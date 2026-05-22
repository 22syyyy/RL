import argparse
import csv
import math
import os
from datetime import datetime

import genesis as gs
import matplotlib.pyplot as plt
import numpy as np

from px4like_controller_bench import (
    PX4ControllerBench,
    SUSPENDED_SYSTEM_URDF,
    build_trace_row,
    load_env_cfg,
)


def spiral_target(base_init_pos, t, warmup_s, radius_start, radius_rate, angular_hz, climb_rate):
    target = np.array(base_init_pos, dtype=np.float64).copy()
    if t < warmup_s:
        return target, 0.0

    local_t = t - warmup_s
    radius = radius_start + radius_rate * local_t
    omega = 2.0 * math.pi * angular_hz
    target[0] += radius * math.cos(omega * local_t)
    target[1] += radius * math.sin(omega * local_t)
    target[2] += climb_rate * local_t
    return target, 0.0


def save_csv(rows, csv_path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved csv to {csv_path}")


def plot_spiral_trace(rows, png_path):
    time = np.array([row["time"] for row in rows], dtype=np.float64)
    uav_x = np.array([row["uav_x"] for row in rows], dtype=np.float64)
    uav_y = np.array([row["uav_y"] for row in rows], dtype=np.float64)
    uav_z = np.array([row["uav_z"] for row in rows], dtype=np.float64)
    target_x = np.array([row["target_x"] for row in rows], dtype=np.float64)
    target_y = np.array([row["target_y"] for row in rows], dtype=np.float64)
    target_z = np.array([row["target_z"] for row in rows], dtype=np.float64)

    fig = plt.figure(figsize=(14, 10))
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")

    ax1.plot(time, target_x, label="target_x", color="tab:red")
    ax1.plot(time, uav_x, label="uav_x", color="tab:blue")
    ax1.plot(time, target_y, label="target_y", color="tab:orange")
    ax1.plot(time, uav_y, label="uav_y", color="tab:green")
    ax1.set_title("XY vs Time")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("m")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(time, target_z, label="target_z", color="tab:red")
    ax2.plot(time, uav_z, label="uav_z", color="tab:blue")
    ax2.set_title("Z vs Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("m")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3.plot(target_x, target_y, label="target_xy", color="tab:red")
    ax3.plot(uav_x, uav_y, label="uav_xy", color="tab:blue")
    ax3.set_title("Top View (XY)")
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("y (m)")
    ax3.axis("equal")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    ax4.plot(target_x, target_y, target_z, label="target_3d", color="tab:red")
    ax4.plot(uav_x, uav_y, uav_z, label="uav_3d", color="tab:blue")
    ax4.set_title("3D Spiral Trace")
    ax4.set_xlabel("x (m)")
    ax4.set_ylabel("y (m)")
    ax4.set_zlabel("z (m)")
    ax4.legend()

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {png_path}")


def plot_pos_vel_bodyrate(rows, png_path):
    time = np.array([row["time"] for row in rows], dtype=np.float64)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    axes = axes.reshape(3, 3)

    for col, axis in enumerate(["x", "y", "z"]):
        axes[0, col].plot(time, [row[f"target_{axis}"] for row in rows], label=f"target_{axis}")
        axes[0, col].plot(time, [row[f"uav_{axis}"] for row in rows], label=f"uav_{axis}")
        axes[0, col].set_title(f"Position {axis.upper()}")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend()

    for col, axis in enumerate(["x", "y", "z"]):
        axes[1, col].plot(time, [row[f"v{axis}_cmd"] for row in rows], label=f"v{axis}_cmd")
        axes[1, col].plot(time, [row[f"uav_v{axis}"] for row in rows], label=f"uav_v{axis}")
        axes[1, col].set_title(f"Velocity {axis.upper()}")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend()

    for col, axis in enumerate(["p", "q", "r"]):
        cmd_key = {"p": "p_cmd", "q": "q_cmd", "r": "r_cmd"}[axis]
        axes[2, col].plot(time, [row[cmd_key] for row in rows], label=cmd_key)
        axes[2, col].plot(time, [row[axis] for row in rows], label=axis)
        axes[2, col].set_title(f"Body Rate {axis.upper()}")
        axes[2, col].set_xlabel("Time (s)")
        axes[2, col].grid(True, alpha=0.3)
        axes[2, col].legend()

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"saved state plot to {png_path}")


def plot_error_rho_xi_grid(time, err_series, rho_series, titles, png_path, prefix):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    axes = axes.reshape(2, 3)

    for col in range(3):
        err = np.array(err_series[col], dtype=np.float64)
        rho = np.array(rho_series[col], dtype=np.float64)
        xi = err / np.maximum(rho, 1e-9)

        axes[0, col].plot(time, err, label=f"{prefix}_err_{titles[col].lower()}")
        axes[0, col].plot(time, rho, label=f"rho_{prefix}_{titles[col].lower()}")
        axes[0, col].plot(time, -rho, linestyle="--", color="tab:gray")
        axes[0, col].set_title(f"{titles[col]} Error vs Rho")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend()

        axes[1, col].plot(time, xi, label=f"xi_{prefix}_{titles[col].lower()}")
        axes[1, col].axhline(1.0, linestyle="--", color="tab:red", alpha=0.5)
        axes[1, col].axhline(-1.0, linestyle="--", color="tab:red", alpha=0.5)
        axes[1, col].set_title(f"Normalized {titles[col]} Error Xi")
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend()

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"saved diagnostic plot to {png_path}")


def plot_ppc_error_diagnostics(rows, png_prefix):
    time = np.array([row["time"] for row in rows], dtype=np.float64)

    plot_error_rho_xi_grid(
        time=time,
        err_series=[[row[f"ppc_pos_err_{axis}"] for row in rows] for axis in ["x", "y", "z"]],
        rho_series=[[row[f"ppc_rho_pos_{axis}"] if f"ppc_rho_pos_{axis}" in rows[0] else 0.0 for row in rows] for axis in ["x", "y", "z"]],
        titles=["Position X", "Position Y", "Position Z"],
        png_path=f"{png_prefix}_pos.png",
        prefix="pos",
    )
    plot_error_rho_xi_grid(
        time=time,
        err_series=[[row[f"ppc_vel_err_{axis}"] for row in rows] for axis in ["x", "y", "z"]],
        rho_series=[[row[f"ppc_rho_vel_{axis}"] for row in rows] for axis in ["x", "y", "z"]],
        titles=["Velocity X", "Velocity Y", "Velocity Z"],
        png_path=f"{png_prefix}_vel.png",
        prefix="vel",
    )
    plot_error_rho_xi_grid(
        time=time,
        err_series=[[row[f"ppc_angular_err_{axis}"] for row in rows] for axis in ["x", "y", "z"]],
        rho_series=[[row[f"ppc_rho_ang_{axis}"] for row in rows] for axis in ["x", "y", "z"]],
        titles=["Angular X", "Angular Y", "Angular Z"],
        png_path=f"{png_prefix}_ang.png",
        prefix="ang",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default=None)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--urdf", type=str, default=SUSPENDED_SYSTEM_URDF)
    parser.add_argument("--hover_thrust", type=float, default=0.53)
    parser.add_argument("--duration_s", type=float, default=20.0)
    parser.add_argument("--warmup_s", type=float, default=1.0)
    parser.add_argument("--radius_start", type=float, default=0.2)
    parser.add_argument("--radius_rate", type=float, default=0.03)
    parser.add_argument("--angular_hz", type=float, default=0.12)
    parser.add_argument("--climb_rate", type=float, default=0.05)
    parser.add_argument("--min_hover_scale", type=float, default=0.75)
    parser.add_argument("--max_hover_scale", type=float, default=1.35)
    parser.add_argument("--ppc_freeze_rho", action="store_true", default=False)
    parser.add_argument("--plot_only", action="store_true", default=False)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    if args.plot_only:
        if not args.csv:
            raise ValueError("--plot_only requires --csv")
        rows = []
        with open(args.csv, "r", newline="") as f:
            for row in csv.DictReader(f):
                rows.append({k: float(v) if k not in {"controller_mode", "sequence"} else v for k, v in row.items()})
        png_path = os.path.splitext(args.csv)[0] + "_spiral.png"
        state_png = os.path.splitext(args.csv)[0] + "_state.png"
        plot_spiral_trace(rows, png_path)
        plot_pos_vel_bodyrate(rows, state_png)
        if "ppc_vel_err_x" in rows[0]:
            ppc_png = os.path.splitext(args.csv)[0] + "_ppc_errors.png"
            plot_ppc_error_diagnostics(rows, ppc_png)
        return

    gs.init()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_cfg, log_dir = load_env_cfg(current_dir, args.exp_name)
    env_cfg["visualize_camera"] = args.record
    env_cfg["max_visualize_FPS"] = 60
    env_cfg["controller_hover_thrust"] = args.hover_thrust

    bench = PX4ControllerBench(
        env_cfg=env_cfg,
        urdf_path=args.urdf,
        device=args.device,
        show_viewer=args.vis,
        record=args.record,
        controller_mode="ppc",
        min_hover_scale=args.min_hover_scale,
        max_hover_scale=args.max_hover_scale,
        ppc_freeze_rho=args.ppc_freeze_rho,
    )

    rows = []
    max_steps = int(args.duration_s / bench.dt)
    base_init = bench.base_init_pos.detach().cpu().numpy()

    if args.record:
        bench.cam.start_recording()

    for step_idx in range(max_steps):
        t = step_idx * bench.dt
        target_pos, target_yaw = spiral_target(
            base_init_pos=base_init,
            t=t,
            warmup_s=args.warmup_s,
            radius_start=args.radius_start,
            radius_rate=args.radius_rate,
            angular_hz=args.angular_hz,
            climb_rate=args.climb_rate,
        )
        if t < args.warmup_s:
            bench.controller.reset_time_origin(t)
        elif abs(t - args.warmup_s) < 0.5 * bench.dt:
            bench.controller.reset_time_origin(t)
        bench.step_position_command(target_pos, target_yaw, t)
        rows.append(build_trace_row(bench, step_idx, "spiral_position"))

    eval_dir = os.path.join(log_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    stem = f"spiral_{bench.urdf_stem}_{datetime.now().strftime('%H%M%S')}"
    csv_path = os.path.join(eval_dir, f"{stem}.csv")
    png_path = os.path.join(eval_dir, f"{stem}.png")
    state_png_path = os.path.join(eval_dir, f"{stem}_state.png")
    ppc_png_path = os.path.join(eval_dir, f"{stem}_ppc_errors.png")

    save_csv(rows, csv_path)
    plot_spiral_trace(rows, png_path)
    plot_pos_vel_bodyrate(rows, state_png_path)
    if "ppc_vel_err_x" in rows[0]:
        plot_ppc_error_diagnostics(rows, ppc_png_path)

    if args.record:
        video_path = os.path.join(eval_dir, f"{stem}.mp4")
        bench.cam.stop_recording(save_to_filename=video_path, fps=env_cfg["max_visualize_FPS"])
        print(f"saved video to {video_path}")


if __name__ == "__main__":
    main()
