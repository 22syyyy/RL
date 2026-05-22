import argparse
import csv
import math
import os
from datetime import datetime

import genesis as gs
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from path import RRT, eval_bspline, generate_bspline_path, optimize_path_with_casadi, point_to_aabb_distance
from px4like_controller_bench import PX4ControllerBench, SUSPENDED_SYSTEM_URDF, build_trace_row, load_env_cfg
from test import plot_pos_vel_bodyrate, plot_ppc_error_diagnostics


def make_box_corners(center, size):
    center = np.asarray(center, dtype=float)
    size = np.asarray(size, dtype=float)
    half = size / 2.0
    min_p = center - half
    max_p = center + half
    return np.array(
        [
            [min_p[0], min_p[1], min_p[2]],
            [min_p[0], min_p[1], max_p[2]],
            [min_p[0], max_p[1], min_p[2]],
            [min_p[0], max_p[1], max_p[2]],
            [max_p[0], min_p[1], min_p[2]],
            [max_p[0], min_p[1], max_p[2]],
            [max_p[0], max_p[1], min_p[2]],
            [max_p[0], max_p[1], max_p[2]],
        ],
        dtype=float,
    )


def build_static_obstacles():
    return [
        make_box_corners(center=(0.55, 0.0, 1.0), size=(0.25, 0.60, 1.0)),
        make_box_corners(center=(1.10, 0.75, 1.10), size=(0.40, 0.40, 0.9)),
        make_box_corners(center=(1.10, -0.75, 1.10), size=(0.40, 0.40, 0.9)),
    ]


def sample_reference(ctrl_pts, dt_ctrl, t, total_time):
    if t <= 0.0:
        pos = np.asarray(ctrl_pts[0], dtype=float)
        return pos, np.zeros(3, dtype=float), np.zeros(3, dtype=float)
    local_t = min(max(t, 0.0), max(total_time - 1e-6, 0.0))
    pos, vel, acc, _, _ = eval_bspline(ctrl_pts, local_t, delta_t=dt_ctrl)
    return np.asarray(pos, dtype=float), np.asarray(vel, dtype=float), np.asarray(acc, dtype=float)


def min_clearance_to_boxes(point, obstacle_corners, robot_radius=0.10):
    clearances = [point_to_aabb_distance(point, corners) - robot_radius for corners in obstacle_corners]
    return float(min(clearances)) if clearances else float("inf")


def cuboid_faces(c):
    return [
        [c[0], c[1], c[3], c[2]],
        [c[4], c[5], c[7], c[6]],
        [c[0], c[1], c[5], c[4]],
        [c[2], c[3], c[7], c[6]],
        [c[0], c[2], c[6], c[4]],
        [c[1], c[3], c[7], c[5]],
    ]


def plot_simulation(rows, obstacle_corners, rrt_path, planned_curve, png_path):
    time = np.array([row["time"] for row in rows], dtype=np.float64)
    uav = np.array([[row["uav_x"], row["uav_y"], row["uav_z"]] for row in rows], dtype=np.float64)
    ref = np.array([[row["target_x"], row["target_y"], row["target_z"]] for row in rows], dtype=np.float64)
    clearance = np.array([row["clearance"] for row in rows], dtype=np.float64)

    fig = plt.figure(figsize=(14, 10))
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    for corners in obstacle_corners:
        poly = Poly3DCollection(cuboid_faces(corners), facecolors="tab:red", edgecolors="k", linewidths=0.5, alpha=0.15)
        ax1.add_collection3d(poly)
    if len(rrt_path) > 0:
        rrt = np.asarray(rrt_path, dtype=float)
        ax1.plot(rrt[:, 0], rrt[:, 1], rrt[:, 2], "--", color="tab:orange", label="rrt_path")
    if len(planned_curve) > 0:
        curve = np.asarray(planned_curve, dtype=float)
        ax1.plot(curve[:, 0], curve[:, 1], curve[:, 2], color="tab:red", label="planned_curve")
    ax1.plot(uav[:, 0], uav[:, 1], uav[:, 2], color="tab:blue", label="uav")
    ax1.set_title("3D Plan vs Tracking")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")
    ax1.legend()
    ax1.view_init(elev=24, azim=-48)

    ax2.plot(ref[:, 0], ref[:, 1], color="tab:red", label="reference_xy")
    ax2.plot(uav[:, 0], uav[:, 1], color="tab:blue", label="uav_xy")
    for corners in obstacle_corners:
        xs = corners[:, 0]
        ys = corners[:, 1]
        ax2.add_patch(
            plt.Rectangle(
                (float(xs.min()), float(ys.min())),
                float(xs.max() - xs.min()),
                float(ys.max() - ys.min()),
                facecolor="tab:red",
                edgecolor="k",
                alpha=0.15,
            )
        )
    ax2.set_title("Top View")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.axis("equal")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3.plot(time, ref[:, 2], color="tab:red", label="target_z")
    ax3.plot(time, uav[:, 2], color="tab:blue", label="uav_z")
    ax3.set_title("Z Tracking")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("m")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    ax4.plot(time, clearance, color="tab:green", label="clearance")
    ax4.axhline(0.0, linestyle="--", color="tab:red", alpha=0.6)
    ax4.set_title("Minimum Obstacle Clearance")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("m")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {png_path}")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved csv to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default=None)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--urdf", type=str, default=SUSPENDED_SYSTEM_URDF)
    parser.add_argument("--hover_thrust", type=float, default=0.53)
    parser.add_argument("--warmup_s", type=float, default=1.0)
    parser.add_argument("--duration_s", type=float, default=16.0)
    parser.add_argument("--start", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    parser.add_argument("--goal", type=float, nargs=3, default=[1.8, 0.0, 1.2])
    parser.add_argument("--fixed_z", type=float, default=1.0)
    parser.add_argument("--robot_radius", type=float, default=0.10)
    parser.add_argument("--planner_expand_dis", type=float, default=0.2)
    parser.add_argument("--planner_resolution", type=float, default=0.03)
    parser.add_argument("--planner_max_iter", type=int, default=1500)
    parser.add_argument("--rand_area", type=float, nargs=2, default=[-2.0, 2.5])
    parser.add_argument("--dt_init", type=float, default=0.15)
    parser.add_argument("--safe_margin", type=float, default=0.08)
    parser.add_argument("--min_hover_scale", type=float, default=0.75)
    parser.add_argument("--max_hover_scale", type=float, default=1.35)
    parser.add_argument("--ppc_freeze_rho", action="store_true", default=False)
    args = parser.parse_args()

    gs.init()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_cfg, log_dir = load_env_cfg(current_dir, args.exp_name)
    env_cfg["visualize_camera"] = args.record
    env_cfg["max_visualize_FPS"] = 60
    env_cfg["controller_hover_thrust"] = args.hover_thrust
    env_cfg["base_init_pos"] = list(args.start)

    obstacle_corners = build_static_obstacles()
    rrt = RRT(
        start=args.start,
        goal=args.goal,
        obstacle_corners=obstacle_corners,
        rand_area=tuple(args.rand_area),
        expand_dis=args.planner_expand_dis,
        path_resolution=args.planner_resolution,
        max_iter=args.planner_max_iter,
        robot_radius=args.robot_radius,
    )
    rrt_path = rrt.planning()
    if rrt_path is None:
        raise RuntimeError("RRT failed to find a path")

    ctrl_pts, dt_ctrl = optimize_path_with_casadi(
        path=rrt_path,
        obstacles=obstacle_corners,
        safe_margin=args.safe_margin,
        dt_init=args.dt_init,
        v_max=2.5,
    )
    planned_curve = generate_bspline_path(ctrl_pts, dt=dt_ctrl)
    total_ref_time = max((len(ctrl_pts) - 4) * dt_ctrl, 0.0)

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
    if args.record:
        bench.cam.start_recording()

    for step_idx in range(max_steps):
        t = step_idx * bench.dt
        if t < args.warmup_s:
            target_pos = np.asarray(args.start, dtype=float)
            target_yaw = 0.0
            bench.controller.reset_time_origin(t)
        else:
            local_t = t - args.warmup_s
            if abs(local_t) < 0.5 * bench.dt:
                bench.controller.reset_time_origin(t)
            target_pos, _, _ = sample_reference(ctrl_pts, dt_ctrl, local_t, total_ref_time)
            target_pos = np.asarray(target_pos, dtype=float).copy()
            target_pos[2] = args.fixed_z
            target_yaw = 0.0

        bench.step_position_command(target_pos, target_yaw, t)
        row = build_trace_row(bench, step_idx, "planned_path_tracking")
        row["clearance"] = min_clearance_to_boxes(
            np.array([row["uav_x"], row["uav_y"], row["uav_z"]], dtype=float),
            obstacle_corners,
            robot_radius=args.robot_radius,
        )
        rows.append(row)

    eval_dir = os.path.join(log_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    stem = f"simulation_{bench.urdf_stem}_{datetime.now().strftime('%H%M%S')}"
    csv_path = os.path.join(eval_dir, f"{stem}.csv")
    png_path = os.path.join(eval_dir, f"{stem}.png")
    state_png_path = os.path.join(eval_dir, f"{stem}_state.png")
    ppc_png_prefix = os.path.join(eval_dir, f"{stem}_ppc_errors")
    save_csv(rows, csv_path)
    plot_simulation(rows, obstacle_corners, rrt_path, planned_curve, png_path)
    plot_pos_vel_bodyrate(rows, state_png_path)
    if "ppc_vel_err_x" in rows[0]:
        plot_ppc_error_diagnostics(rows, ppc_png_prefix)

    if args.record:
        video_path = os.path.join(eval_dir, f"{stem}.mp4")
        bench.cam.stop_recording(save_to_filename=video_path, fps=env_cfg["max_visualize_FPS"])
        print(f"saved video to {video_path}")


if __name__ == "__main__":
    main()
