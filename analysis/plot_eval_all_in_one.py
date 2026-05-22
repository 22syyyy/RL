import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


RAD2DEG = 180.0 / np.pi


def load_trace_csv(csv_path):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for key, value in row.items():
                if key in {"step", "goal_idx", "segment_step", "done", "at_target"}:
                    parsed[key] = int(float(value))
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0].keys()}


def goal_change_indices(goal_ids):
    indices = [0]
    for idx in range(1, len(goal_ids)):
        if goal_ids[idx] != goal_ids[idx - 1]:
            indices.append(idx)
    return indices


def first_available_key(data, candidates):
    for key in candidates:
        if key in data:
            return key
    return None


def angle_series_deg(data, deg_candidates, rad_candidates=()):
    key = first_available_key(data, deg_candidates)
    if key is not None:
        return data[key]
    key = first_available_key(data, rad_candidates)
    if key is not None:
        return data[key] * RAD2DEG
    raise KeyError(f"Missing angle series. Tried deg={deg_candidates}, rad={rad_candidates}")


def annotate_goals(ax, data, change_idx, axis_key, color="black"):
    for idx in change_idx:
        goal_num = int(data["goal_idx"][idx]) + 1
        ax.text(
            data["time"][idx],
            data[axis_key][idx],
            str(goal_num),
            color=color,
            fontsize=9,
            weight="bold",
        )


def annotate_goals_3d(ax, data, change_idx, color="black"):
    for idx in change_idx:
        goal_num = int(data["goal_idx"][idx]) + 1
        ax.text(
            data["goal_x"][idx],
            data["goal_y"][idx],
            data["goal_z"][idx],
            str(goal_num),
            color=color,
            fontsize=10,
            weight="bold",
        )


def apply_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.titlesize": 12,
            "figure.dpi": 300,
        }
    )


def plot_overview(data, change_idx, out_png, label):
    fig = plt.figure(figsize=(16, 10))
    grid = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1], height_ratios=[1, 1, 1])

    ax3d = fig.add_subplot(grid[0:3, 0], projection="3d")
    ax3d.plot(data["uav_x"], data["uav_y"], data["uav_z"], color="#1f77b4", linewidth=2.0, label=f"{label} UAV")
    if {"payload_x", "payload_y", "payload_z"}.issubset(data.keys()):
        ax3d.plot(
            data["payload_x"],
            data["payload_y"],
            data["payload_z"],
            color="#1f77b4",
            linewidth=1.2,
            alpha=0.45,
            linestyle="--",
            label=f"{label} Payload",
        )
    ax3d.scatter(
        data["goal_x"][change_idx],
        data["goal_y"][change_idx],
        data["goal_z"][change_idx],
        color="black",
        marker="*",
        s=80,
        label="Goals",
    )
    annotate_goals_3d(ax3d, data, change_idx)
    ax3d.set_title("3D Continuous Trajectory")
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.legend(loc="upper right")
    ax3d.view_init(elev=20, azim=45)

    axis_specs = [
        ("uav_x", "payload_x", "goal_x", "X"),
        ("uav_y", "payload_y", "goal_y", "Y"),
        ("uav_z", "payload_z", "goal_z", "Z"),
    ]
    for i, (uav_key, payload_key, goal_key, axis_name) in enumerate(axis_specs):
        ax = fig.add_subplot(grid[i, 1])
        ax.plot(data["time"], data[uav_key], color="#1f77b4", linewidth=1.5, label=f"{label} UAV")
        if payload_key in data:
            ax.plot(
                data["time"],
                data[payload_key],
                color="#1f77b4",
                linewidth=1.0,
                alpha=0.45,
                linestyle="--",
                label=f"{label} Payload",
            )
        ax.plot(data["time"], data[goal_key], color="black", linewidth=1.2, linestyle=":", label="Goal")
        for idx in change_idx[1:]:
            ax.axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, goal_key)
        ax.set_ylabel(f"{axis_name} (m)")
        ax.set_title(f"{axis_name}-axis Tracking", loc="left", fontsize=11)
        if i == 0:
            ax.legend(loc="upper right", ncol=2, frameon=True)
        if i < 2:
            plt.setp(ax.get_xticklabels(), visible=False)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.15, hspace=0.4)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(data, change_idx, out_png, label):
    metric_png = out_png.replace(".png", "_metrics.png")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(data["time"], data["goal_distance"], color="#1f77b4", linewidth=1.5, label=label)
    for idx in change_idx[1:]:
        axes[0].axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[0], data, change_idx, "goal_distance")
    axes[0].set_ylabel("Goal Dist (m)")
    axes[0].set_title("Goal Distance", loc="left")
    axes[0].legend(loc="upper right")

    swing_deg = angle_series_deg(
        data,
        ["payload_swing_deg", "cable_cone_angle_body_deg"],
        ["payload_swing_rad", "cable_cone_angle_body_rad"],
    )
    axes[1].plot(data["time"], swing_deg, color="#1f77b4", linewidth=1.5, label=label)
    for idx in change_idx[1:]:
        axes[1].axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    annot = dict(data)
    annot["swing_plot"] = swing_deg
    annotate_goals(axes[1], annot, change_idx, "swing_plot")
    axes[1].set_ylabel("Swing (deg)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Payload Swing", loc="left")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(metric_png, bbox_inches="tight")
    plt.close(fig)
    return metric_png


def plot_attitude(data, change_idx, out_png, label):
    att_png = out_png.replace(".png", "_attitude.png")
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    specs = [("roll_deg", "Roll"), ("pitch_deg", "Pitch"), ("yaw_deg", "Yaw")]
    for idx, (key, title) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[key], color="#1f77b4", linewidth=1.5, label=label)
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, key)
        ax.set_ylabel("deg")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(att_png, bbox_inches="tight")
    plt.close(fig)
    return att_png


def plot_cable_frames(data, change_idx, out_png, label):
    cable_png = out_png.replace(".png", "_cable_frames.png")
    specs = []
    if first_available_key(data, ["cable_pitch_world", "cable_pitch"]):
        specs.append(("cable_pitch_world", "Cable Pitch in World Frame"))
    if first_available_key(data, ["cable_roll_world", "cable_roll"]):
        specs.append(("cable_roll_world", "Cable Roll in World Frame"))
    if first_available_key(data, ["cable_pitch_body", "theta_1x"]):
        specs.append(("cable_pitch_body", "Cable Pitch in Body Frame"))
    if first_available_key(data, ["cable_roll_body", "theta_1y"]):
        specs.append(("cable_roll_body", "Cable Roll in Body Frame"))
    if first_available_key(data, ["cable_cone_angle_body_deg", "payload_swing_deg"]):
        specs.append(("cable_cone_angle_body_deg", "Swing Magnitude in Body Frame"))
    if not specs:
        return None

    fig, axes = plt.subplots(len(specs), 1, figsize=(12, 3 * len(specs)), sharex=True)
    if len(specs) == 1:
        axes = [axes]
    for idx, (key_hint, title) in enumerate(specs):
        ax = axes[idx]
        if "world" in title.lower():
            angle_deg = angle_series_deg(data, [key_hint, "cable_pitch", "cable_roll"], [f"{key_hint}_rad"])
        elif "body frame" in title.lower() and "swing" not in title.lower():
            fallback = ["theta_1x"] if "pitch" in title.lower() else ["theta_1y"]
            angle_deg = angle_series_deg(data, [key_hint] + fallback, [f"{key_hint}_rad"])
        else:
            angle_deg = angle_series_deg(
                data,
                ["cable_cone_angle_body_deg", "payload_swing_deg"],
                ["cable_cone_angle_body_rad", "payload_swing_rad"],
            )
        ax.plot(data["time"], angle_deg, color="#1f77b4", linewidth=1.5, label=label)
        annot = dict(data)
        annot["plot_angle"] = angle_deg
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, annot, change_idx, "plot_angle")
        ax.set_ylabel("deg")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(cable_png, bbox_inches="tight")
    plt.close(fig)
    return cable_png


def plot_low_level_tracking(data, change_idx, out_png, label):
    specs = []
    p_cmd = first_available_key(data, ["p_cmd", "roll_rate_cmd"])
    q_cmd = first_available_key(data, ["q_cmd", "pitch_rate_cmd"])
    r_cmd = first_available_key(data, ["r_cmd", "yaw_rate_cmd"])
    p = first_available_key(data, ["p", "roll_rate"])
    q = first_available_key(data, ["q", "pitch_rate"])
    r = first_available_key(data, ["r", "yaw_rate"])
    if p_cmd and p:
        specs.append((p_cmd, p, "Body Rate p Command vs Actual", "rad/s"))
    if q_cmd and q:
        specs.append((q_cmd, q, "Body Rate q Command vs Actual", "rad/s"))
    if r_cmd and r:
        specs.append((r_cmd, r, "Body Rate r Command vs Actual", "rad/s"))
    if "throttle_cmd" in data and "uav_vz" in data:
        specs.append(("throttle_cmd", "uav_vz", "Throttle vs Vertical Velocity", "cmd / m/s"))
    if not specs:
        return None

    low_png = out_png.replace(".png", "_low_level_tracking.png")
    fig, axes = plt.subplots(len(specs), 1, figsize=(12, 3 * len(specs)), sharex=True)
    if len(specs) == 1:
        axes = [axes]
    for idx, (cmd_key, actual_key, title, ylabel) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color="#d62728", linewidth=1.5, label=f"{label} Cmd")
        ax.plot(data["time"], data[actual_key], color="#1f77b4", linewidth=1.5, label=f"{label} Actual")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, actual_key)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(low_png, bbox_inches="tight")
    plt.close(fig)
    return low_png


def plot_high_level_velocity(data, change_idx, out_png, label):
    required = {"vx_cmd", "vy_cmd", "vz_cmd", "uav_vx", "uav_vy", "uav_vz"}
    if not required.issubset(data.keys()):
        return None

    vel_png = out_png.replace(".png", "_high_level_velocity.png")
    specs = [
        ("vx_cmd", "uav_vx", "Vx Command vs Actual"),
        ("vy_cmd", "uav_vy", "Vy Command vs Actual"),
        ("vz_cmd", "uav_vz", "Vz Command vs Actual"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for idx, (cmd_key, actual_key, title) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color="#d62728", linewidth=1.5, label=f"{label} Cmd")
        ax.plot(data["time"], data[actual_key], color="#1f77b4", linewidth=1.5, label=f"{label} Actual")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, actual_key)
        ax.set_ylabel("m/s")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(vel_png, bbox_inches="tight")
    plt.close(fig)
    return vel_png


def plot_uav_velocity_actual(data, change_idx, out_png, label):
    required = {"uav_vx", "uav_vy", "uav_vz"}
    if not required.issubset(data.keys()):
        return None

    vel_png = out_png.replace(".png", "_uav_velocity.png")
    specs = [
        ("uav_vx", "UAV Vx"),
        ("uav_vy", "UAV Vy"),
        ("uav_vz", "UAV Vz"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for idx, (key, title) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[key], color="#1f77b4", linewidth=1.5, label=label)
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, key)
        ax.set_ylabel("m/s")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(vel_png, bbox_inches="tight")
    plt.close(fig)
    return vel_png


def plot_px4_internal(data, change_idx, out_png):
    required = {
        "acc_cmd_x",
        "acc_cmd_y",
        "acc_cmd_z",
        "rate_sp_x",
        "rate_sp_y",
        "rate_sp_z",
        "thrust_cmd",
        "torque_x",
        "torque_y",
        "torque_z",
    }
    if not required.issubset(data.keys()):
        return None

    rate_x = first_available_key(data, ["p", "roll_rate"])
    rate_y = first_available_key(data, ["q", "pitch_rate"])
    rate_z = first_available_key(data, ["r", "yaw_rate"])
    if not all([rate_x, rate_y, rate_z]):
        return None

    px4_png = out_png.replace(".png", "_px4_internal.png")
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    for key, name in [("acc_cmd_x", "Acc X"), ("acc_cmd_y", "Acc Y"), ("acc_cmd_z", "Acc Z")]:
        axes[0].plot(data["time"], data[key], linewidth=1.2, label=name)
    for change in change_idx[1:]:
        axes[0].axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[0], data, change_idx, "acc_cmd_z")
    axes[0].set_ylabel("m/s^2")
    axes[0].set_title("Acceleration Command", loc="left")
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].plot(data["time"], data["rate_sp_x"], linewidth=1.2, label="rate_sp_x")
    axes[1].plot(data["time"], data[rate_x], linewidth=1.2, label=rate_x)
    axes[1].plot(data["time"], data["rate_sp_y"], linewidth=1.2, label="rate_sp_y")
    axes[1].plot(data["time"], data[rate_y], linewidth=1.2, label=rate_y)
    axes[1].plot(data["time"], data["rate_sp_z"], linewidth=1.2, label="rate_sp_z")
    axes[1].plot(data["time"], data[rate_z], linewidth=1.2, label=rate_z)
    for change in change_idx[1:]:
        axes[1].axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[1], data, change_idx, "rate_sp_z")
    axes[1].set_ylabel("rad/s")
    axes[1].set_title("Body Rate Setpoint vs Actual", loc="left")
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(data["time"], data["thrust_cmd"], linewidth=1.4, label="thrust_cmd")
    for change in change_idx[1:]:
        axes[2].axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[2], data, change_idx, "thrust_cmd")
    axes[2].set_ylabel("cmd")
    axes[2].set_title("Collective Thrust Command", loc="left")
    axes[2].legend(loc="upper right")

    axes[3].plot(data["time"], data["torque_x"], linewidth=1.2, label="torque_x")
    axes[3].plot(data["time"], data["torque_y"], linewidth=1.2, label="torque_y")
    axes[3].plot(data["time"], data["torque_z"], linewidth=1.2, label="torque_z")
    for change in change_idx[1:]:
        axes[3].axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[3], data, change_idx, "torque_z")
    axes[3].set_ylabel("cmd")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Torque Command", loc="left")
    axes[3].legend(loc="upper right", ncol=3)

    plt.tight_layout()
    plt.savefig(px4_png, bbox_inches="tight")
    plt.close(fig)
    return px4_png


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True, help="Base overview PNG path. Other figures use this stem.")
    parser.add_argument("--label", default="Model")
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
    change_idx = goal_change_indices(data["goal_idx"])
    apply_plot_style()

    generated = []
    plot_overview(data, change_idx, args.output, args.label)
    generated.append(args.output)

    metric_png = plot_metrics(data, change_idx, args.output, args.label)
    generated.append(metric_png)

    att_png = plot_attitude(data, change_idx, args.output, args.label)
    generated.append(att_png)

    cable_png = plot_cable_frames(data, change_idx, args.output, args.label)
    if cable_png is not None:
        generated.append(cable_png)

    low_png = plot_low_level_tracking(data, change_idx, args.output, args.label)
    if low_png is not None:
        generated.append(low_png)

    vel_png = plot_high_level_velocity(data, change_idx, args.output, args.label)
    if vel_png is not None:
        generated.append(vel_png)
    else:
        vel_actual_png = plot_uav_velocity_actual(data, change_idx, args.output, args.label)
        if vel_actual_png is not None:
            generated.append(vel_actual_png)

    px4_png = plot_px4_internal(data, change_idx, args.output)
    if px4_png is not None:
        generated.append(px4_png)

    print("Generated:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
