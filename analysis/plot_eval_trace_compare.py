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
                    try:
                        parsed[key] = float(value)
                    except ValueError:
                        parsed[key] = value
            rows.append(parsed)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return rows


def extract_arrays(rows):
    return {key: np.array([row[key] for row in rows]) for key in rows[0].keys()}


def vector_norm(data, keys):
    return np.sqrt(sum(np.square(data[key]) for key in keys))


def disturbance_spans(data):
    if "disturbance_active" not in data:
        return []
    active = data["disturbance_active"] > 0.5
    if not np.any(active):
        return []

    times = data["time"]
    spans = []
    start = None
    for idx, is_active in enumerate(active):
        if is_active and start is None:
            start = times[idx]
        if start is not None and (not is_active or idx == len(active) - 1):
            end_idx = idx if is_active else max(0, idx - 1)
            spans.append((start, times[end_idx]))
            start = None
    return spans


def mark_disturbance(ax, data):
    for start, end in disturbance_spans(data):
        ax.axvspan(start, end, color="#ff7f0e", alpha=0.18, label="Disturbance")


def dedupe_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label not in unique_labels:
            unique_handles.append(handle)
            unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, **kwargs)


def goal_change_indices(goal_ids):
    indices = [0]
    for idx in range(1, len(goal_ids)):
        if goal_ids[idx] != goal_ids[idx - 1]:
            indices.append(idx)
    return indices


def annotate_goals_3d(ax, data, change_idx, color):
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


def annotate_goals_2d(ax, data, change_idx, axis_key, color):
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


def setup_plot_style():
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


def get_command_tracking_specs(data):
    if {"vx_cmd", "vy_cmd", "vz_cmd"}.issubset(data.keys()):
        return [
            ("vx_cmd", "uav_vx", "Vx", "m/s"),
            ("vy_cmd", "uav_vy", "Vy", "m/s"),
            ("vz_cmd", "uav_vz", "Vz", "m/s"),
        ], "_velocity_cmd.png"

    return [
        (first_available_key(data, ["p_cmd", "roll_rate_cmd"]), first_available_key(data, ["p", "roll_rate"]), "Body Rate p", "rad/s"),
        (first_available_key(data, ["q_cmd", "pitch_rate_cmd"]), first_available_key(data, ["q", "pitch_rate"]), "Body Rate q", "rad/s"),
        (first_available_key(data, ["r_cmd", "yaw_rate_cmd"]), first_available_key(data, ["r", "yaw_rate"]), "Body Rate r", "rad/s"),
        ("throttle_cmd", "uav_vz", "Throttle vs Vertical Velocity", "mixed"),
    ], "_command_tracking.png"


def make_cmd_plot_title(title):
    if title == "Throttle vs Vertical Velocity":
        return title
    return f"{title} Command vs Actual"


def make_cmd_ylabel(unit):
    if unit == "mixed":
        return "cmd / m/s"
    return unit


def first_available_key(data, candidates):
    for key in candidates:
        if key in data:
            return key
    return None


def angle_series_deg(data, deg_candidates, rad_candidates):
    key = first_available_key(data, deg_candidates)
    if key is not None:
        return data[key]
    key = first_available_key(data, rad_candidates)
    if key is not None:
        return data[key] * RAD2DEG
    raise KeyError(f"Missing angle series. Tried deg={deg_candidates}, rad={rad_candidates}")


def get_low_level_tracking_specs(data):
    specs = []
    p_cmd = first_available_key(data, ["p_cmd", "roll_rate_cmd"])
    q_cmd = first_available_key(data, ["q_cmd", "pitch_rate_cmd"])
    r_cmd = first_available_key(data, ["r_cmd", "yaw_rate_cmd"])
    p = first_available_key(data, ["p", "roll_rate"])
    q = first_available_key(data, ["q", "pitch_rate"])
    r = first_available_key(data, ["r", "yaw_rate"])
    if p_cmd and p:
        specs.append((p_cmd, p, "Body Rate p", "rad/s"))
    if q_cmd and q:
        specs.append((q_cmd, q, "Body Rate q", "rad/s"))
    if r_cmd and r:
        specs.append((r_cmd, r, "Body Rate r", "rad/s"))
    if {"throttle_cmd", "uav_vz"}.issubset(data.keys()):
        specs.append(("throttle_cmd", "uav_vz", "Throttle vs Vertical Velocity", "mixed"))
    return specs


def plot_command_tracking(data, change_idx, out_png, primary_color, secondary_color, label):
    cmd_specs, cmd_suffix = get_command_tracking_specs(data)
    save_path = out_png.replace(".png", cmd_suffix)
    fig, axes = plt.subplots(len(cmd_specs), 1, figsize=(12, 3 * len(cmd_specs)), sharex=True)
    if len(cmd_specs) == 1:
        axes = [axes]
    for idx, (cmd_key, actual_key, title, unit) in enumerate(cmd_specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color=primary_color, linewidth=1.5, label=f"{label} Cmd")
        ax.plot(data["time"], data[actual_key], color=secondary_color, linewidth=1.5, label=f"{label} Actual")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data)
        annotate_goals_2d(ax, data, change_idx, actual_key, color="black")
        ax.set_ylabel(make_cmd_ylabel(unit))
        ax.set_title(make_cmd_plot_title(title), loc="left")
        dedupe_legend(ax, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_low_level_tracking(data, change_idx, out_png, primary_color, secondary_color, label):
    cmd_specs = get_low_level_tracking_specs(data)
    if not cmd_specs:
        return None
    save_path = out_png.replace(".png", "_low_level_tracking.png")
    fig, axes = plt.subplots(len(cmd_specs), 1, figsize=(12, 3 * len(cmd_specs)), sharex=True)
    if len(cmd_specs) == 1:
        axes = [axes]
    for idx, (cmd_key, actual_key, title, unit) in enumerate(cmd_specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color=primary_color, linewidth=1.5, label=f"{label} Cmd")
        ax.plot(data["time"], data[actual_key], color=secondary_color, linewidth=1.5, label=f"{label} Actual")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data)
        annotate_goals_2d(ax, data, change_idx, actual_key, color="black")
        ax.set_ylabel(make_cmd_ylabel(unit))
        ax.set_title(make_cmd_plot_title(title), loc="left")
        dedupe_legend(ax, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_single_trace(rows, out_png, label):
    data = extract_arrays(rows)
    change_idx = goal_change_indices(data["goal_idx"])
    setup_plot_style()

    fig = plt.figure(figsize=(16, 10))
    grid = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1], height_ratios=[1, 1, 1])

    ax3d = fig.add_subplot(grid[0:3, 0], projection="3d")
    ax3d.plot(
        data["uav_x"], data["uav_y"], data["uav_z"],
        color="#1f77b4", linewidth=2.0, label=f"{label} UAV"
    )
    ax3d.plot(
        data["payload_x"], data["payload_y"], data["payload_z"],
        color="#1f77b4", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label} Payload"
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
    annotate_goals_3d(ax3d, data, change_idx, color="black")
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
        ax.plot(
            data["time"],
            data[payload_key],
            color="#1f77b4",
            linewidth=1.0,
            alpha=0.45,
            linestyle="--",
            label=f"{label} Payload",
        )
        ax.plot(
            data["time"],
            data[goal_key],
            color="black",
            linewidth=1.2,
            linestyle=":",
            label="Goal",
        )
        for idx in change_idx[1:]:
            ax.axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data)
        annotate_goals_2d(ax, data, change_idx, goal_key, color="black")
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

    metric_png = out_png.replace(".png", "_metrics.png")
    fig_metric, axes_metric = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes_metric[0].plot(data["time"], data["goal_distance"], color="#1f77b4", linewidth=1.5, label=label)
    for idx in change_idx[1:]:
        axes_metric[0].axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(axes_metric[0], data)
    annotate_goals_2d(axes_metric[0], data, change_idx, "goal_distance", color="black")
    axes_metric[0].set_ylabel("Goal Dist (m)")
    axes_metric[0].set_title("Goal Distance", loc="left")
    axes_metric[0].legend(loc="upper right")

    swing_deg = angle_series_deg(data, ["payload_swing_deg", "cable_cone_angle_body_deg"], ["payload_swing_rad", "cable_cone_angle_body_rad"])
    axes_metric[1].plot(data["time"], swing_deg, color="#1f77b4", linewidth=1.5, label=label)
    for idx in change_idx[1:]:
        axes_metric[1].axvline(data["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(axes_metric[1], data)
    swing_annot = dict(data)
    swing_annot["payload_swing_plot"] = swing_deg
    annotate_goals_2d(axes_metric[1], swing_annot, change_idx, "payload_swing_plot", color="black")
    axes_metric[1].set_ylabel("Swing (deg)")
    axes_metric[1].set_xlabel("Time (s)")
    axes_metric[1].set_title("Payload Swing", loc="left")
    axes_metric[1].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(metric_png, bbox_inches="tight")
    plt.close(fig_metric)

    att_png = out_png.replace(".png", "_attitude.png")
    fig_att, axes_att = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    att_specs = [
        ("roll_deg", "Roll"),
        ("pitch_deg", "Pitch"),
        ("yaw_deg", "Yaw"),
    ]
    for idx, (key, title) in enumerate(att_specs):
        ax = axes_att[idx]
        ax.plot(data["time"], data[key], color="#1f77b4", linewidth=1.5, label=label)
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data)
        annotate_goals_2d(ax, data, change_idx, key, color="black")
        ax.set_ylabel("deg")
        ax.set_title(f"{title}", loc="left")
        ax.legend(loc="upper right")
    axes_att[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(att_png, bbox_inches="tight")
    plt.close(fig_att)

    cable_png = out_png.replace(".png", "_cable_frames.png")
    cable_specs = [
        (first_available_key(data, ["cable_pitch_world", "cable_pitch"]), "Cable Pitch in World Frame"),
        (first_available_key(data, ["cable_roll_world", "cable_roll"]), "Cable Roll in World Frame"),
        (first_available_key(data, ["cable_pitch_body", "theta_1x"]), "Cable Pitch in Body Frame"),
        (first_available_key(data, ["cable_roll_body", "theta_1y"]), "Cable Roll in Body Frame"),
        (first_available_key(data, ["cable_cone_angle_body_rad", "payload_swing_rad"]), "Swing Magnitude in Body Frame"),
    ]
    fig_cable, axes_cable = plt.subplots(len(cable_specs), 1, figsize=(12, 3 * len(cable_specs)), sharex=True)
    for idx, (key, title) in enumerate(cable_specs):
        ax = axes_cable[idx]
        if "world" in title.lower():
            angle_deg = angle_series_deg(data, [key, f"{key}_deg"], [f"{key}_rad"])
        elif "body frame" in title.lower() and "swing" not in title.lower():
            angle_deg = angle_series_deg(data, [key, f"{key}_deg"], [f"{key}_rad"])
        else:
            angle_deg = angle_series_deg(data, ["cable_cone_angle_body_deg", "payload_swing_deg"], ["cable_cone_angle_body_rad", "payload_swing_rad"])
        ax.plot(data["time"], angle_deg, color="#1f77b4", linewidth=1.5, label=label)
        angle_annot = dict(data)
        angle_annot["plot_angle"] = angle_deg
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data)
        annotate_goals_2d(ax, angle_annot, change_idx, "plot_angle", color="black")
        ax.set_ylabel("deg")
        ax.set_title(f"{title}", loc="left")
        ax.legend(loc="upper right")
    axes_cable[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(cable_png, bbox_inches="tight")
    plt.close(fig_cable)

    yaw_png = out_png.replace(".png", "_yaw_rate_cmd.png")
    fig_yaw, ax_yaw = plt.subplots(1, 1, figsize=(12, 4.5))
    ax_yaw.plot(data["time"], data["yaw_rate_cmd"], color="#1f77b4", linewidth=1.5, label=label)
    for change in change_idx[1:]:
        ax_yaw.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(ax_yaw, data)
    annotate_goals_2d(ax_yaw, data, change_idx, "yaw_rate_cmd", color="black")
    ax_yaw.set_xlabel("Time (s)")
    ax_yaw.set_ylabel("yaw_rate_cmd")
    ax_yaw.set_title("RL Output Yaw Rate Command", loc="left")
    ax_yaw.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(yaw_png, bbox_inches="tight")
    plt.close(fig_yaw)

    vel_png = plot_command_tracking(data, change_idx, out_png, "#d62728", "#1f77b4", label)
    low_level_png = plot_low_level_tracking(data, change_idx, out_png, "#d62728", "#1f77b4", label)

    saved = [out_png, metric_png, att_png, cable_png, yaw_png, vel_png]
    if low_level_png is not None:
        saved.append(low_level_png)
    return saved


def plot_compare(rows_a, rows_b, out_png, label_a, label_b):
    data_a = extract_arrays(rows_a)
    data_b = extract_arrays(rows_b)
    change_a = goal_change_indices(data_a["goal_idx"])
    setup_plot_style()

    fig = plt.figure(figsize=(16, 10))
    grid = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1], height_ratios=[1, 1, 1])

    ax3d = fig.add_subplot(grid[0:3, 0], projection="3d")
    ax3d.plot(data_a["uav_x"], data_a["uav_y"], data_a["uav_z"], color="#1f77b4", linewidth=2.0, label=f"{label_a} UAV")
    ax3d.plot(data_a["payload_x"], data_a["payload_y"], data_a["payload_z"], color="#1f77b4", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_a} Payload")
    ax3d.plot(data_b["uav_x"], data_b["uav_y"], data_b["uav_z"], color="#d62728", linewidth=2.0, label=f"{label_b} UAV")
    ax3d.plot(data_b["payload_x"], data_b["payload_y"], data_b["payload_z"], color="#d62728", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_b} Payload")
    ax3d.scatter(
        data_a["goal_x"][change_a],
        data_a["goal_y"][change_a],
        data_a["goal_z"][change_a],
        color="black",
        marker="*",
        s=80,
        label="Goals",
    )
    annotate_goals_3d(ax3d, data_a, change_a, color="black")
    ax3d.set_title("3D Continuous Trajectory Comparison")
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
        ax.plot(data_a["time"], data_a[uav_key], color="#1f77b4", linewidth=1.5, label=f"{label_a} UAV")
        ax.plot(data_a["time"], data_a[payload_key], color="#1f77b4", linewidth=1.0, alpha=0.45, linestyle="--", label=f"{label_a} Payload")
        ax.plot(data_b["time"], data_b[uav_key], color="#d62728", linewidth=1.5, label=f"{label_b} UAV")
        ax.plot(data_b["time"], data_b[payload_key], color="#d62728", linewidth=1.0, alpha=0.45, linestyle="--", label=f"{label_b} Payload")
        ax.plot(data_a["time"], data_a[goal_key], color="black", linewidth=1.2, linestyle=":", label="Goal")
        for idx in change_a[1:]:
            ax.axvline(data_a["time"][idx], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        annotate_goals_2d(ax, data_a, change_a, goal_key, color="black")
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

    metric_png = out_png.replace(".png", "_metrics.png")
    fig_metric, axes_metric = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes_metric[0].plot(data_a["time"], data_a["goal_distance"], color="#1f77b4", linewidth=1.5, label=label_a)
    axes_metric[0].plot(data_b["time"], data_b["goal_distance"], color="#d62728", linewidth=1.5, label=label_b)
    for idx in change_a[1:]:
        axes_metric[0].axvline(data_a["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(axes_metric[0], data_a)
    mark_disturbance(axes_metric[0], data_b)
    annotate_goals_2d(axes_metric[0], data_a, change_a, "goal_distance", color="black")
    axes_metric[0].set_ylabel("Goal Dist (m)")
    axes_metric[0].set_title("Goal Distance Comparison", loc="left")
    axes_metric[0].legend(loc="upper right")

    swing_deg_a = angle_series_deg(data_a, ["payload_swing_deg", "cable_cone_angle_body_deg"], ["payload_swing_rad", "cable_cone_angle_body_rad"])
    swing_deg_b = angle_series_deg(data_b, ["payload_swing_deg", "cable_cone_angle_body_deg"], ["payload_swing_rad", "cable_cone_angle_body_rad"])
    axes_metric[1].plot(data_a["time"], swing_deg_a, color="#1f77b4", linewidth=1.5, label=label_a)
    axes_metric[1].plot(data_b["time"], swing_deg_b, color="#d62728", linewidth=1.5, label=label_b)
    for idx in change_a[1:]:
        axes_metric[1].axvline(data_a["time"][idx], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(axes_metric[1], data_a)
    mark_disturbance(axes_metric[1], data_b)
    swing_annot = dict(data_a)
    swing_annot["payload_swing_plot"] = swing_deg_a
    annotate_goals_2d(axes_metric[1], swing_annot, change_a, "payload_swing_plot", color="black")
    axes_metric[1].set_ylabel("Swing (deg)")
    axes_metric[1].set_xlabel("Time (s)")
    axes_metric[1].set_title("Payload Swing Comparison", loc="left")
    axes_metric[1].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(metric_png, bbox_inches="tight")
    plt.close(fig_metric)

    att_png = out_png.replace(".png", "_attitude.png")
    fig_att, axes_att = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    att_specs = [("roll_deg", "Roll"), ("pitch_deg", "Pitch"), ("yaw_deg", "Yaw")]
    for idx, (key, title) in enumerate(att_specs):
        ax = axes_att[idx]
        ax.plot(data_a["time"], data_a[key], color="#1f77b4", linewidth=1.5, label=label_a)
        ax.plot(data_b["time"], data_b[key], color="#d62728", linewidth=1.5, label=label_b)
        for change in change_a[1:]:
            ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        annotate_goals_2d(ax, data_a, change_a, key, color="black")
        ax.set_ylabel("deg")
        ax.set_title(f"{title} Comparison", loc="left")
        ax.legend(loc="upper right")
    axes_att[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(att_png, bbox_inches="tight")
    plt.close(fig_att)

    cable_png = out_png.replace(".png", "_cable_frames.png")
    cable_specs = [
        (first_available_key(data_a, ["cable_pitch_world", "cable_pitch"]), "Cable Pitch in World Frame"),
        (first_available_key(data_a, ["cable_roll_world", "cable_roll"]), "Cable Roll in World Frame"),
        (first_available_key(data_a, ["cable_pitch_body", "theta_1x"]), "Cable Pitch in Body Frame"),
        (first_available_key(data_a, ["cable_roll_body", "theta_1y"]), "Cable Roll in Body Frame"),
        (first_available_key(data_a, ["cable_cone_angle_body_rad", "payload_swing_rad"]), "Swing Magnitude in Body Frame"),
    ]
    fig_cable, axes_cable = plt.subplots(len(cable_specs), 1, figsize=(12, 3 * len(cable_specs)), sharex=True)
    for idx, (key, title) in enumerate(cable_specs):
        ax = axes_cable[idx]
        if "world" in title.lower():
            angle_deg_a = angle_series_deg(data_a, [key, f"{key}_deg"], [f"{key}_rad"])
            angle_deg_b = angle_series_deg(data_b, [key, f"{key}_deg"], [f"{key}_rad"])
        elif "body frame" in title.lower() and "swing" not in title.lower():
            angle_deg_a = angle_series_deg(data_a, [key, f"{key}_deg"], [f"{key}_rad"])
            angle_deg_b = angle_series_deg(data_b, [key, f"{key}_deg"], [f"{key}_rad"])
        else:
            angle_deg_a = angle_series_deg(data_a, ["cable_cone_angle_body_deg", "payload_swing_deg"], ["cable_cone_angle_body_rad", "payload_swing_rad"])
            angle_deg_b = angle_series_deg(data_b, ["cable_cone_angle_body_deg", "payload_swing_deg"], ["cable_cone_angle_body_rad", "payload_swing_rad"])
        ax.plot(data_a["time"], angle_deg_a, color="#1f77b4", linewidth=1.5, label=label_a)
        ax.plot(data_b["time"], angle_deg_b, color="#d62728", linewidth=1.5, label=label_b)
        angle_annot = dict(data_a)
        angle_annot["plot_angle"] = angle_deg_a
        for change in change_a[1:]:
            ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        annotate_goals_2d(ax, angle_annot, change_a, "plot_angle", color="black")
        ax.set_ylabel("deg")
        ax.set_title(f"{title}", loc="left")
        ax.legend(loc="upper right")
    axes_cable[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(cable_png, bbox_inches="tight")
    plt.close(fig_cable)

    yaw_png = out_png.replace(".png", "_yaw_rate_cmd.png")
    fig_yaw, ax_yaw = plt.subplots(1, 1, figsize=(12, 4.5))
    ax_yaw.plot(data_a["time"], data_a["yaw_rate_cmd"], color="#1f77b4", linewidth=1.5, label=label_a)
    ax_yaw.plot(data_b["time"], data_b["yaw_rate_cmd"], color="#d62728", linewidth=1.5, label=label_b)
    for change in change_a[1:]:
        ax_yaw.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
    mark_disturbance(ax_yaw, data_a)
    mark_disturbance(ax_yaw, data_b)
    annotate_goals_2d(ax_yaw, data_a, change_a, "yaw_rate_cmd", color="black")
    ax_yaw.set_xlabel("Time (s)")
    ax_yaw.set_ylabel("yaw_rate_cmd")
    ax_yaw.set_title("RL Output Yaw Rate Command", loc="left")
    ax_yaw.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(yaw_png, bbox_inches="tight")
    plt.close(fig_yaw)

    speed_png = out_png.replace(".png", "_speed.png")
    uav_speed_a = vector_norm(data_a, ["uav_vx", "uav_vy", "uav_vz"])
    uav_speed_b = vector_norm(data_b, ["uav_vx", "uav_vy", "uav_vz"])
    payload_speed_a = vector_norm(data_a, ["payload_vx", "payload_vy", "payload_vz"])
    payload_speed_b = vector_norm(data_b, ["payload_vx", "payload_vy", "payload_vz"])
    fig_speed, axes_speed = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes_speed[0].plot(data_a["time"], uav_speed_a, color="#1f77b4", linewidth=1.5, label=label_a)
    axes_speed[0].plot(data_b["time"], uav_speed_b, color="#d62728", linewidth=1.5, label=label_b)
    axes_speed[0].set_ylabel("UAV speed (m/s)")
    axes_speed[0].set_title("UAV Speed Norm Comparison", loc="left")
    axes_speed[0].legend(loc="upper right")
    axes_speed[1].plot(data_a["time"], payload_speed_a, color="#1f77b4", linewidth=1.5, label=label_a)
    axes_speed[1].plot(data_b["time"], payload_speed_b, color="#d62728", linewidth=1.5, label=label_b)
    axes_speed[1].set_ylabel("Payload speed (m/s)")
    axes_speed[1].set_xlabel("Time (s)")
    axes_speed[1].set_title("Payload Speed Norm Comparison", loc="left")
    axes_speed[1].legend(loc="upper right")
    for ax in axes_speed:
        for change in change_a[1:]:
            ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(speed_png, bbox_inches="tight")
    plt.close(fig_speed)

    velocity_components_png = out_png.replace(".png", "_velocity_components.png")
    velocity_specs = [
        ("uav_vx", "UAV vx"),
        ("uav_vy", "UAV vy"),
        ("uav_vz", "UAV vz"),
        ("payload_vx", "Payload vx"),
        ("payload_vy", "Payload vy"),
        ("payload_vz", "Payload vz"),
    ]
    fig_vel_components, axes_vel_components = plt.subplots(6, 1, figsize=(12, 15), sharex=True)
    for idx, (key, title) in enumerate(velocity_specs):
        ax = axes_vel_components[idx]
        ax.plot(data_a["time"], data_a[key], color="#1f77b4", linewidth=1.4, label=label_a)
        ax.plot(data_b["time"], data_b[key], color="#d62728", linewidth=1.4, label=label_b)
        for change in change_a[1:]:
            ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.25)
        ax.set_ylabel("m/s")
        ax.set_title(f"{title} Comparison", loc="left")
        ax.legend(loc="upper right")
    axes_vel_components[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(velocity_components_png, bbox_inches="tight")
    plt.close(fig_vel_components)

    vel_png = out_png.replace(".png", get_command_tracking_specs(data_a)[1])
    cmd_specs, _ = get_command_tracking_specs(data_a)
    fig_vel, axes_vel = plt.subplots(len(cmd_specs), 1, figsize=(12, 3 * len(cmd_specs)), sharex=True)
    if len(cmd_specs) == 1:
        axes_vel = [axes_vel]
    for idx, (cmd_key, actual_key, title, unit) in enumerate(cmd_specs):
        ax = axes_vel[idx]
        ax.plot(data_a["time"], data_a[cmd_key], color="#1f77b4", linewidth=1.5, label=f"{label_a} Cmd")
        ax.plot(data_a["time"], data_a[actual_key], color="#1f77b4", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_a} Actual")
        ax.plot(data_b["time"], data_b[cmd_key], color="#d62728", linewidth=1.5, label=f"{label_b} Cmd")
        ax.plot(data_b["time"], data_b[actual_key], color="#d62728", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_b} Actual")
        for change in change_a[1:]:
            ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
        mark_disturbance(ax, data_a)
        mark_disturbance(ax, data_b)
        annotate_goals_2d(ax, data_a, change_a, actual_key, color="black")
        ax.set_ylabel(make_cmd_ylabel(unit))
        ax.set_title(make_cmd_plot_title(title), loc="left")
        ax.legend(loc="upper right", ncol=2)
    axes_vel[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(vel_png, bbox_inches="tight")
    plt.close(fig_vel)

    low_level_png = None
    low_level_specs = get_low_level_tracking_specs(data_a)
    if low_level_specs:
        low_level_png = out_png.replace(".png", "_low_level_tracking.png")
        fig_low, axes_low = plt.subplots(len(low_level_specs), 1, figsize=(12, 3 * len(low_level_specs)), sharex=True)
        if len(low_level_specs) == 1:
            axes_low = [axes_low]
        for idx, (cmd_key, actual_key, title, unit) in enumerate(low_level_specs):
            ax = axes_low[idx]
            ax.plot(data_a["time"], data_a[cmd_key], color="#1f77b4", linewidth=1.5, label=f"{label_a} Cmd")
            ax.plot(data_a["time"], data_a[actual_key], color="#1f77b4", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_a} Actual")
            ax.plot(data_b["time"], data_b[cmd_key], color="#d62728", linewidth=1.5, label=f"{label_b} Cmd")
            ax.plot(data_b["time"], data_b[actual_key], color="#d62728", linewidth=1.2, alpha=0.45, linestyle="--", label=f"{label_b} Actual")
            for change in change_a[1:]:
                ax.axvline(data_a["time"][change], color="black", linewidth=0.7, alpha=0.18)
            mark_disturbance(ax, data_a)
            mark_disturbance(ax, data_b)
            annotate_goals_2d(ax, data_a, change_a, actual_key, color="black")
            ax.set_ylabel(make_cmd_ylabel(unit))
            ax.set_title(make_cmd_plot_title(title), loc="left")
            ax.legend(loc="upper right", ncol=2)
        axes_low[-1].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(low_level_png, bbox_inches="tight")
        plt.close(fig_low)

    saved = [out_png, metric_png, att_png, cable_png, yaw_png, speed_png, velocity_components_png, vel_png]
    if low_level_png is not None:
        saved.append(low_level_png)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Single CSV trace to plot.")
    parser.add_argument("--csv-a", type=str, default=None, help="First CSV trace for comparison.")
    parser.add_argument("--csv-b", type=str, default=None, help="Second CSV trace for comparison.")
    parser.add_argument("--label", type=str, default="Model")
    parser.add_argument("--label-a", type=str, default="Model A")
    parser.add_argument("--label-b", type=str, default="Model B")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    if args.csv:
        rows = load_trace_csv(args.csv)
        saved = plot_single_trace(rows, args.output, args.label)
    elif args.csv_a and args.csv_b:
        rows_a = load_trace_csv(args.csv_a)
        rows_b = load_trace_csv(args.csv_b)
        saved = plot_compare(rows_a, rows_b, args.output, args.label_a, args.label_b)
    else:
        raise ValueError("Provide either --csv or both --csv-a and --csv-b.")

    for path in saved:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
