import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_trace_csv(csv_path):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for key, value in row.items():
                if key in {"step", "goal_idx", "segment_step", "done", "at_target"}:
                    parsed[key] = int(float(value))
                    continue
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    parsed[key] = value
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


def annotate_goals(ax, data, change_idx, axis_key):
    if "goal_idx" not in data:
        return
    for idx in change_idx:
        goal_num = int(data["goal_idx"][idx]) + 1
        ax.text(data["time"][idx], data[axis_key][idx], str(goal_num), color="black", fontsize=9, weight="bold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="PX4Like")
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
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
        "roll_rate",
        "pitch_rate",
        "yaw_rate",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing fields for px4 low-level plot: {', '.join(missing)}")

    goal_ids = data["goal_idx"] if "goal_idx" in data else np.zeros_like(data["time"], dtype=int)
    change_idx = goal_change_indices(goal_ids)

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

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    acc_specs = [("acc_cmd_x", "Acc X"), ("acc_cmd_y", "Acc Y"), ("acc_cmd_z", "Acc Z")]
    for key, name in acc_specs:
        axes[0].plot(data["time"], data[key], linewidth=1.2, label=name)
    for change in change_idx[1:]:
        axes[0].axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
    annotate_goals(axes[0], data, change_idx, "acc_cmd_z")
    axes[0].set_ylabel("m/s^2")
    axes[0].set_title("Acceleration Command", loc="left")
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].plot(data["time"], data["rate_sp_x"], linewidth=1.2, label="rate_sp_x")
    axes[1].plot(data["time"], data["roll_rate"], linewidth=1.2, label="roll_rate")
    axes[1].plot(data["time"], data["rate_sp_y"], linewidth=1.2, label="rate_sp_y")
    axes[1].plot(data["time"], data["pitch_rate"], linewidth=1.2, label="pitch_rate")
    axes[1].plot(data["time"], data["rate_sp_z"], linewidth=1.2, label="rate_sp_z")
    axes[1].plot(data["time"], data["yaw_rate"], linewidth=1.2, label="yaw_rate")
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
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
