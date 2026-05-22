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


def first_available(data, candidates):
    for key in candidates:
        if key in data:
            return key
    return None


def annotate_goals(ax, data, change_idx, axis_key):
    for idx in change_idx:
        goal_num = int(data["goal_idx"][idx]) + 1
        ax.text(data["time"][idx], data[axis_key][idx], str(goal_num), color="black", fontsize=9, weight="bold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="Model")
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
    change_idx = goal_change_indices(data["goal_idx"])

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

    specs = []
    p_cmd = first_available(data, ["p_cmd", "roll_rate_cmd"])
    q_cmd = first_available(data, ["q_cmd", "pitch_rate_cmd"])
    r_cmd = first_available(data, ["r_cmd", "yaw_rate_cmd"])
    p = first_available(data, ["p", "roll_rate"])
    q = first_available(data, ["q", "pitch_rate"])
    r = first_available(data, ["r", "yaw_rate"])
    if p_cmd and p:
        specs.append((p_cmd, p, "Body Rate p Command vs Actual", "rad/s"))
    if q_cmd and q:
        specs.append((q_cmd, q, "Body Rate q Command vs Actual", "rad/s"))
    if r_cmd and r:
        specs.append((r_cmd, r, "Body Rate r Command vs Actual", "rad/s"))
    throttle_cmd = first_available(data, ["throttle_cmd", "thrust_cmd", "control_collective"])
    if throttle_cmd:
        specs.append((throttle_cmd, "uav_vz", "Throttle vs Vertical Velocity", "cmd / m/s"))

    fig, axes = plt.subplots(len(specs), 1, figsize=(12, 12), sharex=True)
    for idx, (cmd_key, actual_key, title, ylabel) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color="#d62728", linewidth=1.5, label=f"{args.label} Cmd")
        ax.plot(data["time"], data[actual_key], color="#1f77b4", linewidth=1.5, label=f"{args.label} Actual")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, actual_key)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
