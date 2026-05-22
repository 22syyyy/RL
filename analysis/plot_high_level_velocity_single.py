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
    parser.add_argument("--label", default="VelModel")
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
    cmd_keys = ("vx_cmd", "vy_cmd", "vz_cmd")
    actual_keys = ("uav_vx", "uav_vy", "uav_vz")
    label_suffix = "Cmd"
    title_suffix = "Command vs Actual"
    actual_label_suffix = "Actual"
    controller_mode = data["controller_mode"][0] if "controller_mode" in data and len(data["controller_mode"]) > 0 else ""
    if controller_mode == "ppc":
        cmd_keys = ("ppc_vel_ref_x", "ppc_vel_ref_y", "ppc_vel_ref_z")
        label_suffix = "VelRef"
        title_suffix = "Reference vs Actual"
    required = set(cmd_keys + actual_keys)
    if not required.issubset(data.keys()):
        missing = ", ".join(sorted(required - set(data.keys())))
        raise ValueError(f"CSV does not contain high-level velocity fields: {missing}")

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

    specs = [
        (cmd_keys[0], actual_keys[0], f"Vx {title_suffix}"),
        (cmd_keys[1], actual_keys[1], f"Vy {title_suffix}"),
        (cmd_keys[2], actual_keys[2], f"Vz {title_suffix}"),
    ]

    fig, axes = plt.subplots(len(specs), 1, figsize=(12, 9), sharex=True)
    for idx, (cmd_key, actual_key, title) in enumerate(specs):
        ax = axes[idx]
        ax.plot(data["time"], data[cmd_key], color="#d62728", linewidth=1.5, label=f"{args.label} {label_suffix}")
        ax.plot(data["time"], data[actual_key], color="#1f77b4", linewidth=1.5, label=f"{args.label} {actual_label_suffix}")
        for change in change_idx[1:]:
            ax.axvline(data["time"][change], color="black", linewidth=0.7, alpha=0.18)
        annotate_goals(ax, data, change_idx, actual_key)
        ax.set_ylabel("m/s")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
