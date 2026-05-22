import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({key: float(value) if value.replace(".", "", 1).replace("-", "", 1).isdigit() else value for key, value in row.items()})
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def data_array(rows, key, default=None):
    if key in rows[0]:
        return np.array([float(row[key]) for row in rows])
    if default is not None:
        return np.full((len(rows),), default, dtype=float)
    raise KeyError(f"Missing key {key}")


def speed_norm(rows, prefix):
    return np.sqrt(
        data_array(rows, f"{prefix}_vx") ** 2
        + data_array(rows, f"{prefix}_vy") ** 2
        + data_array(rows, f"{prefix}_vz") ** 2
    )


def disturbance_spans(rows):
    if "disturbance_active" not in rows[0]:
        return []
    times = data_array(rows, "time")
    active = data_array(rows, "disturbance_active", 0.0) > 0.5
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


def mark_disturbance(ax, datasets):
    did_label = False
    for rows in datasets:
        for start, end in disturbance_spans(rows):
            ax.axvspan(start, end, color="#ff7f0e", alpha=0.16, label="disturbance" if not did_label else None)
            did_label = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="append", required=True, help="CSV path. Repeat for each run.")
    parser.add_argument("--label", action="append", required=True, help="Label. Repeat in the same order as --csv.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="Disturbance Summary")
    args = parser.parse_args()

    if len(args.csv) != len(args.label):
        raise ValueError("--csv and --label counts must match")

    datasets = [load_csv(path) for path in args.csv]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28, "figure.dpi": 180})
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    specs = [
        ("goal_distance", "Goal distance (m)", lambda rows: data_array(rows, "goal_distance")),
        (
            "cable_cone_angle_body_deg",
            "Cable swing (deg)",
            lambda rows: data_array(rows, "cable_cone_angle_body_deg"),
        ),
        ("uav_speed", "UAV speed norm (m/s)", lambda rows: speed_norm(rows, "uav")),
        ("payload_speed", "Payload speed norm (m/s)", lambda rows: speed_norm(rows, "payload")),
    ]

    for ax, (_, ylabel, getter) in zip(axes, specs):
        for idx, (rows, label) in enumerate(zip(datasets, args.label)):
            ax.plot(data_array(rows, "time"), getter(rows), color=colors[idx % len(colors)], linewidth=1.4, label=label)
        mark_disturbance(ax, datasets)
        ax.set_ylabel(ylabel)
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(args.title, y=0.995)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
