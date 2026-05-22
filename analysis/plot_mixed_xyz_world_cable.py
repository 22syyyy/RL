import csv
import os
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = "logs/disturbance_compare"
DEFAULT_HOVER_CSV = os.path.join(BASE_DIR, "hover_fixed_payload_mixed_forces.csv")
DEFAULT_PASSING_CSV = os.path.join(BASE_DIR, "passing_fixed_payload_mixed_forces.csv")
DEFAULT_OUT_PATH = os.path.join(BASE_DIR, "plots", "hover_vs_passing_mixed_xyz_world_cable.png")
DEFAULT_LABEL_A = "hover"
DEFAULT_LABEL_B = "passing"


def parse_value(value):
    try:
        return float(value)
    except ValueError:
        return value


def load_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({key: parse_value(value) for key, value in row.items()})
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0].keys()}


def first_available(data, keys):
    for key in keys:
        if key in data:
            return key
    raise KeyError(f"Missing all keys: {keys}")


def disturbance_spans(*datasets):
    spans = []
    for data in datasets:
        if "disturbance_active" not in data:
            continue
        active = data["disturbance_active"].astype(float) > 0.5
        times = data["time"].astype(float)
        start = None
        for idx, is_active in enumerate(active):
            if is_active and start is None:
                start = times[idx]
            if start is not None and (not is_active or idx == len(active) - 1):
                end_idx = idx if is_active else max(0, idx - 1)
                spans.append((start, times[end_idx]))
                start = None
    return spans


def shade_disturbance(ax, spans):
    labeled = False
    for start, end in spans:
        ax.axvspan(
            start,
            end,
            color="#ff7f0e",
            alpha=0.15,
            label="disturbance" if not labeled else None,
        )
        labeled = True


def disturbance_events(data):
    if "disturbance_active" not in data:
        return []
    active = data["disturbance_active"].astype(float) > 0.5
    times = data["time"].astype(float)
    fx = data["disturbance_fx"].astype(float) if "disturbance_fx" in data else np.zeros_like(times)
    fy = data["disturbance_fy"].astype(float) if "disturbance_fy" in data else np.zeros_like(times)
    fz = data["disturbance_fz"].astype(float) if "disturbance_fz" in data else np.zeros_like(times)

    events = []
    start_idx = None
    for idx, is_active in enumerate(active):
        if is_active and start_idx is None:
            start_idx = idx
        if start_idx is not None and (not is_active or idx == len(active) - 1):
            end_idx = idx if is_active else max(0, idx - 1)
            force = np.array([fx[start_idx], fy[start_idx], fz[start_idx]], dtype=float)
            events.append((times[start_idx], times[end_idx], force))
            start_idx = None
    return events


def annotate_disturbances(ax, events):
    ymin, ymax = ax.get_ylim()
    y = ymax - 0.08 * (ymax - ymin)
    for start, end, force in events:
        magnitude = float(np.linalg.norm(force))
        label = f"F=({force[0]:.1f},{force[1]:.1f},{force[2]:.1f})N |F|={magnitude:.2f}"
        ax.text(
            0.5 * (start + end),
            y,
            label,
            ha="center",
            va="top",
            fontsize=8,
            color="#8a4b08",
            rotation=0,
        )


def dedupe_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, loc="upper right", ncol=2)


def plot(csv_a, csv_b, output, title, label_a, label_b, include_payload_b=False):
    data_a = load_csv(csv_a)
    data_b = load_csv(csv_b)
    spans = disturbance_spans(data_a, data_b)
    events = disturbance_events(data_a) or disturbance_events(data_b)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "figure.dpi": 220,
        }
    )

    fig, axes = plt.subplots(5, 1, figsize=(13, 14), sharex=True)

    position_specs = [
        ("x", "X Position"),
        ("y", "Y Position"),
        ("z", "Z Position"),
    ]
    for ax, (axis_name, title) in zip(axes[:3], position_specs):
        time_a = data_a["time"].astype(float)
        time_b = data_b["time"].astype(float)
        ax.plot(time_a, data_a[f"uav_{axis_name}"].astype(float), color="#1f77b4", linewidth=1.45, label=f"{label_a} UAV")
        ax.plot(time_b, data_b[f"uav_{axis_name}"].astype(float), color="#d62728", linewidth=1.45, label=f"{label_b} UAV")
        if include_payload_b:
            ax.plot(
                time_b,
                data_b[f"payload_{axis_name}"].astype(float),
                color="#9467bd",
                linewidth=1.2,
                linestyle="--",
                label=f"{label_b} payload",
            )
        ax.plot(time_a, data_a[f"goal_{axis_name}"].astype(float), color="black", linewidth=1.0, linestyle=":", label="goal")
        shade_disturbance(ax, spans)
        annotate_disturbances(ax, events)
        ax.set_ylabel("m")
        ax.set_title(title, loc="left")
        dedupe_legend(ax)

    cable_specs = [
        (["cable_pitch_world", "cable_pitch"], "Cable Pitch in World Frame"),
        (["cable_roll_world", "cable_roll"], "Cable Roll in World Frame"),
    ]
    for ax, (keys, title) in zip(axes[3:], cable_specs):
        key_a = first_available(data_a, keys)
        key_b = first_available(data_b, keys)
        ax.plot(data_a["time"].astype(float), data_a[key_a].astype(float), color="#1f77b4", linewidth=1.45, label=label_a)
        ax.plot(data_b["time"].astype(float), data_b[key_b].astype(float), color="#d62728", linewidth=1.45, label=label_b)
        shade_disturbance(ax, spans)
        annotate_disturbances(ax, events)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.25)
        ax.set_ylabel("deg")
        ax.set_title(title, loc="left")
        dedupe_legend(ax)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hover-csv", default=DEFAULT_HOVER_CSV)
    parser.add_argument("--passing-csv", default=DEFAULT_PASSING_CSV)
    parser.add_argument("--output", default=DEFAULT_OUT_PATH)
    parser.add_argument("--title", default="Hover vs Passing: Mixed Payload Disturbances")
    parser.add_argument("--label-a", default=DEFAULT_LABEL_A)
    parser.add_argument("--label-b", default=DEFAULT_LABEL_B)
    parser.add_argument("--include-payload-b", action="store_true", default=False)
    args = parser.parse_args()
    plot(args.hover_csv, args.passing_csv, args.output, args.title, args.label_a, args.label_b, args.include_payload_b)
