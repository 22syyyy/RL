import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = "logs/disturbance_compare"
OUT_DIR = os.path.join(BASE_DIR, "plots", "cable_group_compare")


RUNS = {
    "hover_no_disturb": {
        "csv": os.path.join(BASE_DIR, "hover_model800_repeat_point_no_disturb.csv"),
        "label": "hover no_disturb",
    },
    "hover_payload_fy1": {
        "csv": os.path.join(BASE_DIR, "hover_model800_repeat_point_disturb_fy1.csv"),
        "label": "hover payload_fy1",
    },
    "hover_uav_fy3": {
        "csv": os.path.join(BASE_DIR, "hover_model800_repeat_point_uav_disturb_fy3.csv"),
        "label": "hover uav_fy3",
    },
    "passing_no_disturb": {
        "csv": os.path.join(BASE_DIR, "passing_model800_repeat_point_no_disturb.csv"),
        "label": "passing no_disturb",
    },
    "passing_payload_fy1": {
        "csv": os.path.join(BASE_DIR, "passing_model800_repeat_point_payload_disturb_fy1.csv"),
        "label": "passing payload_fy1",
    },
    "passing_uav_fy3": {
        "csv": os.path.join(BASE_DIR, "passing_model800_repeat_point_uav_disturb_fy3.csv"),
        "label": "passing uav_fy3",
    },
}


GROUPS = [
    (
        "hover_by_disturbance_cable_frames.png",
        "Hover Model: Different Disturbances",
        ["hover_no_disturb", "hover_payload_fy1", "hover_uav_fy3"],
    ),
    (
        "passing_by_disturbance_cable_frames.png",
        "Passing Model: Different Disturbances",
        ["passing_no_disturb", "passing_payload_fy1", "passing_uav_fy3"],
    ),
    (
        "no_disturb_by_model_cable_frames.png",
        "No Disturbance: Different Models",
        ["hover_no_disturb", "passing_no_disturb"],
    ),
    (
        "payload_fy1_by_model_cable_frames.png",
        "Payload fy1 Disturbance: Different Models",
        ["hover_payload_fy1", "passing_payload_fy1"],
    ),
    (
        "uav_fy3_by_model_cable_frames.png",
        "UAV fy3 Disturbance: Different Models",
        ["hover_uav_fy3", "passing_uav_fy3"],
    ),
    (
        "all_runs_cable_frames.png",
        "All Runs Overview",
        [
            "hover_no_disturb",
            "hover_payload_fy1",
            "hover_uav_fy3",
            "passing_no_disturb",
            "passing_payload_fy1",
            "passing_uav_fy3",
        ],
    ),
]


SERIES = [
    ("cable_pitch_world", "Cable Pitch in World Frame"),
    ("cable_roll_world", "Cable Roll in World Frame"),
    ("cable_pitch_body", "Cable Pitch in Body Frame"),
    ("cable_roll_body", "Cable Roll in Body Frame"),
    ("cable_cone_angle_body_deg", "Swing Magnitude in Body Frame"),
]


COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
]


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


def first_available(data, candidates):
    for key in candidates:
        if key in data:
            return key
    raise KeyError(f"Missing all candidate keys: {candidates}")


def series_values(data, key):
    if key == "cable_pitch_world":
        return data[first_available(data, ["cable_pitch_world", "cable_pitch"])]
    if key == "cable_roll_world":
        return data[first_available(data, ["cable_roll_world", "cable_roll"])]
    if key == "cable_pitch_body":
        return data[first_available(data, ["cable_pitch_body", "theta_1x"])]
    if key == "cable_roll_body":
        return data[first_available(data, ["cable_roll_body", "theta_1y"])]
    return data[first_available(data, ["cable_cone_angle_body_deg", "payload_swing_deg"])]


def disturbance_spans(data):
    if "disturbance_active" not in data:
        return []
    active = data["disturbance_active"].astype(float) > 0.5
    times = data["time"].astype(float)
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
    labeled = False
    for data in datasets:
        for start, end in disturbance_spans(data):
            ax.axvspan(
                start,
                end,
                color="#ff7f0e",
                alpha=0.14,
                label="disturbance" if not labeled else None,
            )
            labeled = True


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
    ax.legend(unique_handles, unique_labels, loc="upper right")


def plot_group(filename, title, run_keys, loaded):
    datasets = [loaded[key] for key in run_keys]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 220,
        }
    )
    fig, axes = plt.subplots(len(SERIES), 1, figsize=(13, 15), sharex=True)
    for ax, (series_key, subplot_title) in zip(axes, SERIES):
        for idx, run_key in enumerate(run_keys):
            data = loaded[run_key]
            ax.plot(
                data["time"].astype(float),
                series_values(data, series_key).astype(float),
                color=COLORS[idx % len(COLORS)],
                linewidth=1.35,
                label=RUNS[run_key]["label"],
            )
        mark_disturbance(ax, datasets)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.22)
        ax.set_ylabel("deg")
        ax.set_title(subplot_title, loc="left")
        dedupe_legend(ax)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    loaded = {key: load_csv(spec["csv"]) for key, spec in RUNS.items()}
    for filename, title, run_keys in GROUPS:
        plot_group(filename, title, run_keys, loaded)


if __name__ == "__main__":
    main()
