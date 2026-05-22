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
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    parsed[key] = value
            rows.append(parsed)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0].keys()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
    vertical_velocity_key = "uav_vz"
    vertical_velocity_label = "uav_vz"
    required = {"time", "thrust_cmd", "acc_cmd_z", "pitch_deg", vertical_velocity_key}
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing thrust diagnostic fields: {', '.join(missing)}")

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

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)

    axes[0].plot(data["time"], data["thrust_cmd"], linewidth=1.4, label="thrust_cmd")
    axes[0].set_ylabel("cmd")
    axes[0].set_title("Collective Thrust Command", loc="left")
    axes[0].legend(loc="upper right")

    axes[1].plot(data["time"], data["acc_cmd_z"], linewidth=1.4, label="acc_cmd_z")
    axes[1].set_ylabel("m/s^2")
    axes[1].set_title("Acceleration Command Z", loc="left")
    axes[1].legend(loc="upper right")

    axes[2].plot(data["time"], data["pitch_deg"], linewidth=1.4, label="pitch_deg")
    axes[2].set_ylabel("deg")
    axes[2].set_title("Pitch Angle", loc="left")
    axes[2].legend(loc="upper right")

    axes[3].plot(data["time"], data[vertical_velocity_key], linewidth=1.4, label=vertical_velocity_label)
    axes[3].set_ylabel("m/s")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Vertical Velocity", loc="left")
    axes[3].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
