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
    required = {
        "time",
        "p",
        "q",
        "r",
        "p_cmd",
        "q_cmd",
        "r_cmd",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing body-rate tracking fields: {', '.join(missing)}")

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

    axes[0].plot(data["time"], data["p_cmd"], linewidth=1.0, label="p_cmd")
    axes[0].plot(data["time"], data["p"], linewidth=1.2, label="p")
    axes[0].set_ylabel("rad/s")
    axes[0].set_title("Body Rate Tracking: P Channel", loc="left")
    axes[0].legend(loc="upper right", ncol=2)

    axes[1].plot(data["time"], data["q_cmd"], linewidth=1.0, label="q_cmd")
    axes[1].plot(data["time"], data["q"], linewidth=1.2, label="q")
    axes[1].set_ylabel("rad/s")
    axes[1].set_title("Body Rate Tracking: Q Channel", loc="left")
    axes[1].legend(loc="upper right", ncol=2)

    axes[2].plot(data["time"], data["r_cmd"], linewidth=1.0, label="r_cmd")
    axes[2].plot(data["time"], data["r"], linewidth=1.2, label="r")
    axes[2].set_ylabel("rad/s")
    axes[2].set_title("Body Rate Tracking: R Channel", loc="left")
    axes[2].legend(loc="upper right", ncol=2)

    diff_x = data["p"] - data["p_cmd"]
    diff_y = data["q"] - data["q_cmd"]
    diff_z = data["r"] - data["r_cmd"]
    axes[3].plot(data["time"], diff_x, linewidth=1.2, label="p - p_cmd")
    axes[3].plot(data["time"], diff_y, linewidth=1.2, label="q - q_cmd")
    axes[3].plot(data["time"], diff_z, linewidth=1.2, label="r - r_cmd")
    axes[3].set_ylabel("rad/s")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Body Rate Tracking Error", loc="left")
    axes[3].legend(loc="upper right", ncol=3)

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
