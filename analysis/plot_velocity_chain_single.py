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
    required = {"time", "vx_cmd", "uav_vx", "acc_cmd_x", "q_cmd", "pitch_deg"}
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing velocity-chain fields: {', '.join(missing)}")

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

    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)

    axes[0].plot(data["time"], data["vx_cmd"], color="#d62728", linewidth=1.5, label="vx_cmd")
    axes[0].plot(data["time"], data["uav_vx"], color="#1f77b4", linewidth=1.5, label="uav_vx")
    axes[0].set_ylabel("m/s")
    axes[0].set_title("Velocity Command vs Actual", loc="left")
    axes[0].legend(loc="upper right")

    vel_err_x = data["vx_cmd"] - data["uav_vx"]
    axes[1].plot(data["time"], vel_err_x, color="#9467bd", linewidth=1.5, label="vx_error")
    axes[1].set_ylabel("m/s")
    axes[1].set_title("Velocity Error", loc="left")
    axes[1].legend(loc="upper right")

    axes[2].plot(data["time"], data["acc_cmd_x"], color="#2ca02c", linewidth=1.5, label="acc_cmd_x")
    axes[2].set_ylabel("m/s^2")
    axes[2].set_title("Acceleration Command", loc="left")
    axes[2].legend(loc="upper right")

    axes[3].plot(data["time"], data["q_cmd"], color="#ff7f0e", linewidth=1.5, label="q_cmd")
    axes[3].set_ylabel("rad/s")
    axes[3].set_title("Pitch Rate Command", loc="left")
    axes[3].legend(loc="upper right")

    axes[4].plot(data["time"], data["pitch_deg"], color="#8c564b", linewidth=1.5, label="pitch_deg")
    axes[4].set_ylabel("deg")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_title("Pitch Angle", loc="left")
    axes[4].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
