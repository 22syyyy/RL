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
    parser.add_argument("--label", default="PX4Like")
    args = parser.parse_args()

    data = load_trace_csv(args.csv)
    required = {
        "time",
        "motor_0",
        "motor_1",
        "motor_2",
        "motor_3",
        "motor_sat_frac",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing diagnostics fields: {', '.join(missing)}")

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

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    if {"ppc_vel_err_x", "ppc_vel_err_y", "ppc_vel_err_z"}.issubset(data.keys()):
        err_keys = ("ppc_vel_err_x", "ppc_vel_err_y", "ppc_vel_err_z")
        err_label = "PPC Velocity Error"
    else:
        err_keys = ("vel_err_x", "vel_err_y", "vel_err_z")
        err_label = "Velocity Error"

    axes[0].plot(data["time"], data[err_keys[0]], linewidth=1.2, label=err_keys[0])
    axes[0].plot(data["time"], data[err_keys[1]], linewidth=1.2, label=err_keys[1])
    axes[0].plot(data["time"], data[err_keys[2]], linewidth=1.2, label=err_keys[2])
    axes[0].set_ylabel("m/s")
    axes[0].set_title(err_label, loc="left")
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].plot(data["time"], data["motor_0"], linewidth=1.2, label="motor_0")
    axes[1].plot(data["time"], data["motor_1"], linewidth=1.2, label="motor_1")
    axes[1].plot(data["time"], data["motor_2"], linewidth=1.2, label="motor_2")
    axes[1].plot(data["time"], data["motor_3"], linewidth=1.2, label="motor_3")
    axes[1].set_ylabel("cmd")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_title("Motor Outputs", loc="left")
    axes[1].legend(loc="upper right", ncol=4)

    axes[2].plot(data["time"], data["motor_sat_frac"], linewidth=1.4, label="motor_sat_frac")
    axes[2].set_ylabel("ratio")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Motor Saturation Fraction", loc="left")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
