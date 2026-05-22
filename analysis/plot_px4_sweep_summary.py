import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_summary_csv(csv_path):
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

    data = load_summary_csv(args.csv)
    required = {
        "freq_hz",
        "vx_rmse",
        "vy_rmse",
        "vz_rmse",
        "vx_amp_ratio",
        "vy_amp_ratio",
        "vz_amp_ratio",
        "vx_phase_lag_s",
        "vy_phase_lag_s",
        "vz_phase_lag_s",
        "motor_sat_frac_mean",
        "motor_sat_frac_max",
        "cable_angle_deg_mean",
        "cable_angle_deg_max",
        "pitch_deg_abs_max",
        "roll_deg_abs_max",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing sweep summary fields: {', '.join(missing)}")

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

    freqs = data["freq_hz"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), sharex=True)

    axes[0, 0].plot(freqs, data["vx_rmse"], marker="o", label="vx_rmse")
    axes[0, 0].plot(freqs, data["vy_rmse"], marker="o", label="vy_rmse")
    axes[0, 0].plot(freqs, data["vz_rmse"], marker="o", label="vz_rmse")
    axes[0, 0].set_title("RMSE vs Frequency", loc="left")
    axes[0, 0].set_ylabel("m/s")
    axes[0, 0].legend()

    axes[0, 1].plot(freqs, data["vx_amp_ratio"], marker="o", label="vx_amp")
    axes[0, 1].plot(freqs, data["vy_amp_ratio"], marker="o", label="vy_amp")
    axes[0, 1].plot(freqs, data["vz_amp_ratio"], marker="o", label="vz_amp")
    axes[0, 1].axhline(1.0, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0, 1].set_title("Amplitude Ratio vs Frequency", loc="left")
    axes[0, 1].set_ylabel("actual / cmd")
    axes[0, 1].legend()

    axes[1, 0].plot(freqs, data["vx_phase_lag_s"], marker="o", label="vx_lag")
    axes[1, 0].plot(freqs, data["vy_phase_lag_s"], marker="o", label="vy_lag")
    axes[1, 0].plot(freqs, data["vz_phase_lag_s"], marker="o", label="vz_lag")
    axes[1, 0].set_title("Estimated Phase Lag vs Frequency", loc="left")
    axes[1, 0].set_ylabel("s")
    axes[1, 0].legend()

    axes[1, 1].plot(freqs, data["motor_sat_frac_mean"], marker="o", label="sat_mean")
    axes[1, 1].plot(freqs, data["motor_sat_frac_max"], marker="o", label="sat_max")
    axes[1, 1].set_title("Motor Saturation vs Frequency", loc="left")
    axes[1, 1].set_ylabel("fraction")
    axes[1, 1].legend()

    axes[2, 0].plot(freqs, data["cable_angle_deg_mean"], marker="o", label="cable_mean")
    axes[2, 0].plot(freqs, data["cable_angle_deg_max"], marker="o", label="cable_max")
    axes[2, 0].set_title("Cable Angle vs Frequency", loc="left")
    axes[2, 0].set_xlabel("Frequency (Hz)")
    axes[2, 0].set_ylabel("deg")
    axes[2, 0].legend()

    axes[2, 1].plot(freqs, data["pitch_deg_abs_max"], marker="o", label="|pitch|max")
    axes[2, 1].plot(freqs, data["roll_deg_abs_max"], marker="o", label="|roll|max")
    axes[2, 1].set_title("Attitude Excursion vs Frequency", loc="left")
    axes[2, 1].set_xlabel("Frequency (Hz)")
    axes[2, 1].set_ylabel("deg")
    axes[2, 1].legend()

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
