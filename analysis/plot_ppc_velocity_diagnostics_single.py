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
        "ppc_vel_err_z",
        "ppc_rho_vel_z",
        "ppc_xi_vel_z",
        "ppc_epsilon_vel_z",
        "ppc_r_vel_z",
        "ppc_thrust_xy_denom",
        "ppc_tilt_ref_raw_x",
        "ppc_tilt_ref_raw_y",
        "ppc_tilt_ref_x",
        "ppc_tilt_ref_y",
        "ppc_current_tilt_x",
        "ppc_current_tilt_y",
        "ppc_z_term_base",
        "ppc_z_term_feedback",
        "ppc_z_term_feedback_safe",
        "ppc_thrust_acc_raw",
        "ppc_thrust_acc_clipped",
        "acc_cmd_z",
        "thrust_cmd",
        "rate_sp_x",
        "rate_sp_y",
        "rate_sp_z",
        "torque_x",
        "torque_y",
        "torque_z",
        "motor_sat_frac",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing PPC diagnostic fields: {', '.join(missing)}")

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

    fig, axes = plt.subplots(9, 1, figsize=(12, 21), sharex=True)

    axes[0].plot(data["time"], data["ppc_vel_err_z"], linewidth=1.4, label="ppc_vel_err_z")
    axes[0].plot(data["time"], data["ppc_rho_vel_z"], linewidth=1.2, label="ppc_rho_vel_z")
    axes[0].set_ylabel("m/s")
    axes[0].set_title("PPC Vertical Velocity Error vs Envelope", loc="left")
    axes[0].legend(loc="upper right", ncol=2)

    axes[1].plot(data["time"], data["ppc_xi_vel_z"], linewidth=1.2, label="ppc_xi_vel_z")
    axes[1].plot(data["time"], data["ppc_epsilon_vel_z"], linewidth=1.2, label="ppc_epsilon_vel_z")
    axes[1].plot(data["time"], data["ppc_r_vel_z"], linewidth=1.2, label="ppc_r_vel_z")
    axes[1].set_ylabel("ratio / aux")
    axes[1].set_title("PPC Z-Layer Nonlinear Terms", loc="left")
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(data["time"], data["ppc_z_term_base"], linewidth=1.2, label="ppc_z_term_base")
    axes[2].plot(data["time"], data["ppc_z_term_feedback"], linewidth=1.2, label="ppc_z_term_feedback")
    axes[2].plot(data["time"], data["ppc_z_term_feedback_safe"], linewidth=1.2, label="ppc_z_term_feedback_safe")
    axes[2].plot(data["time"], data["ppc_thrust_acc_raw"], linewidth=1.2, label="ppc_thrust_acc_raw")
    axes[2].plot(data["time"], data["ppc_thrust_acc_clipped"], linewidth=1.2, label="ppc_thrust_acc_clipped")
    axes[2].set_ylabel("m/s^2")
    axes[2].set_title("Z Thrust Terms Decomposition", loc="left")
    axes[2].legend(loc="upper right", ncol=5)

    zoom_mask = (data["time"] >= 15.5) & (data["time"] <= 17.5)
    zoom_t = data["time"][zoom_mask]
    if zoom_t.size > 0:
        axes[3].plot(zoom_t, data["ppc_z_term_feedback"][zoom_mask], linewidth=1.2, label="ppc_z_term_feedback")
        axes[3].plot(zoom_t, data["ppc_thrust_acc_raw"][zoom_mask], linewidth=1.2, label="ppc_thrust_acc_raw")
        axes[3].plot(zoom_t, data["ppc_thrust_acc_clipped"][zoom_mask], linewidth=1.2, label="ppc_thrust_acc_clipped")
        axes[3].set_xlim(15.5, 17.5)
    axes[3].set_ylabel("m/s^2")
    axes[3].set_title("Z Thrust Terms Zoom (15.5s-17.5s)", loc="left")
    axes[3].legend(loc="upper right", ncol=3)

    axes[4].plot(data["time"], data["ppc_thrust_xy_denom"], linewidth=1.2, label="ppc_thrust_xy_denom")
    axes[4].plot(data["time"], data["ppc_tilt_ref_raw_x"], linewidth=1.2, label="ppc_tilt_ref_raw_x")
    axes[4].plot(data["time"], data["ppc_tilt_ref_raw_y"], linewidth=1.2, label="ppc_tilt_ref_raw_y")
    axes[4].plot(data["time"], data["ppc_tilt_ref_x"], linewidth=1.2, label="ppc_tilt_ref_x")
    axes[4].plot(data["time"], data["ppc_tilt_ref_y"], linewidth=1.2, label="ppc_tilt_ref_y")
    axes[4].plot(data["time"], data["ppc_current_tilt_x"], linewidth=1.0, label="ppc_current_tilt_x")
    axes[4].plot(data["time"], data["ppc_current_tilt_y"], linewidth=1.0, label="ppc_current_tilt_y")
    axes[4].set_ylabel("aux / tilt")
    axes[4].set_title("Tilt Reference vs Thrust Coupling", loc="left")
    axes[4].legend(loc="upper right", ncol=4)

    axes[5].plot(data["time"], data["thrust_cmd"], linewidth=1.4, label="thrust_cmd")
    axes[5].plot(data["time"], data["acc_cmd_z"], linewidth=1.2, label="acc_cmd_z")
    axes[5].set_ylabel("cmd / m/s^2")
    axes[5].set_title("Collective Thrust and Z Acceleration Command", loc="left")
    axes[5].legend(loc="upper right", ncol=2)

    axes[6].plot(data["time"], data["rate_sp_x"], linewidth=1.2, label="rate_sp_x")
    axes[6].plot(data["time"], data["rate_sp_y"], linewidth=1.2, label="rate_sp_y")
    axes[6].plot(data["time"], data["rate_sp_z"], linewidth=1.2, label="rate_sp_z")
    axes[6].set_ylabel("rad/s")
    axes[6].set_title("Reference Body Rates", loc="left")
    axes[6].legend(loc="upper right", ncol=3)

    axes[7].plot(data["time"], data["torque_x"], linewidth=1.2, label="torque_x")
    axes[7].plot(data["time"], data["torque_y"], linewidth=1.2, label="torque_y")
    axes[7].plot(data["time"], data["torque_z"], linewidth=1.2, label="torque_z")
    axes[7].set_ylabel("cmd")
    axes[7].set_title("Torque Commands", loc="left")
    axes[7].legend(loc="upper right", ncol=3)

    axes[8].plot(data["time"], data["motor_sat_frac"], linewidth=1.4, label="motor_sat_frac")
    axes[8].set_ylabel("ratio")
    axes[8].set_ylim(-0.05, 1.05)
    axes[8].set_xlabel("Time (s)")
    axes[8].set_title("Motor Saturation Fraction", loc="left")
    axes[8].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
