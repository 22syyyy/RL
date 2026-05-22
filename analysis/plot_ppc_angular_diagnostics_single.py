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
        "ppc_e_tilt_x",
        "ppc_e_tilt_y",
        "ppc_e_yaw",
        "ppc_rho_ang_x",
        "ppc_rho_ang_y",
        "ppc_rho_ang_z",
        "ppc_epsilon_ang_x",
        "ppc_epsilon_ang_y",
        "ppc_epsilon_ang_z",
        "ppc_r_ang_x",
        "ppc_r_ang_y",
        "ppc_r_ang_z",
        "ppc_a_term_x",
        "ppc_a_term_y",
        "ppc_b_term_raw",
        "ppc_b_term_scale",
        "ppc_b_term",
        "ppc_cos_theta",
        "ppc_det_j_phitheta",
        "rate_sp_x",
        "rate_sp_y",
        "rate_sp_z",
        "ppc_omega_err_x",
        "ppc_omega_err_y",
        "ppc_omega_err_z",
        "ppc_rho_omega_x",
        "ppc_rho_omega_y",
        "ppc_rho_omega_z",
        "ppc_xi_omega_x",
        "ppc_xi_omega_y",
        "ppc_xi_omega_z",
        "ppc_epsilon_omega_x",
        "ppc_epsilon_omega_y",
        "ppc_epsilon_omega_z",
        "ppc_r_omega_x",
        "ppc_r_omega_y",
        "ppc_r_omega_z",
        "ppc_tau_inertial_x",
        "ppc_tau_inertial_y",
        "ppc_tau_inertial_z",
        "torque_x",
        "torque_y",
        "torque_z",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"CSV missing PPC angular diagnostic fields: {', '.join(missing)}")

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

    fig, axes = plt.subplots(9, 1, figsize=(12, 22), sharex=True)

    axes[0].plot(data["time"], data["ppc_e_tilt_x"], linewidth=1.2, label="ppc_e_tilt_x")
    axes[0].plot(data["time"], data["ppc_e_tilt_y"], linewidth=1.2, label="ppc_e_tilt_y")
    axes[0].plot(data["time"], data["ppc_e_yaw"], linewidth=1.2, label="ppc_e_yaw")
    axes[0].set_ylabel("rad")
    axes[0].set_title("Angular Errors", loc="left")
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].plot(data["time"], data["ppc_rho_ang_x"], linewidth=1.2, label="ppc_rho_ang_x")
    axes[1].plot(data["time"], data["ppc_rho_ang_y"], linewidth=1.2, label="ppc_rho_ang_y")
    axes[1].plot(data["time"], data["ppc_rho_ang_z"], linewidth=1.2, label="ppc_rho_ang_z")
    axes[1].set_ylabel("rad")
    axes[1].set_title("Angular Envelopes", loc="left")
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(data["time"], data["ppc_epsilon_ang_x"], linewidth=1.2, label="ppc_epsilon_ang_x")
    axes[2].plot(data["time"], data["ppc_epsilon_ang_y"], linewidth=1.2, label="ppc_epsilon_ang_y")
    axes[2].plot(data["time"], data["ppc_epsilon_ang_z"], linewidth=1.2, label="ppc_epsilon_ang_z")
    axes[2].plot(data["time"], data["ppc_r_ang_x"], linewidth=1.0, label="ppc_r_ang_x")
    axes[2].plot(data["time"], data["ppc_r_ang_y"], linewidth=1.0, label="ppc_r_ang_y")
    axes[2].plot(data["time"], data["ppc_r_ang_z"], linewidth=1.0, label="ppc_r_ang_z")
    axes[2].set_ylabel("aux")
    axes[2].set_title("Angular Nonlinear Terms", loc="left")
    axes[2].legend(loc="upper right", ncol=3)

    axes[3].plot(data["time"], data["ppc_a_term_x"], linewidth=1.2, label="ppc_a_term_x")
    axes[3].plot(data["time"], data["ppc_a_term_y"], linewidth=1.2, label="ppc_a_term_y")
    axes[3].plot(data["time"], data["ppc_b_term_raw"], linewidth=1.2, label="ppc_b_term_raw")
    axes[3].plot(data["time"], data["ppc_b_term"], linewidth=1.2, label="ppc_b_term")
    axes[3].set_ylabel("rad/s")
    axes[3].set_title("Omega Reference Generator Terms", loc="left")
    axes[3].legend(loc="upper right", ncol=4)

    axes[4].plot(data["time"], data["ppc_b_term_scale"], linewidth=1.2, label="ppc_b_term_scale")
    axes[4].set_ylabel("ratio")
    axes[4].set_title("Low-Thrust B-Term Protection Scale", loc="left")
    axes[4].legend(loc="upper right")

    axes[5].plot(data["time"], data["rate_sp_x"], linewidth=1.2, label="rate_sp_x")
    axes[5].plot(data["time"], data["rate_sp_y"], linewidth=1.2, label="rate_sp_y")
    axes[5].plot(data["time"], data["rate_sp_z"], linewidth=1.2, label="rate_sp_z")
    axes[5].plot(data["time"], data["ppc_cos_theta"], linewidth=1.0, label="ppc_cos_theta")
    axes[5].plot(data["time"], data["ppc_det_j_phitheta"], linewidth=1.0, label="ppc_det_j_phitheta")
    axes[5].set_ylabel("mixed")
    axes[5].set_title("Reference Rates and Geometric Conditioning", loc="left")
    axes[5].legend(loc="upper right", ncol=3)

    axes[6].plot(data["time"], data["ppc_omega_err_x"], linewidth=1.2, label="ppc_omega_err_x")
    axes[6].plot(data["time"], data["ppc_omega_err_y"], linewidth=1.2, label="ppc_omega_err_y")
    axes[6].plot(data["time"], data["ppc_omega_err_z"], linewidth=1.2, label="ppc_omega_err_z")
    axes[6].plot(data["time"], data["ppc_rho_omega_x"], linewidth=1.0, label="ppc_rho_omega_x")
    axes[6].plot(data["time"], data["ppc_rho_omega_y"], linewidth=1.0, label="ppc_rho_omega_y")
    axes[6].plot(data["time"], data["ppc_rho_omega_z"], linewidth=1.0, label="ppc_rho_omega_z")
    axes[6].set_ylabel("rad/s")
    axes[6].set_title("Omega Error vs Envelope", loc="left")
    axes[6].legend(loc="upper right", ncol=3)

    axes[7].plot(data["time"], data["ppc_xi_omega_x"], linewidth=1.2, label="ppc_xi_omega_x")
    axes[7].plot(data["time"], data["ppc_xi_omega_y"], linewidth=1.2, label="ppc_xi_omega_y")
    axes[7].plot(data["time"], data["ppc_xi_omega_z"], linewidth=1.2, label="ppc_xi_omega_z")
    axes[7].plot(data["time"], data["ppc_epsilon_omega_x"], linewidth=1.0, label="ppc_epsilon_omega_x")
    axes[7].plot(data["time"], data["ppc_epsilon_omega_y"], linewidth=1.0, label="ppc_epsilon_omega_y")
    axes[7].plot(data["time"], data["ppc_epsilon_omega_z"], linewidth=1.0, label="ppc_epsilon_omega_z")
    axes[7].plot(data["time"], data["ppc_r_omega_x"], linewidth=0.9, label="ppc_r_omega_x")
    axes[7].plot(data["time"], data["ppc_r_omega_y"], linewidth=0.9, label="ppc_r_omega_y")
    axes[7].plot(data["time"], data["ppc_r_omega_z"], linewidth=0.9, label="ppc_r_omega_z")
    axes[7].set_ylabel("aux")
    axes[7].set_title("Omega Nonlinear Terms", loc="left")
    axes[7].legend(loc="upper right", ncol=3)

    axes[8].plot(data["time"], data["ppc_tau_inertial_x"], linewidth=1.2, label="ppc_tau_inertial_x")
    axes[8].plot(data["time"], data["ppc_tau_inertial_y"], linewidth=1.2, label="ppc_tau_inertial_y")
    axes[8].plot(data["time"], data["ppc_tau_inertial_z"], linewidth=1.2, label="ppc_tau_inertial_z")
    axes[8].plot(data["time"], data["torque_x"], linewidth=1.0, label="torque_x")
    axes[8].plot(data["time"], data["torque_y"], linewidth=1.0, label="torque_y")
    axes[8].plot(data["time"], data["torque_z"], linewidth=1.0, label="torque_z")
    axes[8].set_ylabel("cmd")
    axes[8].set_xlabel("Time (s)")
    axes[8].set_title("Omega Torque Request vs Clipped Torque", loc="left")
    axes[8].legend(loc="upper right", ncol=3)

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
