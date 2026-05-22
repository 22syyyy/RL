import argparse
import csv
import os
import subprocess
import sys


def load_csv_keys(csv_path):
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return set(reader.fieldnames)


def run_plot(cmd):
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Plot command failed: {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Evaluation CSV trace.")
    parser.add_argument("--out-dir", default=None, help="Directory to save generated plots. Defaults to CSV directory.")
    parser.add_argument("--prefix", default=None, help="Filename prefix. Defaults to CSV stem.")
    parser.add_argument("--label", default="Model", help="Legend label.")
    args = parser.parse_args()

    csv_path = os.path.abspath(args.csv)
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(csv_path)
    os.makedirs(out_dir, exist_ok=True)

    csv_stem = os.path.splitext(os.path.basename(csv_path))[0]
    prefix = args.prefix or csv_stem
    script_dir = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable

    keys = load_csv_keys(csv_path)
    generated = []

    overview_png = os.path.join(out_dir, f"{prefix}_overview.png")
    run_plot(
        [
            py,
            os.path.join(script_dir, "plot_eval_trace_compare.py"),
            "--csv",
            csv_path,
            "--label",
            args.label,
            "--output",
            overview_png,
        ]
    )
    generated.append(overview_png)

    low_level_png = os.path.join(out_dir, f"{prefix}_low_level_tracking.png")
    run_plot(
        [
            py,
            os.path.join(script_dir, "plot_low_level_tracking_single.py"),
            "--csv",
            csv_path,
            "--label",
            args.label,
            "--output",
            low_level_png,
        ]
    )
    generated.append(low_level_png)

    if {"vx_cmd", "vy_cmd", "vz_cmd"}.issubset(keys):
        vel_png = os.path.join(out_dir, f"{prefix}_high_level_velocity.png")
        run_plot(
            [
                py,
                os.path.join(script_dir, "plot_high_level_velocity_single.py"),
                "--csv",
                csv_path,
                "--label",
                args.label,
                "--output",
                vel_png,
            ]
        )
        generated.append(vel_png)

    px4_required = {
        "acc_cmd_x",
        "acc_cmd_y",
        "acc_cmd_z",
        "rate_sp_x",
        "rate_sp_y",
        "rate_sp_z",
        "thrust_cmd",
        "torque_x",
        "torque_y",
        "torque_z",
    }
    if px4_required.issubset(keys):
        px4_png = os.path.join(out_dir, f"{prefix}_px4_internal.png")
        run_plot(
            [
                py,
                os.path.join(script_dir, "plot_px4_low_level_single.py"),
                "--csv",
                csv_path,
                "--label",
                args.label,
                "--output",
                px4_png,
            ]
        )
        generated.append(px4_png)

    print("Generated plots:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
