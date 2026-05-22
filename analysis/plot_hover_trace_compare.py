import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({key: float(value) for key, value in row.items()})
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def series(rows, key):
    return [row[key] for row in rows]


def plot_pair(ax, rows_a, rows_b, key, label_a, label_b, ylabel):
    ax.plot(series(rows_a, "time"), series(rows_a, key), linewidth=1.3, label=label_a)
    ax.plot(series(rows_b, "time"), series(rows_b, key), linewidth=1.3, label=label_b)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_a", required=True)
    parser.add_argument("--csv_b", required=True)
    parser.add_argument("--label_a", default="A")
    parser.add_argument("--label_b", default="B")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows_a = load_csv(args.csv_a)
    rows_b = load_csv(args.csv_b)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 160,
        }
    )

    fig, axes = plt.subplots(7, 1, figsize=(13, 16), sharex=False)
    plot_pair(axes[0], rows_a, rows_b, "goal_distance", args.label_a, args.label_b, "goal dist (m)")
    plot_pair(axes[1], rows_a, rows_b, "cable_body_angle_deg", args.label_a, args.label_b, "cable angle (deg)")
    plot_pair(
        axes[2],
        rows_a,
        rows_b,
        "cable_angle_vel_norm_deg_s",
        args.label_a,
        args.label_b,
        "cable angle vel (deg/s)",
    )
    plot_pair(axes[3], rows_a, rows_b, "payload_vel_norm", args.label_a, args.label_b, "payload speed (m/s)")
    plot_pair(axes[4], rows_a, rows_b, "hover_step", args.label_a, args.label_b, "hover step")
    plot_pair(axes[5], rows_a, rows_b, "at_target", args.label_a, args.label_b, "at target")

    for action_key in ("action_0", "action_1", "action_2", "action_3"):
        axes[6].plot(series(rows_a, "time"), series(rows_a, action_key), linewidth=1.0, alpha=0.85, label=f"{args.label_a} {action_key}")
        axes[6].plot(series(rows_b, "time"), series(rows_b, action_key), linewidth=1.0, alpha=0.75, linestyle="--", label=f"{args.label_b} {action_key}")
    axes[6].set_ylabel("actions")
    axes[6].set_xlabel("time (s)")
    axes[6].grid(True, alpha=0.25)

    for ax in axes:
        ax.legend(loc="upper right", ncols=2)

    fig.suptitle("Hover Fixed Waypoint Trace Comparison", y=0.995)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {args.out}")


if __name__ == "__main__":
    main()
