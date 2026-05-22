import argparse
import csv
import os
import random
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_cfgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env_config",
        type=str,
        default="s1_env_config",
        help="Environment config name under config/envs without .yaml",
    )
    parser.add_argument("--num_waypoints", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Defaults to logs/fixed_waypoints_<env_config>_seed<seed>.csv",
    )
    args = parser.parse_args()

    current_dir = PROJECT_ROOT
    _, _, _, command_cfg = get_cfgs(current_dir=current_dir, config_name=args.env_config, subfolder="envs")

    rng = random.Random(args.seed)
    x_min, x_max = command_cfg["pos_x_range"]
    y_min, y_max = command_cfg["pos_y_range"]
    z_min, z_max = command_cfg["pos_z_range"]

    rows = []
    for idx in range(args.num_waypoints):
        rows.append(
            {
                "goal_idx": idx,
                "goal_x": rng.uniform(x_min, x_max),
                "goal_y": rng.uniform(y_min, y_max),
                "goal_z": rng.uniform(z_min, z_max),
            }
        )

    output_path = args.output
    if output_path is None:
        output_path = os.path.join(
            current_dir,
            "logs",
            f"fixed_waypoints_{args.env_config}_seed{args.seed}.csv",
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["goal_idx", "goal_x", "goal_y", "goal_z"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} waypoints to {output_path}")
    print(f"x range: [{x_min}, {x_max}]")
    print(f"y range: [{y_min}, {y_max}]")
    print(f"z range: [{z_min}, {z_max}]")


if __name__ == "__main__":
    main()
