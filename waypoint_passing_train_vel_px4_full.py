import argparse
import os
import pickle
import shutil
from datetime import datetime

import genesis as gs

from envs.scenario1_env_vel_PX4_full import HoverEnv
from utils.config import process_config
from utils.on_policy_runner import OnPolicyRunner


def main():
    envkey = {
        "s1_waypoint_passing_vel_px4_full": "s1_env_vel_px4_full_config",
    }
    trainkey = {
        "s1_waypoint_passing_vel_px4_full": "s1_train_config",
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="s1_waypoint_passing_vel_px4_full")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=16)
    parser.add_argument("--max_iterations", type=int, default=20)
    args = parser.parse_args()

    gs.init(logging_level="error")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    logs_root = os.path.join(current_dir, "logs")
    os.makedirs(logs_root, exist_ok=True)
    log_dir = os.path.join(logs_root, f"{args.exp_name}_{timestamp}")

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(
        args, current_dir, envkey, trainkey
    )

    if args.vis:
        env_cfg["visualize_target"] = True

    env = HoverEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device="cuda:0")

    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    print(f"model saved to {os.path.join(log_dir, f'model_{runner.current_learning_iteration}.pt')}")


if __name__ == "__main__":
    main()
