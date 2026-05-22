"""Stage 1 training: scenario3 payload targeting with delta actions.

Three-phase curriculum (manual resume between phases):

  Phase 1 — fast explore (iter 0-400):
    python3 train_s3_targeting.py -B 512 --max_iterations 400 --scale_multiplier 2.0

  Phase 2 — standard constraint (iter 400-900):
    python3 train_s3_targeting.py -B 512 --max_iterations 500 --scale_multiplier 1.0 \\
        --resume_path logs/s3_payload_targeting_<timestamp>/model_400.pt

  Phase 3 — tight constraint (iter 900-1400):
    python3 train_s3_targeting.py -B 512 --max_iterations 500 --scale_multiplier 0.7 \\
        --resume_path logs/s3_payload_targeting_<timestamp>/model_400.pt
"""

import argparse
import os
import pickle
import shutil
from datetime import datetime

import genesis as gs

from envs.scenario3_env import HoverEnv
from utils.config import process_config
from utils.on_policy_runner import OnPolicyRunner


def main():
    envkey = {"s3_payload_targeting": "s3_env_config"}
    trainkey = {"s3_payload_targeting": "s3_train_config"}

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="s3_payload_targeting")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=512)
    parser.add_argument("--max_iterations", type=int, default=400)
    parser.add_argument("--resume_path", type=str, default=None)
    parser.add_argument(
        "--scale_multiplier",
        type=float,
        default=None,
        help="Override delta_scale_multiplier from config. "
             "Phase 1: 2.0 | Phase 2: 1.0 | Phase 3: 0.7",
    )
    args = parser.parse_args()

    gs.init(logging_level="error")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    log_dir = f"logs/{args.exp_name}_{timestamp}"

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(
        args, current_dir, envkey, trainkey
    )

    if args.scale_multiplier is not None:
        env_cfg["delta_scale_multiplier"] = args.scale_multiplier
        print(f"[S3] delta_scale_multiplier overridden to {args.scale_multiplier}")

    effective_scales = [
        s * env_cfg["delta_scale_multiplier"]
        for s in env_cfg["delta_action_base_scales"]
    ]
    print(f"[S3] Effective delta scales (throttle/roll/pitch/yaw): {effective_scales}")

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
    if args.resume_path is not None:
        runner.load(args.resume_path)

    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    print(
        "model saved to {}".format(
            os.path.join(log_dir, "model_{}.pt".format(runner.current_learning_iteration))
        )
    )


if __name__ == "__main__":
    main()
