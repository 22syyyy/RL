"""Quick eval for scenario3 targeting policy.

Checks:
  - UAV z height vs target z + cable_length (obs fix validation)
  - Payload distance to target
  - Crash rate / arrival rate

Usage:
  python3 eval_s3_targeting.py --ckpt_path logs/s3_payload_targeting_.../model_1600.pt
  python3 eval_s3_targeting.py --ckpt_path logs/s3_payload_targeting_.../model_1600.pt --vis
"""

import argparse
import os
import pickle

import genesis as gs
import torch

from envs.scenario3_env import HoverEnv
from utils.on_policy_runner import OnPolicyRunner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--vis", action="store_true", default=False)
    args = parser.parse_args()

    log_dir = os.path.dirname(args.ckpt_path)
    gs.init(logging_level="error")

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(
        open(os.path.join(log_dir, "cfgs.pkl"), "rb")
    )
    env_cfg["visualize_target"] = args.vis
    env_cfg["num_envs"] = 1

    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device="cuda:0")
    runner.load(args.ckpt_path)
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.reset()
    cable_len = float(env_cfg.get("cable_length", 0.48))
    threshold = env_cfg["at_target_threshold"]

    episodes = 0
    crashes = 0
    arrivals = 0

    # Per-step accumulators
    uav_z_errors = []      # UAV z vs (target_z + cable_len)
    payload_dists = []
    uav_zs = []
    target_zs = []

    with torch.no_grad():
        while episodes < args.episodes:
            actions = policy(obs)
            obs, _, rewards, dones, infos = env.step(actions)

            uav_z = env.base_pos[0, 2].item()
            target_z = env.commands[0, 2].item()
            hover_target_z = target_z + cable_len
            payload_dist = torch.norm(env.rel_pos_payload[0]).item()

            uav_z_errors.append(abs(uav_z - hover_target_z))
            payload_dists.append(payload_dist)
            uav_zs.append(uav_z)
            target_zs.append(target_z)

            if payload_dist < threshold:
                arrivals += 1

            if dones[0].item():
                timeout = infos.get("time_outs", torch.zeros(1))[0].item()
                if timeout < 0.5:
                    crashes += 1
                episodes += 1

    n = max(1, len(uav_z_errors))
    print(f"\n=== Eval: {args.ckpt_path} ===")
    print(f"Episodes: {episodes}  |  Crash rate: {crashes / episodes:.2f}  |  Steps with payload<threshold: {arrivals}/{n}")
    print(f"\n-- UAV height --")
    print(f"  Mean target_z:        {sum(target_zs)/n:.3f} m")
    print(f"  Mean UAV z:           {sum(uav_zs)/n:.3f} m")
    print(f"  Expected UAV z:       mean(target_z) + {cable_len} = {sum(target_zs)/n + cable_len:.3f} m")
    print(f"  Mean |UAV_z - hover_target_z|: {sum(uav_z_errors)/n:.3f} m")
    print(f"  Max  |UAV_z - hover_target_z|: {max(uav_z_errors):.3f} m")
    print(f"\n-- Payload distance to target --")
    print(f"  Mean: {sum(payload_dists)/n:.3f} m")
    print(f"  Min:  {min(payload_dists):.3f} m")


if __name__ == "__main__":
    main()
