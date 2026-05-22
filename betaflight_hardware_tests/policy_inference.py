import argparse
import pickle
from pathlib import Path

import torch

from rsl_rl.modules import ActorCritic


DEFAULT_LOG_DIR = str(Path(__file__).resolve().parent / "models" / "s1_waypoint_passing")


OBS_LAYOUT = [
    ("rel_pos_xy", 0, 2),
    ("rel_pos_z", 2, 3),
    ("next_rel_pos_xy", 3, 5),
    ("next_rel_pos_z", 5, 6),
    ("base_lin_vel_xy", 6, 8),
    ("base_lin_vel_z", 8, 9),
    ("base_rotmat_flat", 9, 18),
    ("last_actions", 18, 22),
    ("cable_angle_pitch_roll", 22, 24),
    ("cable_angle_vel_pitch_roll", 24, 26),
]


def load_policy(log_dir, ckpt, device):
    with open(f"{log_dir}/cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, _, _, train_cfg = pickle.load(f)

    policy = ActorCritic(
        obs_cfg["num_obs"],
        obs_cfg["num_obs"],
        env_cfg["num_actions"],
        **train_cfg["policy"],
    ).to(device)

    checkpoint = torch.load(f"{log_dir}/model_{ckpt}.pt", map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy, env_cfg, obs_cfg


def infer_action(policy, obs):
    with torch.inference_mode():
        return policy.act_inference(obs)


def decode_action(action, env_cfg):
    clipped = torch.clamp(action, -env_cfg["clip_actions"], env_cfg["clip_actions"])
    return {
        "action_clipped": clipped,
        "throttle_cmd": torch.sqrt(clipped[:, 0] * 0.5 + 0.5),
        "roll_rate_cmd": clipped[:, 1] * env_cfg["max_roll_rate"],
        "pitch_rate_cmd": clipped[:, 2] * env_cfg["max_pitch_rate"],
        "yaw_rate_cmd": clipped[:, 3] * env_cfg["max_yaw_rate"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--ckpt", type=int, default=800)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--obs",
        type=float,
        nargs=26,
        help="One normalized 26-D observation in eval/env order.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    policy, env_cfg, obs_cfg = load_policy(args.log_dir, args.ckpt, device)

    if args.obs is None:
        print("obs_dim:", obs_cfg["num_obs"])
        print("obs_layout:", OBS_LAYOUT)
        print("action_order: [collective/throttle, roll_rate, pitch_rate, yaw_rate]")
        print(
            "action_scale:",
            {
                "clip_actions": env_cfg["clip_actions"],
                "throttle_cmd": "sqrt(action[0] * 0.5 + 0.5)",
                "roll_rate_cmd": env_cfg["max_roll_rate"],
                "pitch_rate_cmd": env_cfg["max_pitch_rate"],
                "yaw_rate_cmd": env_cfg["max_yaw_rate"],
            },
        )
        return

    obs = torch.tensor([args.obs], dtype=torch.float32, device=device)
    action = infer_action(policy, obs)
    decoded = decode_action(action, env_cfg)

    print("raw_action:", action.detach().cpu().numpy().tolist()[0])
    for key, value in decoded.items():
        print(f"{key}:", value.detach().cpu().numpy().tolist()[0])


if __name__ == "__main__":
    main()
