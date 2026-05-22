import argparse
import csv
import os
import pickle

import torch
from envs.scenario1_env_vel import HoverEnv
from genesis.utils.geom import quat_to_R
from utils.fixed_waypoints import attach_fixed_waypoint_sequence, load_waypoints_csv
from utils.on_policy_runner import OnPolicyRunner

import genesis as gs

RAD2DEG = 180.0 / 3.141592653589793


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="s1_waypoint_passing_vel")
    parser.add_argument("--ckpt", type=int, default=800)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--dump_csv", action="store_true", default=False)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--waypoints_file", type=str, default=None)
    args = parser.parse_args()

    gs.init()

    log_dir = f"logs/{args.exp_name}"
    analysis_dir = os.path.join(log_dir, "analysis")
    if args.dump_csv:
        os.makedirs(analysis_dir, exist_ok=True)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(f"{log_dir}/cfgs.pkl", "rb"))

    env_cfg["visualize_target"] = True
    env_cfg["visualize_camera"] = args.record
    env_cfg["max_visualize_FPS"] = 60

    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )
    if args.waypoints_file is not None:
        waypoint_tensor = load_waypoints_csv(args.waypoints_file, env.device)
        attach_fixed_waypoint_sequence(env, waypoint_tensor)
        print(f"Loaded {waypoint_tensor.shape[0]} fixed waypoints from {args.waypoints_file}")

    runner = OnPolicyRunner(env, train_cfg, log_dir, device="cuda:0")
    resume_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.reset()

    max_sim_step = env.max_episode_length
    dt = env.dt

    trace_rows = []
    goal_idx = 0
    segment_step = 0
    prev_goal = env.commands[0].detach().clone()

    def tensor3_to_list(tensor):
        return tensor[0].detach().cpu().tolist()

    def scalar_tensor(tensor):
        return float(tensor[0].detach().cpu().item())

    def build_trace_row(step_idx, action_tensor, reward_tensor, done_tensor, info_dict):
        nonlocal goal_idx, segment_step, prev_goal

        current_goal = env.commands[0].detach().clone()
        if not torch.allclose(current_goal, prev_goal):
            goal_idx += 1
            segment_step = 0
            prev_goal = current_goal.clone()

        uav_pos = tensor3_to_list(env.base_pos)
        payload_pos = tensor3_to_list(env.payload_pos)
        goal_pos = current_goal.detach().cpu().tolist()
        uav_vel = tensor3_to_list(env.base_lin_vel)
        payload_vel = tensor3_to_list(env.payload_lin_vel)
        euler = tensor3_to_list(env.base_euler)
        ang_vel = tensor3_to_list(env.base_ang_vel)
        cable_angle = tensor3_to_list(env.cable_angle)
        cable_angle_vel = tensor3_to_list(env.cable_angle_vel)
        action_vals = action_tensor[0].detach().cpu().tolist()
        cable_vector_world = (env.payload_pos - env.base_pos)[0]
        rotmat = quat_to_R(env.base_quat)[0]
        cable_vector_body = torch.matmul(rotmat.transpose(0, 1), cable_vector_world)
        theta_1x = float(torch.atan2(cable_vector_body[0], -cable_vector_body[2]).detach().cpu().item())
        theta_1y = float(torch.atan2(cable_vector_body[1], -cable_vector_body[2]).detach().cpu().item())

        reward_terms = {}
        for name, reward_func in env.reward_functions.items():
            reward_terms[name] = float((reward_func() * env.reward_scales[name])[0].detach().cpu().item())

        cable_pitch_body_deg = theta_1x * RAD2DEG
        cable_roll_body_deg = theta_1y * RAD2DEG
        cable_pitch_world_deg = cable_angle[0] * RAD2DEG
        cable_roll_world_deg = cable_angle[1] * RAD2DEG
        cable_pitch_world_rate_deg = cable_angle_vel[0] * RAD2DEG
        cable_roll_world_rate_deg = cable_angle_vel[1] * RAD2DEG
        cable_cone_angle_body_deg = scalar_tensor(env.cable_body_angle) * RAD2DEG

        row = {
            "step": int(step_idx),
            "time": float(step_idx * dt),
            "goal_idx": int(goal_idx),
            "segment_step": int(segment_step),
            "uav_x": uav_pos[0],
            "uav_y": uav_pos[1],
            "uav_z": uav_pos[2],
            "payload_x": payload_pos[0],
            "payload_y": payload_pos[1],
            "payload_z": payload_pos[2],
            "goal_x": goal_pos[0],
            "goal_y": goal_pos[1],
            "goal_z": goal_pos[2],
            "uav_vx": uav_vel[0],
            "uav_vy": uav_vel[1],
            "uav_vz": uav_vel[2],
            "payload_vx": payload_vel[0],
            "payload_vy": payload_vel[1],
            "payload_vz": payload_vel[2],
            "roll_deg": euler[0],
            "pitch_deg": euler[1],
            "yaw_deg": euler[2],
            "p": ang_vel[0],
            "q": ang_vel[1],
            "r": ang_vel[2],
            "roll_rate": ang_vel[0],
            "pitch_rate": ang_vel[1],
            "yaw_rate": ang_vel[2],
            "goal_distance": scalar_tensor(torch.norm(env.rel_pos, dim=1)),
            "payload_goal_distance": scalar_tensor(torch.norm(env.rel_pos_payload, dim=1)),
            "payload_swing_deg": cable_cone_angle_body_deg,
            "cable_cone_angle_body_deg": cable_cone_angle_body_deg,
            "cable_pitch_body": cable_pitch_body_deg,
            "cable_roll_body": cable_roll_body_deg,
            "theta_1x": cable_pitch_body_deg,
            "theta_1y": cable_roll_body_deg,
            "cable_pitch_world": cable_pitch_world_deg,
            "cable_roll_world": cable_roll_world_deg,
            "cable_pitch_world_rate": cable_pitch_world_rate_deg,
            "cable_roll_world_rate": cable_roll_world_rate_deg,
            "cable_pitch": cable_pitch_world_deg,
            "cable_roll": cable_roll_world_deg,
            "cable_pitch_rate": cable_pitch_world_rate_deg,
            "cable_roll_rate": cable_roll_world_rate_deg,
            "action_0": action_vals[0],
            "action_1": action_vals[1],
            "action_2": action_vals[2],
            "action_3": action_vals[3],
            "vx_cmd": scalar_tensor(env.vx_cmd.unsqueeze(1)),
            "vy_cmd": scalar_tensor(env.vy_cmd.unsqueeze(1)),
            "vz_cmd": scalar_tensor(env.vz_cmd.unsqueeze(1)),
            "r_cmd": scalar_tensor(env.yaw_rate_cmd.unsqueeze(1)),
            "yaw_rate_cmd": scalar_tensor(env.yaw_rate_cmd.unsqueeze(1)),
            "throttle_cmd": scalar_tensor(env.throttle_cmd.unsqueeze(1)),
            "p_cmd": scalar_tensor(env.roll_rate_cmd.unsqueeze(1)),
            "q_cmd": scalar_tensor(env.pitch_rate_cmd.unsqueeze(1)),
            "roll_rate_cmd": scalar_tensor(env.roll_rate_cmd.unsqueeze(1)),
            "pitch_rate_cmd": scalar_tensor(env.pitch_rate_cmd.unsqueeze(1)),
            "reward": float(reward_tensor[0].detach().cpu().item()),
            "rew_target": reward_terms.get("target", 0.0),
            "rew_smooth": reward_terms.get("smooth", 0.0),
            "rew_yaw": reward_terms.get("yaw", 0.0),
            "rew_angular": reward_terms.get("angular", 0.0),
            "rew_crash": reward_terms.get("crash", 0.0),
            "rew_cable_angle_safety": reward_terms.get("cable_angle_safety", 0.0),
            "done": int(done_tensor[0].detach().cpu().item()),
            "timeout": float(info_dict.get("time_outs", torch.zeros_like(done_tensor))[0].detach().cpu().item()),
            "at_target": int(torch.norm(env.rel_pos, dim=1)[0].detach().cpu().item() < env_cfg["at_target_threshold"]),
        }
        segment_step += 1
        return row

    def save_trace_csv(rows):
        if not rows:
            return None
        csv_name = args.csv_name or f"eval_trace_ckpt_{args.ckpt:04d}.csv"
        csv_path = os.path.join(analysis_dir, csv_name)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return csv_path

    def fixed_waypoints_done_now():
        if args.waypoints_file is None:
            return False
        active_idx = int(env.fixed_waypoint_active_idx[0].item())
        if active_idx < 0:
            return False
        last_idx = int(env.fixed_waypoint_count - 1)
        reached = bool(torch.norm(env.rel_pos, dim=1)[0].detach().cpu().item() < env_cfg["at_target_threshold"])
        return active_idx == last_idx and reached

    with torch.no_grad():
        if args.record:
            env.cam.start_recording()
            for cur_step in range(max_sim_step):
                actions = policy(obs)
                obs, _, rews, dones, infos = env.step(actions)
                if args.dump_csv:
                    trace_rows.append(build_trace_row(cur_step, actions, rews, dones, infos))
                env.cam.render()
                if fixed_waypoints_done_now() or (args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item())):
                    print(f"Completed fixed waypoint sequence at step {cur_step}")
                    break
            env.cam.stop_recording(save_to_filename=f"{log_dir}/video.mp4", fps=env_cfg["max_visualize_FPS"])
        else:
            for cur_step in range(max_sim_step):
                actions = policy(obs)
                obs, _, rews, dones, infos = env.step(actions)
                if args.dump_csv:
                    trace_rows.append(build_trace_row(cur_step, actions, rews, dones, infos))
                if fixed_waypoints_done_now() or (args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item())):
                    print(f"Completed fixed waypoint sequence at step {cur_step}")
                    break

    if args.dump_csv:
        csv_path = save_trace_csv(trace_rows)
        if csv_path is not None:
            print(f"Saved CSV trace to {csv_path}")


if __name__ == "__main__":
    main()
