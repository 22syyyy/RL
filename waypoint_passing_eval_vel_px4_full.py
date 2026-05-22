import argparse
import csv
import os
import pickle
from glob import glob

import genesis as gs
import torch
from genesis.utils.geom import quat_to_R

from envs.scenario1_env_vel_PX4_full import HoverEnv
from utils.fixed_waypoints import attach_fixed_waypoint_sequence, load_waypoints_csv
from utils.on_policy_runner import OnPolicyRunner

RAD2DEG = 180.0 / 3.141592653589793


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default=None)
    parser.add_argument("--ckpt", type=int, default=20)
    parser.add_argument("--debug_every", type=int, default=20)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--dump_csv", action="store_true", default=False)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--waypoints_file", type=str, default=None)
    args = parser.parse_args()

    gs.init()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    logs_root = os.path.join(current_dir, "logs")
    exp_prefix = "s1_waypoint_passing_vel_px4_full"

    candidates = sorted(
        [
            path
            for path in glob(os.path.join(logs_root, f"{exp_prefix}_*"))
            if os.path.isdir(path) and os.path.isfile(os.path.join(path, "cfgs.pkl"))
        ]
    )
    if args.exp_name is None:
        if not candidates:
            raise FileNotFoundError(f"No completed runs found under {logs_root}/ with prefix {exp_prefix}_*")
        log_dir = candidates[-1]
    else:
        log_dir = os.path.join(logs_root, args.exp_name)

    cfg_path = os.path.join(log_dir, "cfgs.pkl")
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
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
    runner.load(os.path.join(log_dir, f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.reset()
    max_sim_step = env.max_episode_length
    rollout_rows = []
    goal_idx = 0
    segment_step = 0
    prev_goal = env.commands[0].detach().cpu().clone()

    def append_rollout_row(cur_step, actions):
        nonlocal goal_idx, segment_step, prev_goal
        current_goal = env.commands[0].detach().cpu()
        if not torch.allclose(current_goal, prev_goal, atol=1e-6):
            goal_idx += 1
            segment_step = 0
            prev_goal = current_goal.clone()

        cable_vector_world = (env.payload_pos - env.base_pos)[0]
        rotmat = quat_to_R(env.base_quat)[0]
        cable_vector_body = torch.matmul(rotmat.transpose(0, 1), cable_vector_world)
        cable_pitch_body = float(torch.atan2(cable_vector_body[0], -cable_vector_body[2]).item())
        cable_roll_body = float(torch.atan2(cable_vector_body[1], -cable_vector_body[2]).item())

        cable_pitch_body_deg = cable_pitch_body * RAD2DEG
        cable_roll_body_deg = cable_roll_body * RAD2DEG
        cable_pitch_world_rad = float(env.cable_angle[0, 0].item())
        cable_roll_world_rad = float(env.cable_angle[0, 1].item())
        cable_pitch_world_deg = cable_pitch_world_rad * RAD2DEG
        cable_roll_world_deg = cable_roll_world_rad * RAD2DEG
        cable_pitch_world_rate_rad_s = float(env.cable_angle_vel[0, 0].item())
        cable_roll_world_rate_rad_s = float(env.cable_angle_vel[0, 1].item())
        cable_pitch_world_rate_deg_s = cable_pitch_world_rate_rad_s * RAD2DEG
        cable_roll_world_rate_deg_s = cable_roll_world_rate_rad_s * RAD2DEG
        cable_cone_angle_body_rad = float(env.cable_body_angle[0].item())
        cable_cone_angle_body_deg = cable_cone_angle_body_rad * RAD2DEG

        rollout_rows.append(
            {
                "step": cur_step,
                "time": float(cur_step * env.dt),
                "goal_idx": int(goal_idx),
                "segment_step": int(segment_step),
                "done": int(env.reset_buf[0].item()),
                "at_target": int((torch.norm(env.rel_pos[0]).item() < env.env_cfg["at_target_threshold"])),
                "uav_x": float(env.base_pos[0, 0].item()),
                "uav_y": float(env.base_pos[0, 1].item()),
                "uav_z": float(env.base_pos[0, 2].item()),
                "base_x": float(env.base_pos[0, 0].item()),
                "base_y": float(env.base_pos[0, 1].item()),
                "base_z": float(env.base_pos[0, 2].item()),
                "payload_x": float(env.payload_pos[0, 0].item()),
                "payload_y": float(env.payload_pos[0, 1].item()),
                "payload_z": float(env.payload_pos[0, 2].item()),
                "goal_x": float(env.commands[0, 0].item()),
                "goal_y": float(env.commands[0, 1].item()),
                "goal_z": float(env.commands[0, 2].item()),
                "goal_distance": float(torch.norm(env.rel_pos[0]).item()),
                "rel_x": float(env.rel_pos[0, 0].item()),
                "rel_y": float(env.rel_pos[0, 1].item()),
                "rel_z": float(env.rel_pos[0, 2].item()),
                "uav_vx": float(env.base_lin_vel[0, 0].item()),
                "uav_vy": float(env.base_lin_vel[0, 1].item()),
                "uav_vz": float(env.base_lin_vel[0, 2].item()),
                "vel_x": float(env.base_lin_vel[0, 0].item()),
                "vel_y": float(env.base_lin_vel[0, 1].item()),
                "vel_z": float(env.base_lin_vel[0, 2].item()),
                "vx_cmd": float(env.last_vel_sp[0, 0].item()),
                "vy_cmd": float(env.last_vel_sp[0, 1].item()),
                "vz_cmd": float(env.last_vel_sp[0, 2].item()),
                "vel_err_x": float((env.last_vel_sp[0, 0] - env.base_lin_vel[0, 0]).item()),
                "vel_err_y": float((env.last_vel_sp[0, 1] - env.base_lin_vel[0, 1]).item()),
                "vel_err_z": float((env.last_vel_sp[0, 2] - env.base_lin_vel[0, 2]).item()),
                "r_cmd": float(env.controller.last_rate_sp[0, 2].item()),
                "yaw_rate_cmd": float(env.yaw_rate_cmd[0].item()),
                "acc_cmd_x": float(env.controller.last_acc_cmd[0, 0].item()),
                "acc_cmd_y": float(env.controller.last_acc_cmd[0, 1].item()),
                "acc_cmd_z": float(env.controller.last_acc_cmd[0, 2].item()),
                "p_cmd": float(env.controller.last_rate_sp[0, 0].item()),
                "q_cmd": float(env.controller.last_rate_sp[0, 1].item()),
                "rate_sp_x": float(env.controller.last_rate_sp[0, 0].item()),
                "rate_sp_y": float(env.controller.last_rate_sp[0, 1].item()),
                "rate_sp_z": float(env.controller.last_rate_sp[0, 2].item()),
                "thrust_cmd": float(env.controller.last_thrust_cmd[0].item()),
                "torque_x": float(env.controller.last_torque_cmd[0, 0].item()),
                "torque_y": float(env.controller.last_torque_cmd[0, 1].item()),
                "torque_z": float(env.controller.last_torque_cmd[0, 2].item()),
                "control_collective": float(env.last_controls[0, 0].item()),
                "control_roll": float(env.last_controls[0, 1].item()),
                "control_pitch": float(env.last_controls[0, 2].item()),
                "control_yaw": float(env.last_controls[0, 3].item()),
                "motor_0": float(env.last_motor_outputs[0, 0].item()),
                "motor_1": float(env.last_motor_outputs[0, 1].item()),
                "motor_2": float(env.last_motor_outputs[0, 2].item()),
                "motor_3": float(env.last_motor_outputs[0, 3].item()),
                "motor_sat_0": int(env.last_motor_sat_mask[0, 0].item()),
                "motor_sat_1": int(env.last_motor_sat_mask[0, 1].item()),
                "motor_sat_2": int(env.last_motor_sat_mask[0, 2].item()),
                "motor_sat_3": int(env.last_motor_sat_mask[0, 3].item()),
                "motor_sat_count": int(env.last_motor_sat_count[0].item()),
                "motor_sat_frac": float(env.last_motor_sat_frac[0].item()),
                "action_0": float(actions[0, 0].item()),
                "action_1": float(actions[0, 1].item()),
                "action_2": float(actions[0, 2].item()),
                "action_3": float(actions[0, 3].item()),
                "roll_deg": float(env.base_euler[0, 0].item() * 180.0 / 3.141592653589793),
                "pitch_deg": float(env.base_euler[0, 1].item() * 180.0 / 3.141592653589793),
                "yaw_deg": float(env.base_euler[0, 2].item() * 180.0 / 3.141592653589793),
                "p": float(env.base_ang_vel[0, 0].item()),
                "q": float(env.base_ang_vel[0, 1].item()),
                "r": float(env.base_ang_vel[0, 2].item()),
                "roll_rate": float(env.base_ang_vel[0, 0].item()),
                "pitch_rate": float(env.base_ang_vel[0, 1].item()),
                "yaw_rate": float(env.base_ang_vel[0, 2].item()),
                "cable_pitch_body": cable_pitch_body_deg,
                "cable_roll_body": cable_roll_body_deg,
                "theta_1x": cable_pitch_body_deg,
                "theta_1y": cable_roll_body_deg,
                "cable_pitch_world": cable_pitch_world_deg,
                "cable_roll_world": cable_roll_world_deg,
                "cable_pitch_world_rate": cable_pitch_world_rate_deg_s,
                "cable_roll_world_rate": cable_roll_world_rate_deg_s,
                "cable_pitch": cable_pitch_world_deg,
                "cable_roll": cable_roll_world_deg,
                "cable_pitch_rate": cable_pitch_world_rate_deg_s,
                "cable_roll_rate": cable_roll_world_rate_deg_s,
                "payload_swing_deg": cable_cone_angle_body_deg,
                "cable_cone_angle_body_deg": cable_cone_angle_body_deg,
                "cable_body_angle": cable_cone_angle_body_deg,
            }
        )
        segment_step += 1

    with torch.no_grad():
        def fixed_waypoints_done_now():
            if args.waypoints_file is None:
                return False
            active_idx = int(env.fixed_waypoint_active_idx[0].item())
            if active_idx < 0:
                return False
            last_idx = int(env.fixed_waypoint_count - 1)
            reached = bool(torch.norm(env.rel_pos, dim=1)[0].detach().cpu().item() < env_cfg["at_target_threshold"])
            return active_idx == last_idx and reached

        if args.record:
            env.cam.start_recording()
        for cur_step in range(max_sim_step):
            actions = policy(obs)
            obs, _, _, _, _ = env.step(actions)
            if args.dump_csv:
                append_rollout_row(cur_step, actions)
            if args.debug_every > 0 and cur_step % args.debug_every == 0:
                rel_pos = env.rel_pos[0].detach().cpu().tolist()
                base_pos = env.base_pos[0].detach().cpu().tolist()
                goal_pos = env.commands[0].detach().cpu().tolist()
                action_vals = actions[0].detach().cpu().tolist()
                print(
                    f"step={cur_step:04d} "
                    f"rel_pos={[round(v, 4) for v in rel_pos]} "
                    f"base_pos={[round(v, 4) for v in base_pos]} "
                    f"goal_pos={[round(v, 4) for v in goal_pos]} "
                    f"action={[round(v, 4) for v in action_vals]}"
                )
            if args.record:
                env.cam.render()
            if fixed_waypoints_done_now() or (args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item())):
                print(f"Completed fixed waypoint sequence at step {cur_step}")
                break
        if args.record:
            env.cam.stop_recording(save_to_filename=os.path.join(log_dir, f"video_ckpt_{args.ckpt}.mp4"), fps=env_cfg["max_visualize_FPS"])

    if args.dump_csv and rollout_rows:
        csv_dir = os.path.join(log_dir, "eval")
        os.makedirs(csv_dir, exist_ok=True)
        csv_name = args.csv_name or f"rollout_ckpt_{args.ckpt}.csv"
        csv_path = os.path.join(csv_dir, csv_name)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rollout_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rollout_rows)
        print(f"saved csv to {csv_path}")


if __name__ == "__main__":
    main()
