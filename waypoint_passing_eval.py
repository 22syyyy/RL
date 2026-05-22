import argparse
import csv
import os
import pickle
from pathlib import Path

import torch
from envs.scenario1_env import HoverEnv as Scenario1Env
from envs.scenario2_hover_env import HoverEnv as Scenario2HoverEnv
from envs.scenario2_env import HoverEnv as Scenario2Env
from envs.scenario3_hover_env import HoverEnv as Scenario3HoverEnv
from envs.scenario3_env import HoverEnv as Scenario3Env
from genesis.utils.geom import quat_to_R
from utils.fixed_waypoints import attach_fixed_waypoint_sequence, load_waypoints_csv
from utils.on_policy_runner import OnPolicyRunner

import genesis as gs

RAD2DEG = 180.0 / 3.141592653589793


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="s1_waypoint_passing")
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--payload_targeting_env", action="store_true", default=False)
    parser.add_argument("--payload_hover_env", action="store_true", default=False)
    parser.add_argument("--s3_targeting_env", action="store_true", default=False)
    parser.add_argument("--s3_hover_env", action="store_true", default=False)
    parser.add_argument("--ckpt", type=int, default=800)
    parser.add_argument("--eval_episode_length_s", type=float, default=None)
    parser.add_argument("--single_pendulum_urdf", action="store_true", default=False)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--video_name", type=str, default=None)
    parser.add_argument("--visualize_disturbance", action="store_true", default=False)
    parser.add_argument("--dump_csv", action="store_true", default=False)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--waypoints_file", type=str, default=None)
    parser.add_argument("--run_full_episode", action="store_true", default=False)
    parser.add_argument("--disturbance", action="store_true", default=False)
    parser.add_argument("--disturbance_mode", choices=["at_target", "fixed_time"], default="at_target")
    parser.add_argument("--disturbance_times", type=str, default="4,8,12")
    parser.add_argument("--disturbance_forces", type=str, default=None)
    parser.add_argument("--disturbance_duration_s", type=float, default=None)
    parser.add_argument("--disturbance_target", choices=["payload", "uav"], default="payload")
    parser.add_argument("--disturbance_after_hover_steps", type=int, default=30)
    parser.add_argument("--disturbance_duration_steps", type=int, default=20)
    parser.add_argument("--disturbance_fx", type=float, default=0.0)
    parser.add_argument("--disturbance_fy", type=float, default=1.0)
    parser.add_argument("--disturbance_fz", type=float, default=0.0)
    args = parser.parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    gs.init()

    log_dir = args.log_dir or f"logs/{args.exp_name}"
    analysis_dir = os.path.join(log_dir, "analysis")
    if args.dump_csv:
        os.makedirs(analysis_dir, exist_ok=True)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(f"{log_dir}/cfgs.pkl", "rb"))
    if args.eval_episode_length_s is not None:
        env_cfg["episode_length_s"] = args.eval_episode_length_s
    if args.single_pendulum_urdf:
        env_cfg["suspended_system_urdf"] = str(
            Path(__file__).resolve().parent / "assets" / "suspended_system" / "single_pendulum.urdf"
        )
        env_cfg["cable_joint_names"] = ["single_pendulum_pitch_joint", "single_pendulum_roll_joint", "joint_end_sphere"]

    env_cfg["visualize_target"] = True
    env_cfg["visualize_camera"] = args.record
    env_cfg["visualize_disturbance"] = args.visualize_disturbance
    env_cfg["max_visualize_FPS"] = 60

    if args.s3_hover_env:
        env_cls = Scenario3HoverEnv
    elif args.s3_targeting_env:
        env_cls = Scenario3Env
    elif args.payload_hover_env:
        env_cls = Scenario2HoverEnv
    elif args.payload_targeting_env:
        env_cls = Scenario2Env
    else:
        env_cls = Scenario1Env
    env = env_cls(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis or args.record,
        device=device,
    )
    if args.waypoints_file is not None:
        waypoint_tensor = load_waypoints_csv(args.waypoints_file, env.device)
        attach_fixed_waypoint_sequence(env, waypoint_tensor)
        print(f"Loaded {waypoint_tensor.shape[0]} fixed waypoints from {args.waypoints_file}")

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=device)
    resume_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=device)

    obs, _ = env.reset()
    max_sim_step = env.max_episode_length
    dt = env.dt

    trace_rows = []
    goal_idx = 0
    segment_step = 0
    prev_goal = env.commands[0].detach().clone()
    at_target_streak = 0
    disturbance_start_step = None
    disturbance_end_step = None
    disturbance_is_active = False
    disturbance_has_applied = False
    disturbance_link_name = "end_sphere" if args.disturbance_target == "payload" else "base_link"
    disturbance_link_idx = env.drone.get_link(name=disturbance_link_name).idx
    disturbance_force = torch.tensor(
        [[args.disturbance_fx, args.disturbance_fy, args.disturbance_fz]],
        device=env.device,
        dtype=torch.float32,
    )
    current_disturbance_force = torch.zeros_like(disturbance_force)
    disturbance_duration_steps = (
        max(1, int(round(args.disturbance_duration_s / env.dt)))
        if args.disturbance_duration_s is not None
        else max(1, args.disturbance_duration_steps)
    )
    fixed_disturbance_events = []
    if args.disturbance_mode == "fixed_time":
        fixed_disturbance_times = [
            float(value.strip())
            for value in args.disturbance_times.split(",")
            if value.strip()
        ]
        if args.disturbance_forces is None:
            fixed_force_values = [
                [args.disturbance_fx, args.disturbance_fy, args.disturbance_fz]
                for _ in fixed_disturbance_times
            ]
        else:
            fixed_force_values = []
            for force_text in args.disturbance_forces.split(";"):
                values = [float(value.strip()) for value in force_text.split(",") if value.strip()]
                if len(values) != 3:
                    raise ValueError("--disturbance_forces must use triples like '1,0,0;0,1,0;0,0,1'")
                fixed_force_values.append(values)
            if len(fixed_force_values) != len(fixed_disturbance_times):
                raise ValueError("--disturbance_forces count must match --disturbance_times count")

        for start_s, force_values in zip(fixed_disturbance_times, fixed_force_values):
            start_step = int(round(start_s / env.dt))
            fixed_disturbance_events.append(
                (
                    start_step,
                    start_step + disturbance_duration_steps,
                    torch.tensor([force_values], device=env.device, dtype=torch.float32),
                )
            )
        if args.disturbance:
            print(
                "Fixed-time disturbance schedule: "
                + ", ".join(
                    f"{start * env.dt:.2f}-{(end - 1) * env.dt:.2f}s "
                    f"force=({force[0, 0].item():.3f}, {force[0, 1].item():.3f}, {force[0, 2].item():.3f}) N"
                    for start, end, force in fixed_disturbance_events
                )
            )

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
            "roll_deg": euler[0] * 180.0 / 3.141592653589793,
            "pitch_deg": euler[1] * 180.0 / 3.141592653589793,
            "yaw_deg": euler[2] * 180.0 / 3.141592653589793,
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
            "throttle_cmd": scalar_tensor(env.throttle_cmd.unsqueeze(1)),
            "p_cmd": scalar_tensor(env.roll_rate_cmd.unsqueeze(1)),
            "q_cmd": scalar_tensor(env.pitch_rate_cmd.unsqueeze(1)),
            "r_cmd": scalar_tensor(env.yaw_rate_cmd.unsqueeze(1)),
            "roll_rate_cmd": scalar_tensor(env.roll_rate_cmd.unsqueeze(1)),
            "pitch_rate_cmd": scalar_tensor(env.pitch_rate_cmd.unsqueeze(1)),
            "yaw_rate_cmd": scalar_tensor(env.yaw_rate_cmd.unsqueeze(1)),
            "reward": float(reward_tensor[0].detach().cpu().item()),
            "rew_target": reward_terms.get("target", 0.0),
            "rew_smooth": reward_terms.get("smooth", 0.0),
            "rew_yaw": reward_terms.get("yaw", 0.0),
            "rew_angular": reward_terms.get("angular", 0.0),
            "rew_crash": reward_terms.get("crash", 0.0),
            "rew_cable_angle_safety": reward_terms.get("cable_angle_safety", 0.0),
            "done": int(done_tensor[0].detach().cpu().item()),
            "timeout": float(info_dict.get("time_outs", torch.zeros_like(done_tensor))[0].detach().cpu().item()),
            "at_target": int(at_target_now()),
            "disturbance_enabled": int(args.disturbance),
            "disturbance_target": args.disturbance_target,
            "disturbance_active": int(disturbance_is_active),
            "disturbance_applied": int(disturbance_has_applied),
            "disturbance_fx": scalar_tensor(current_disturbance_force[:, 0]) if disturbance_is_active else 0.0,
            "disturbance_fy": scalar_tensor(current_disturbance_force[:, 1]) if disturbance_is_active else 0.0,
            "disturbance_fz": scalar_tensor(current_disturbance_force[:, 2]) if disturbance_is_active else 0.0,
        }
        segment_step += 1
        return row

    def save_trace_csv(rows):
        if not rows:
            return None
        csv_name = args.csv_name or f"eval_trace_ckpt_{args.ckpt:04d}.csv"
        csv_path = os.path.join(analysis_dir, csv_name)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return csv_path

    def video_output_path():
        video_name = args.video_name or "video.mp4"
        video_path = os.path.join(analysis_dir, video_name)
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        return video_path

    def at_target_now():
        rel = env.rel_pos_payload if (
            args.payload_targeting_env
            or args.payload_hover_env
            or args.s3_targeting_env
            or args.s3_hover_env
        ) else env.rel_pos
        return bool(torch.norm(rel, dim=1)[0].detach().cpu().item() < env_cfg["at_target_threshold"])

    def fixed_waypoints_done_now():
        if args.waypoints_file is None:
            return False
        active_idx = int(env.fixed_waypoint_active_idx[0].item())
        if active_idx < 0:
            return False
        last_idx = int(env.fixed_waypoint_count - 1)
        return active_idx == last_idx and at_target_now()

    def update_disturbance(step):
        nonlocal disturbance_start_step, disturbance_end_step, disturbance_is_active, disturbance_has_applied, current_disturbance_force, at_target_streak
        at_target_streak = at_target_streak + 1 if at_target_now() else 0

        if not args.disturbance:
            disturbance_is_active = False
            current_disturbance_force = torch.zeros_like(disturbance_force)
            return

        if args.disturbance_mode == "fixed_time":
            disturbance_is_active = False
            current_disturbance_force = torch.zeros_like(disturbance_force)
            for start, end, force in fixed_disturbance_events:
                if start <= step < end:
                    disturbance_is_active = True
                    current_disturbance_force = force
                    break
            if disturbance_is_active:
                disturbance_has_applied = True
        elif disturbance_start_step is None and at_target_streak >= args.disturbance_after_hover_steps:
            disturbance_start_step = step
            disturbance_end_step = step + disturbance_duration_steps
            disturbance_is_active = True
            disturbance_has_applied = True
            current_disturbance_force = disturbance_force
            print(
                "Applying disturbance "
                f"target={args.disturbance_target} "
                f"force=({args.disturbance_fx:.3f}, {args.disturbance_fy:.3f}, {args.disturbance_fz:.3f}) N "
                f"from step {disturbance_start_step} to {disturbance_end_step - 1}"
            )
        else:
            disturbance_is_active = (
                disturbance_start_step is not None
                and disturbance_end_step is not None
                and disturbance_start_step <= step < disturbance_end_step
            )
            current_disturbance_force = disturbance_force if disturbance_is_active else torch.zeros_like(disturbance_force)
        if disturbance_is_active:
            env.scene.sim.rigid_solver.apply_links_external_force(
                current_disturbance_force,
                links_idx=[disturbance_link_idx],
                envs_idx=[0],
            )

    with torch.no_grad():
        if args.record:
            env.cam.start_recording()
            for cur_step in range(max_sim_step):
                update_disturbance(cur_step)
                actions = policy(obs)
                obs, _, rews, dones, infos = env.step(actions)
                env.set_disturbance_visual(disturbance_is_active, current_disturbance_force)
                if args.dump_csv:
                    trace_rows.append(build_trace_row(cur_step, actions, rews, dones, infos))
                env.cam.render()
                if not args.run_full_episode and (
                    fixed_waypoints_done_now()
                    or (args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item()))
                ):
                    print(f"Completed fixed waypoint sequence at step {cur_step}")
                    break
            env.cam.stop_recording(save_to_filename=video_output_path(), fps=env_cfg["max_visualize_FPS"])
        else:
            for cur_step in range(max_sim_step):
                update_disturbance(cur_step)
                actions = policy(obs)
                obs, _, rews, dones, infos = env.step(actions)
                env.set_disturbance_visual(disturbance_is_active, current_disturbance_force)
                if args.dump_csv:
                    trace_rows.append(build_trace_row(cur_step, actions, rews, dones, infos))
                if not args.run_full_episode and (
                    fixed_waypoints_done_now()
                    or (args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item()))
                ):
                    print(f"Completed fixed waypoint sequence at step {cur_step}")
                    break

    if args.dump_csv:
        csv_path = save_trace_csv(trace_rows)
        if csv_path is not None:
            print(f"Saved CSV trace to {csv_path}")


if __name__ == "__main__":
    main()
