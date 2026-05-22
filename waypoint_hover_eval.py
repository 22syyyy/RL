import argparse
import csv
import glob
import os
import pickle
import re
from pathlib import Path

import genesis as gs
import torch
from genesis.utils.geom import quat_to_R

from envs.scenario1_hover_env import HoverEnv
from utils.fixed_waypoints import attach_fixed_waypoint_sequence, load_waypoints_csv
from utils.on_policy_runner import OnPolicyRunner

RAD2DEG = 180.0 / 3.141592653589793


def _latest_run_dir(exp_name):
    matches = sorted(glob.glob(os.path.join("logs", f"{exp_name}_*")))
    if not matches:
        raise FileNotFoundError(f"No run directory found for logs/{exp_name}_*")
    return matches[-1]


def _checkpoint_iter(path):
    match = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def _latest_checkpoint(log_dir):
    matches = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoints found in {log_dir}")
    return max(matches, key=_checkpoint_iter)


def _scalar(tensor):
    return float(tensor.detach().cpu().item())


def _vec3(tensor):
    return tensor.detach().cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="s1_waypoint_hover")
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--eval_episode_length_s", type=float, default=None)
    parser.add_argument("--single_pendulum_urdf", action="store_true", default=False)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument("--visualize_disturbance", action="store_true", default=False)
    parser.add_argument("--dump_csv", action="store_true", default=False)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--waypoints_file", type=str, default=None)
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

    gs.init()

    log_dir = args.log_dir or _latest_run_dir(args.exp_name)
    ckpt_path = _latest_checkpoint(log_dir) if args.ckpt < 0 else os.path.join(log_dir, f"model_{args.ckpt}.pt")
    ckpt_iter = _checkpoint_iter(ckpt_path)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(os.path.join(log_dir, "cfgs.pkl"), "rb"))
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

    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis or args.record,
    )
    if args.waypoints_file is not None:
        waypoint_tensor = load_waypoints_csv(args.waypoints_file, env.device)
        attach_fixed_waypoint_sequence(env, waypoint_tensor)
        print(f"Loaded {waypoint_tensor.shape[0]} fixed waypoints from {args.waypoints_file}")

    runner = OnPolicyRunner(env, train_cfg, log_dir, device="cuda:0")
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device="cuda:0")
    obs, _ = env.reset()
    max_steps = args.episodes * env.max_episode_length
    threshold = env_cfg["at_target_threshold"]

    episodes = 0
    crashes = 0
    arrivals = 0
    hover_successes = 0
    target_segments = 1
    current_segment_arrived = False
    arrival_times = []
    segment_start_step = 0
    all_cable_angles = []
    all_cable_angle_vels = []
    travel_cable_angles = []
    travel_cable_angle_vels = []
    hover_cable_angles = []
    hover_cable_angle_vels = []
    hover_payload_vels = []
    uav_speeds = []
    payload_speeds = []
    travel_uav_speeds = []
    travel_payload_speeds = []
    hover_uav_speeds = []
    hover_payload_speeds = []
    all_rewards = []
    trace_rows = []
    prev_command = env.commands[0].detach().clone()
    trace_prev_command = env.commands[0].detach().clone()
    trace_goal_idx = 0
    trace_segment_step = 0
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

    def append_trace(step, actions, reward, done, timeout):
        nonlocal trace_goal_idx, trace_segment_step, trace_prev_command
        if not args.dump_csv:
            return
        current_goal = env.commands[0].detach().clone()
        if not torch.allclose(current_goal, trace_prev_command):
            trace_goal_idx += 1
            trace_segment_step = 0
            trace_prev_command = current_goal.clone()

        uav_pos = env.base_pos[0].detach().cpu().tolist()
        payload_pos = env.payload_pos[0].detach().cpu().tolist()
        goal_pos = current_goal.detach().cpu().tolist()
        uav_vel = env.base_lin_vel[0].detach().cpu().tolist()
        payload_vel = env.payload_lin_vel[0].detach().cpu().tolist()
        euler = env.base_euler[0].detach().cpu().tolist()
        ang_vel = env.base_ang_vel[0].detach().cpu().tolist()
        cable_angle = env.cable_angle[0].detach().cpu().tolist()
        cable_angle_vel = env.cable_angle_vel[0].detach().cpu().tolist()
        action_vals = actions[0].detach().cpu().tolist()
        motor_rpms = getattr(env, "motor_rpms", torch.zeros((env.num_envs, 4), device=env.device))[0].detach().cpu().tolist()

        cable_vector_world = (env.payload_pos - env.base_pos)[0]
        rotmat = quat_to_R(env.base_quat)[0]
        cable_vector_body = torch.matmul(rotmat.transpose(0, 1), cable_vector_world)
        theta_1x = float(torch.atan2(cable_vector_body[0], -cable_vector_body[2]).detach().cpu().item())
        theta_1y = float(torch.atan2(cable_vector_body[1], -cable_vector_body[2]).detach().cpu().item())
        cable_cone_angle_body_deg = _scalar(env.cable_body_angle[0]) * RAD2DEG

        reward_terms = {}
        for name, reward_func in env.reward_functions.items():
            reward_terms[name] = _scalar((reward_func() * env.reward_scales[name])[0])

        trace_rows.append(
            {
                "step": step,
                "time": step * env.dt,
                "episode": episodes,
                "goal_idx": int(trace_goal_idx),
                "segment_step": int(trace_segment_step),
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
                "roll_deg": euler[0] * RAD2DEG,
                "pitch_deg": euler[1] * RAD2DEG,
                "yaw_deg": euler[2] * RAD2DEG,
                "p": ang_vel[0],
                "q": ang_vel[1],
                "r": ang_vel[2],
                "roll_rate": ang_vel[0],
                "pitch_rate": ang_vel[1],
                "yaw_rate": ang_vel[2],
                "goal_distance": _scalar(torch.norm(env.rel_pos[0])),
                "payload_goal_distance": _scalar(torch.norm(env.rel_pos_payload[0])),
                "at_target": int(bool(env.at_target_buf[0].item())),
                "hover_step": int(env.hover_step_buf[0].detach().cpu().item()),
                "hover_required_steps": int(env.hover_required_steps),
                "payload_swing_deg": cable_cone_angle_body_deg,
                "cable_body_angle_deg": cable_cone_angle_body_deg,
                "cable_cone_angle_body_deg": cable_cone_angle_body_deg,
                "cable_pitch_body": theta_1x * RAD2DEG,
                "cable_roll_body": theta_1y * RAD2DEG,
                "theta_1x": theta_1x * RAD2DEG,
                "theta_1y": theta_1y * RAD2DEG,
                "cable_pitch_world": cable_angle[0] * RAD2DEG,
                "cable_roll_world": cable_angle[1] * RAD2DEG,
                "cable_pitch_world_rate": cable_angle_vel[0] * RAD2DEG,
                "cable_roll_world_rate": cable_angle_vel[1] * RAD2DEG,
                "cable_pitch": cable_angle[0] * RAD2DEG,
                "cable_roll": cable_angle[1] * RAD2DEG,
                "cable_pitch_rate": cable_angle_vel[0] * RAD2DEG,
                "cable_roll_rate": cable_angle_vel[1] * RAD2DEG,
                "cable_angle_vel_norm_deg_s": _scalar(torch.norm(env.cable_angle_vel[0])) * RAD2DEG,
                "payload_vel_norm": _scalar(torch.norm(env.payload_lin_vel[0])),
                "reward": _scalar(reward[0]),
                "rew_target": reward_terms.get("target", 0.0),
                "rew_smooth": reward_terms.get("smooth", 0.0),
                "rew_yaw": reward_terms.get("yaw", 0.0),
                "rew_angular": reward_terms.get("angular", 0.0),
                "rew_crash": reward_terms.get("crash", 0.0),
                "rew_cable_angle_safety": reward_terms.get("cable_angle_safety", 0.0),
                "rew_hover_stay": reward_terms.get("hover_stay", 0.0),
                "rew_hover_progress": reward_terms.get("hover_progress", 0.0),
                "rew_hover_velocity": reward_terms.get("hover_velocity", 0.0),
                "rew_cable_swing": reward_terms.get("cable_swing", 0.0),
                "rew_cable_swing_vel": reward_terms.get("cable_swing_vel", 0.0),
                "rew_payload_velocity": reward_terms.get("payload_velocity", 0.0),
                "done": int(done[0].detach().cpu().item()),
                "timeout": float(timeout),
                "action_0": action_vals[0],
                "action_1": action_vals[1],
                "action_2": action_vals[2],
                "action_3": action_vals[3],
                "throttle_cmd": _scalar(env.throttle_cmd[0]),
                "p_cmd": _scalar(env.roll_rate_cmd[0]),
                "q_cmd": _scalar(env.pitch_rate_cmd[0]),
                "r_cmd": _scalar(env.yaw_rate_cmd[0]),
                "roll_rate_cmd": _scalar(env.roll_rate_cmd[0]),
                "pitch_rate_cmd": _scalar(env.pitch_rate_cmd[0]),
                "yaw_rate_cmd": _scalar(env.yaw_rate_cmd[0]),
                "motor_rpm_0": motor_rpms[0],
                "motor_rpm_1": motor_rpms[1],
                "motor_rpm_2": motor_rpms[2],
                "motor_rpm_3": motor_rpms[3],
                "disturbance_enabled": int(args.disturbance),
                "disturbance_target": args.disturbance_target,
                "disturbance_active": int(disturbance_is_active),
                "disturbance_applied": int(disturbance_has_applied),
                "disturbance_fx": _scalar(current_disturbance_force[0, 0]) if disturbance_is_active else 0.0,
                "disturbance_fy": _scalar(current_disturbance_force[0, 1]) if disturbance_is_active else 0.0,
                "disturbance_fz": _scalar(current_disturbance_force[0, 2]) if disturbance_is_active else 0.0,
            }
        )
        trace_segment_step += 1

    def fixed_waypoints_done_now():
        if args.waypoints_file is None:
            return False
        active_idx = int(env.fixed_waypoint_active_idx[0].item())
        if active_idx < 0:
            return False
        last_idx = int(env.fixed_waypoint_count - 1)
        reached = bool(torch.norm(env.rel_pos, dim=1)[0].detach().cpu().item() < threshold)
        return active_idx == last_idx and reached

    def update_disturbance(step):
        nonlocal disturbance_start_step, disturbance_end_step, disturbance_is_active, disturbance_has_applied, current_disturbance_force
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
        elif disturbance_start_step is None:
            hover_steps = int(env.hover_step_buf[0].detach().cpu().item())
            if bool(env.at_target_buf[0].item()) and hover_steps >= args.disturbance_after_hover_steps:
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

        for step in range(max_steps):
            update_disturbance(step)
            actions = policy(obs)
            obs, _, rewards, dones, infos = env.step(actions)
            env.set_disturbance_visual(disturbance_is_active, current_disturbance_force)
            all_rewards.append(_scalar(rewards[0]))

            at_target = bool(env.at_target_buf[0].item())
            uav_speed = _scalar(torch.norm(env.base_lin_vel[0]))
            payload_speed = _scalar(torch.norm(env.payload_lin_vel[0]))
            cable_angle = _scalar(env.cable_body_angle[0]) * RAD2DEG
            cable_angle_vel = _scalar(torch.norm(env.cable_angle_vel[0])) * RAD2DEG
            uav_speeds.append(uav_speed)
            payload_speeds.append(payload_speed)
            all_cable_angles.append(cable_angle)
            all_cable_angle_vels.append(cable_angle_vel)
            if at_target:
                hover_cable_angles.append(cable_angle)
                hover_cable_angle_vels.append(cable_angle_vel)
                hover_payload_vels.append(payload_speed)
                hover_uav_speeds.append(uav_speed)
                hover_payload_speeds.append(payload_speed)
                if not current_segment_arrived:
                    arrivals += 1
                    current_segment_arrived = True
                    arrival_times.append((step - segment_start_step) * env.dt)
            else:
                travel_uav_speeds.append(uav_speed)
                travel_payload_speeds.append(payload_speed)
                travel_cable_angles.append(cable_angle)
                travel_cable_angle_vels.append(cable_angle_vel)

            command_changed = not torch.allclose(env.commands[0].detach(), prev_command)
            done = bool(dones[0].detach().cpu().item())
            timeout = _scalar(infos.get("time_outs", torch.zeros_like(dones))[0])
            append_trace(step, actions, rewards, dones, timeout)

            if args.record:
                env.cam.render()

            if fixed_waypoints_done_now() or (
                args.waypoints_file is not None and bool(env.fixed_waypoint_finished[0].item())
            ):
                print(f"Completed fixed waypoint sequence at step {step}")
                break

            if command_changed:
                if not done:
                    hover_successes += 1
                target_segments += 1
                current_segment_arrived = False
                segment_start_step = step
                prev_command = env.commands[0].detach().clone()

            if done:
                episodes += 1
                crashes += int(timeout < 0.5)
                current_segment_arrived = False
                segment_start_step = step
                prev_command = env.commands[0].detach().clone()
                if episodes >= args.episodes:
                    break

        if args.record:
            out_path = os.path.join(log_dir, f"hover_eval_ckpt_{ckpt_iter}.mp4")
            env.cam.stop_recording(save_to_filename=out_path, fps=env_cfg["max_visualize_FPS"])
            print(f"Saved video to {out_path}")

    attempted_segments = max(1, target_segments)
    print(f"Run dir: {log_dir}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Episodes: {episodes}")
    print(f"Crash rate: {crashes / max(1, episodes):.3f}")
    print(f"Arrival success rate: {arrivals / attempted_segments:.3f} ({arrivals}/{attempted_segments})")
    print(f"Hover success rate: {hover_successes / attempted_segments:.3f} ({hover_successes}/{attempted_segments})")
    print(f"Mean reward per step: {sum(all_rewards) / max(1, len(all_rewards)):.4f}")
    if uav_speeds:
        print(f"UAV speed mean/max: {sum(uav_speeds) / len(uav_speeds):.3f}/{max(uav_speeds):.3f} m/s")
        print(f"Payload speed mean/max: {sum(payload_speeds) / len(payload_speeds):.3f}/{max(payload_speeds):.3f} m/s")
        print(f"Full cable angle mean/max: {sum(all_cable_angles) / len(all_cable_angles):.3f}/{max(all_cable_angles):.3f} deg")
        print(
            "Full cable angle velocity mean/max: "
            f"{sum(all_cable_angle_vels) / len(all_cable_angle_vels):.3f}/{max(all_cable_angle_vels):.3f} deg/s"
        )
    if travel_uav_speeds:
        print(
            "Travel UAV speed mean/max: "
            f"{sum(travel_uav_speeds) / len(travel_uav_speeds):.3f}/{max(travel_uav_speeds):.3f} m/s"
        )
        print(
            "Travel payload speed mean/max: "
            f"{sum(travel_payload_speeds) / len(travel_payload_speeds):.3f}/{max(travel_payload_speeds):.3f} m/s"
        )
        print(
            "Travel cable angle mean/max: "
            f"{sum(travel_cable_angles) / len(travel_cable_angles):.3f}/{max(travel_cable_angles):.3f} deg"
        )
        print(
            "Travel cable angle velocity mean/max: "
            f"{sum(travel_cable_angle_vels) / len(travel_cable_angle_vels):.3f}/{max(travel_cable_angle_vels):.3f} deg/s"
        )
    if arrival_times:
        print(f"Mean arrival time: {sum(arrival_times) / len(arrival_times):.3f}s")
    if hover_cable_angles:
        print(f"Hover UAV speed mean/max: {sum(hover_uav_speeds) / len(hover_uav_speeds):.3f}/{max(hover_uav_speeds):.3f} m/s")
        print(f"Hover cable angle mean/max: {sum(hover_cable_angles) / len(hover_cable_angles):.3f}/{max(hover_cable_angles):.3f} deg")
        print(
            "Hover cable angle velocity mean/max: "
            f"{sum(hover_cable_angle_vels) / len(hover_cable_angle_vels):.3f}/{max(hover_cable_angle_vels):.3f} deg/s"
        )
        print(f"Hover payload velocity mean/max: {sum(hover_payload_vels) / len(hover_payload_vels):.3f}/{max(hover_payload_vels):.3f} m/s")

    if args.dump_csv and trace_rows:
        analysis_dir = os.path.join(log_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        csv_name = args.csv_name or f"hover_eval_ckpt_{ckpt_iter}.csv"
        csv_path = os.path.join(analysis_dir, csv_name)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trace_rows)
        print(f"Saved CSV trace to {csv_path}")


if __name__ == "__main__":
    main()
