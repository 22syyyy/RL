import torch

import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_quat_by_quat

from envs.scenario2_env import HoverEnv as PayloadTargetingEnv
import utils.mixer as mixer


class HoverEnv(PayloadTargetingEnv):
    """Scenario 2 fine-tuning environment for payload damping, hover, and weak swing suppression.

    Observation and action layouts are inherited from scenario2_env, so existing
    26-dimensional scenario2 payload-targeting checkpoints remain loadable.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.finetune_step = 0
        self.hover_timer = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.hover_success_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.payload_success_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.max_hover_timer = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.metric_steps = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.payload_dist_sum = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.near_goal_count = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.hover_condition_count = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.payload_speed_near_goal_sum = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.cable_angle_sum = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.cable_angle_rate_sum = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.payload_dist_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.payload_speed_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.near_goal_current = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.hover_condition_current = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.cable_angle_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.cable_angle_rate_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.uav_ang_vel_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.action_rate_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.throttle_action_rate_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.yaw_action_rate_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        obs_last_actions = self.last_actions.clone()
        exec_actions = self.actions

        self.throttle_cmd = torch.sqrt(exec_actions[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = exec_actions[:, 1] * self.env_cfg["max_roll_rate"]
        self.pitch_rate_cmd = exec_actions[:, 2] * self.env_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = exec_actions[:, 3] * self.env_cfg["max_yaw_rate"]

        ang_vel = self.drone.get_ang()
        quad_mixer = mixer.QuadXMixer(
            roll_p=0.1,
            roll_i=0.05,
            roll_d=0.0001,
            pitch_p=0.1,
            pitch_i=0.05,
            pitch_d=0.0001,
            yaw_p=0.1,
            yaw_i=0.05,
            yaw_d=0.0001,
        )
        roll_pid, pitch_pid, yaw_pid = quad_mixer.pid_attitude_command_for_mix(
            roll_vel_r=ang_vel[:, 0],
            pitch_vel_r=ang_vel[:, 1],
            yaw_vel_r=ang_vel[:, 2],
            roll_vel_d=self.roll_rate_cmd,
            pitch_vel_d=self.pitch_rate_cmd,
            yaw_vel_d=self.yaw_rate_cmd,
            dt=0.01,
        )
        motor_outputs = quad_mixer.mix(
            throttle=self.throttle_cmd,
            roll_pid=roll_pid,
            pitch_pid=pitch_pid,
            yaw_pid=yaw_pid,
        )
        rpm_scale = torch.sqrt(torch.tensor(self.env_cfg["TWR_max"], device=self.device))
        self.motor_rpms = motor_outputs * rpm_scale * 14468.429183500699 * 4.71
        self.drone.set_propellels_rpm(self.motor_rpms)

        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        self.scene.step()

        self.episode_length_buf += 1
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[:] = self.drone.get_pos()
        self.rel_pos = self.commands - self.base_pos
        self.next_rel_pos = self.next_commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.base_quat[:] = self.drone.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        self.base_lin_vel[:] = self.drone.get_vel()
        self.base_ang_vel[:] = self.drone.get_ang()
        self.last_payload_pos[:] = self.payload_pos
        self.payload_pos[:] = self.drone.get_link(name="end_sphere").get_pos()
        self.payload_lin_vel[:] = self.drone.get_link(name="end_sphere").get_vel()
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos

        self._update_safety_states()
        self._update_finetune_metrics()

        self.crash_condition = (
            (torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"])
            | (torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"])
            | (torch.abs(self.rel_pos[:, 0]) > self.env_cfg["termination_if_x_greater_than"])
            | (torch.abs(self.rel_pos[:, 1]) > self.env_cfg["termination_if_y_greater_than"])
            | (torch.abs(self.rel_pos[:, 2]) > self.env_cfg["termination_if_z_greater_than"])
            | (self.base_pos[:, 2] < self.env_cfg["termination_if_close_to_ground"])
            | (self.safety_violation_count > self.max_safety_violations)
            | (self.cable_body_angle > self.env_cfg.get("termination_cable_angle_threshold", 1.57079632679))
        )
        self.reset_buf = (self.episode_length_buf > self.max_episode_length) | self.crash_condition

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())

        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        obs = self._build_observations(obs_last_actions)
        self.last_actions[:] = self.actions[:]
        return obs, None, self.rew_buf, self.reset_buf, self.extras

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        metric_steps = torch.clamp(self.metric_steps[envs_idx], min=1.0)
        near_goal_count = self.near_goal_count[envs_idx]
        average_payload_dist = self.payload_dist_sum[envs_idx] / metric_steps
        average_payload_speed_near_goal = self.payload_speed_near_goal_sum[envs_idx] / torch.clamp(
            near_goal_count, min=1.0
        )
        near_goal_ratio = near_goal_count / metric_steps
        hover_condition_ratio = self.hover_condition_count[envs_idx] / metric_steps
        cable_angle = self.cable_angle_sum[envs_idx] / metric_steps
        cable_angle_rate = self.cable_angle_rate_sum[envs_idx] / metric_steps
        hover_timer = self.max_hover_timer[envs_idx]
        hover_success_rate = self.hover_success_buf[envs_idx].float().mean().item()
        payload_success_rate = self.payload_success_buf[envs_idx].float().mean().item()
        total_reward = sum(torch.mean(v[envs_idx]).item() for v in self.episode_sums.values())

        super().reset_idx(envs_idx)

        self.hover_timer[envs_idx] = 0.0
        self.hover_success_buf[envs_idx] = False
        self.payload_success_buf[envs_idx] = False
        self.max_hover_timer[envs_idx] = 0.0
        self.metric_steps[envs_idx] = 0.0
        self.payload_dist_sum[envs_idx] = 0.0
        self.near_goal_count[envs_idx] = 0.0
        self.hover_condition_count[envs_idx] = 0.0
        self.payload_speed_near_goal_sum[envs_idx] = 0.0
        self.cable_angle_sum[envs_idx] = 0.0
        self.cable_angle_rate_sum[envs_idx] = 0.0

        if "episode" in self.extras:
            self.extras["episode"]["hover_timer"] = hover_timer.mean().item()
            self.extras["episode"]["hover_success_rate"] = hover_success_rate
            self.extras["episode"]["hover_condition_ratio"] = hover_condition_ratio.mean().item()
            self.extras["episode"]["payload_speed_near_goal"] = average_payload_speed_near_goal.mean().item()
            self.extras["episode"]["near_goal_ratio"] = near_goal_ratio.mean().item()
            self.extras["episode"]["average_payload_dist"] = average_payload_dist.mean().item()
            self.extras["episode"]["average_payload_speed_near_goal"] = average_payload_speed_near_goal.mean().item()
            self.extras["episode"]["cable_angle"] = cable_angle.mean().item()
            self.extras["episode"]["cable_angle_rate"] = cable_angle_rate.mean().item()
            self.extras["episode"]["payload_success_rate"] = payload_success_rate
            self.extras["episode"]["total_reward"] = total_reward
            reward_log_aliases = (
                "payload_velocity_near_goal_penalty",
                "hover_stay_reward",
                "cable_angle_penalty",
                "cable_angle_rate_penalty",
                "cable_angle_rate_transport_penalty",
                "uav_angular_velocity_near_goal_penalty",
                "action_rate_near_goal_penalty",
                "action_throttle_rate_near_goal_penalty",
                "action_yaw_rate_near_goal_penalty",
            )
            for reward_name in reward_log_aliases:
                prefixed_name = "rew_" + reward_name
                if prefixed_name in self.extras["episode"]:
                    self.extras["episode"][reward_name] = self.extras["episode"][prefixed_name]

    def _update_finetune_metrics(self):
        self.finetune_step += 1
        self.payload_dist_current = torch.norm(self.rel_pos_payload, dim=1)
        self.payload_speed_current = torch.norm(self.payload_lin_vel, dim=1)
        self.near_goal_current = self.payload_dist_current < self.reward_cfg.get("near_goal_radius", 0.30)
        self.hover_condition_current = (
            (self.payload_dist_current < self.reward_cfg.get("hover_radius", 0.15))
            & (self.payload_speed_current < self.reward_cfg.get("hover_speed_threshold", 0.20))
        )
        self.cable_angle_current = torch.norm(self.cable_angle, dim=1)
        self.cable_angle_rate_current = torch.norm(self.cable_angle_vel, dim=1)
        self.uav_ang_vel_current = torch.norm(self.base_ang_vel, dim=1)
        self.action_rate_current = torch.norm(self.actions - self.last_actions, dim=1)
        action_delta = torch.abs(self.actions - self.last_actions)
        self.throttle_action_rate_current = action_delta[:, 0]
        self.yaw_action_rate_current = action_delta[:, 3]

        self.hover_timer[self.hover_condition_current] += self.dt
        self.hover_timer[~self.hover_condition_current] = 0.0
        self.max_hover_timer = torch.maximum(self.max_hover_timer, self.hover_timer)
        hover_success = self.hover_timer > self.reward_cfg.get("hover_success_time_s", 1.0)
        self.hover_success_buf |= hover_success
        self.payload_success_buf |= self.payload_dist_current < self.env_cfg["at_target_threshold"]
        if self.reward_cfg.get("resample_on_hover_success", True):
            hover_done_idx = hover_success.nonzero(as_tuple=False).flatten()
            if len(hover_done_idx) > 0:
                self.hover_timer[hover_done_idx] = 0.0
                self._resample_commands(hover_done_idx)

        self.metric_steps += 1.0
        self.payload_dist_sum += self.payload_dist_current
        self.near_goal_count += self.near_goal_current.float()
        self.hover_condition_count += self.hover_condition_current.float()
        self.payload_speed_near_goal_sum += self.near_goal_current.float() * self.payload_speed_current
        self.cable_angle_sum += self.cable_angle_current
        self.cable_angle_rate_sum += self.cable_angle_rate_current

    def _reward_payload_velocity_near_goal_penalty(self):
        return self.near_goal_current.float() * self.payload_speed_current

    def _reward_hover_stay_reward(self):
        hover_ramp_steps = max(1.0, float(self.reward_cfg.get("hover_ramp_steps", 10000)))
        hover_coef = min(1.0, float(self.finetune_step) / hover_ramp_steps)
        return hover_coef * self.hover_condition_current.float()

    def _reward_cable_angle_penalty(self):
        swing_ramp_steps = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        swing_coef = min(1.0, float(self.finetune_step) / swing_ramp_steps)
        return swing_coef * self.near_goal_current.float() * self.cable_angle_current

    def _reward_cable_angle_rate_penalty(self):
        swing_ramp_steps = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        swing_coef = min(1.0, float(self.finetune_step) / swing_ramp_steps)
        return swing_coef * self.near_goal_current.float() * self.cable_angle_rate_current

    def _reward_cable_angle_rate_transport_penalty(self):
        swing_ramp_steps = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        swing_coef = min(1.0, float(self.finetune_step) / swing_ramp_steps)
        transport_mask = ~self.near_goal_current
        return swing_coef * transport_mask.float() * self.cable_angle_rate_current

    def _reward_uav_angular_velocity_near_goal_penalty(self):
        uav_damping_ramp_steps = max(1.0, float(self.reward_cfg.get("uav_damping_ramp_steps", 10000)))
        uav_damping_coef = min(1.0, float(self.finetune_step) / uav_damping_ramp_steps)
        return uav_damping_coef * self.near_goal_current.float() * self.uav_ang_vel_current

    def _reward_action_rate_near_goal_penalty(self):
        action_damping_ramp_steps = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        action_damping_coef = min(1.0, float(self.finetune_step) / action_damping_ramp_steps)
        return action_damping_coef * self.near_goal_current.float() * self.action_rate_current

    def _reward_action_throttle_rate_near_goal_penalty(self):
        action_damping_ramp_steps = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        action_damping_coef = min(1.0, float(self.finetune_step) / action_damping_ramp_steps)
        return action_damping_coef * self.near_goal_current.float() * self.throttle_action_rate_current

    def _reward_action_yaw_rate_near_goal_penalty(self):
        action_damping_ramp_steps = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        action_damping_coef = min(1.0, float(self.finetune_step) / action_damping_ramp_steps)
        return action_damping_coef * self.near_goal_current.float() * self.yaw_action_rate_current
