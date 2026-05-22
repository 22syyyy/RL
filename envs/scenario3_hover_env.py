import torch

import genesis as gs

from envs.scenario1_env import gs_rand_float
from envs.scenario3_env import HoverEnv as S3TargetingEnv


class HoverEnv(S3TargetingEnv):
    """Scenario 3 hover fine-tune environment.

    Inherits the delta-action + 37-dim obs from scenario3_env.
    Adds payload hover metrics and fine-tune rewards.
    Stage 2 training loads a scenario3_env checkpoint directly (dims match).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.finetune_step = 0

        # Hover metric buffers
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

        # Per-step metric snapshots (used by reward functions)
        self.payload_dist_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.payload_speed_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.near_goal_current = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.hover_condition_current = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.cable_angle_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.cable_angle_rate_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.uav_ang_vel_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.delta_action_norm_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.delta_throttle_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.delta_yaw_current = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

    # ------------------------------------------------------------------
    # Disable targeting auto-resample; hover env manages its own
    # ------------------------------------------------------------------

    def _at_target(self):
        return torch.tensor([], device=self.device, dtype=torch.long)

    # ------------------------------------------------------------------
    # Subclass hook called after physics, before rewards
    # ------------------------------------------------------------------

    def _post_physics_update(self):
        self._update_finetune_metrics()

    # ------------------------------------------------------------------
    # Hover metrics
    # ------------------------------------------------------------------

    def _update_finetune_metrics(self):
        self.finetune_step += 1

        self.payload_dist_current = torch.norm(self.rel_pos_payload, dim=1)
        self.payload_speed_current = torch.norm(self.payload_lin_vel, dim=1)
        self.near_goal_current = (
            self.payload_dist_current < self.reward_cfg.get("near_goal_radius", 0.30)
        )
        self.hover_condition_current = (
            (self.payload_dist_current < self.reward_cfg.get("hover_radius", 0.15))
            & (self.payload_speed_current < self.reward_cfg.get("hover_speed_threshold", 0.20))
        )
        self.cable_angle_current = torch.norm(self.cable_angle, dim=1)
        self.cable_angle_rate_current = torch.norm(self.cable_angle_vel, dim=1)
        self.uav_ang_vel_current = torch.norm(self.base_ang_vel, dim=1)

        # Delta-action magnitudes (policy output, not physical rate)
        self.delta_action_norm_current = torch.norm(self.delta_actions, dim=1)
        self.delta_throttle_current = torch.abs(self.delta_actions[:, 0])
        self.delta_yaw_current = torch.abs(self.delta_actions[:, 3])

        # Hover timer: counts consecutive steps inside hover_condition
        self.hover_timer[self.hover_condition_current] += self.dt
        self.hover_timer[~self.hover_condition_current] = 0.0
        self.max_hover_timer = torch.maximum(self.max_hover_timer, self.hover_timer)

        hover_success = self.hover_timer > self.reward_cfg.get("hover_success_time_s", 1.0)
        self.hover_success_buf |= hover_success
        self.payload_success_buf |= (self.payload_dist_current < self.env_cfg["at_target_threshold"])

        if self.reward_cfg.get("resample_on_hover_success", True):
            hover_done_idx = hover_success.nonzero(as_tuple=False).flatten()
            if len(hover_done_idx) > 0:
                self.hover_timer[hover_done_idx] = 0.0
                self._resample_commands(hover_done_idx)

        # Accumulate episode stats
        self.metric_steps += 1.0
        self.payload_dist_sum += self.payload_dist_current
        self.near_goal_count += self.near_goal_current.float()
        self.hover_condition_count += self.hover_condition_current.float()
        self.payload_speed_near_goal_sum += self.near_goal_current.float() * self.payload_speed_current
        self.cable_angle_sum += self.cable_angle_current
        self.cable_angle_rate_sum += self.cable_angle_rate_current

    # ------------------------------------------------------------------
    # Reset (log hover metrics, then call parent)
    # ------------------------------------------------------------------

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        metric_steps = torch.clamp(self.metric_steps[envs_idx], min=1.0)
        near_goal_count = self.near_goal_count[envs_idx]
        average_payload_dist = self.payload_dist_sum[envs_idx] / metric_steps
        average_payload_speed_ng = self.payload_speed_near_goal_sum[envs_idx] / torch.clamp(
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

        # Randomize start position if ranges are configured
        x_range = self.env_cfg.get("init_pos_x_range", None)
        y_range = self.env_cfg.get("init_pos_y_range", None)
        z_range = self.env_cfg.get("init_pos_z_range", None)
        if x_range is not None and y_range is not None and z_range is not None:
            n = len(envs_idx)
            rand_pos = torch.stack([
                gs_rand_float(*x_range, (n,), self.device),
                gs_rand_float(*y_range, (n,), self.device),
                gs_rand_float(*z_range, (n,), self.device),
            ], dim=1).to(dtype=gs.tc_float)
            cable_len = float(self.env_cfg.get("cable_length", 0.48))
            payload_offset = torch.tensor([0.0, 0.0, cable_len], device=self.device, dtype=gs.tc_float)
            self.base_pos[envs_idx] = rand_pos
            self.last_base_pos[envs_idx] = rand_pos
            self.payload_pos[envs_idx] = rand_pos - payload_offset
            self.last_payload_pos[envs_idx] = rand_pos - payload_offset
            self.rel_pos = self.commands - self.base_pos
            self.last_rel_pos = self.commands - self.last_base_pos
            self.rel_pos_payload = self.commands - self.payload_pos
            self.last_rel_pos_payload = self.commands - self.last_payload_pos
            self.drone.set_pos(rand_pos, zero_velocity=True, envs_idx=envs_idx)

        # Reset hover metric buffers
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
            ep = self.extras["episode"]
            ep["hover_timer"] = hover_timer.mean().item()
            ep["hover_success_rate"] = hover_success_rate
            ep["payload_success_rate"] = payload_success_rate
            ep["hover_condition_ratio"] = hover_condition_ratio.mean().item()
            ep["near_goal_ratio"] = near_goal_ratio.mean().item()
            ep["average_payload_dist"] = average_payload_dist.mean().item()
            ep["average_payload_speed_near_goal"] = average_payload_speed_ng.mean().item()
            ep["cable_angle"] = cable_angle.mean().item()
            ep["cable_angle_rate"] = cable_angle_rate.mean().item()
            ep["total_reward"] = total_reward

    # ------------------------------------------------------------------
    # Fine-tune reward functions
    # ------------------------------------------------------------------

    def _reward_payload_velocity_near_goal_penalty(self):
        return self.near_goal_current.float() * self.payload_speed_current

    def _reward_hover_stay_reward(self):
        ramp = max(1.0, float(self.reward_cfg.get("hover_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        sigma = float(self.reward_cfg.get("hover_sigma", 0.10))
        return coef * torch.exp(-self.payload_dist_current / sigma)

    def _reward_cable_angle_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.cable_angle_current

    def _reward_cable_angle_rate_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.cable_angle_rate_current

    def _reward_cable_angle_rate_transport_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("swing_ramp_steps", 20000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * (~self.near_goal_current).float() * self.cable_angle_rate_current

    def _reward_uav_angular_velocity_near_goal_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("uav_damping_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.uav_ang_vel_current

    def _reward_delta_action_near_goal_penalty(self):
        """Near-goal penalty on total delta-action magnitude (replaces action_rate_near_goal)."""
        ramp = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.delta_action_norm_current

    def _reward_delta_throttle_near_goal_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.delta_throttle_current

    def _reward_delta_yaw_near_goal_penalty(self):
        ramp = max(1.0, float(self.reward_cfg.get("action_damping_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        return coef * self.near_goal_current.float() * self.delta_yaw_current

    def _reward_uav_hover_position_penalty(self):
        """Near-goal penalty: UAV should be directly above target (target + [0,0,cable_length])."""
        ramp = max(1.0, float(self.reward_cfg.get("uav_damping_ramp_steps", 10000)))
        coef = min(1.0, self.finetune_step / ramp)
        cable_len = float(self.env_cfg.get("cable_length", 0.48))
        uav_hover_target = self.commands + torch.tensor(
            [0.0, 0.0, cable_len], device=self.device, dtype=gs.tc_float
        )
        uav_pos_error = torch.norm(self.base_pos - uav_hover_target, dim=1)
        return coef * self.near_goal_current.float() * uav_pos_error

    def _reward_velocity_alignment(self):
        """During transport: reward UAV velocity directed toward its hover target (payload target + cable offset)."""
        cable_len = float(self.env_cfg.get("cable_length", 0.48))
        uav_target = self.commands + torch.tensor(
            [0.0, 0.0, cable_len], device=self.device, dtype=gs.tc_float
        )
        direction = uav_target - self.base_pos
        dist = torch.norm(direction, dim=1, keepdim=True).clamp(min=1e-6)
        dir_normalized = direction / dist
        alignment = torch.tanh(torch.sum(self.base_lin_vel * dir_normalized, dim=1))
        return (~self.near_goal_current).float() * alignment
