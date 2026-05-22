import math
import torch

import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_quat_by_quat, quat_to_R

from envs.scenario1_env import HoverEnv as BaseHoverEnv
import utils.mixer as mixer


class HoverEnv(BaseHoverEnv):
    """Scenario 3: payload targeting with relative (delta) actions and 37-dim obs.

    Obs layout (37 dims):
      [0:3]   UAV to target xyz
      [3:6]   Payload to target xyz
      [6:9]   UAV linear velocity xyz
      [9:12]  Payload linear velocity xyz  ← new vs scenario2
      [12:21] UAV attitude rotation matrix (flattened)
      [21:23] cable_angle
      [23:25] cable_angle_vel
      [25:37] action history [a_{t-1}, a_{t-2}, a_{t-3}], each 4-dim absolute action

    Action (4 dims): policy outputs delta Δa ∈ [-1, 1].
      Integrated absolute action: a_t = clip(a_{t-1} + Δa × scale_per_dim, -1, 1)
      Physical mapping is identical to scenario1/2 (throttle/rates).
    """

    HOVER_ACTION = [1.0, 0.0, 0.0, 0.0]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        base_scales = self.env_cfg.get("delta_action_base_scales", [0.08, 0.25, 0.25, 0.08])
        multiplier = float(self.env_cfg.get("delta_scale_multiplier", 1.0))
        self.delta_scales = torch.tensor(
            [s * multiplier for s in base_scales],
            device=self.device, dtype=gs.tc_float,
        )

        self.action_history_len = int(self.env_cfg.get("action_history_len", 3))
        history_dim = self.action_history_len * self.num_actions

        hover = torch.tensor(self.HOVER_ACTION, device=self.device, dtype=gs.tc_float)
        self.current_action = hover.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.action_history = hover.repeat(self.action_history_len).unsqueeze(0).expand(
            self.num_envs, history_dim
        ).clone()

        self.delta_actions = torch.zeros_like(self.current_action)

    # ------------------------------------------------------------------
    # Payload-targeting overrides
    # ------------------------------------------------------------------

    def _at_target(self):
        return (
            (torch.norm(self.rel_pos_payload, dim=1) < self.env_cfg["at_target_threshold"])
            .nonzero(as_tuple=False)
            .flatten()
        )

    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos_payload) - torch.square(self.rel_pos_payload)
        return torch.sum(target_rew, dim=1)

    def _reward_delta_action_penalty(self):
        """Regularise policy to prefer Δa ≈ 0 (only move when necessary)."""
        return torch.sum(torch.square(self.delta_actions), dim=1)

    # ------------------------------------------------------------------
    # Hook for subclass metric injection (before reward computation)
    # ------------------------------------------------------------------

    def _post_physics_update(self):
        pass

    # ------------------------------------------------------------------
    # Core step (full override — handles delta integration explicitly)
    # ------------------------------------------------------------------

    def step(self, delta_actions):
        delta_actions = torch.clip(delta_actions, -1.0, 1.0)
        self.delta_actions = delta_actions

        # Integrate: a_t = clip(a_{t-1} + Δa × scale, -1, 1)
        new_action = torch.clip(
            self.current_action + delta_actions * self.delta_scales,
            -1.0, 1.0,
        )

        # Snapshot pre-update history for obs (consistent with scenario2 convention:
        # obs at time t contains actions from t-1 onwards)
        obs_action_history = self.action_history.clone()

        # Physical motor commands from integrated absolute action
        self.throttle_cmd = torch.sqrt(new_action[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = new_action[:, 1] * self.env_cfg["max_roll_rate"]
        self.pitch_rate_cmd = new_action[:, 2] * self.env_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = new_action[:, 3] * self.env_cfg["max_yaw_rate"]

        ang_vel = self.drone.get_ang()
        quad_mixer = mixer.QuadXMixer(
            roll_p=0.1, roll_i=0.05, roll_d=0.0001,
            pitch_p=0.1, pitch_i=0.05, pitch_d=0.0001,
            yaw_p=0.1, yaw_i=0.05, yaw_d=0.0001,
        )
        roll_pid, pitch_pid, yaw_pid = quad_mixer.pid_attitude_command_for_mix(
            roll_vel_r=ang_vel[:, 0], pitch_vel_r=ang_vel[:, 1], yaw_vel_r=ang_vel[:, 2],
            roll_vel_d=self.roll_rate_cmd, pitch_vel_d=self.pitch_rate_cmd,
            yaw_vel_d=self.yaw_rate_cmd,
            dt=self.dt,
        )
        motor_outputs = quad_mixer.mix(
            throttle=self.throttle_cmd,
            roll_pid=roll_pid,
            pitch_pid=pitch_pid,
            yaw_pid=yaw_pid,
        )
        self.drone.set_propellels_rpm(
            motor_outputs
            * torch.sqrt(torch.tensor(self.env_cfg["TWR_max"], device=self.device))
            * 14468.429183500699
            * 4.71
        )

        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        self.scene.step()

        # Update state buffers (same order as base)
        self.episode_length_buf += 1
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[:] = self.drone.get_pos()
        self.rel_pos = self.commands - self.base_pos
        self.next_rel_pos = self.next_commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.base_quat[:] = self.drone.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(
                torch.ones_like(self.base_quat) * self.inv_base_init_quat,
                self.base_quat,
            )
        )
        self.base_lin_vel[:] = self.drone.get_vel()
        self.base_ang_vel[:] = self.drone.get_ang()
        self.last_payload_pos[:] = self.payload_pos
        self.payload_pos[:] = self.drone.get_link(name="end_sphere").get_pos()
        self.payload_lin_vel[:] = self.drone.get_link(name="end_sphere").get_vel()
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos

        self._update_safety_states()
        self._post_physics_update()  # subclass hook: hover metrics run here

        # Resample when payload reaches target
        envs_idx = self._at_target()
        self._resample_commands(envs_idx)

        # Termination
        self.crash_condition = (
            (torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"])
            | (torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"])
            | (torch.abs(self.rel_pos[:, 0]) > self.env_cfg["termination_if_x_greater_than"])
            | (torch.abs(self.rel_pos[:, 1]) > self.env_cfg["termination_if_y_greater_than"])
            | (torch.abs(self.rel_pos[:, 2]) > self.env_cfg["termination_if_z_greater_than"])
            | (self.base_pos[:, 2] < self.env_cfg["termination_if_close_to_ground"])
            | (self.safety_violation_count > self.max_safety_violations)
            | (self.cable_body_angle > self.env_cfg.get("termination_cable_angle_threshold", math.radians(90)))
        )
        self.reset_buf = (self.episode_length_buf > self.max_episode_length) | self.crash_condition

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())

        # Reward computation
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # Build obs with pre-update history (a_{t-1}, a_{t-2}, a_{t-3})
        obs = self._build_observations(obs_action_history)

        # Shift history left and prepend new_action: [a_t, a_{t-1}, a_{t-2}]
        self.action_history[:, self.num_actions:] = self.action_history[:, :-self.num_actions].clone()
        self.action_history[:, :self.num_actions] = new_action

        self.current_action = new_action
        self.actions[:] = new_action
        self.last_actions[:] = new_action

        return obs, None, self.rew_buf, self.reset_buf, self.extras

    # ------------------------------------------------------------------
    # Obs / Reset
    # ------------------------------------------------------------------

    def _build_observations(self, action_history=None):
        if action_history is None:
            action_history = self.action_history
        rotmat_flat = quat_to_R(self.base_quat).reshape(self.num_envs, 9)
        sc = self.obs_scales
        cable_len = float(self.env_cfg.get("cable_length", 0.48))
        uav_hover_target = self.commands + torch.tensor(
            [0.0, 0.0, cable_len], device=self.device, dtype=self.base_pos.dtype
        )
        uav_hover_rel_pos = uav_hover_target - self.base_pos
        self.obs_buf = torch.cat(
            [
                torch.clip(uav_hover_rel_pos[:, 0:2] * sc["rel_pos_xy"], -1, 1),
                torch.clip(uav_hover_rel_pos[:, 2:3] * sc["rel_pos_z"], -1, 1),
                torch.clip(self.rel_pos_payload[:, 0:2] * sc["rel_pos_xy"], -1, 1),
                torch.clip(self.rel_pos_payload[:, 2:3] * sc["rel_pos_z"], -1, 1),
                torch.clip(self.base_lin_vel[:, 0:2] * sc["lin_vel_xy"], -1, 1),
                torch.clip(self.base_lin_vel[:, 2:3] * sc["lin_vel_z"], -1, 1),
                torch.clip(self.payload_lin_vel * sc.get("payload_lin_vel", 0.1), -1, 1),
                rotmat_flat,
                torch.clip(self.cable_angle * sc.get("cable_angle", 1.0), -1, 1),
                torch.clip(self.cable_angle_vel * sc.get("cable_angle_vel", 0.1), -1, 1),
                action_history,  # already in [-1, 1]
            ],
            dim=-1,
        )
        return self.obs_buf

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._build_observations(self.action_history), None

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        super().reset_idx(envs_idx)
        hover = torch.tensor(self.HOVER_ACTION, device=self.device, dtype=gs.tc_float)
        self.current_action[envs_idx] = hover
        self.action_history[envs_idx] = hover.repeat(self.action_history_len)
        self.last_actions[envs_idx] = hover
