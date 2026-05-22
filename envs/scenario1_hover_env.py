import torch

import genesis as gs
from genesis.utils.geom import quat_to_R, quat_to_xyz, transform_quat_by_quat

from envs.scenario1_env import HoverEnv as BaseHoverEnv
import utils.mixer as mixer


class HoverEnv(BaseHoverEnv):
    """Scenario 1 variant: reach a random waypoint, hover there, then resample."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hover_required_steps = max(1, int(self.env_cfg.get("hover_time_s", 1.0) / self.dt))
        self.hover_step_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.at_target_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.actions

        self.throttle_cmd = torch.sqrt(exec_actions[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = exec_actions[:, 1] * self.env_cfg["max_roll_rate"]
        self.pitch_rate_cmd = exec_actions[:, 2] * self.env_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = exec_actions[:, 3] * self.env_cfg["max_yaw_rate"]

        ang_vel = self.drone.get_ang()
        quad_mixer = mixer.QuadXMixer(
            roll_p=0.1, roll_i=0.05, roll_d=0.0001,
            pitch_p=0.1, pitch_i=0.05, pitch_d=0.0001,
            yaw_p=0.1, yaw_i=0.05, yaw_d=0.0001,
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
        self._update_hover_progress()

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

        rotmat = quat_to_R(self.base_quat)
        rotmat_flat = rotmat.reshape(self.num_envs, 9)
        self.obs_buf = torch.cat(
            [
                torch.clip(self.rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.next_rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.next_rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.base_lin_vel[:, 0:2] * self.obs_scales["lin_vel_xy"], -1, 1),
                torch.clip(self.base_lin_vel[:, 2:3] * self.obs_scales["lin_vel_z"], -1, 1),
                rotmat_flat,
                self.last_actions,
                torch.clip(self.cable_angle * self.obs_scales.get("cable_angle", 1.0), -1, 1),
                torch.clip(self.cable_angle_vel * self.obs_scales.get("cable_angle_vel", 0.1), -1, 1),
            ],
            axis=-1,
        )

        self.last_actions[:] = self.actions[:]
        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        super().reset_idx(envs_idx)
        self.hover_step_buf[envs_idx] = 0
        self.at_target_buf[envs_idx] = False

    def _update_hover_progress(self):
        self.at_target_buf = torch.norm(self.rel_pos, dim=1) < self.env_cfg["at_target_threshold"]
        self.hover_step_buf[self.at_target_buf] += 1
        self.hover_step_buf[~self.at_target_buf] = 0

        hover_done_idx = (self.hover_step_buf >= self.hover_required_steps).nonzero(as_tuple=False).flatten()
        if len(hover_done_idx) > 0:
            self.hover_step_buf[hover_done_idx] = 0
            self.at_target_buf[hover_done_idx] = False
            self._resample_commands(hover_done_idx)

    def _near_target_weight(self):
        return torch.exp(-self.reward_cfg.get("near_target_lambda", 4.0) * torch.norm(self.rel_pos, dim=1))

    def _reward_hover_stay(self):
        return self.at_target_buf.float()

    def _reward_hover_progress(self):
        return torch.clamp(self.hover_step_buf.float() / self.hover_required_steps, 0.0, 1.0)

    def _reward_hover_velocity(self):
        return self.at_target_buf.float() * torch.norm(self.base_lin_vel, dim=1)

    def _reward_cable_swing(self):
        return self._near_target_weight() * torch.sum(torch.square(self.cable_angle), dim=1)

    def _reward_cable_swing_vel(self):
        return self._near_target_weight() * torch.sum(torch.square(self.cable_angle_vel), dim=1)

    def _reward_payload_velocity(self):
        return self._near_target_weight() * torch.norm(self.payload_lin_vel, dim=1)
