import math

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, quat_to_R, quat_to_xyz, transform_by_quat, transform_quat_by_quat

from envs.scenario1_env_vel import HoverEnv as BaseHoverEnv
from utils.genesis_geometric_controller import GenesisGeometricController
from utils.px4_like_controller import PX4LikeVelController


class HoverEnv(BaseHoverEnv):
    """Waypoint-passing task with the local torch velocity controller stack.

    Differences from the original velocity environment:
    - action = [vx, vy, vz, yaw_rate]
    - low-level control uses `PX4LikeVelController`
    - keeps the original reward / reset / termination / payload-cable states
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Read the unified controller config keys and keep a fallback for older logs.
        self.controller_attitude_gain_scale = float(
            self.env_cfg.get("controller_attitude_gain_scale", self.env_cfg.get("px4_atti_gain_scale", 0.26))
        )
        self.controller_rate_gain_scale = float(
            self.env_cfg.get("controller_rate_gain_scale", self.env_cfg.get("px4_rate_gain_scale", 0.18))
        )
        self.controller_hover_thrust = float(
            self.env_cfg.get("controller_hover_thrust", self.env_cfg.get("hover_collective", 0.60))
        )
        self.low_level_controller = self.env_cfg.get("low_level_controller", "px4_like")
        self.yaw_sp = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.pos_sp = self.base_init_pos.repeat(self.num_envs, 1).clone()

        self.mixer_matrix = torch.tensor(
            [
                [1.0, -1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, 1.0],
            ],
            device=self.device,
            dtype=gs.tc_float,
        )
        if self.low_level_controller == "px4_like":
            self.controller = PX4LikeVelController(
                num_envs=self.num_envs,
                device=str(self.device),
                att_p=(
                    6.5 * self.controller_attitude_gain_scale,
                    6.5 * self.controller_attitude_gain_scale,
                    2.8 * self.controller_attitude_gain_scale,
                ),
                rate_p=(
                    0.5 * self.controller_rate_gain_scale,
                    0.5 * self.controller_rate_gain_scale,
                    0.2 * self.controller_rate_gain_scale,
                ),
                rate_i=(
                    0.08 * self.controller_rate_gain_scale,
                    0.08 * self.controller_rate_gain_scale,
                    0.05 * self.controller_rate_gain_scale,
                ),
                rate_d=(
                    0.001 * self.controller_rate_gain_scale,
                    0.001 * self.controller_rate_gain_scale,
                    0.0,
                ),
                hover_thrust=self.controller_hover_thrust,
            )
        elif self.low_level_controller == "genesis_geo":
            total_mass = (
                float(self.env_cfg.get("m_quad", self.env_cfg.get("quad_mass", 0.30)))
                + float(self.env_cfg.get("m_load", self.env_cfg.get("payload_mass", 0.068)))
                + float(self.env_cfg.get("cable_mass", 0.0064))
            )
            self.controller = GenesisGeometricController(
                num_envs=self.num_envs,
                device=str(self.device),
                mass=total_mass,
                hover_thrust=self.controller_hover_thrust,
                disturbance_alpha=float(self.env_cfg.get("genesis_geo_disturbance_alpha", 0.0)),
            )
        else:
            raise ValueError(f"Unsupported low_level_controller: {self.low_level_controller}")
        self.last_vel_sp = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_controls = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.last_motor_outputs = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.last_motor_sat_mask = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.bool)
        self.last_motor_sat_count = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.last_motor_sat_frac = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

    def reset_idx(self, envs_idx):
        super().reset_idx(envs_idx)
        if len(envs_idx) == 0:
            return
        self.yaw_sp[envs_idx] = 0.0
        self.pos_sp[envs_idx] = self.base_pos[envs_idx]
        self.controller.reset(envs_idx)
        self.last_vel_sp[envs_idx] = 0.0
        self.last_controls[envs_idx] = 0.0
        self.last_controls[envs_idx, 0] = self.controller_hover_thrust
        self.last_motor_outputs[envs_idx] = 0.0
        self.last_motor_sat_mask[envs_idx] = False
        self.last_motor_sat_count[envs_idx] = 0
        self.last_motor_sat_frac[envs_idx] = 0.0

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])

        # The policy emits world-frame velocity and yaw-rate commands.
        self.vx_cmd = self.actions[:, 0] * self.env_cfg["max_vx"]
        self.vy_cmd = self.actions[:, 1] * self.env_cfg["max_vy"]
        self.vz_cmd = self.actions[:, 2] * self.env_cfg["max_vz"]
        self.yaw_rate_cmd = self.actions[:, 3] * self.env_cfg["max_yaw_rate"]

        vel_sp = torch.stack([self.vx_cmd, self.vy_cmd, self.vz_cmd], dim=-1)
        self.last_vel_sp = vel_sp.clone()
        self.pos_sp += vel_sp * self.dt
        self.yaw_sp = (self.yaw_sp + self.yaw_rate_cmd * self.dt + math.pi) % (2.0 * math.pi) - math.pi

        cur_vel = self.drone.get_vel()
        cur_quat = self.drone.get_quat()
        cur_ang_body = transform_by_quat(self.drone.get_ang(), inv_quat(cur_quat))

        # Convert the high-level command into collective thrust and body torques.
        if self.low_level_controller == "px4_like":
            thrust_cmd, torque_cmd, _, _ = self.controller.update(
                vel_sp=vel_sp,
                vel_world=cur_vel,
                quat_wxyz=cur_quat,
                ang_vel_body=cur_ang_body,
                dt=self.dt,
                yaw_sp=self.yaw_sp,
            )
        else:
            thrust_cmd, torque_cmd, _, _ = self.controller.update(
                pos=self.base_pos,
                vel=cur_vel,
                quat_wxyz=cur_quat,
                ang_vel_body=cur_ang_body,
                target_pos=None,
                target_vel=vel_sp,
                target_acc=torch.zeros_like(vel_sp),
                yaw_sp=self.yaw_sp,
                yaw_rate_sp=self.yaw_rate_cmd,
                last_collective=self.last_controls[:, 0],
                dt=self.dt,
            )
        controls = torch.cat([thrust_cmd.unsqueeze(-1), torque_cmd], dim=-1)
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_controls = controls.clone()
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_mask = motor_sat_mask.clone()
        self.last_motor_sat_count = motor_sat_mask.sum(dim=-1)
        self.last_motor_sat_frac = self.last_motor_sat_count.to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs
            * torch.sqrt(torch.tensor(self.env_cfg["TWR_max"], device=self.device))
            * 14468.429183500699
            * 4.71
        )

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
        self.base_ang_vel[:] = transform_by_quat(self.drone.get_ang(), inv_quat(self.base_quat))
        self.last_payload_pos[:] = self.payload_pos
        self.payload_pos[:] = self.drone.get_link(name="end_sphere").get_pos()
        self.payload_lin_vel[:] = self.drone.get_link(name="end_sphere").get_vel()
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos

        self._update_safety_states()

        envs_idx = self._at_target()
        self._resample_commands(envs_idx)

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
