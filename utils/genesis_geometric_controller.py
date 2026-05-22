import math

import torch

from utils.px4_like_controller import (
    _normalize,
    quat_conjugate,
    quat_multiply,
    quat_to_rotmat,
    rotmat_to_quat,
    vee_map,
    wrap_pi,
)


class GenesisGeometricController:
    """Genesis-compatible geometric attitude controller.

    This adapts the control structure from ``geometric (1).py`` to the bench
    interface used in this repository. It consumes Genesis UAV state tensors
    and returns normalized collective thrust plus normalized torque commands.
    """

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda",
        mass: float = 0.3744,
        gravity: float = 9.81,
        hover_thrust: float = 0.60,
        pos_p=(0.0, 0.0, 0.0),
        vel_p=(1.8, 1.8, 2.5),
        att_p=(3.2, 3.2, 1.2),
        rate_p=(0.08, 0.08, 0.04),
        rate_d=(0.0, 0.0, 0.0),
        disturbance_alpha: float = 0.0,
        disturbance_limit=(3.0, 3.0, 4.0),
        max_tilt_deg: float = 20.0,
        thrust_limits=(0.0, 1.0),
        torque_limits=(1.0, 1.0, 0.5),
    ):
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.mass = float(mass)
        self.gravity = float(gravity)
        self.hover_thrust = float(hover_thrust)
        self.pos_p = torch.tensor(pos_p, device=self.device, dtype=torch.float32)
        self.vel_p = torch.tensor(vel_p, device=self.device, dtype=torch.float32)
        self.att_p = torch.tensor(att_p, device=self.device, dtype=torch.float32)
        self.rate_p = torch.tensor(rate_p, device=self.device, dtype=torch.float32)
        self.rate_d = torch.tensor(rate_d, device=self.device, dtype=torch.float32)
        self.disturbance_alpha = float(disturbance_alpha)
        self.disturbance_limit = torch.tensor(disturbance_limit, device=self.device, dtype=torch.float32)
        self.max_tilt_rad = math.radians(float(max_tilt_deg))
        self.thrust_min, self.thrust_max = thrust_limits
        self.torque_limits = torch.tensor(torque_limits, device=self.device, dtype=torch.float32)

        self.e3 = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).repeat(num_envs, 1)
        self.reset()

    def reset(self, env_ids=None):
        if env_ids is None:
            self.last_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_rate_err = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.disturbance_acc = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_acc_cmd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_rate_sp = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_torque_cmd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_thrust_cmd = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            self.last_q_des = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
            self.last_pos_err = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_vel_err = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            self.last_disturbance_raw = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
            return
        self.last_vel[env_ids] = 0.0
        self.last_rate_err[env_ids] = 0.0
        self.disturbance_acc[env_ids] = 0.0
        self.last_acc_cmd[env_ids] = 0.0
        self.last_rate_sp[env_ids] = 0.0
        self.last_torque_cmd[env_ids] = 0.0
        self.last_thrust_cmd[env_ids] = 0.0
        self.last_q_des[env_ids] = 0.0
        self.last_pos_err[env_ids] = 0.0
        self.last_vel_err[env_ids] = 0.0
        self.last_disturbance_raw[env_ids] = 0.0

    def update(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        quat_wxyz: torch.Tensor,
        ang_vel_body: torch.Tensor,
        target_pos: torch.Tensor | None,
        target_vel: torch.Tensor,
        target_acc: torch.Tensor,
        yaw_sp: torch.Tensor,
        yaw_rate_sp: torch.Tensor,
        last_collective: torch.Tensor,
        dt: float,
    ):
        pos_err = torch.zeros_like(vel) if target_pos is None else target_pos - pos
        vel_err = target_vel - vel
        des_acc = self.pos_p * pos_err + self.vel_p * vel_err + target_acc

        dt_safe = max(float(dt), 1e-6)
        measured_acc = (vel - self.last_vel) / dt_safe
        self.last_vel = vel.clone()
        rot_cur = quat_to_rotmat(quat_wxyz)
        thrust_axis = rot_cur[..., :, 2]
        thrust_acc_est = (last_collective / max(self.hover_thrust, 1e-6)).unsqueeze(-1) * self.gravity * thrust_axis
        gravity_vec = -self.gravity * self.e3
        disturbance_raw = measured_acc - gravity_vec - thrust_acc_est
        if self.disturbance_alpha > 0.0:
            self.disturbance_acc = (1.0 - self.disturbance_alpha) * self.disturbance_acc + self.disturbance_alpha * disturbance_raw
            self.disturbance_acc = torch.clamp(self.disturbance_acc, -self.disturbance_limit, self.disturbance_limit)
        else:
            self.disturbance_acc.zero_()

        acc_cmd = des_acc + self.gravity * self.e3 - self.disturbance_acc
        acc_z = torch.clamp(acc_cmd[..., 2], min=1e-3)
        max_acc_xy = torch.tan(torch.tensor(self.max_tilt_rad, device=self.device)) * acc_z
        acc_xy = acc_cmd[..., :2]
        acc_xy_norm = torch.norm(acc_xy, dim=-1, keepdim=True)
        acc_xy_scale = torch.clamp(max_acc_xy.unsqueeze(-1) / torch.clamp(acc_xy_norm, min=1e-6), max=1.0)
        acc_cmd[..., :2] = acc_xy * acc_xy_scale

        z_b_des = _normalize(acc_cmd)
        x_c = torch.stack([torch.cos(yaw_sp), torch.sin(yaw_sp), torch.zeros_like(yaw_sp)], dim=-1)
        y_b_des = _normalize(torch.cross(z_b_des, x_c, dim=-1))
        x_b_des = _normalize(torch.cross(y_b_des, z_b_des, dim=-1))
        rot_des = torch.stack([x_b_des, y_b_des, z_b_des], dim=-1)
        q_des = rotmat_to_quat(rot_des)

        collective = self.hover_thrust * torch.sum(acc_cmd * z_b_des, dim=-1) / self.gravity
        collective = torch.clamp(collective, self.thrust_min, self.thrust_max)

        rot_err = torch.matmul(rot_cur.transpose(-2, -1), rot_des) - torch.matmul(rot_des.transpose(-2, -1), rot_cur)
        att_err = 0.5 * vee_map(rot_err)
        yaw_err = wrap_pi(yaw_sp - torch.atan2(rot_cur[..., 1, 0], rot_cur[..., 0, 0]))
        rate_sp = self.att_p * att_err
        rate_sp[..., 2] = rate_sp[..., 2] + yaw_rate_sp + 0.5 * yaw_err
        rate_sp = torch.clamp(rate_sp, min=torch.tensor([-6.0, -6.0, -3.0], device=self.device), max=torch.tensor([6.0, 6.0, 3.0], device=self.device))

        rate_err = rate_sp - ang_vel_body
        rate_err_dot = (rate_err - self.last_rate_err) / dt_safe
        self.last_rate_err = rate_err.clone()
        torque = self.rate_p * rate_err + self.rate_d * rate_err_dot
        torque = torch.clamp(torque, -self.torque_limits, self.torque_limits)

        self.last_pos_err = pos_err.clone()
        self.last_vel_err = vel_err.clone()
        self.last_acc_cmd = acc_cmd.clone()
        self.last_rate_sp = rate_sp.clone()
        self.last_torque_cmd = torque.clone()
        self.last_thrust_cmd = collective.clone()
        self.last_q_des = q_des.clone()
        self.last_disturbance_raw = disturbance_raw.clone()
        return collective, torque, rate_sp, q_des

    def export_debug_tensors(self):
        return {
            "disturbance_acc": self.disturbance_acc.clone(),
            "disturbance_raw": self.last_disturbance_raw.clone(),
            "pos_err": self.last_pos_err.clone(),
            "vel_err": self.last_vel_err.clone(),
            "q_des": self.last_q_des.clone(),
        }
