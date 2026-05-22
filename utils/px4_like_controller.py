import math

import torch


def _normalize(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return v / torch.clamp(torch.norm(v, dim=-1, keepdim=True), min=eps)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = _normalize(q)
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
            torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
            torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_quat(r: torch.Tensor) -> torch.Tensor:
    trace = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-6)) / 2.0
    x = (r[..., 2, 1] - r[..., 1, 2]) / (4.0 * w)
    y = (r[..., 0, 2] - r[..., 2, 0]) / (4.0 * w)
    z = (r[..., 1, 0] - r[..., 0, 1]) / (4.0 * w)
    return _normalize(torch.stack([w, x, y, z], dim=-1))


def quat_to_yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=-1)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny, cosy)


def wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2 * math.pi) - math.pi


def vee_map(skew: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            skew[..., 2, 1],
            skew[..., 0, 2],
            skew[..., 1, 0],
        ],
        dim=-1,
    )


class PX4LikeVelController:
    """Minimal torch velocity-to-attitude controller stack.

    Inputs:
    - vel_sp: [N, 3] world-frame velocity setpoint
    - vel_world: [N, 3] world-frame velocity
    - quat_wxyz: [N, 4] attitude quaternion in wxyz
    - ang_vel_body: [N, 3] body-frame angular velocity
    - dt: scalar timestep
    - yaw_sp: [N] desired yaw angle in world frame

    Outputs:
    - thrust_cmd: [N] normalized collective thrust
    - torque_cmd: [N, 3]
    - rate_sp: [N, 3]
    - q_des: [N, 4]
    """

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda",
        vel_p=(1.5, 1.5, 2.0),
        vel_i=(0.0, 0.0, 0.3),
        vel_d=(0.0, 0.0, 0.0),
        att_p=(4.0, 4.0, 1.5),
        rate_p=(0.12, 0.12, 0.06),
        rate_i=(0.02, 0.02, 0.015),
        rate_d=(0.002, 0.002, 0.0),
        hover_thrust: float = 0.60,
        gravity: float = 9.81,
        max_tilt_deg: float = 35.0,
        thrust_limits=(0.0, 1.0),
        vel_int_limits=(2.0, 2.0, 3.0),
        rate_int_limits=(1.0, 1.0, 0.5),
        rate_sp_limits=(6.0, 6.0, 3.0),
        torque_limits=(1.0, 1.0, 0.5),
    ):
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.vel_p = torch.tensor(vel_p, device=self.device, dtype=torch.float32)
        self.vel_i = torch.tensor(vel_i, device=self.device, dtype=torch.float32)
        self.vel_d = torch.tensor(vel_d, device=self.device, dtype=torch.float32)
        self.att_p = torch.tensor(att_p, device=self.device, dtype=torch.float32)
        self.rate_p = torch.tensor(rate_p, device=self.device, dtype=torch.float32)
        self.rate_i = torch.tensor(rate_i, device=self.device, dtype=torch.float32)
        self.rate_d = torch.tensor(rate_d, device=self.device, dtype=torch.float32)
        self.hover_thrust = hover_thrust
        self.gravity = gravity
        self.max_tilt_rad = math.radians(max_tilt_deg)
        self.thrust_min, self.thrust_max = thrust_limits
        self.vel_int_limits = torch.tensor(vel_int_limits, device=self.device, dtype=torch.float32)
        self.rate_int_limits = torch.tensor(rate_int_limits, device=self.device, dtype=torch.float32)
        self.rate_sp_limits = torch.tensor(rate_sp_limits, device=self.device, dtype=torch.float32)
        self.torque_limits = torch.tensor(torque_limits, device=self.device, dtype=torch.float32)

        self.vel_int = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_vel_err = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.rate_int = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_rate_err = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_acc_cmd = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_q_des = torch.zeros((num_envs, 4), device=self.device, dtype=torch.float32)
        self.last_rate_sp = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_torque_cmd = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_thrust_cmd = torch.zeros((num_envs,), device=self.device, dtype=torch.float32)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.vel_int.zero_()
            self.last_vel_err.zero_()
            self.rate_int.zero_()
            self.last_rate_err.zero_()
            self.last_acc_cmd.zero_()
            self.last_q_des.zero_()
            self.last_rate_sp.zero_()
            self.last_torque_cmd.zero_()
            self.last_thrust_cmd.zero_()
            return
        self.vel_int[env_ids] = 0.0
        self.last_vel_err[env_ids] = 0.0
        self.rate_int[env_ids] = 0.0
        self.last_rate_err[env_ids] = 0.0
        self.last_acc_cmd[env_ids] = 0.0
        self.last_q_des[env_ids] = 0.0
        self.last_rate_sp[env_ids] = 0.0
        self.last_torque_cmd[env_ids] = 0.0
        self.last_thrust_cmd[env_ids] = 0.0

    def velocity_to_attitude(
        self,
        vel_sp: torch.Tensor,
        vel_world: torch.Tensor,
        quat_wxyz: torch.Tensor,
        dt: float,
        yaw_sp: torch.Tensor,
    ):
        vel_err = vel_sp - vel_world
        self.vel_int = torch.clamp(
            self.vel_int + vel_err * dt,
            -self.vel_int_limits,
            self.vel_int_limits,
        )
        vel_err_dot = (vel_err - self.last_vel_err) / max(dt, 1e-6)
        self.last_vel_err = vel_err

        acc_cmd = self.vel_p * vel_err + self.vel_i * self.vel_int + self.vel_d * vel_err_dot
        acc_cmd[..., 2] = acc_cmd[..., 2] + self.gravity

        # Constrain horizontal acceleration demand to the configured max tilt.
        acc_z = torch.clamp(acc_cmd[..., 2], min=1e-3)
        max_acc_xy = torch.tan(torch.tensor(self.max_tilt_rad, device=self.device)) * acc_z
        acc_xy = acc_cmd[..., :2]
        acc_xy_norm = torch.norm(acc_xy, dim=-1, keepdim=True)
        acc_xy_scale = torch.clamp(max_acc_xy.unsqueeze(-1) / torch.clamp(acc_xy_norm, min=1e-6), max=1.0)
        acc_cmd[..., :2] = acc_xy * acc_xy_scale
        self.last_acc_cmd = acc_cmd.clone()

        desired_z = _normalize(acc_cmd)

        yaw = yaw_sp
        x_c = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], dim=-1)
        desired_y = _normalize(torch.cross(desired_z, x_c, dim=-1))
        desired_x = _normalize(torch.cross(desired_y, desired_z, dim=-1))

        rot_des = torch.stack([desired_x, desired_y, desired_z], dim=-1)
        q_des = rotmat_to_quat(rot_des)

        current_z = quat_to_rotmat(quat_wxyz)[..., :, 2]
        desired_thrust_axis_world = quat_to_rotmat(q_des)[..., :, 2]
        thrust_axis_world = desired_thrust_axis_world
        thrust = self.hover_thrust * torch.sum(acc_cmd * thrust_axis_world, dim=-1) / self.gravity
        thrust = torch.clamp(thrust, self.thrust_min, self.thrust_max)
        thrust_sat_high = thrust >= (self.thrust_max - 1e-4)
        thrust_sat_low = thrust <= (self.thrust_min + 1e-4)
        freeze_z_int = (thrust_sat_high & (vel_err[..., 2] > 0.0)) | (thrust_sat_low & (vel_err[..., 2] < 0.0))
        self.vel_int[..., 2] = torch.where(freeze_z_int, self.vel_int[..., 2] - vel_err[..., 2] * dt, self.vel_int[..., 2])
        self.last_thrust_cmd = thrust.clone()
        self.last_q_des = q_des.clone()

        return thrust, q_des, vel_err, current_z

    def attitude_to_rate(self, quat_wxyz: torch.Tensor, q_des: torch.Tensor) -> torch.Tensor:
        rot_cur = quat_to_rotmat(quat_wxyz)
        rot_des = quat_to_rotmat(q_des)
        rot_err = torch.matmul(rot_cur.transpose(-2, -1), rot_des) - torch.matmul(
            rot_des.transpose(-2, -1), rot_cur
        )
        att_err = 0.5 * vee_map(rot_err)
        rate_sp = self.att_p * att_err
        rate_sp = torch.clamp(rate_sp, -self.rate_sp_limits, self.rate_sp_limits)
        self.last_rate_sp = rate_sp.clone()
        return rate_sp

    def rate_to_torque(self, rate_sp: torch.Tensor, ang_vel_body: torch.Tensor, dt: float) -> torch.Tensor:
        rate_err = rate_sp - ang_vel_body
        self.rate_int = torch.clamp(
            self.rate_int + rate_err * dt,
            -self.rate_int_limits,
            self.rate_int_limits,
        )
        rate_err_dot = (rate_err - self.last_rate_err) / max(dt, 1e-6)
        self.last_rate_err = rate_err
        torque = self.rate_p * rate_err + self.rate_i * self.rate_int + self.rate_d * rate_err_dot
        torque = torch.clamp(torque, -self.torque_limits, self.torque_limits)
        torque_sat = torch.abs(torque) >= (self.torque_limits - 1e-4)
        freeze_rate_int = torque_sat & (torch.sign(rate_err) == torch.sign(torque))
        self.rate_int = torch.where(freeze_rate_int, self.rate_int - rate_err * dt, self.rate_int)
        self.last_torque_cmd = torque.clone()
        return torque

    def update(
        self,
        vel_sp: torch.Tensor,
        vel_world: torch.Tensor,
        quat_wxyz: torch.Tensor,
        ang_vel_body: torch.Tensor,
        dt: float,
        yaw_sp: torch.Tensor,
    ):
        thrust_cmd, q_des, _, _ = self.velocity_to_attitude(vel_sp, vel_world, quat_wxyz, dt, yaw_sp)
        rate_sp = self.attitude_to_rate(quat_wxyz, q_des)
        torque_cmd = self.rate_to_torque(rate_sp, ang_vel_body, dt)
        return thrust_cmd, torque_cmd, rate_sp, q_des
