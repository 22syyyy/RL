from dataclasses import dataclass

import torch


OBS_SCALES = {
    "rel_pos_xy": 1.0 / 3.0,
    "rel_pos_z": 1.0,
    "lin_vel_xy": 0.1,
    "lin_vel_z": 0.3,
    "cable_angle": 0.66666667,
    "cable_angle_vel": 0.1,
}


@dataclass
class MocapState:
    timestamp_s: float
    uav_pos: tuple[float, float, float]
    uav_quat_wxyz: tuple[float, float, float, float]
    payload_pos: tuple[float, float, float]
    target_pos: tuple[float, float, float]
    next_target_pos: tuple[float, float, float]


def clip_tensor(value, lo=-1.0, hi=1.0):
    return torch.clamp(value, lo, hi)


def quat_wxyz_to_rotmat(quat):
    q = quat / torch.clamp(torch.norm(quat), min=1e-6)
    w, x, y, z = q

    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
        ]
    )


def cable_angle_from_positions(payload_pos, uav_pos):
    cable_vector = payload_pos - uav_pos
    return torch.stack(
        [
            torch.atan2(cable_vector[0], -cable_vector[2]),
            torch.atan2(cable_vector[1], -cable_vector[2]),
        ]
    )


class ObsBuilder:
    """Build the 26-D policy observation from raw mocap-style state.

    This mirrors envs/scenario1_env.py:
    rel_pos = target - base_pos
    next_rel_pos = next_target - base_pos
    cable_angle = atan2(payload_pos - base_pos, -z)
    velocity and cable_angle_vel are finite differences from previous state.
    """

    def __init__(self, device, default_dt=0.01, max_dt=0.2):
        self.device = device
        self.default_dt = default_dt
        self.max_dt = max_dt
        self.prev_timestamp_s = None
        self.prev_uav_pos = None
        self.prev_cable_angle = None

    def reset(self):
        self.prev_timestamp_s = None
        self.prev_uav_pos = None
        self.prev_cable_angle = None

    def _dt(self, timestamp_s):
        if self.prev_timestamp_s is None:
            return self.default_dt
        dt = timestamp_s - self.prev_timestamp_s
        if dt <= 1e-6 or dt > self.max_dt:
            return self.default_dt
        return dt

    def build(self, state, last_actions):
        timestamp_s = float(state.timestamp_s)
        dt = self._dt(timestamp_s)

        uav_pos = torch.tensor(state.uav_pos, dtype=torch.float32, device=self.device)
        payload_pos = torch.tensor(state.payload_pos, dtype=torch.float32, device=self.device)
        target_pos = torch.tensor(state.target_pos, dtype=torch.float32, device=self.device)
        next_target_pos = torch.tensor(state.next_target_pos, dtype=torch.float32, device=self.device)
        quat = torch.tensor(state.uav_quat_wxyz, dtype=torch.float32, device=self.device)
        last_actions = torch.tensor(last_actions, dtype=torch.float32, device=self.device)

        if self.prev_uav_pos is None:
            uav_lin_vel = torch.zeros(3, dtype=torch.float32, device=self.device)
        else:
            uav_lin_vel = (uav_pos - self.prev_uav_pos) / dt

        cable_angle = cable_angle_from_positions(payload_pos, uav_pos)
        if self.prev_cable_angle is None:
            cable_angle_vel = torch.zeros(2, dtype=torch.float32, device=self.device)
        else:
            cable_angle_vel = (cable_angle - self.prev_cable_angle) / dt

        rel_pos = target_pos - uav_pos
        next_rel_pos = next_target_pos - uav_pos
        rotmat_flat = quat_wxyz_to_rotmat(quat).reshape(9)

        obs = torch.cat(
            [
                clip_tensor(rel_pos[0:2] * OBS_SCALES["rel_pos_xy"]),
                clip_tensor(rel_pos[2:3] * OBS_SCALES["rel_pos_z"]),
                clip_tensor(next_rel_pos[0:2] * OBS_SCALES["rel_pos_xy"]),
                clip_tensor(next_rel_pos[2:3] * OBS_SCALES["rel_pos_z"]),
                clip_tensor(uav_lin_vel[0:2] * OBS_SCALES["lin_vel_xy"]),
                clip_tensor(uav_lin_vel[2:3] * OBS_SCALES["lin_vel_z"]),
                rotmat_flat,
                last_actions,
                clip_tensor(cable_angle * OBS_SCALES["cable_angle"]),
                clip_tensor(cable_angle_vel * OBS_SCALES["cable_angle_vel"]),
            ]
        )

        if obs.numel() != 26:
            raise ValueError(f"Expected 26-D obs, got {obs.numel()}")

        self.prev_timestamp_s = timestamp_s
        self.prev_uav_pos = uav_pos.clone()
        self.prev_cable_angle = cable_angle.clone()

        return obs.reshape(1, 26)


def build_obs_from_fake_state(state, last_actions, device):
    return ObsBuilder(device).build(state, last_actions)
