import math
import time

from obs_builder import MocapState


class BaseStateProvider:
    def get_state(self):
        raise NotImplementedError


def payload_pos_from_cable_angles(uav_pos, cable_angle, cable_length=0.48):
    pitch, roll = cable_angle
    return (
        uav_pos[0] + math.tan(pitch) * cable_length,
        uav_pos[1] + math.tan(roll) * cable_length,
        uav_pos[2] - cable_length,
    )


class FakeStateProvider(BaseStateProvider):
    def __init__(self, start_time=None):
        self.start_time = time.monotonic() if start_time is None else start_time

    def get_state(self):
        t = time.monotonic() - self.start_time
        target_x = 0.35 * math.sin(0.4 * t)
        target_y = 0.25 * math.cos(0.3 * t)
        next_target_x = 0.35 * math.sin(0.4 * t + 0.2)
        next_target_y = 0.25 * math.cos(0.3 * t + 0.2)

        uav_pos = (
            0.04 * math.sin(0.25 * t),
            0.03 * math.cos(0.2 * t),
            1.0 + 0.02 * math.sin(0.15 * t),
        )
        cable_angle = (
            0.03 * math.sin(0.7 * t),
            0.02 * math.cos(0.6 * t),
        )

        return MocapState(
            timestamp_s=t,
            uav_pos=uav_pos,
            uav_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            payload_pos=payload_pos_from_cable_angles(uav_pos, cable_angle),
            target_pos=(target_x, target_y, 1.0),
            next_target_pos=(next_target_x, next_target_y, 1.0),
        )


class StateTimeoutGuard:
    def __init__(self, stale_timeout_s=0.2, max_state_dt_s=0.2):
        self.stale_timeout_s = stale_timeout_s
        self.max_state_dt_s = max_state_dt_s
        self.last_state_timestamp_s = None
        self.last_receive_monotonic_s = None

    def check(self, state, now_monotonic_s):
        state_timestamp_s = float(state.timestamp_s)

        if self.last_state_timestamp_s is not None:
            state_dt = state_timestamp_s - self.last_state_timestamp_s
            if state_dt <= 0.0:
                return False, f"stale state timestamp: dt={state_dt:.6f}s"
            if state_dt > self.max_state_dt_s:
                return False, f"large state dt: dt={state_dt:.6f}s"

        if self.last_receive_monotonic_s is not None:
            receive_dt = now_monotonic_s - self.last_receive_monotonic_s
            if receive_dt > self.stale_timeout_s:
                return False, f"state receive timeout: dt={receive_dt:.6f}s"

        self.last_state_timestamp_s = state_timestamp_s
        self.last_receive_monotonic_s = now_monotonic_s
        return True, ""
