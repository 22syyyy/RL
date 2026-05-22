import numpy as np


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def policy_action_to_command(action):
    """
    action:
      a[0] = collective / throttle action
      a[1] = roll rate action
      a[2] = pitch rate action
      a[3] = yaw rate action
    """
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

    throttle_cmd = np.sqrt(a[0] * 0.5 + 0.5)  # 0..1
    roll_rate = a[1] * 15.0                   # rad/s
    pitch_rate = a[2] * 15.0                  # rad/s
    yaw_rate = a[3] * 5.0                     # rad/s

    return throttle_cmd, roll_rate, pitch_rate, yaw_rate


def command_to_rc_for_test(throttle_cmd, roll_rate, pitch_rate, yaw_rate):
    """
    For Betaflight Receiver tab testing only.
    Keep throttle and rate authority limited.
    """

    max_roll_rate = 15.0
    max_pitch_rate = 15.0
    max_yaw_rate = 5.0

    rate_us = 300

    rc_roll = 1500 + roll_rate / max_roll_rate * rate_us
    rc_pitch = 1500 + pitch_rate / max_pitch_rate * rate_us
    rc_yaw = 1500 + yaw_rate / max_yaw_rate * rate_us

    rc_throttle = 1000 + throttle_cmd * 200

    rc_roll = int(clip(rc_roll, 1000, 2000))
    rc_pitch = int(clip(rc_pitch, 1000, 2000))
    rc_yaw = int(clip(rc_yaw, 1000, 2000))
    rc_throttle = int(clip(rc_throttle, 1000, 1200))

    return [
        rc_roll,
        rc_pitch,
        rc_throttle,
        rc_yaw,
        1000,  # aux1
        1000,  # aux2
        1000,  # aux3
        1000,  # aux4
    ]


if __name__ == "__main__":
    test_actions = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0],
        [0.0, -0.5, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.5],
    ]

    for action in test_actions:
        command = policy_action_to_command(action)
        rc = command_to_rc_for_test(*command)

        print("action:", action)
        print("command:", command)
        print("rc:", rc)
        print()
