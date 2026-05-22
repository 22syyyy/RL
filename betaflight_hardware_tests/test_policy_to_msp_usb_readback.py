import time
import sys
from pathlib import Path

import serial
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy_inference import DEFAULT_LOG_DIR, infer_action, load_policy
from test_action_to_msp_usb_readback import (
    BAUD,
    PORT,
    expected_readback_from_sent,
    request_rc,
    send_rc,
)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def policy_action_to_rc_for_usb_test(action, rate_us=300):
    """
    Convert policy action to MSP_SET_RAW_RC channel order:
    [roll, pitch, throttle, yaw, aux1, aux2, aux3, aux4].

    Throttle is intentionally limited to 1000..1200 for USB readback testing.
    """
    a0 = clip(float(action[0]), -1.0, 1.0)
    a1 = clip(float(action[1]), -1.0, 1.0)
    a2 = clip(float(action[2]), -1.0, 1.0)
    a3 = clip(float(action[3]), -1.0, 1.0)

    throttle_norm = (a0 * 0.5 + 0.5) ** 0.5

    rc_roll = 1500 + a1 * rate_us
    rc_pitch = 1500 + a2 * rate_us
    rc_throttle = 1000 + throttle_norm * 200
    rc_yaw = 1500 + a3 * rate_us

    return [
        int(clip(rc_roll, 1000, 2000)),
        int(clip(rc_pitch, 1000, 2000)),
        int(clip(rc_throttle, 1000, 1200)),
        int(clip(rc_yaw, 1000, 2000)),
        1000,
        1000,
        1000,
        1000,
    ]


def build_test_obs(device):
    obs = torch.zeros((1, 26), dtype=torch.float32, device=device)
    obs[0, 9:18] = torch.tensor(
        [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    return obs


def main():
    device = torch.device("cpu")
    policy, _, _ = load_policy(DEFAULT_LOG_DIR, 800, device)

    obs = build_test_obs(device)
    raw_action = infer_action(policy, obs)[0].detach().cpu().numpy()
    sent = policy_action_to_rc_for_usb_test(raw_action)
    expected = expected_readback_from_sent(sent)

    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    time.sleep(1.0)
    ser.reset_input_buffer()

    try:
        for _ in range(20):
            send_rc(ser, sent)
            time.sleep(0.02)

        time.sleep(0.05)
        readback = request_rc(ser)

        print("raw_action:", raw_action.tolist())
        print("sent:      ", sent)
        print("expected:  ", expected)
        print("readback:  ", readback[:8])
        print("match:     ", expected == readback[:8])

    finally:
        neutral = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
        for _ in range(20):
            send_rc(ser, neutral)
            time.sleep(0.02)
        ser.close()


if __name__ == "__main__":
    main()
