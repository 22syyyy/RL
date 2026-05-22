import math
import struct
import time

import serial


PORT = "/dev/ttyACM0"
BAUD = 115200

MSP_SET_RAW_RC = 200


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def build_msp_v1(cmd, payload=b""):
    size = len(payload)
    checksum = size ^ cmd
    for byte in payload:
        checksum ^= byte
    return b"$M<" + bytes([size, cmd]) + payload + bytes([checksum])


def send_rc(ser, channels):
    payload = struct.pack("<8H", *channels)
    packet = build_msp_v1(MSP_SET_RAW_RC, payload)
    ser.write(packet)


def action_to_rc(action, rate_us=300):
    """
    action[0] = throttle / collective
    action[1] = roll
    action[2] = pitch
    action[3] = yaw

    RC order assumed:
    [roll, pitch, throttle, yaw, aux1, aux2, aux3, aux4]
    """
    a0 = clip(float(action[0]), -1.0, 1.0)
    a1 = clip(float(action[1]), -1.0, 1.0)
    a2 = clip(float(action[2]), -1.0, 1.0)
    a3 = clip(float(action[3]), -1.0, 1.0)

    _throttle_norm = math.sqrt(a0 * 0.5 + 0.5)

    rc_roll = 1500 + a1 * rate_us
    rc_pitch = 1500 + a2 * rate_us
    rc_yaw = 1500 + a3 * rate_us

    # USB communication test only: keep throttle at minimum.
    rc_throttle = 1000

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


def main():
    ser = serial.Serial(PORT, BAUD, timeout=0.02)
    time.sleep(1.0)

    tests = [
        ("neutral", [0.0, 0.0, 0.0, 0.0]),
        ("positive roll", [0.0, 0.5, 0.0, 0.0]),
        ("negative roll", [0.0, -0.5, 0.0, 0.0]),
        ("positive pitch", [0.0, 0.0, 0.5, 0.0]),
        ("negative pitch", [0.0, 0.0, -0.5, 0.0]),
        ("positive yaw", [0.0, 0.0, 0.0, 0.5]),
        ("negative yaw", [0.0, 0.0, 0.0, -0.5]),
    ]

    try:
        while True:
            for label, action in tests:
                rc = action_to_rc(action)
                print(f"{label:16s} action={action} rc={rc}")

                start = time.time()
                while time.time() - start < 2.0:
                    send_rc(ser, rc)
                    time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nStopping. Sending neutral low throttle.")
        neutral = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
        for _ in range(30):
            send_rc(ser, neutral)
            time.sleep(0.02)

    finally:
        ser.close()


if __name__ == "__main__":
    main()
