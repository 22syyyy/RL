import time
import math
import struct
import serial


PORT = "/dev/ttyACM0"
BAUD = 115200

MSP_RC = 105
MSP_SET_RAW_RC = 200


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def build_msp_v1(cmd, payload=b""):
    size = len(payload)
    checksum = size ^ cmd

    for b in payload:
        checksum ^= b

    return b"$M<" + bytes([size, cmd]) + payload + bytes([checksum])


def read_one_msp_v1_response(ser, timeout=1.0):
    deadline = time.time() + timeout
    buf = bytearray()

    # Find header: $M>
    while time.time() < deadline:
        b = ser.read(1)
        if not b:
            continue

        buf += b

        if len(buf) >= 3 and buf[-3:] == b"$M>":
            break

        if len(buf) > 32:
            buf = buf[-3:]
    else:
        raise TimeoutError("Timeout waiting for MSP header")

    size_b = ser.read(1)
    cmd_b = ser.read(1)

    if len(size_b) != 1 or len(cmd_b) != 1:
        raise TimeoutError("Timeout reading MSP size/cmd")

    size = size_b[0]
    cmd = cmd_b[0]

    payload = ser.read(size)
    checksum_b = ser.read(1)

    if len(payload) != size or len(checksum_b) != 1:
        raise TimeoutError("Timeout reading MSP payload/checksum")

    checksum = size ^ cmd
    for x in payload:
        checksum ^= x

    if checksum != checksum_b[0]:
        raise ValueError(f"Bad checksum for cmd {cmd}: got {checksum_b[0]}, expected {checksum}")

    return cmd, payload


def read_msp_v1_response(ser, expected_cmd, timeout=1.0):
    deadline = time.time() + timeout

    while time.time() < deadline:
        remaining = max(0.05, deadline - time.time())
        cmd, payload = read_one_msp_v1_response(ser, timeout=remaining)

        # MSP_SET_RAW_RC = 200 may arrive first as an ACK; ignore it.
        if cmd == expected_cmd:
            return payload

        print(f"Ignoring MSP response cmd={cmd}, waiting for cmd={expected_cmd}")

    raise TimeoutError(f"Timeout waiting for MSP cmd {expected_cmd}")


def send_rc(ser, channels):
    payload = struct.pack("<8H", *channels)
    ser.write(build_msp_v1(MSP_SET_RAW_RC, payload))


def request_rc(ser):
    ser.write(build_msp_v1(MSP_RC))
    payload = read_msp_v1_response(ser, MSP_RC, timeout=1.0)

    # MSP_RC 返回的是 uint16 通道，数量可能大于 8
    n = len(payload) // 2
    values = list(struct.unpack("<" + "H" * n, payload[: n * 2]))
    return values


def expected_readback_from_sent(sent):
    return [
        sent[0],  # roll
        sent[1],  # pitch
        sent[3],  # yaw
        sent[2],  # throttle
        sent[4],
        sent[5],
        sent[6],
        sent[7],
    ]


def action_to_rc(action, rate_us=300, use_action_throttle=False):
    a0 = clip(float(action[0]), -1.0, 1.0)
    a1 = clip(float(action[1]), -1.0, 1.0)
    a2 = clip(float(action[2]), -1.0, 1.0)
    a3 = clip(float(action[3]), -1.0, 1.0)

    throttle_norm = math.sqrt(a0 * 0.5 + 0.5)

    rc_roll = 1500 + a1 * rate_us
    rc_pitch = 1500 + a2 * rate_us
    rc_yaw = 1500 + a3 * rate_us

    # Default tests keep throttle at minimum. Throttle-only tests use 1000..1200.
    rc_throttle = 1000 + throttle_norm * 200 if use_action_throttle else 1000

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
    tests = [
        ("neutral",           [0.0, 0.0, 0.0, 0.0], False),
        ("positive roll",     [0.0, 0.5, 0.0, 0.0], False),
        ("negative roll",     [0.0, -0.5, 0.0, 0.0], False),
        ("positive pitch",    [0.0, 0.0, 0.5, 0.0], False),
        ("negative pitch",    [0.0, 0.0, -0.5, 0.0], False),
        ("positive yaw",      [0.0, 0.0, 0.0, 0.5], False),
        ("negative yaw",      [0.0, 0.0, 0.0, -0.5], False),
        ("throttle minimum",  [-1.0, 0.0, 0.0, 0.0], True),
        ("throttle middle",   [0.0, 0.0, 0.0, 0.0], True),
        ("throttle maximum",  [1.0, 0.0, 0.0, 0.0], True),
    ]

    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    time.sleep(1.0)
    ser.reset_input_buffer()

    try:
        for label, action, use_action_throttle in tests:
            sent = action_to_rc(action, use_action_throttle=use_action_throttle)

            # 连续发一小段时间，因为 RC 输入通常需要持续刷新
            for _ in range(20):
                send_rc(ser, sent)
                time.sleep(0.02)

            time.sleep(0.05)
            readback = request_rc(ser)
            expected = expected_readback_from_sent(sent)

            print("=" * 60)
            print(label)
            print("action:   ", action)
            print("sent:     ", sent)
            print("expected: ", expected)
            print("readback: ", readback[:8])
            print("match:    ", expected == readback[:8])

        print("=" * 60)
        print("Done.")

    finally:
        neutral = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
        for _ in range(20):
            send_rc(ser, neutral)
            time.sleep(0.02)
        ser.close()


if __name__ == "__main__":
    main()
