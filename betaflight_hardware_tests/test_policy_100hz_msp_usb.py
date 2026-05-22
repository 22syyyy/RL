import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import serial
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy_inference import DEFAULT_LOG_DIR, infer_action, load_policy
from obs_builder import ObsBuilder
from state_provider import FakeStateProvider, StateTimeoutGuard
from test_action_to_msp_usb_readback import (
    BAUD,
    PORT,
    expected_readback_from_sent,
    request_rc,
    send_rc,
)


NEUTRAL_LOW_THROTTLE = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class SafeBetaflightAdapter:
    def __init__(
        self,
        roll_sign=1.0,
        pitch_sign=1.0,
        yaw_sign=1.0,
        roll_us=150.0,
        pitch_us=150.0,
        yaw_us=100.0,
        throttle_min=1000,
        throttle_max=1200,
        action_alpha=0.2,
    ):
        self.roll_sign = roll_sign
        self.pitch_sign = pitch_sign
        self.yaw_sign = yaw_sign
        self.roll_us = roll_us
        self.pitch_us = pitch_us
        self.yaw_us = yaw_us
        self.throttle_min = throttle_min
        self.throttle_max = throttle_max
        self.action_alpha = action_alpha
        self.filtered_action = None

    def filter_action(self, action):
        action = [clip(float(x), -1.0, 1.0) for x in action]
        if self.filtered_action is None:
            self.filtered_action = action
            return action

        self.filtered_action = [
            self.action_alpha * new + (1.0 - self.action_alpha) * old
            for new, old in zip(action, self.filtered_action)
        ]
        return self.filtered_action

    def action_to_rc(self, action):
        a0, a1, a2, a3 = self.filter_action(action)
        throttle_norm = (a0 * 0.5 + 0.5) ** 0.5

        rc_roll = 1500 + self.roll_sign * a1 * self.roll_us
        rc_pitch = 1500 + self.pitch_sign * a2 * self.pitch_us
        rc_yaw = 1500 + self.yaw_sign * a3 * self.yaw_us
        rc_throttle = self.throttle_min + throttle_norm * (self.throttle_max - self.throttle_min)

        return [
            int(clip(rc_roll, 1000, 2000)),
            int(clip(rc_pitch, 1000, 2000)),
            int(clip(rc_throttle, self.throttle_min, self.throttle_max)),
            int(clip(rc_yaw, 1000, 2000)),
            1000,
            1000,
            1000,
            1000,
        ]


def send_neutral(ser, count=50, dt=0.02):
    for _ in range(count):
        send_rc(ser, NEUTRAL_LOW_THROTTLE)
        time.sleep(dt)


def make_csv_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["time_s", "state_timestamp_s", "loop_dt_s", "state_ok", "error", "match"]
        + [f"uav_pos_{axis}" for axis in ("x", "y", "z")]
        + [f"uav_quat_{axis}" for axis in ("w", "x", "y", "z")]
        + [f"payload_pos_{axis}" for axis in ("x", "y", "z")]
        + [f"target_pos_{axis}" for axis in ("x", "y", "z")]
        + [f"next_target_pos_{axis}" for axis in ("x", "y", "z")]
        + [f"obs_{idx}" for idx in range(26)]
        + [f"raw_action_{idx}" for idx in range(4)]
        + [f"clipped_action_{idx}" for idx in range(4)]
        + [f"filtered_action_{idx}" for idx in range(4)]
        + [f"sent_rc_{idx}" for idx in range(8)]
        + [f"readback_{idx}" for idx in range(8)]
    )
    csv_file = path.open("w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    return csv_file, writer


def add_tuple_fields(row, prefix, values, labels):
    for label, value in zip(labels, values):
        row[f"{prefix}_{label}"] = value


def build_log_row(
    time_s,
    loop_dt_s,
    state,
    state_ok,
    obs,
    raw_action,
    filtered_action,
    sent_rc,
    readback,
    match,
    error="",
):
    raw_values = raw_action if raw_action is not None else [""] * 4
    clipped_action = [clip(float(x), -1.0, 1.0) if x != "" else "" for x in raw_values]
    row = {
        "time_s": time_s,
        "state_timestamp_s": "" if state is None else state.timestamp_s,
        "loop_dt_s": loop_dt_s,
        "state_ok": state_ok,
        "error": error,
        "match": match,
    }
    if state is not None:
        add_tuple_fields(row, "uav_pos", state.uav_pos, ("x", "y", "z"))
        add_tuple_fields(row, "uav_quat", state.uav_quat_wxyz, ("w", "x", "y", "z"))
        add_tuple_fields(row, "payload_pos", state.payload_pos, ("x", "y", "z"))
        add_tuple_fields(row, "target_pos", state.target_pos, ("x", "y", "z"))
        add_tuple_fields(row, "next_target_pos", state.next_target_pos, ("x", "y", "z"))

    obs_values = obs.detach().cpu().reshape(-1).tolist() if obs is not None else [""] * 26
    for idx, value in enumerate(obs_values):
        row[f"obs_{idx}"] = value
    for idx, value in enumerate(raw_values):
        row[f"raw_action_{idx}"] = float(value) if value != "" else ""
    for idx, value in enumerate(clipped_action):
        row[f"clipped_action_{idx}"] = value
    filtered_values = filtered_action if filtered_action is not None else [""] * 4
    for idx, value in enumerate(filtered_values):
        row[f"filtered_action_{idx}"] = value
    for idx, value in enumerate(sent_rc):
        row[f"sent_rc_{idx}"] = value
    readback_values = readback[:8] if readback is not None else [""] * 8
    for idx, value in enumerate(readback_values):
        row[f"readback_{idx}"] = value
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--ckpt", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--hz", type=float, default=100.0)
    parser.add_argument("--readback_hz", type=float, default=2.0)
    parser.add_argument("--csv_path", default=None)
    parser.add_argument("--state_timeout_s", type=float, default=0.2)
    parser.add_argument("--max_state_dt_s", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device(args.device)
    policy, _, _ = load_policy(args.log_dir, args.ckpt, device)
    adapter = SafeBetaflightAdapter()
    obs_builder = ObsBuilder(device)
    state_provider = FakeStateProvider()
    state_guard = StateTimeoutGuard(
        stale_timeout_s=args.state_timeout_s,
        max_state_dt_s=args.max_state_dt_s,
    )

    if args.csv_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = Path(__file__).resolve().parent / "logs" / f"policy_100hz_msp_usb_{timestamp}.csv"
    else:
        csv_path = Path(args.csv_path)
    csv_file, csv_writer = make_csv_writer(csv_path)

    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    time.sleep(1.0)
    ser.reset_input_buffer()

    dt = 1.0 / args.hz
    readback_interval = 1.0 / args.readback_hz
    start_time = time.monotonic()
    next_step = start_time
    next_readback = start_time
    last_action = None
    last_rc = NEUTRAL_LOW_THROTTLE
    last_obs_action = [0.0, 0.0, 0.0, 0.0]
    last_loop_time = start_time

    print("Starting 100 Hz policy -> MSP USB test.")
    print(f"CSV log: {csv_path}")
    print("Press Ctrl+C to stop; neutral low throttle will be sent on exit.")

    try:
        while True:
            now = time.monotonic()
            if now - start_time >= args.duration_s:
                break

            if now < next_step:
                time.sleep(min(next_step - now, 0.001))
                continue

            time_s = now - start_time
            loop_dt_s = now - last_loop_time
            last_loop_time = now
            state = state_provider.get_state()
            state_ok, state_error = state_guard.check(state, now)
            if not state_ok:
                print(f"State error: {state_error}")
                csv_writer.writerow(
                    build_log_row(
                        time_s,
                        loop_dt_s,
                        state,
                        state_ok,
                        None,
                        None,
                        adapter.filtered_action,
                        last_rc,
                        None,
                        "",
                        error=state_error,
                    )
                )
                csv_file.flush()
                break

            obs = obs_builder.build(state, last_obs_action)

            with torch.inference_mode():
                action = infer_action(policy, obs)[0].detach().cpu().numpy()

            rc = adapter.action_to_rc(action)
            send_rc(ser, rc)

            last_action = action
            last_rc = rc
            last_obs_action = [clip(float(x), -1.0, 1.0) for x in action]

            readback = None
            match = ""
            error = ""
            if now >= next_readback:
                try:
                    readback = request_rc(ser)
                    expected = expected_readback_from_sent(rc)
                    match = expected == readback[:8]
                except Exception as exc:
                    error = repr(exc)
                    print(f"Readback error: {error}")
                    csv_writer.writerow(
                        build_log_row(
                            time_s,
                            loop_dt_s,
                            state,
                            state_ok,
                            obs,
                            action,
                            adapter.filtered_action,
                            rc,
                            readback,
                            match,
                            error,
                        )
                    )
                    csv_file.flush()
                    break

                print(
                    f"t={time_s:6.2f}s "
                    f"loop_dt={loop_dt_s:.4f}s "
                    f"raw_action={[round(float(x), 4) for x in action]} "
                    f"rc={rc} "
                    f"readback={readback[:8]} "
                    f"match={match}"
                )
                next_readback += readback_interval

            csv_writer.writerow(
                build_log_row(time_s, loop_dt_s, state, state_ok, obs, action, adapter.filtered_action, rc, readback, match, error)
            )
            csv_file.flush()
            next_step += dt

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as exc:
        print(f"\nFatal error: {exc!r}")

    finally:
        print("Sending neutral low throttle.")
        try:
            send_neutral(ser)
        finally:
            ser.close()
            csv_file.close()
        if last_action is not None:
            print("last_action:", [float(x) for x in last_action])
            print("last_rc:", last_rc)


if __name__ == "__main__":
    main()
