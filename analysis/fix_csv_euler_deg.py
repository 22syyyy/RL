import argparse
import csv
import math
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Input CSV whose *_deg fields are actually in radians.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Defaults to writing '<input>_degfixed.csv'.",
    )
    args = parser.parse_args()

    in_path = args.csv
    if args.output is None:
        root, ext = os.path.splitext(in_path)
        out_path = f"{root}_degfixed{ext}"
    else:
        out_path = args.output

    with open(in_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    if not rows or not fieldnames:
        raise ValueError(f"CSV is empty or missing header: {in_path}")

    targets = [name for name in ("roll_deg", "pitch_deg", "yaw_deg") if name in fieldnames]
    if not targets:
        raise ValueError(f"No roll_deg/pitch_deg/yaw_deg columns found in {in_path}")

    for row in rows:
        for key in targets:
            row[key] = str(float(row[key]) * 180.0 / math.pi)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved fixed CSV to {out_path}")


if __name__ == "__main__":
    main()
