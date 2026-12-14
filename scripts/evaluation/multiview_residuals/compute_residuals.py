#!/usr/bin/env python3

import argparse
import csv
import json
import math
from pathlib import Path


FORCE_COLS = [
    "pelvis_tx_force",
    "pelvis_ty_force",
    "pelvis_tz_force",
]

MOMENT_COLS = [
    "pelvis_tilt_moment",
    "pelvis_list_moment",
    "pelvis_rotation_moment",
]


def load_opensim_sto(path: Path):
    """Read an OpenSim STO file after the endheader line."""

    lines = path.read_text().splitlines()

    header_index = None

    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            header_index = i
            break

    if header_index is None:
        raise ValueError(f"No endheader found in {path}")

    data_lines = lines[header_index + 1:]

    reader = csv.DictReader(
        data_lines,
        delimiter="\t",
    )

    rows = list(reader)

    if not rows:
        raise ValueError(f"No data rows found in {path}")

    return rows


def calculate_residuals(
    sto_path: Path,
    body_mass_kg: float,
    body_height_m: float,
):
    rows = load_opensim_sto(sto_path)

    required = FORCE_COLS + MOMENT_COLS

    missing = [
        col for col in required
        if col not in rows[0]
    ]

    if missing:
        raise ValueError(
            f"Missing residual columns: {missing}"
        )

    force_residuals = []
    moment_residuals = []

    for row in rows:

        fx = float(row["pelvis_tx_force"])
        fy = float(row["pelvis_ty_force"])
        fz = float(row["pelvis_tz_force"])

        mx = float(row["pelvis_tilt_moment"])
        my = float(row["pelvis_list_moment"])
        mz = float(row["pelvis_rotation_moment"])

        # Markus definition:
        # residual magnitude independently for each frame
        f_r = math.sqrt(
            fx * fx +
            fy * fy +
            fz * fz
        )

        m_r = math.sqrt(
            mx * mx +
            my * my +
            mz * mz
        )

        force_residuals.append(f_r)
        moment_residuals.append(m_r)

    # Mean across all frames in this trial
    force_residual_n = (
        sum(force_residuals) / len(force_residuals)
    )

    moment_residual_nm = (
        sum(moment_residuals) / len(moment_residuals)
    )

    body_weight_n = body_mass_kg * 9.81

    # Markus:
    # Force [BW%] = Force / 9.81 / mass * 100
    force_bw_percent = (
        force_residual_n / body_weight_n
    ) * 100.0

    # Markus:
    # Moment [BWBH%] =
    # Moment / 9.81 / mass / height * 100
    moment_bwbh_percent = (
        moment_residual_nm
        / body_weight_n
        / body_height_m
    ) * 100.0

    return {
        "file": str(sto_path),
        "frames": len(rows),
        "body_mass_kg": body_mass_kg,
        "body_height_m": body_height_m,
        "residual_force_N": force_residual_n,
        "residual_moment_Nm": moment_residual_nm,
        "residual_force_BW_percent": force_bw_percent,
        "residual_moment_BWBH_percent": moment_bwbh_percent,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("sto_file", type=Path)
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--json", action="store_true")

    args = parser.parse_args()

    result = calculate_residuals(
        args.sto_file,
        args.mass,
        args.height,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"File: {result['file']}")
    print(f"Frames: {result['frames']}")
    print(
        f"Residual force: "
        f"{result['residual_force_N']:.6f} N"
    )
    print(
        f"Residual moment: "
        f"{result['residual_moment_Nm']:.6f} Nm"
    )
    print(
        f"Residual force: "
        f"{result['residual_force_BW_percent']:.6f} BW%"
    )
    print(
        f"Residual moment: "
        f"{result['residual_moment_BWBH_percent']:.6f} BWBH%"
    )


if __name__ == "__main__":
    main()
