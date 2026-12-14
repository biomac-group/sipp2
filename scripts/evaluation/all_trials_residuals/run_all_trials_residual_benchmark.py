#!/usr/bin/env python3

import argparse
import os
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MRIGAIT_ROOT = Path(
    os.environ.get(
        "MRIGAIT_HOST_DIR",
        REPO_ROOT / "external" / "mrigait_empkins",
    )
)

DEFAULT_JOBS_ROOT = REPO_ROOT / "jobs_runtime"

DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "scripts"
    / "evaluation"
    / "all_trials_residuals"
    / "results"
)

DEFAULT_FRONTEND_DATA = (
    REPO_ROOT
    / "frontend"
    / "src"
    / "allTrialsResidualData.ts"
)

PARTICIPANTS = [
    "P01",
    "P02",
    "P03",
    "P04",
    "P05",
    "P06",
]

TRIAL_CONDITIONS = {
    1: "1.3 m/s level",
    2: "0.8 m/s level",
    3: "1.3 m/s incline",
    4: "0.8 m/s incline",
    5: "1.3 m/s decline",
    6: "0.8 m/s decline",
}

# Current benchmark-valid set.
#
# These combinations do not have the finalized inputs/reference
# required by the current repository benchmark.
EXCLUDED_COMBINATIONS = {
    ("P01", 3),
    ("P01", 4),
    ("P01", 5),
    ("P01", 6),
    ("P06", 5),
}

RESIDUAL_COLUMNS = [
    "pelvis_tx_force",
    "pelvis_ty_force",
    "pelvis_tz_force",
    "pelvis_tilt_moment",
    "pelvis_list_moment",
    "pelvis_rotation_moment",
]


def require_file(path: Path, description: str):
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def load_opensim_table(path: Path):
    require_file(path, "OpenSim table")

    lines = path.read_text(
        errors="ignore"
    ).splitlines()

    try:
        header_end = next(
            i
            for i, line in enumerate(lines)
            if line.strip().lower() == "endheader"
        )
    except StopIteration as exc:
        raise ValueError(
            f"No endheader found in {path}"
        ) from exc

    columns = lines[header_end + 1].split()

    rows = []

    for line in lines[header_end + 2:]:
        if not line.strip():
            continue

        try:
            rows.append(
                [
                    float(value)
                    for value in line.split()
                ]
            )
        except ValueError:
            continue

    if not rows:
        raise ValueError(
            f"No numeric rows found in {path}"
        )

    return columns, rows


def get_last_time(path: Path) -> float:
    _, rows = load_opensim_table(path)
    return float(rows[-1][0])


def calculate_residuals(
    sto_path: Path,
    body_mass_kg: float,
    body_height_m: float,
    valid_end_time_s: float,
):
    columns, rows = load_opensim_table(
        sto_path
    )

    missing = [
        column
        for column in RESIDUAL_COLUMNS
        if column not in columns
    ]

    if missing:
        raise ValueError(
            f"Missing residual columns in "
            f"{sto_path}: {missing}"
        )

    indices = {
        name: columns.index(name)
        for name in RESIDUAL_COLUMNS
    }

    valid_rows = [
        row
        for row in rows
        if row[0] <= valid_end_time_s + 1e-9
    ]

    if not valid_rows:
        raise ValueError(
            f"No rows inside valid GRF time range "
            f"for {sto_path}"
        )

    force_residuals = []
    moment_residuals = []

    for row in valid_rows:
        fx = row[
            indices["pelvis_tx_force"]
        ]
        fy = row[
            indices["pelvis_ty_force"]
        ]
        fz = row[
            indices["pelvis_tz_force"]
        ]

        mx = row[
            indices["pelvis_tilt_moment"]
        ]
        my = row[
            indices["pelvis_list_moment"]
        ]
        mz = row[
            indices["pelvis_rotation_moment"]
        ]

        force_residuals.append(
            math.sqrt(
                fx * fx +
                fy * fy +
                fz * fz
            )
        )

        moment_residuals.append(
            math.sqrt(
                mx * mx +
                my * my +
                mz * mz
            )
        )

    mean_force_n = (
        sum(force_residuals)
        / len(force_residuals)
    )

    mean_moment_nm = (
        sum(moment_residuals)
        / len(moment_residuals)
    )

    body_weight_n = (
        body_mass_kg * 9.81
    )

    force_bw_percent = (
        mean_force_n
        / body_weight_n
        * 100.0
    )

    moment_bwbh_percent = (
        mean_moment_nm
        / body_weight_n
        / body_height_m
        * 100.0
    )

    return {
        "Frames": len(valid_rows),
        "Valid_end_time_s":
            valid_end_time_s,
        "Residual_force_N":
            mean_force_n,
        "Residual_moment_Nm":
            mean_moment_nm,
        "Residual_force_BW_percent":
            force_bw_percent,
        "Residual_moment_BWBH_percent":
            moment_bwbh_percent,
    }


def load_participant_metadata(
    participant_info_path: Path,
):
    require_file(
        participant_info_path,
        "Participant metadata",
    )

    metadata = {}

    with participant_info_path.open(
        newline=""
    ) as file:
        for row in csv.DictReader(file):
            metadata[row["participant"]] = {
                "mass": float(row["mass"]),
                "height": float(
                    row["height"]
                ),
            }

    return metadata


def write_csv(
    path: Path,
    rows,
):
    if not rows:
        raise ValueError(
            f"No rows available for {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def build_frontend_rows(rows):
    return [
        {
            "participant":
                row["Participant"],
            "trial":
                int(row["Trial"]),
            "condition":
                row["Condition"],
            "model":
                row["Model"],
            "massKg":
                float(row["Mass_kg"]),
            "heightM":
                float(row["Height_m"]),
            "frames":
                int(row["Frames"]),
            "validEndTimeS":
                float(
                    row[
                        "Valid_end_time_s"
                    ]
                ),
            "forceBwPercent":
                float(
                    row[
                        "Residual_force_BW_percent"
                    ]
                ),
            "momentBwbhPercent":
                float(
                    row[
                        "Residual_moment_BWBH_percent"
                    ]
                ),
        }
        for row in rows
    ]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the all-trials "
            "inverse-dynamics residual benchmark."
        )
    )

    parser.add_argument(
        "--mrigait-root",
        type=Path,
        default=DEFAULT_MRIGAIT_ROOT,
    )

    parser.add_argument(
        "--jobs-root",
        type=Path,
        default=DEFAULT_JOBS_ROOT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--frontend-data",
        type=Path,
        default=DEFAULT_FRONTEND_DATA,
    )

    args = parser.parse_args()

    participant_info = (
        args.mrigait_root
        / "data"
        / "participant_info.csv"
    )

    metadata = (
        load_participant_metadata(
            participant_info
        )
    )

    rows = []

    for participant in PARTICIPANTS:
        if participant not in metadata:
            raise ValueError(
                f"Missing metadata for "
                f"{participant}"
            )

        mass = metadata[
            participant
        ]["mass"]

        height = metadata[
            participant
        ]["height"]

        for trial in range(1, 7):
            if (
                participant,
                trial,
            ) in EXCLUDED_COMBINATIONS:
                print(
                    f"SKIP {participant} "
                    f"Trial{trial}"
                )
                continue

            raw_grf = (
                args.mrigait_root
                / "data"
                / participant
                / "gait"
                / f"Trial{trial}.mot"
            )

            require_file(
                raw_grf,
                (
                    f"{participant} "
                    f"Trial{trial} GRF"
                ),
            )

            valid_end_time_s = (
                get_last_time(raw_grf)
            )

            id_results = (
                args.mrigait_root
                / "results"
                / participant
                / "gait"
                / "ID_results"
            )

            generated = (
                args.jobs_root
                / "all_trials_benchmark"
                / participant
                / f"Trial{trial}"
            )

            model_paths = {
                "Generic OpenSim (Baseline)":
                    id_results
                    / (
                        f"Trial{trial}_"
                        "ignore_physics.sto"
                    ),

                "Reference SIPP + HIT":
                    id_results
                    / (
                        f"Trial{trial}_"
                        "HIT_body.sto"
                    ),

                "SMPL + HIT":
                    generated
                    / f"Trial{trial}_SMPL_HIT.sto",

                "SMPL + SOMA":
                    generated
                    / f"Trial{trial}_SMPL_SOMA.sto",

                "SMPL + No Internal Tissue Estimation":
                    generated
                    / f"Trial{trial}_NO_TISSUE.sto",

                "Picture (Front) + SAM3D + HIT":
                    generated
                    / f"Trial{trial}_WEB.sto",

                "Picture (Front) + SAM3D + SOMA":
                    generated
                    / f"Trial{trial}_SOMA.sto",
            }

            print(
                f"{participant} "
                f"Trial{trial} "
                f"GRF end="
                f"{valid_end_time_s:.2f}s"
            )

            for (
                model_name,
                sto_path,
            ) in model_paths.items():
                require_file(
                    sto_path,
                    (
                        f"{participant} "
                        f"Trial{trial} "
                        f"{model_name}"
                    ),
                )

                result = (
                    calculate_residuals(
                        sto_path,
                        mass,
                        height,
                        valid_end_time_s,
                    )
                )

                rows.append({
                    "Participant":
                        participant,
                    "Trial":
                        trial,
                    "Condition":
                        TRIAL_CONDITIONS[
                            trial
                        ],
                    "Model":
                        model_name,
                    "Mass_kg":
                        mass,
                    "Height_m":
                        height,
                    **result,
                })

    observation_count = len({
        (row["Participant"], row["Trial"])
        for row in rows
    })

    if len(rows) != 217:
        raise RuntimeError(
            "Expected 217 model rows "
            f"but generated {len(rows)}"
        )

    if observation_count != 31:
        raise RuntimeError(
            "Expected 31 valid "
            "participant-trial observations "
            f"but generated "
            f"{observation_count}"
        )

    participant_results_path = (
        args.output_dir
        / "participant_results.csv"
    )

    write_csv(
        participant_results_path,
        rows,
    )

    trial_groups = defaultdict(list)
    overall_groups = defaultdict(list)

    for row in rows:
        trial_groups[
            (
                row["Trial"],
                row["Condition"],
                row["Model"],
            )
        ].append(row)

        overall_groups[
            row["Model"]
        ].append(row)

    trial_summary = []

    for (
        trial,
        condition,
        model,
    ), group in sorted(
        trial_groups.items(),
        key=lambda item: (
            item[0][0],
            item[0][2],
        ),
    ):
        trial_summary.append({
            "Trial":
                trial,
            "Condition":
                condition,
            "Model":
                model,
            "Participants":
                len({
                    row["Participant"]
                    for row in group
                }),
            "Observations":
                len(group),
            "Mean_force_BW_percent":
                sum(
                    row[
                        "Residual_force_BW_percent"
                    ]
                    for row in group
                ) / len(group),
            "Mean_moment_BWBH_percent":
                sum(
                    row[
                        "Residual_moment_BWBH_percent"
                    ]
                    for row in group
                ) / len(group),
        })

    write_csv(
        args.output_dir
        / "trial_summary_results.csv",
        trial_summary,
    )

    overall_summary = []

    for model, group in (
        overall_groups.items()
    ):
        overall_summary.append({
            "Model":
                model,
            "Observations":
                len(group),
            "Mean_force_BW_percent":
                sum(
                    row[
                        "Residual_force_BW_percent"
                    ]
                    for row in group
                ) / len(group),
            "Mean_moment_BWBH_percent":
                sum(
                    row[
                        "Residual_moment_BWBH_percent"
                    ]
                    for row in group
                ) / len(group),
        })

    write_csv(
        args.output_dir
        / "overall_summary_results.csv",
        overall_summary,
    )

    frontend_rows = (
        build_frontend_rows(rows)
    )

    args.frontend_data.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.frontend_data.write_text(
        (
            "// Generated by "
            "run_all_trials_residual_benchmark.py.\n"
            "// Residuals are evaluated only "
            "over time covered by available "
            "GRF data.\n\n"
            "export const "
            "allTrialsResidualData = "
            + json.dumps(
                frontend_rows,
                indent=2,
            )
            + " as const;\n"
        )
    )

    print()
    print("=" * 72)
    print(
        f"Model rows: {len(rows)}"
    )
    print(
        "Participant/trial observations: "
        f"{observation_count}"
    )
    print("=" * 72)

    print()
    print("OVERALL")

    for row in overall_summary:
        print(
            f"{row['Model']:30s} "
            f"n={row['Observations']:2d} | "
            f"Force="
            f"{row['Mean_force_BW_percent']:.6f} "
            f"BW% | "
            f"Moment="
            f"{row['Mean_moment_BWBH_percent']:.6f} "
            f"BWBH%"
        )

    print()
    print(
        "Participant results:",
        participant_results_path,
    )

    print(
        "Frontend data:",
        args.frontend_data,
    )


if __name__ == "__main__":
    main()
