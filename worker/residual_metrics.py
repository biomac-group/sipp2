#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


GRAVITY = 9.81

FORCE_COLUMNS = [
    "pelvis_tx_force",
    "pelvis_ty_force",
    "pelvis_tz_force",
]

MOMENT_COLUMNS = [
    "pelvis_tilt_moment",
    "pelvis_list_moment",
    "pelvis_rotation_moment",
]


def read_participant_info(path: Path) -> dict[str, dict]:
    participants: dict[str, dict] = {}

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        for row in csv.reader(handle):
            if not row:
                continue

            participant = row[0].strip().upper()

            if not re.fullmatch(r"P\d+", participant):
                continue

            participants[participant] = {
                "participant": participant,
                "mass": float(row[2]),
                "height": float(row[3]),
                "sex": row[4].strip().upper(),
            }

    if not participants:
        raise ValueError(
            f"No participant rows found in {path}"
        )

    return participants


def read_sto(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    header_row = None

    with path.open(
        encoding="utf-8",
        errors="replace",
    ) as handle:
        for index, line in enumerate(handle):
            if line.strip().lower() == "endheader":
                header_row = index + 1
                break

    if header_row is None:
        raise ValueError(
            f"endheader not found in {path}"
        )

    dataframe = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=header_row,
        engine="python",
    )

    required_columns = (
        FORCE_COLUMNS + MOMENT_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {path}: "
            f"{missing_columns}"
        )

    numeric_columns = required_columns.copy()

    if "time" in dataframe.columns:
        numeric_columns.insert(0, "time")

    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    dataframe = dataframe.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if dataframe.empty:
        raise ValueError(
            f"No valid residual rows in {path}"
        )

    return dataframe


def find_generic_sto(
    root: Path,
    results_root: Path,
    participant_info: dict,
    trial: int,
) -> Path:
    participant = participant_info["participant"]

    sex_name = (
        "female"
        if participant_info["sex"].startswith("F")
        else "male"
    )

    generated_baseline = (
        results_root
        / participant
        / f"Trial{trial}_generic_{sex_name}_body.sto"
    )

    if generated_baseline.exists():
        return generated_baseline

    folder = (
        root
        / participant
        / "gait"
        / "ID_results"
    )

    sex_name = (
        "female"
        if participant_info["sex"].startswith("F")
        else "male"
    )

    preferred = (
        folder
        / f"Trial{trial}_generic_{sex_name}_body.sto"
    )

    if preferred.exists():
        return preferred

    candidates = sorted(
        folder.glob(
            f"Trial{trial}_generic*.sto"
        )
    )

    if candidates:
        return candidates[0]

    ignore_physics = (
        folder
        / f"Trial{trial}_ignore_physics.sto"
    )

    if ignore_physics.exists():
        return ignore_physics

    raise FileNotFoundError(
        f"No generic or ignore-physics Trial {trial} "
        f"STO found in {folder}"
    )


def find_reference_sto(
    root: Path,
    participant: str,
    trial: int,
) -> Path:
    return (
        root
        / participant
        / "gait"
        / "ID_results"
        / f"Trial{trial}_HIT_body.sto"
    )


def find_web_sto(
    results_root: Path,
    participant: str,
    trial: int,
) -> Path:
    folder = results_root / participant

    candidates = []

    for path in folder.glob(
        f"Trial{trial}_*.sto"
    ):
        filename = path.name.lower()

        if "mode2" in filename:
            continue

        if "reference" in filename:
            continue

        if "generic" in filename:
            continue

        candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No saved Web SIPP Trial {trial} STO "
            f"found in {folder}. Run the inverse-"
            f"dynamics benchmark and save "
            f"Trial{trial}_<job-id>.sto first."
        )

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def calculate_residuals(
    participant_info: dict,
    model: str,
    sto_path: Path,
    trial: int,
    timeseries_path: Path | None,
) -> dict:
    dataframe = read_sto(sto_path)

    force_xyz = dataframe[
        FORCE_COLUMNS
    ].to_numpy(dtype=float)

    moment_xyz = dataframe[
        MOMENT_COLUMNS
    ].to_numpy(dtype=float)

    residual_force = np.linalg.norm(
        force_xyz,
        axis=1,
    )

    residual_moment = np.linalg.norm(
        moment_xyz,
        axis=1,
    )

    mean_force = float(
        residual_force.mean()
    )

    mean_moment = float(
        residual_moment.mean()
    )

    mass = participant_info["mass"]
    height = participant_info["height"]

    force_bw_percent = (
        mean_force
        / (GRAVITY * mass)
        * 100.0
    )

    moment_bwbh_percent = (
        mean_moment
        / (
            GRAVITY
            * mass
            * height
        )
        * 100.0
    )

    if timeseries_path is not None:
        if "time" in dataframe.columns:
            time_values = dataframe[
                "time"
            ].to_numpy()
        else:
            time_values = np.arange(
                len(dataframe)
            )

        timeseries = pd.DataFrame({
            "time": time_values,
            "Fx_N": force_xyz[:, 0],
            "Fy_N": force_xyz[:, 1],
            "Fz_N": force_xyz[:, 2],
            "Fr_N": residual_force,
            "Mx_Nm": moment_xyz[:, 0],
            "My_Nm": moment_xyz[:, 1],
            "Mz_Nm": moment_xyz[:, 2],
            "Mr_Nm": residual_moment,
        })

        timeseries_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        timeseries.to_csv(
            timeseries_path,
            index=False,
        )

    return {
        "participant": (
            participant_info["participant"]
        ),
        "trial": trial,
        "sex": participant_info["sex"],
        "body_mass_kg": mass,
        "body_height_m": height,
        "model": model,
        "frames": len(dataframe),
        "mean_residual_force_N": mean_force,
        "residual_force_BW_percent": (
            force_bw_percent
        ),
        "mean_residual_moment_Nm": (
            mean_moment
        ),
        "residual_moment_BWBH_percent": (
            moment_bwbh_percent
        ),
        "source_file": str(sto_path),
    }


def add_generic_comparisons(
    rows: list[dict],
) -> None:
    generic = next(
        row
        for row in rows
        if row["model"] == "Generic"
    )

    lowest_force = min(
        row["residual_force_BW_percent"]
        for row in rows
    )

    lowest_moment = min(
        row[
            "residual_moment_BWBH_percent"
        ]
        for row in rows
    )

    for row in rows:
        row[
            "force_reduction_vs_generic_percent"
        ] = (
            (
                generic[
                    "residual_force_BW_percent"
                ]
                - row[
                    "residual_force_BW_percent"
                ]
            )
            / generic[
                "residual_force_BW_percent"
            ]
            * 100.0
        )

        row[
            "moment_reduction_vs_generic_percent"
        ] = (
            (
                generic[
                    "residual_moment_BWBH_percent"
                ]
                - row[
                    "residual_moment_BWBH_percent"
                ]
            )
            / generic[
                "residual_moment_BWBH_percent"
            ]
            * 100.0
        )

        row["best_force"] = bool(
            np.isclose(
                row[
                    "residual_force_BW_percent"
                ],
                lowest_force,
            )
        )

        row["best_moment"] = bool(
            np.isclose(
                row[
                    "residual_moment_BWBH_percent"
                ],
                lowest_moment,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participants",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--trial",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--participant-info",
        type=Path,
        default=Path(
            "/data/mrigait_empkins/"
            "data/participant_info.csv"
        ),
    )

    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path(
            "/data/mrigait_empkins/results"
        ),
    )

    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(
            "/data/jobs/benchmark_results"
        ),
    )

    parser.add_argument(
        "--write-timeseries",
        action="store_true",
    )

    arguments = parser.parse_args()

    participant_information = (
        read_participant_info(
            arguments.participant_info
        )
    )

    all_rows = []

    for participant in [
        item.upper()
        for item in arguments.participants
    ]:
        info = participant_information[
            participant
        ]

        model_paths = {
            "Generic": find_generic_sto(
                arguments.reference_root,
                arguments.results_root,
                info,
                arguments.trial,
            ),
            "Reference SIPP": (
                find_reference_sto(
                    arguments.reference_root,
                    participant,
                    arguments.trial,
                )
            ),
            "Web SIPP": find_web_sto(
                arguments.results_root,
                participant,
                arguments.trial,
            ),
        }

        print(
            f"\n=== {participant} "
            f"Trial {arguments.trial} ==="
        )

        participant_rows = []

        for model, sto_path in (
            model_paths.items()
        ):
            print(
                f"{model}: {sto_path}"
            )

            filename_model = (
                model.lower()
                .replace(" ", "_")
            )

            if arguments.write_timeseries:
                timeseries_path = (
                    arguments.results_root
                    / participant
                    / (
                        f"Trial{arguments.trial}_"
                        f"{filename_model}_"
                        f"residual_timeseries.csv"
                    )
                )
            else:
                timeseries_path = None

            row = calculate_residuals(
                info,
                model,
                sto_path,
                arguments.trial,
                timeseries_path,
            )

            participant_rows.append(row)

        add_generic_comparisons(
            participant_rows
        )

        output_directory = (
            arguments.results_root
            / participant
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        csv_path = (
            output_directory
            / (
                f"Trial{arguments.trial}_"
                f"residual_metrics.csv"
            )
        )

        json_path = (
            output_directory
            / (
                f"Trial{arguments.trial}_"
                f"residual_metrics.json"
            )
        )

        participant_dataframe = (
            pd.DataFrame(
                participant_rows
            )
        )

        participant_dataframe.to_csv(
            csv_path,
            index=False,
        )

        json_path.write_text(
            json.dumps(
                participant_rows,
                indent=2,
            ),
            encoding="utf-8",
        )

        all_rows.extend(
            participant_rows
        )

        display_columns = [
            "model",
            "mean_residual_force_N",
            "residual_force_BW_percent",
            "mean_residual_moment_Nm",
            "residual_moment_BWBH_percent",
            (
                "force_reduction_"
                "vs_generic_percent"
            ),
            (
                "moment_reduction_"
                "vs_generic_percent"
            ),
            "best_force",
            "best_moment",
        ]

        print(
            participant_dataframe[
                display_columns
            ]
            .round(5)
            .to_string(index=False)
        )

        print(f"Saved: {csv_path}")
        print(f"Saved: {json_path}")

    all_dataframe = pd.DataFrame(
        all_rows
    )

    all_results_path = (
        arguments.results_root
        / (
            f"Trial{arguments.trial}_"
            f"residual_metrics_"
            f"all_participants.csv"
        )
    )

    group_summary_path = (
        arguments.results_root
        / (
            f"Trial{arguments.trial}_"
            f"residual_metrics_"
            f"group_summary.csv"
        )
    )

    all_dataframe.to_csv(
        all_results_path,
        index=False,
    )

    group_summary = (
        all_dataframe
        .groupby(
            "model",
            sort=False,
        )
        .agg(
            participants=(
                "participant",
                "nunique",
            ),
            mean_Fr_N=(
                "mean_residual_force_N",
                "mean",
            ),
            mean_Fr_BW_percent=(
                "residual_force_BW_percent",
                "mean",
            ),
            mean_Mr_Nm=(
                "mean_residual_moment_Nm",
                "mean",
            ),
            mean_Mr_BWBH_percent=(
                (
                    "residual_moment_"
                    "BWBH_percent"
                ),
                "mean",
            ),
            mean_force_reduction_percent=(
                (
                    "force_reduction_"
                    "vs_generic_percent"
                ),
                "mean",
            ),
            mean_moment_reduction_percent=(
                (
                    "moment_reduction_"
                    "vs_generic_percent"
                ),
                "mean",
            ),
        )
        .reset_index()
    )

    group_summary.to_csv(
        group_summary_path,
        index=False,
    )

    print(
        f"\nSaved: {all_results_path}"
    )

    print(
        f"Saved: {group_summary_path}"
    )


if __name__ == "__main__":
    main()
