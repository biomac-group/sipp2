#!/usr/bin/env python3

import argparse
import os
import importlib.util
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MRIGAIT_ROOT = Path(
    os.environ.get(
        "MRIGAIT_HOST_DIR",
        REPO_ROOT / "external" / "mrigait_empkins",
    )
)

DEFAULT_JOBS_ROOT = REPO_ROOT / "jobs_runtime"

DEFAULT_OUTPUT_DIR = Path(
    "/tmp/trial1_residual_benchmark"
)

PARTICIPANTS = [
    "P01",
    "P02",
    "P03",
    "P04",
    "P05",
    "P06",
]


def load_residual_calculator():
    script = (
        REPO_ROOT
        / "scripts"
        / "evaluation"
        / "multiview_residuals"
        / "compute_residuals.py"
    )

    if not script.is_file():
        raise FileNotFoundError(
            f"Residual calculator not found: {script}"
        )

    spec = importlib.util.spec_from_file_location(
        "compute_residuals",
        script,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load residual calculator"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.calculate_residuals


def require_file(path: Path, description: str):
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def model_paths(
    participant: str,
    mrigait_root: Path,
    jobs_root: Path,
):
    id_results = (
        mrigait_root
        / "results"
        / participant
        / "gait"
        / "ID_results"
    )

    return {
        "Generic": (
            id_results
            / "Trial1_ignore_physics.sto"
        ),

        "Reference SIPP": (
            id_results
            / "Trial1_HIT_body.sto"
        ),

        "Web SIPP": (
            jobs_root
            / f"eval_{participant.lower()}_front"
            / "outputs"
            / "Trial1_ID.sto"
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the Trial 1 residual benchmark "
            "for Generic, Reference SIPP and Web SIPP."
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

    args = parser.parse_args()

    participant_info_path = (
        args.mrigait_root
        / "data"
        / "participant_info.csv"
    )

    require_file(
        participant_info_path,
        "Participant metadata",
    )

    participant_info = pd.read_csv(
        participant_info_path
    )

    calculate_residuals = (
        load_residual_calculator()
    )

    rows = []

    for participant in PARTICIPANTS:
        info = participant_info[
            participant_info["participant"]
            == participant
        ]

        if len(info) != 1:
            raise ValueError(
                f"Participant metadata invalid for "
                f"{participant}"
            )

        info = info.iloc[0]

        mass = float(info["mass"])
        height = float(info["height"])

        print()
        print("=" * 72)
        print(participant)
        print(
            f"Mass: {mass:.1f} kg | "
            f"Height: {height:.2f} m"
        )
        print("=" * 72)

        paths = model_paths(
            participant,
            args.mrigait_root,
            args.jobs_root,
        )

        participant_rows = []

        for model_name, sto_path in paths.items():
            require_file(
                sto_path,
                f"{participant} {model_name} STO",
            )

            result = calculate_residuals(
                sto_path,
                mass,
                height,
            )

            row = {
                "Participant": participant,
                "Model": model_name,
                "Mass_kg": mass,
                "Height_m": height,
                "Frames": result["frames"],
                "Residual_force_N":
                    result["residual_force_N"],
                "Residual_moment_Nm":
                    result["residual_moment_Nm"],
                "Residual_force_BW_percent":
                    result[
                        "residual_force_BW_percent"
                    ],
                "Residual_moment_BWBH_percent":
                    result[
                        "residual_moment_BWBH_percent"
                    ],
            }

            participant_rows.append(row)

            print(
                f"{model_name:16s} "
                f"Force = "
                f"{row['Residual_force_BW_percent']:.6f} BW% | "
                f"Moment = "
                f"{row['Residual_moment_BWBH_percent']:.6f} BWBH%"
            )

        generic = next(
            row
            for row in participant_rows
            if row["Model"] == "Generic"
        )

        for row in participant_rows:
            if row["Model"] == "Generic":
                row["Force_change_percent"] = 0.0
                row["Moment_change_percent"] = 0.0
            else:
                row["Force_change_percent"] = (
                    (
                        generic[
                            "Residual_force_BW_percent"
                        ]
                        - row[
                            "Residual_force_BW_percent"
                        ]
                    )
                    / generic[
                        "Residual_force_BW_percent"
                    ]
                    * 100.0
                )

                row["Moment_change_percent"] = (
                    (
                        generic[
                            "Residual_moment_BWBH_percent"
                        ]
                        - row[
                            "Residual_moment_BWBH_percent"
                        ]
                    )
                    / generic[
                        "Residual_moment_BWBH_percent"
                    ]
                    * 100.0
                )

        rows.extend(participant_rows)

    df = pd.DataFrame(rows)

    print()
    print("=" * 100)
    print("PARTICIPANT RESULTS")
    print("=" * 100)

    display_columns = [
        "Participant",
        "Model",
        "Residual_force_BW_percent",
        "Residual_moment_BWBH_percent",
        "Force_change_percent",
        "Moment_change_percent",
    ]

    print(
        df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    summary_rows = []

    print()
    print("=" * 100)
    print("GROUP SUMMARY")
    print("=" * 100)

    for model_name in [
        "Generic",
        "Reference SIPP",
        "Web SIPP",
    ]:
        model_df = df[
            df["Model"] == model_name
        ]

        summary = {
            "Model": model_name,
            "N": len(model_df),

            "Mean_force_BW_percent":
                model_df[
                    "Residual_force_BW_percent"
                ].mean(),

            "Mean_moment_BWBH_percent":
                model_df[
                    "Residual_moment_BWBH_percent"
                ].mean(),

            "Mean_force_change_percent":
                model_df[
                    "Force_change_percent"
                ].mean(),

            "Mean_moment_change_percent":
                model_df[
                    "Moment_change_percent"
                ].mean(),
        }

        summary_rows.append(summary)

        print()
        print(model_name)
        print("-" * 60)

        print(
            "Mean residual force : "
            f"{summary['Mean_force_BW_percent']:.6f} BW%"
        )

        print(
            "Mean residual moment: "
            f"{summary['Mean_moment_BWBH_percent']:.6f} BWBH%"
        )

        print(
            "Mean force change   : "
            f"{summary['Mean_force_change_percent']:.6f}%"
        )

        print(
            "Mean moment change  : "
            f"{summary['Mean_moment_change_percent']:.6f}%"
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    participant_output = (
        args.output_dir
        / "participant_results.csv"
    )

    summary_output = (
        args.output_dir
        / "summary_results.csv"
    )

    df.to_csv(
        participant_output,
        index=False,
    )

    summary_df.to_csv(
        summary_output,
        index=False,
    )

    print()
    print("=" * 100)
    print("SAVED")
    print("=" * 100)
    print(participant_output)
    print(summary_output)


if __name__ == "__main__":
    main()
