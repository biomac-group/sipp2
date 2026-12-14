#!/usr/bin/env python3

import argparse
import shutil
import subprocess
from pathlib import Path


REFERENCE_DIR = Path("/data/mrigait_empkins")
BENCHMARK_DIR = Path("/data/jobs/benchmark_results")
OPENSIM_PYTHON = Path("/opt/opensim-env/bin/python")

DEFAULT_PARTICIPANT = "P01"
DEFAULT_LOWPASS_FREQUENCY = 15.0


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} was not found:\n{path}")


def run_command(command: list[str]) -> None:
    print("\n=== Running command ===")
    print(" ".join(str(part) for part in command))
    print()

    subprocess.run(
        [str(part) for part in command],
        cwd=str(REFERENCE_DIR),
        check=True,
    )


def prepare_paths(
    participant: str,
    trial: int,
    lowpass_frequency: float,
    osim_file: Path,
) -> dict[str, Path]:
    participant_results = REFERENCE_DIR / "results" / participant / "gait"

    ik_path = (
        participant_results
        / "addB-ignore_phys"
        / "IK"
        / f"Trial{trial}.mot"
    )

    mot_path = (
        REFERENCE_DIR
        / "data"
        / participant
        / "gait"
        / f"Trial{trial}.mot"
    )

    personalized_osim = osim_file

    reference_sto = (
        participant_results
        / "ID_results"
        / f"Trial{trial}_HIT_body.sto"
    )

    participant_output_dir = BENCHMARK_DIR / participant
    participant_output_dir.mkdir(parents=True, exist_ok=True)

    writable_input_dir = participant_output_dir / f"Trial{trial}_inputs"
    writable_input_dir.mkdir(parents=True, exist_ok=True)

    writable_ik_path = writable_input_dir / f"Trial{trial}_ik.mot"
    writable_mot_path = writable_input_dir / f"Trial{trial}_grf.mot"

    shutil.copy2(ik_path, writable_ik_path)
    shutil.copy2(mot_path, writable_mot_path)

    suffix = (
        ""
        if lowpass_frequency == DEFAULT_LOWPASS_FREQUENCY
        else f"_f{lowpass_frequency:g}"
    )

    generated_sto = (
        participant_output_dir
        / f"Trial{trial}_mode2{suffix}.sto"
    )

    inverse_dynamics_script = (
        Path("/app/inverse_dynamics_benchmark.py")
    )

    source_id_setup = (
        REFERENCE_DIR / "results" / "prelim" / "id_setup.xml"
    )
    source_external_forces = (
        REFERENCE_DIR
        / "results"
        / "prelim"
        / "external_forces_settings.xml"
    )

    writable_id_setup = writable_input_dir / "id_setup.xml"
    writable_external_forces = (
        writable_input_dir / "external_forces_settings.xml"
    )

    shutil.copy2(source_id_setup, writable_id_setup)
    shutil.copy2(source_external_forces, writable_external_forces)

    return {
        "ik_path": writable_ik_path,
        "mot_path": writable_mot_path,
        "personalized_osim": personalized_osim,
        "reference_sto": reference_sto,
        "generated_sto": generated_sto,
        "inverse_dynamics_script": inverse_dynamics_script,
        "id_setup_file": writable_id_setup,
        "external_forces_file": writable_external_forces,
    }


def validate_inputs(paths: dict[str, Path]) -> None:
    require_file(OPENSIM_PYTHON, "OpenSim Python interpreter")
    require_file(
        paths["inverse_dynamics_script"],
        "Inverse-dynamics script",
    )
    require_file(paths["ik_path"], "Inverse-kinematics file")
    require_file(paths["mot_path"], "External-force motion file")
    require_file(
        paths["personalized_osim"],
        "Personalized HIT OpenSim model",
    )
    require_file(
        paths["id_setup_file"],
        "Writable inverse-dynamics setup XML",
    )
    require_file(
        paths["external_forces_file"],
        "Writable external-forces XML",
    )

    if not paths["reference_sto"].is_file():
        print(
            "Warning: reference result was not found:\n"
            f"{paths['reference_sto']}"
        )


def run_benchmark(
    participant: str,
    trial: int,
    lowpass_frequency: float,
    osim_file: Path,
) -> None:
    paths = prepare_paths(
        participant,
        trial,
        lowpass_frequency,
        osim_file,
    )
    validate_inputs(paths)

    print("=" * 72)
    print(f"Participant: {participant}")
    print(f"Trial:       {trial}")
    print(f"Model:       {paths['personalized_osim']}")
    print(f"Output:      {paths['generated_sto']}")
    print(f"Reference:   {paths['reference_sto']}")
    print("=" * 72)

    command = [
        OPENSIM_PYTHON,
        paths["inverse_dynamics_script"],
        f"--ik_path={paths['ik_path']}",
        f"--mot_path={paths['mot_path']}",
        f"--output_file={paths['generated_sto']}",
        f"--osim_file={paths['personalized_osim']}",
        f"--lowpass_f={lowpass_frequency}",
        f"--id_setup_file={paths['id_setup_file']}",
        f"--external_forces_file={paths['external_forces_file']}",
    ]

    run_command(command)

    require_file(
        paths["generated_sto"],
        "Generated inverse-dynamics result",
    )

    print("\nBenchmark completed successfully.")
    print(f"Generated: {paths['generated_sto']}")
    print(f"Reference: {paths['reference_sto']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--participant",
        default=DEFAULT_PARTICIPANT,
        choices=[f"P{i:02d}" for i in range(1, 7)],
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=1,
        choices=range(1, 7),
    )
    parser.add_argument(
        "--lowpass-f",
        type=float,
        default=DEFAULT_LOWPASS_FREQUENCY,
    )
    parser.add_argument(
        "--osim-file",
        type=Path,
        required=True,
        help="Personalized OpenSim model path inside the container.",
    )
    args = parser.parse_args()

    excluded_trials = {
        ("P01", 3),
        ("P01", 4),
        ("P01", 5),
        ("P01", 6),
        ("P06", 5),
    }

    if (args.participant, args.trial) in excluded_trials:
        raise ValueError(
            f"{args.participant} Trial {args.trial} is excluded from the benchmark."
        )

    run_benchmark(
        args.participant,
        args.trial,
        args.lowpass_f,
        args.osim_file,
    )


if __name__ == "__main__":
    main()
