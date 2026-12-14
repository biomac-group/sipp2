from pathlib import Path
import importlib.util
import subprocess
import sys

import pandas as pd


ROOT = Path("/data/mrigait_empkins")
OUTPUT_DIR = Path("/data/jobs/mrigait_web_benchmark")

PARTICIPANTS = [
    "P01",
    "P02",
    "P03",
    "P04",
    "P05",
    "P06",
]


def load_submission_benchmark():
    """Load the MRIgait benchmark implementation from the paper submission tag."""

    if not ROOT.exists():
        raise FileNotFoundError(
            f"MRIgait repository not found: {ROOT}"
        )

    code = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "show",
            "PlosCompBiol-Submission:"
            "src/mrigait_benchmark/mrigait_benchmark.py",
        ],
        text=True,
    )

    module_path = Path(
        "/tmp/mrigait_benchmark_submission.py"
    )
    module_path.write_text(code)

    sys.path.insert(0, str(ROOT))

    spec = importlib.util.spec_from_file_location(
        "mrigait_submission",
        module_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load MRIgait benchmark module"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def get_models(participant: str):
    """Return MRI ground truth and evaluated OpenSim models."""

    gt = (
        ROOT
        / "results"
        / participant
        / "MRI"
        / "osim_models"
        / "mri2.osim"
    )

    models = {
        "Generic OpenSim (Scaled Baseline)": (
            ROOT
            / "results"
            / participant
            / "gait"
            / "addB-ignore_phys"
            / "Models"
            / "match_markers_but_ignore_physics.osim"
        ),
        "SIPP + HIT (Reference)": (
            ROOT
            / "results"
            / participant
            / "bodyhull"
            / "osim_models"
            / "HIT_body_w_skel.osim"
        ),
        "SMPL + HIT": Path(
            f"/data/jobs/eval_{participant.lower()}_smpl/"
            "outputs/personalized_model.osim"
        ),
        "Picture (Front) + SAM3D + HIT": Path(
            f"/data/jobs/eval_{participant.lower()}_front/"
            "outputs/personalized_model.osim"
        ),
        "Picture (Front) + SAM3D + SOMA": (
            Path(__file__).resolve().parents[3]
            / "scripts"
            / "evaluation"
            / "soma"
            / "results"
            / "sam3d_front_soma"
            / participant
            / "personalized_model.osim"
        ),

        "Pictures (Front + Back Oblique) + SAM3D + HIT": Path(
            f"/data/jobs/eval_{participant.lower()}_"
            "mv2_front_back_oblique/"
            "outputs/personalized_model.osim"
        ),
    }

    return gt, models


def main():
    benchmark = load_submission_benchmark()

    rows = []

    for participant in PARTICIPANTS:
        gt, models = get_models(participant)

        if not gt.exists():
            raise FileNotFoundError(
                f"Missing MRI ground truth: {gt}"
            )

        print()
        print("=" * 70)
        print(participant)
        print("=" * 70)

        for model_name, model_path in models.items():
            if not model_path.exists():
                print(
                    f"SKIP {model_name}: "
                    f"model not found at {model_path}"
                )
                continue

            print(f"Running {model_name}")

            result = benchmark.main(
                gt_model=str(gt),
                model2=str(model_path),
                trajectory_files=[],
                verbose=False,
                return_not_kinetic=True,
            )

            row = result.iloc[0]

            rows.append(
                {
                    "Participant": participant,
                    "Model": model_name,
                    "M_MAD_g":
                        float(row["mass"]) * 1000.0,
                    "CoM_MAD_cm":
                        float(row["mass_center"]) * 100.0,
                    "I_MAD_kgm2":
                        float(row["inertia"]),
                    "M_MRD_percent":
                        float(row["rel_mass"]) * 100.0,
                    "CoM_MRD_percent":
                        float(
                            row["rel_mass_center"]
                        ) * 100.0,
                    "I_MRD_percent":
                        float(
                            row["rel_inertia"]
                        ) * 100.0,
                }
            )

    df = pd.DataFrame(rows)

    print()
    print("=" * 90)
    print("PARTICIPANT RESULTS")
    print("=" * 90)
    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    metrics = [
        "M_MAD_g",
        "CoM_MAD_cm",
        "I_MAD_kgm2",
        "M_MRD_percent",
        "CoM_MRD_percent",
        "I_MRD_percent",
    ]

    summary_rows = []

    print()
    print("=" * 90)
    print("MEAN ± SD")
    print("=" * 90)

    model_order = [
        "Generic OpenSim (Scaled Baseline)",
        "SIPP + HIT (Reference)",
        "SMPL + HIT",
        "Picture (Front) + SAM3D + HIT",
        "Picture (Front) + SAM3D + SOMA",
        "Pictures (Front + Back Oblique) + SAM3D + HIT",
    ]

    for model_name in model_order:
        model_df = df[df["Model"] == model_name]

        summary_row = {
            "Model": model_name,
            "N": len(model_df),
        }

        print()
        print(f"{model_name} (n={len(model_df)})")
        print("-" * 60)

        for metric in metrics:
            mean = model_df[metric].mean()
            sd = model_df[metric].std()

            summary_row[f"{metric}_mean"] = mean
            summary_row[f"{metric}_sd"] = sd

            print(
                f"{metric:20s}: "
                f"{mean:.4f} ± {sd:.4f}"
            )

        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    participant_csv = (
        OUTPUT_DIR
        / "participant_results.csv"
    )

    summary_csv = (
        OUTPUT_DIR
        / "summary_results.csv"
    )

    df.to_csv(
        participant_csv,
        index=False,
    )

    summary_df.to_csv(
        summary_csv,
        index=False,
    )

    print()
    print("=" * 90)
    print("SAVED")
    print("=" * 90)
    print(participant_csv)
    print(summary_csv)


if __name__ == "__main__":
    main()
