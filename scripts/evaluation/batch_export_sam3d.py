import argparse
import csv
import time
from pathlib import Path
import sys

# Allow this script to be executed directly from tools/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator
from tools.vis_utils import visualize_sample_together


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def save_preview(image_path, outputs, faces, output_path):
    img = cv2.imread(str(image_path))

    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    preview = visualize_sample_together(
        img,
        outputs,
        faces,
    ).astype(np.uint8)

    # Web/evaluation preview only.
    max_width = 1600

    if preview.shape[1] > max_width:
        scale = max_width / preview.shape[1]

        preview = cv2.resize(
            preview,
            (
                max_width,
                int(preview.shape[0] * scale),
            ),
            interpolation=cv2.INTER_AREA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(output_path),
        preview,
        [cv2.IMWRITE_PNG_COMPRESSION, 6],
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mhr", required=True)

    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Load SAM3D once
    # --------------------------------------------------------

    print("\nLoading SAM3D...")

    init_start = time.perf_counter()

    model, model_cfg = load_sam_3d_body(
        args.checkpoint,
        device=device,
        mhr_path=args.mhr,
    )

    detector = HumanDetector(
        name="vitdet",
        device=device,
        path="",
    )

    fov_estimator = FOVEstimator(
        name="moge2",
        device=device,
        path="",
    )

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=detector,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    init_time = time.perf_counter() - init_start

    print(f"SAM3D initialization: {init_time:.2f} sec")

    required = [
        "mhr_model_params",
        "shape_params",
        "expr_params",
        "pred_vertices",
        "pred_cam_t",
    ]

    diagnostics = [
        "global_rot",
        "body_pose_params",
        "scale_params",
        "pred_keypoints_3d",
    ]

    timing_rows = []

    participant_dirs = sorted(
        d for d in input_root.iterdir()
        if d.is_dir() and d.name.startswith("P")
    )

    print("\nParticipants:", len(participant_dirs))

    # --------------------------------------------------------
    # Process all participants / views
    # --------------------------------------------------------

    for participant_dir in participant_dirs:

        participant = participant_dir.name

        images = sorted(
            f for f in participant_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(
            f"\n=== {participant}: {len(images)} images ==="
        )

        for image_path in images:

            stem = image_path.stem

            result_dir = (
                output_root
                / participant
                / stem
            )

            result_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            npz_path = (
                result_dir
                / "sam3d_output.npz"
            )

            preview_path = (
                result_dir
                / "sam3d_preview.png"
            )

            print(f"\n{participant} / {image_path.name}")

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start = time.perf_counter()

            outputs = estimator.process_one_image(
                str(image_path)
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            inference_time = time.perf_counter() - start

            if len(outputs) == 0:
                print("  ERROR: no person detected")

                timing_rows.append(
                    {
                        "participant": participant,
                        "image": image_path.name,
                        "people_detected": 0,
                        "inference_seconds": inference_time,
                        "status": "no_person",
                    }
                )

                continue

            print("  People detected:", len(outputs))

            # Current protocol = one target participant.
            # Choose the largest detected person so background people
            # do not become the reconstruction target.
            def bbox_area(person):
                bbox = np.asarray(person["bbox"]).reshape(-1)
                if bbox.size < 4:
                    return -1.0

                width = max(0.0, float(bbox[2] - bbox[0]))
                height = max(0.0, float(bbox[3] - bbox[1]))
                return width * height

            selected_index = max(
                range(len(outputs)),
                key=lambda i: bbox_area(outputs[i]),
            )

            out = outputs[selected_index]
            selected_outputs = [out]

            print(
                "  Selected person:",
                selected_index,
                "bbox area:",
                round(bbox_area(out), 2),
            )

            missing = [
                key for key in required
                if key not in out
            ]

            if missing:
                raise RuntimeError(
                    f"{image_path}: missing outputs {missing}"
                )

            save_data = {
                key: np.asarray(out[key])
                for key in required
            }

            for key in diagnostics:
                if key in out and out[key] is not None:
                    save_data[key] = np.asarray(out[key])

            np.savez_compressed(
                npz_path,
                **save_data,
            )

            save_preview(
                image_path,
                selected_outputs,
                estimator.faces,
                preview_path,
            )

            print(
                f"  Inference: {inference_time:.2f} sec"
            )
            print("  Saved:", npz_path)
            print("  Preview:", preview_path)

            timing_rows.append(
                {
                    "participant": participant,
                    "image": image_path.name,
                    "people_detected": len(outputs),
                    "inference_seconds": inference_time,
                    "status": "ok",
                }
            )

    # --------------------------------------------------------
    # Timing report
    # --------------------------------------------------------

    timing_file = output_root / "sam3d_timings.csv"

    with timing_file.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "participant",
                "image",
                "people_detected",
                "inference_seconds",
                "status",
            ],
        )

        writer.writeheader()
        writer.writerows(timing_rows)

    print("\n===================================")
    print("Batch SAM3D completed")
    print("Initialization:", f"{init_time:.2f} sec")
    print("Timing CSV:", timing_file)
    print("===================================")


if __name__ == "__main__":
    main()
