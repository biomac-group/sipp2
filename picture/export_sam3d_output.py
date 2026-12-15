import argparse
import gc
from pathlib import Path
import sys
import time

import os

# Use the TorchScript MHR model that ships with the checkpoint
# (assets/mhr_model.pt), the one SAM 3D Body was trained with. Without this,
# SAM 3D Body switches to rebuilding MHR from the PyMomentum source assets
# whenever PyMomentum is installed, which it is in this image for the
# MHR -> SMPL conversion. Any value disables that path.
os.environ.setdefault("MOMENTUM_ENABLED", "0")

# SAM 3D Body is cloned into the picture image (see Dockerfile).
SAM3D_ROOT = Path(os.environ.get("SAM3D_ROOT", "/opt/sam-3d-body"))
if str(SAM3D_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3D_ROOT))

import cv2
import numpy as np
import torch

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.data.utils.io import load_image
from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator
from tools.vis_utils import visualize_sample_together


MOGE_REPO = "microsoft/moge-2-vitl-normal"


def step(frac: float, text: str) -> None:
    """Progress marker; picture/service.py forwards it to the job timeline."""
    print(f"SIPP_STEP|{frac:.2f}|{text}", flush=True)


def free_gpu_memory() -> None:
    """Return the memory of models that are no longer referenced to the GPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_people(image_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    """Person boxes (N x 4), from the detector SAM 3D Body uses by default."""
    detector = HumanDetector(name="vitdet", device=device, path="")
    # Same settings as SAM3DBodyEstimator.process_one_image.
    return detector.run_human_detection(
        image_bgr,
        det_cat_id=0,
        bbox_thr=0.5,
        nms_thr=0.3,
        default_to_full_image=False,
    )


def estimate_camera(image_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Camera intrinsics (1 x 3 x 3), from the depth model."""
    fov_estimator = FOVEstimator(
        name="moge2",
        device=device,
        # SAM 3D Body defaults to Ruicheng/moge-2-vitl-normal, whose weights moved
        # to microsoft/moge-2-vitl-normal on 2026-12-11 (same file).
        path=MOGE_REPO,
    )
    return fov_estimator.get_cam_intrinsics(image_rgb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mhr", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    t0 = time.perf_counter()

    # The three models run one after the other, and each is released before the
    # next is loaded. Holding all of them at once needs about 12 GB of GPU
    # memory; like this, the step fits on an 8 GB GPU.
    image_bgr = load_image(args.image, backend="cv2", image_format="bgr")

    step(0.05, "Detecting the person in the photo")
    boxes = detect_people(image_bgr, device)
    free_gpu_memory()
    print("Found boxes:", boxes)

    if len(boxes) == 0:
        raise RuntimeError("SAM3D detected no person.")

    step(0.18, "Estimating the camera from the photo")
    cam_int = estimate_camera(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), device)
    free_gpu_memory()

    step(0.28, "Loading SAM 3D Body")
    model, model_cfg = load_sam_3d_body(
        args.checkpoint,
        device=device,
        mhr_path=args.mhr,
    )

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=None,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t1 = time.perf_counter()

    step(0.42, "Reconstructing the 3D body (SAM 3D Body)")
    outputs = estimator.process_one_image(args.image, bboxes=boxes, cam_int=cam_int)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t2 = time.perf_counter()

    if len(outputs) == 0:
        raise RuntimeError("SAM3D detected no person.")

    print("People detected:", len(outputs))

    # Select the dominant/foreground person.
    # This avoids accidentally choosing a smaller person in the background.
    def bbox_area(person):
        bbox = np.asarray(person["bbox"]).reshape(-1)
        if bbox.size < 4:
            return -1.0

        width = max(0.0, float(bbox[2] - bbox[0]))
        height = max(0.0, float(bbox[3] - bbox[1]))
        return width * height

    step(0.50, "Selecting the foreground person")
    selected_index = max(
        range(len(outputs)),
        key=lambda i: bbox_area(outputs[i]),
    )

    out = outputs[selected_index]
    selected_outputs = [out]

    print(
        "Selected person:",
        selected_index,
        "bbox area:",
        round(bbox_area(out), 2),
    )

    required = [
        "mhr_model_params",
        "shape_params",
        "expr_params",
        "pred_vertices",
        "pred_cam_t",
    ]

    missing = [key for key in required if key not in out]
    if missing:
        raise RuntimeError(f"Missing SAM3D outputs: {missing}")

    save_data = {
        key: np.asarray(out[key])
        for key in required
    }

    # Extra outputs kept for diagnostics.
    for key in [
        "global_rot",
        "body_pose_params",
        "scale_params",
        "pred_keypoints_3d",
    ]:
        if key in out and out[key] is not None:
            save_data[key] = np.asarray(out[key])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_path, **save_data)

    print("Saved:", output_path)
    print("Keys:")
    for key, value in save_data.items():
        print(f"  {key}: {value.shape}")

    if args.preview:
        step(0.55, "Rendering the reconstruction preview")
        img = cv2.imread(args.image)
        if img is None:
            raise RuntimeError(f"Could not read image for preview: {args.image}")

        preview = visualize_sample_together(
            img,
            selected_outputs,
            estimator.faces,
        )

        preview_path = Path(args.preview)
        preview_path.parent.mkdir(parents=True, exist_ok=True)

        preview = preview.astype(np.uint8)

        # Web preview only: keep the scientific SAM3D outputs unchanged,
        # but avoid sending an extremely large rendered image to the UI.
        max_width = 1600

        if preview.shape[1] > max_width:
            scale = max_width / preview.shape[1]
            new_size = (
                max_width,
                int(preview.shape[0] * scale),
            )

            preview = cv2.resize(
                preview,
                new_size,
                interpolation=cv2.INTER_AREA,
            )

        ok = cv2.imwrite(
            str(preview_path),
            preview,
            [cv2.IMWRITE_PNG_COMPRESSION, 6],
        )

        if not ok:
            raise RuntimeError(
                f"Failed to save SAM3D preview: {preview_path}"
            )

        print("SAM3D preview:", preview_path)

    print(f"Detector, camera, loading: {t1 - t0:.2f} sec")
    print(f"SAM3D inference:      {t2 - t1:.2f} sec")
    print(f"Total:                {t2 - t0:.2f} sec")


if __name__ == "__main__":
    main()
