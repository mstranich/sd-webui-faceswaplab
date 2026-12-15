import os
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime

DEFAULT_FACEFUSION_MODELS_DIR = (
    r"D:\pinokio\api\facefusion-pinokio.git\facefusion\.assets\models"
)

LANDMARKER_MODEL_FILES: Dict[str, str] = {
    "2dfan4": "2dfan4.onnx",
    "peppa_wutz": "peppa_wutz.onnx",
    "fan_68_5": "fan_68_5.onnx",
}


def resolve_landmarker_model_path(
    model_name: str, models_dir: Optional[str] = None
) -> str:
    """Resolve the ONNX path for a face landmarker model."""
    filename = LANDMARKER_MODEL_FILES[model_name]
    local_dir = os.path.join("models", "faceswaplab", "landmarkers")
    local_path = os.path.join(local_dir, filename)
    if os.path.isfile(local_path):
        return local_path

    ff_dir = models_dir or DEFAULT_FACEFUSION_MODELS_DIR
    ff_path = os.path.join(ff_dir, filename)
    if os.path.isfile(ff_path):
        return ff_path

    raise FileNotFoundError(
        f"Landmarker model '{filename}' not found in '{local_dir}' or '{ff_dir}'."
    )


@lru_cache(maxsize=8)
def _get_session(model_path: str) -> onnxruntime.InferenceSession:
    available = onnxruntime.get_available_providers()
    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
    ]
    if not providers:
        providers = available
    return onnxruntime.InferenceSession(model_path, providers=providers)


def _warp_face_by_bbox(
    frame: np.ndarray, bbox: np.ndarray, crop_size: Tuple[int, int] = (256, 256)
) -> Tuple[np.ndarray, np.ndarray]:
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    scale = 195.0 / max(w, h, 1.0)
    cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
    tx = crop_size[0] / 2.0 - cx * scale
    ty = crop_size[1] / 2.0 - cy * scale
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    crop = cv2.warpAffine(frame, M, crop_size, flags=cv2.INTER_AREA)
    return crop, M


def _run_2dfan4(
    crop: np.ndarray, M: np.ndarray, models_dir: Optional[str]
) -> Tuple[np.ndarray, float]:
    session = _get_session(resolve_landmarker_model_path("2dfan4", models_dir))
    inp = crop[:, :, ::-1].astype(np.float32) / 255.0
    inp = np.expand_dims(inp.transpose(2, 0, 1), axis=0)
    preds, heatmap = session.run(None, {session.get_inputs()[0].name: inp})
    lmk = preds[0].reshape(-1, 3)[:, :2] * 4.0
    lmk_img = cv2.transform(lmk[None, :, :].astype(np.float32), cv2.invertAffineTransform(M))[0]
    score = float(np.mean(np.amax(heatmap, axis=(2, 3))))
    return lmk_img.astype(np.float32), score


def _run_peppa_wutz(
    crop: np.ndarray, M: np.ndarray, models_dir: Optional[str]
) -> Tuple[np.ndarray, float]:
    session = _get_session(resolve_landmarker_model_path("peppa_wutz", models_dir))
    inp = crop[:, :, ::-1].astype(np.float32) / 255.0
    inp = (inp - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    inp = np.expand_dims(inp.transpose(2, 0, 1), axis=0)
    out = session.run(None, {session.get_inputs()[0].name: inp})[0][0]
    lmk = out.reshape(-1, 3)[:, :2] * 256.0
    lmk_img = cv2.transform(lmk[None, :, :].astype(np.float32), cv2.invertAffineTransform(M))[0]
    score = float(np.mean(np.clip(out.reshape(-1, 3)[:, 2], 0.0, 1.0)))
    return lmk_img.astype(np.float32), score


def detect_face_landmarks(
    vision_frame: np.ndarray,
    bbox: np.ndarray,
    model: str = "2dfan4",
    score_thresh: float = 0.5,
    models_dir: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """Detect 68-point facial landmarks for a bbox."""
    crop, M = _warp_face_by_bbox(vision_frame, bbox, (256, 256))
    candidates: List[Tuple[np.ndarray, float]] = []

    models = ["2dfan4", "peppa_wutz"] if model == "many" else [model]
    for m in models:
        try:
            if m == "2dfan4":
                candidates.append(_run_2dfan4(crop, M, models_dir))
            elif m == "peppa_wutz":
                candidates.append(_run_peppa_wutz(crop, M, models_dir))
        except FileNotFoundError:
            continue

    if not candidates:
        return None, 0.0
    best_lmk, best_score = max(candidates, key=lambda x: x[1])
    if best_score < score_thresh:
        return None, best_score
    return best_lmk, best_score


def convert_landmark_68_to_5(
    landmark_68: np.ndarray, models_dir: Optional[str] = None
) -> np.ndarray:
    """Convert 68-point landmarks to 5-point landmarks (left eye, right eye, nose, left mouth, right mouth)."""
    return np.array(
        [
            np.mean(landmark_68[36:42], axis=0),
            np.mean(landmark_68[42:48], axis=0),
            landmark_68[30],
            landmark_68[48],
            landmark_68[54],
        ],
        dtype=np.float32,
    )
