import os
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime

DEFAULT_FACEFUSION_MODELS_DIR = (
    r"D:\pinokio\api\facefusion-pinokio.git\facefusion\.assets\models"
)

FACE_MASK_AREA_SET: Dict[str, List[int]] = {
    "upper-face": [0, 1, 2, 31, 32, 33, 34, 35, 14, 15, 16, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17],
    "lower-face": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 34, 33, 32, 31],
    "mouth": [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67],
}

FACE_MASK_REGION_SET: Dict[str, int] = {
    "skin": 1,
    "left-eyebrow": 2,
    "right-eyebrow": 3,
    "left-eye": 4,
    "right-eye": 5,
    "glasses": 6,
    "nose": 10,
    "mouth": 11,
    "upper-lip": 12,
    "lower-lip": 13,
}

_MODEL_SIZES: Dict[str, Tuple[int, int]] = {
    "xseg_1": (256, 256),
    "xseg_2": (256, 256),
    "xseg_3": (256, 256),
    "bisenet_resnet_18": (512, 512),
    "bisenet_resnet_34": (512, 512),
}


def resolve_mask_model_path(
    model_name: str, models_dir: Optional[str] = None
) -> str:
    """Resolve the ONNX path for a FaceFusion mask model."""
    filename = f"{model_name}.onnx"
    local_masks_dir = os.path.join("models", "faceswaplab", "masks")
    local_path = os.path.join(local_masks_dir, filename)
    if os.path.isfile(local_path):
        return local_path

    ff_dir = models_dir or DEFAULT_FACEFUSION_MODELS_DIR
    ff_path = os.path.join(ff_dir, filename)
    if os.path.isfile(ff_path):
        return ff_path

    raise FileNotFoundError(
        f"Mask model '{filename}' not found in '{local_masks_dir}' or '{ff_dir}'."
    )


@lru_cache(maxsize=8)
def _get_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Load and cache an ONNX Runtime InferenceSession."""
    available = onnxruntime.get_available_providers()
    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
    ]
    if not providers:
        providers = available
    return onnxruntime.InferenceSession(model_path, providers=providers)


def create_box_mask(
    crop_vision_frame: np.ndarray,
    face_mask_blur: float = 0.3,
    face_mask_padding: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> np.ndarray:
    """Create a soft rectangular box mask (float32 in [0, 1])."""
    h, w = crop_vision_frame.shape[:2]
    blur_amount = int(w * 0.5 * face_mask_blur)
    blur_area = max(blur_amount // 2, 1)
    box_mask = np.ones((h, w), dtype=np.float32)
    top, right, bottom, left = face_mask_padding
    box_mask[: max(blur_area, int(h * top / 100)), :] = 0
    box_mask[-max(blur_area, int(h * bottom / 100)) :, :] = 0
    box_mask[:, : max(blur_area, int(w * left / 100))] = 0
    box_mask[:, -max(blur_area, int(w * right / 100)) :] = 0

    if blur_amount > 0:
        box_mask = cv2.GaussianBlur(box_mask, (0, 0), blur_amount * 0.25)
    return box_mask


def create_occlusion_mask(
    crop_vision_frame: np.ndarray,
    model_name: str = "xseg_3",
    models_dir: Optional[str] = None,
) -> np.ndarray:
    """Create an occlusion mask using XSeg ONNX model(s) (float32 in [0, 1])."""
    model_names = ["xseg_1", "xseg_2", "xseg_3"] if model_name == "many" else [model_name]
    temp_masks: List[np.ndarray] = []
    h, w = crop_vision_frame.shape[:2]

    for name in model_names:
        model_size = _MODEL_SIZES.get(name, (256, 256))
        model_path = resolve_mask_model_path(name, models_dir)
        session = _get_onnx_session(model_path)
        input_name = session.get_inputs()[0].name

        prep = cv2.resize(crop_vision_frame, model_size)
        prep = np.expand_dims(prep, axis=0).astype(np.float32) / 255.0
        out = session.run(None, {input_name: prep})[0][0]
        mask = out.transpose(0, 1, 2).clip(0, 1).astype(np.float32)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask = cv2.resize(mask, (w, h))
        temp_masks.append(mask)

    occlusion_mask = np.minimum.reduce(temp_masks)
    occlusion_mask = (
        cv2.GaussianBlur(occlusion_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5
    ) * 2
    return occlusion_mask.astype(np.float32)


def create_area_mask(
    crop_vision_frame: np.ndarray,
    face_landmark_68: np.ndarray,
    face_mask_areas: Sequence[str],
) -> np.ndarray:
    """Create a convex-hull area mask from 68-point landmarks (float32 in [0, 1])."""
    h, w = crop_vision_frame.shape[:2]
    landmark_points: List[int] = []
    for area in face_mask_areas:
        if area in FACE_MASK_AREA_SET:
            landmark_points.extend(FACE_MASK_AREA_SET[area])
    if not landmark_points:
        return np.zeros((h, w), dtype=np.float32)

    convex_hull = cv2.convexHull(face_landmark_68[landmark_points].astype(np.int32))
    area_mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillConvexPoly(area_mask, convex_hull, 1.0)
    area_mask = (
        cv2.GaussianBlur(area_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5
    ) * 2
    return area_mask.astype(np.float32)


def create_region_mask(
    crop_vision_frame: np.ndarray,
    face_mask_regions: Sequence[str],
    model_name: str = "bisenet_resnet_34",
    models_dir: Optional[str] = None,
) -> np.ndarray:
    """Create a semantic region mask using BiSeNet ONNX (float32 in [0, 1])."""
    model_size = _MODEL_SIZES.get(model_name, (512, 512))
    model_path = resolve_mask_model_path(model_name, models_dir)
    session = _get_onnx_session(model_path)
    input_name = session.get_inputs()[0].name
    h, w = crop_vision_frame.shape[:2]

    prep = cv2.resize(crop_vision_frame, model_size)
    prep = prep[:, :, ::-1].astype(np.float32) / 255.0
    prep = (prep - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    prep = np.expand_dims(prep, axis=0).transpose(0, 3, 1, 2)

    out = session.run(None, {input_name: prep})[0][0]
    region_ids = [
        FACE_MASK_REGION_SET[r] for r in face_mask_regions if r in FACE_MASK_REGION_SET
    ]
    region_mask = np.isin(out.argmax(axis=0), region_ids).astype(np.float32)
    region_mask = cv2.resize(region_mask, (w, h))
    region_mask = (
        cv2.GaussianBlur(region_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5
    ) * 2
    return region_mask.astype(np.float32)


def create_combined_mask(
    crop_vision_frame: np.ndarray,
    mask_types: Sequence[str],
    occluder_model: str = "xseg_3",
    parser_model: str = "bisenet_resnet_34",
    mask_blur: float = 0.3,
    mask_padding: Tuple[int, int, int, int] = (0, 0, 0, 0),
    mask_regions: Optional[Sequence[str]] = None,
    mask_areas: Optional[Sequence[str]] = None,
    face_landmark_68: Optional[np.ndarray] = None,
    models_dir: Optional[str] = None,
) -> np.ndarray:
    """Combine selected face masks and return a uint8 [0..255] mask."""
    masks: List[np.ndarray] = []

    if "box" in mask_types:
        masks.append(
            create_box_mask(
                crop_vision_frame,
                face_mask_blur=mask_blur,
                face_mask_padding=mask_padding,
            )
        )
    if "occlusion" in mask_types:
        masks.append(
            create_occlusion_mask(
                crop_vision_frame,
                model_name=occluder_model,
                models_dir=models_dir,
            )
        )
    if "area" in mask_types and face_landmark_68 is not None:
        areas = (
            mask_areas
            if mask_areas is not None
            else list(FACE_MASK_AREA_SET.keys())
        )
        masks.append(
            create_area_mask(
                crop_vision_frame,
                face_landmark_68=face_landmark_68,
                face_mask_areas=areas,
            )
        )
    if "region" in mask_types:
        regions = (
            mask_regions
            if mask_regions is not None
            else list(FACE_MASK_REGION_SET.keys())
        )
        masks.append(
            create_region_mask(
                crop_vision_frame,
                face_mask_regions=regions,
                model_name=parser_model,
                models_dir=models_dir,
            )
        )

    if not masks:
        masks.append(create_box_mask(crop_vision_frame, face_mask_blur=mask_blur))

    combined = np.minimum.reduce(masks)
    return (combined * 255.0).clip(0, 255).astype(np.uint8)
