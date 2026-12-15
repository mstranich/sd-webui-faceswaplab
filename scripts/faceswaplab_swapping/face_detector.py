import os
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime

DEFAULT_FACEFUSION_MODELS_DIR = (
    r"D:\pinokio\api\facefusion-pinokio.git\facefusion\.assets\models"
)

DETECTOR_MODEL_FILES: Dict[str, str] = {
    "yolo_face": "yoloface_8n.onnx",
    "retinaface": "retinaface_10g.onnx",
    "scrfd": "scrfd_2.5g.onnx",
    "yunet": "yunet_2023_mar.onnx",
}

DETECTOR_SIZES: List[str] = [
    "160x160",
    "320x320",
    "480x480",
    "512x512",
    "640x640",
    "768x768",
    "960x960",
    "1024x1024",
]


def resolve_detector_model_path(
    model_name: str, models_dir: Optional[str] = None
) -> str:
    """Resolve the ONNX path for a face detector model."""
    filename = DETECTOR_MODEL_FILES[model_name]
    local_dir = os.path.join("models", "faceswaplab", "detectors")
    local_path = os.path.join(local_dir, filename)
    if os.path.isfile(local_path):
        return local_path

    ff_dir = models_dir or DEFAULT_FACEFUSION_MODELS_DIR
    ff_path = os.path.join(ff_dir, filename)
    if os.path.isfile(ff_path):
        return ff_path

    raise FileNotFoundError(
        f"Detector model '{filename}' not found in '{local_dir}' or '{ff_dir}'."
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


def _unpack_size(size_str: str) -> Tuple[int, int]:
    w_str, h_str = size_str.lower().split("x")
    return int(w_str), int(h_str)


def _resize_pad(
    frame: np.ndarray, target_size: Tuple[int, int]
) -> Tuple[np.ndarray, float, float]:
    h, w = frame.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, w / nw, h / nh


def _nms(bboxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> List[int]:
    if len(bboxes) == 0:
        return []
    x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _detect_yolo(
    frame: np.ndarray, score_thresh: float, models_dir: Optional[str]
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    session = _get_session(resolve_detector_model_path("yolo_face", models_dir))
    canvas, rw, rh = _resize_pad(frame, (640, 640))
    inp = canvas[:, :, ::-1].astype(np.float32) / 255.0
    inp = np.expand_dims(inp.transpose(2, 0, 1), axis=0)
    pred = session.run(None, {session.get_inputs()[0].name: inp})[0]
    pred = np.squeeze(pred).T
    scores = pred[:, 4]
    keep = scores >= score_thresh
    pred = pred[keep]
    scores = scores[keep]
    if len(pred) == 0:
        return [], [], []

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    bboxes = np.stack(
        [(cx - w / 2) * rw, (cy - h / 2) * rh, (cx + w / 2) * rw, (cy + h / 2) * rh],
        axis=-1,
    ).astype(np.float32)
    kps_raw = pred[:, 5:].reshape(-1, 5, 3)[:, :, :2]
    kps = np.stack([kps_raw[:, :, 0] * rw, kps_raw[:, :, 1] * rh], axis=-1).astype(
        np.float32
    )
    return list(bboxes), list(kps), [float(s) for s in scores]


def _detect_retina_or_scrfd(
    model_name: str,
    frame: np.ndarray,
    size_str: str,
    score_thresh: float,
    models_dir: Optional[str],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    session = _get_session(resolve_detector_model_path(model_name, models_dir))
    tw, th = _unpack_size(size_str)
    canvas, rw, rh = _resize_pad(frame, (tw, th))
    inp = (canvas[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
    inp = np.expand_dims(inp.transpose(2, 0, 1), axis=0)
    detections = session.run(None, {session.get_inputs()[0].name: inp})

    strides = [8, 16, 32]
    num_anchors = 2
    bboxes_all, kps_all, scores_all = [], [], []
    for idx, stride in enumerate(strides):
        s = detections[idx].reshape(-1)
        b = detections[idx + 3].reshape(-1, 4) * stride
        k = detections[idx + 6].reshape(-1, 10) * stride
        fh, fw = th // stride, tw // stride
        yv, xv = np.mgrid[:fh, :fw]
        centers = np.stack((xv, yv), axis=-1).reshape(-1, 2) * stride
        centers = np.repeat(centers, num_anchors, axis=0).astype(np.float32)

        keep = s >= score_thresh
        if not np.any(keep):
            continue
        bboxes = _distance2bbox(centers[keep], b[keep])
        bboxes[:, [0, 2]] *= rw
        bboxes[:, [1, 3]] *= rh
        kps = _distance2kps(centers[keep], k[keep])
        kps[:, :, 0] *= rw
        kps[:, :, 1] *= rh
        bboxes_all.append(bboxes.astype(np.float32))
        kps_all.append(kps.astype(np.float32))
        scores_all.extend([float(v) for v in s[keep]])

    if not bboxes_all:
        return [], [], []
    return (
        list(np.concatenate(bboxes_all, axis=0)),
        list(np.concatenate(kps_all, axis=0)),
        scores_all,
    )


def _detect_yunet(
    frame: np.ndarray, size_str: str, score_thresh: float, models_dir: Optional[str]
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    session = _get_session(resolve_detector_model_path("yunet", models_dir))
    tw, th = _unpack_size(size_str)
    canvas, rw, rh = _resize_pad(frame, (tw, th))
    inp = np.expand_dims(canvas.astype(np.float32).transpose(2, 0, 1), axis=0)
    detections = session.run(None, {session.get_inputs()[0].name: inp})

    strides = [8, 16, 32]
    bboxes_all, kps_all, scores_all = [], [], []
    for idx, stride in enumerate(strides):
        cls = detections[idx].reshape(-1)
        obj = detections[idx + 3].reshape(-1)
        bbox_raw = detections[idx + 6].reshape(-1, 4)
        kps_raw = detections[idx + 9].reshape(-1, 10)
        s = np.sqrt(np.clip(cls * obj, 0.0, 1.0))
        keep = s >= score_thresh
        if not np.any(keep):
            continue

        fh, fw = th // stride, tw // stride
        yv, xv = np.mgrid[:fh, :fw]
        centers = (np.stack((xv, yv), axis=-1).reshape(-1, 2) * stride).astype(
            np.float32
        )
        c = centers[keep]
        b = bbox_raw[keep]
        cx = c[:, 0] + b[:, 0] * stride
        cy = c[:, 1] + b[:, 1] * stride
        bw = np.exp(b[:, 2]) * stride
        bh = np.exp(b[:, 3]) * stride
        bboxes = np.stack(
            [(cx - bw / 2) * rw, (cy - bh / 2) * rh, (cx + bw / 2) * rw, (cy + bh / 2) * rh],
            axis=-1,
        ).astype(np.float32)

        kr = kps_raw[keep].reshape(-1, 5, 2)
        kps = np.stack(
            [(c[:, 0:1] + kr[:, :, 0] * stride) * rw, (c[:, 1:2] + kr[:, :, 1] * stride) * rh],
            axis=-1,
        ).astype(np.float32)
        bboxes_all.append(bboxes)
        kps_all.append(kps)
        scores_all.extend([float(v) for v in s[keep]])

    if not bboxes_all:
        return [], [], []
    return (
        list(np.concatenate(bboxes_all, axis=0)),
        list(np.concatenate(kps_all, axis=0)),
        scores_all,
    )


def _rotate_frame_and_back(
    frame: np.ndarray, angle: int
) -> Tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE), w, h
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180), w, h
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE), w, h
    return frame, w, h


def _unrotate_coords(
    bboxes: List[np.ndarray], kps_list: List[np.ndarray], angle: int, orig_w: int, orig_h: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    if angle == 0 or not bboxes:
        return bboxes, kps_list
    out_b, out_k = [], []
    for b, k in zip(bboxes, kps_list):
        pts = np.array([[b[0], b[1]], [b[2], b[3]]], dtype=np.float32)
        if angle == 90:
            pts_u = np.stack([pts[:, 1], orig_h - pts[:, 0]], axis=-1)
            k_u = np.stack([k[:, 1], orig_h - k[:, 0]], axis=-1)
        elif angle == 180:
            pts_u = np.stack([orig_w - pts[:, 0], orig_h - pts[:, 1]], axis=-1)
            k_u = np.stack([orig_w - k[:, 0], orig_h - k[:, 1]], axis=-1)
        else:  # 270
            pts_u = np.stack([orig_w - pts[:, 1], pts[:, 0]], axis=-1)
            k_u = np.stack([orig_w - k[:, 1], k[:, 0]], axis=-1)
        x1, y1 = np.min(pts_u[:, 0]), np.min(pts_u[:, 1])
        x2, y2 = np.max(pts_u[:, 0]), np.max(pts_u[:, 1])
        out_b.append(np.array([x1, y1, x2, y2], dtype=np.float32))
        out_k.append(k_u.astype(np.float32))
    return out_b, out_k


def detect_faces(
    vision_frame: np.ndarray,
    model: str = "yolo_face",
    size: str = "640x640",
    score: float = 0.5,
    angles: Sequence[int] = (0,),
    models_dir: Optional[str] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Detect faces using FaceFusion ONNX detectors with multi-angle and NMS support."""
    models = ["retinaface", "scrfd", "yolo_face"] if model == "many" else [model]
    all_bboxes: List[np.ndarray] = []
    all_kps: List[np.ndarray] = []
    all_scores: List[float] = []

    for angle in angles or (0,):
        rot_frame, orig_w, orig_h = _rotate_frame_and_back(vision_frame, int(angle))
        for m in models:
            if m == "yolo_face":
                b, k, s = _detect_yolo(rot_frame, score, models_dir)
            elif m in ("retinaface", "scrfd"):
                b, k, s = _detect_retina_or_scrfd(m, rot_frame, size, score, models_dir)
            elif m == "yunet":
                b, k, s = _detect_yunet(rot_frame, size, score, models_dir)
            else:
                continue
            b, k = _unrotate_coords(b, k, int(angle), orig_w, orig_h)
            all_bboxes.extend(b)
            all_kps.extend(k)
            all_scores.extend(s)

    if not all_bboxes:
        return [], [], []

    keep = _nms(np.stack(all_bboxes, axis=0), np.array(all_scores, dtype=np.float32))
    return (
        [all_bboxes[i] for i in keep],
        [all_kps[i] for i in keep],
        [all_scores[i] for i in keep],
    )
