from typing import Any, List, Optional

import numpy as np

FACE_SELECTOR_MODES: List[str] = ["one", "many", "reference"]
FACE_SELECTOR_ORDERS: List[str] = [
    "left-right",
    "right-left",
    "top-bottom",
    "bottom-top",
    "small-large",
    "large-small",
    "best-worst",
    "worst-best",
]
FACE_SELECTOR_GENDERS: List[str] = ["none", "female", "male"]


def _face_area(face: Any) -> float:
    b = face.bbox
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def sort_faces_by_order(faces: List[Any], order: str) -> List[Any]:
    if not faces:
        return faces
    if order == "left-right":
        return sorted(faces, key=lambda f: float(f.bbox[0]))
    if order == "right-left":
        return sorted(faces, key=lambda f: float(f.bbox[0]), reverse=True)
    if order == "top-bottom":
        return sorted(faces, key=lambda f: float(f.bbox[1]))
    if order == "bottom-top":
        return sorted(faces, key=lambda f: float(f.bbox[1]), reverse=True)
    if order == "small-large":
        return sorted(faces, key=_face_area)
    if order == "large-small":
        return sorted(faces, key=_face_area, reverse=True)
    if order == "best-worst":
        return sorted(faces, key=lambda f: float(getattr(f, "det_score", 0.0)), reverse=True)
    if order == "worst-best":
        return sorted(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
    return faces


def _cosine_distance(emb1: np.ndarray, emb2: np.ndarray) -> float:
    e1 = emb1.reshape(-1)
    e2 = emb2.reshape(-1)
    denom = (np.linalg.norm(e1) * np.linalg.norm(e2)) + 1e-8
    return float(1.0 - np.dot(e1, e2) / denom)


def select_faces(
    faces: List[Any],
    mode: str = "many",
    order: str = "left-right",
    gender: str = "none",
    age_start: int = 0,
    age_end: int = 100,
    ref_face: Optional[Any] = None,
    ref_distance: float = 0.6,
) -> List[Any]:
    """Sort and filter detected faces using FaceFusion Face Selector rules."""
    if not faces:
        return []

    filtered = sort_faces_by_order(list(faces), order)

    if gender in ("female", "male"):
        target_g = 0 if gender == "female" else 1
        filtered = [f for f in filtered if getattr(f, "gender", None) == target_g]

    if age_start > 0 or age_end < 100:
        filtered = [
            f
            for f in filtered
            if getattr(f, "age", None) is None
            or age_start <= int(f.age) <= age_end
        ]

    if not filtered:
        return []

    if mode == "one":
        return [filtered[0]]
    if mode == "reference" and ref_face is not None:
        ref_emb = getattr(ref_face, "normed_embedding", None)
        if ref_emb is not None:
            return [
                f
                for f in filtered
                if getattr(f, "normed_embedding", None) is not None
                and _cosine_distance(f.normed_embedding, ref_emb) <= ref_distance
            ]
    return filtered
