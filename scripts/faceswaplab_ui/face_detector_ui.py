from typing import Any

import gradio as gr
from modules import shared

from scripts.faceswaplab_swapping.face_detector import DETECTOR_SIZES
from scripts.faceswaplab_utils.sd_utils import get_sd_option


def _bind_opt(component: Any, opt_key: str) -> None:
    setattr(component, "do_not_save_to_config", True)

    def _update(val: Any) -> None:
        shared.opts.data[opt_key] = val

    component.change(_update, inputs=[component], outputs=[], show_progress="hidden")


def face_detector_ui(id_prefix: str = "faceswaplab") -> None:
    """Render the Face Detector accordion wired live to shared.opts."""
    with gr.Accordion("Face Detector", open=False):
        with gr.Row():
            det_model = gr.Dropdown(
                choices=["yolo_face", "retinaface", "scrfd", "yunet", "many"],
                value=get_sd_option("faceswaplab_face_detector_model", "yolo_face"),
                label="Face Detector Model",
                elem_id=f"{id_prefix}_fd_model",
            )
            det_size = gr.Dropdown(
                choices=DETECTOR_SIZES,
                value=get_sd_option("faceswaplab_face_detector_size", "640x640"),
                label="Face Detector Size",
                elem_id=f"{id_prefix}_fd_size",
            )
        det_angles = gr.CheckboxGroup(
            choices=[0, 90, 180, 270],
            value=get_sd_option("faceswaplab_face_detector_angles", [0]),
            label="Face Detector Angles",
            elem_id=f"{id_prefix}_fd_angles",
        )
        det_score = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            value=get_sd_option("faceswaplab_face_detector_score", 0.5),
            label="Face Detector Score",
            elem_id=f"{id_prefix}_fd_score",
        )

        _bind_opt(det_model, "faceswaplab_face_detector_model")
        _bind_opt(det_size, "faceswaplab_face_detector_size")
        _bind_opt(det_angles, "faceswaplab_face_detector_angles")
        _bind_opt(det_score, "faceswaplab_face_detector_score")
