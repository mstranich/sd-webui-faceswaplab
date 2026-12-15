from typing import Any

import gradio as gr
from modules import shared

from scripts.faceswaplab_swapping.face_selector import (
    FACE_SELECTOR_GENDERS,
    FACE_SELECTOR_MODES,
    FACE_SELECTOR_ORDERS,
)
from scripts.faceswaplab_utils.sd_utils import get_sd_option


def _bind_opt(component: Any, opt_key: str) -> None:
    setattr(component, "do_not_save_to_config", True)

    def _update(val: Any) -> None:
        shared.opts.data[opt_key] = val

    component.change(_update, inputs=[component], outputs=[], show_progress="hidden")


def face_selector_ui(id_prefix: str = "faceswaplab") -> None:
    """Render the Face Selector accordion wired live to shared.opts."""
    with gr.Accordion("Face Selector", open=True):
        with gr.Row():
            fs_mode = gr.Dropdown(
                choices=FACE_SELECTOR_MODES,
                value=get_sd_option("faceswaplab_face_selector_mode", "many"),
                label="Face Selector Mode",
                elem_id=f"{id_prefix}_fs_mode",
            )
            fs_order = gr.Dropdown(
                choices=FACE_SELECTOR_ORDERS,
                value=get_sd_option("faceswaplab_face_selector_order", "left-right"),
                label="Face Selector Order",
                elem_id=f"{id_prefix}_fs_order",
            )
            fs_gender = gr.Dropdown(
                choices=FACE_SELECTOR_GENDERS,
                value=get_sd_option("faceswaplab_face_selector_gender", "none"),
                label="Face Selector Gender",
                elem_id=f"{id_prefix}_fs_gender",
            )
        with gr.Row():
            fs_age_start = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_selector_age_start", 0),
                label="Age Start",
                elem_id=f"{id_prefix}_fs_age_start",
            )
            fs_age_end = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_selector_age_end", 100),
                label="Age End",
                elem_id=f"{id_prefix}_fs_age_end",
            )
            fs_ref_dist = gr.Slider(
                0.0,
                1.5,
                step=0.05,
                value=get_sd_option("faceswaplab_reference_face_distance", 0.6),
                label="Reference Face Distance",
                elem_id=f"{id_prefix}_fs_ref_dist",
            )

        _bind_opt(fs_mode, "faceswaplab_face_selector_mode")
        _bind_opt(fs_order, "faceswaplab_face_selector_order")
        _bind_opt(fs_gender, "faceswaplab_face_selector_gender")
        _bind_opt(fs_age_start, "faceswaplab_face_selector_age_start")
        _bind_opt(fs_age_end, "faceswaplab_face_selector_age_end")
        _bind_opt(fs_ref_dist, "faceswaplab_reference_face_distance")
