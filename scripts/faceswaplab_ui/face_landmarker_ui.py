from typing import Any

import gradio as gr
from modules import shared

from scripts.faceswaplab_utils.sd_utils import get_sd_option


def _bind_opt(component: Any, opt_key: str) -> None:
    setattr(component, "do_not_save_to_config", True)

    def _update(val: Any) -> None:
        shared.opts.data[opt_key] = val

    component.change(_update, inputs=[component], outputs=[], show_progress="hidden")


def face_landmarker_ui(id_prefix: str = "faceswaplab") -> None:
    """Render the Face Landmarker accordion wired live to shared.opts."""
    with gr.Accordion("Face Landmarker", open=False):
        with gr.Row():
            lm_model = gr.Dropdown(
                choices=["2dfan4", "peppa_wutz", "many"],
                value=get_sd_option("faceswaplab_face_landmarker_model", "2dfan4"),
                label="Face Landmarker Model",
                elem_id=f"{id_prefix}_fl_model",
            )
            lm_score = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=get_sd_option("faceswaplab_face_landmarker_score", 0.5),
                label="Face Landmarker Score",
                elem_id=f"{id_prefix}_fl_score",
            )

        _bind_opt(lm_model, "faceswaplab_face_landmarker_model")
        _bind_opt(lm_score, "faceswaplab_face_landmarker_score")
