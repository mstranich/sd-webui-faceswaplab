from typing import Any

import gradio as gr
from modules import shared

from scripts.faceswaplab_swapping.facefusion_masker import (
    FACE_MASK_AREA_SET,
    FACE_MASK_REGION_SET,
)
from scripts.faceswaplab_utils.sd_utils import get_sd_option


def _bind_opt(component: Any, opt_key: str) -> None:
    """Bind a Gradio component's change event to update shared.opts live."""
    setattr(component, "do_not_save_to_config", True)

    def _update(val: Any) -> None:
        shared.opts.data[opt_key] = val

    component.change(_update, inputs=[component], outputs=[], show_progress="hidden")


def facefusion_mask_ui(id_prefix: str = "faceswaplab") -> None:
    """Render the Face Mask accordion wired live to shared.opts."""
    areas = list(FACE_MASK_AREA_SET.keys())
    regions = list(FACE_MASK_REGION_SET.keys())

    with gr.Accordion("Face Mask", open=False):
        mask_types = gr.CheckboxGroup(
            choices=["box", "occlusion", "area", "region"],
            value=get_sd_option("faceswaplab_face_mask_types", ["occlusion"]),
            label="Face Mask Types",
            elem_id=f"{id_prefix}_ff_mask_types",
        )
        mask_areas = gr.CheckboxGroup(
            choices=areas,
            value=get_sd_option("faceswaplab_face_mask_areas", areas),
            label="Face Mask Areas",
            elem_id=f"{id_prefix}_ff_mask_areas",
        )
        mask_regions = gr.CheckboxGroup(
            choices=regions,
            value=get_sd_option("faceswaplab_face_mask_regions", regions),
            label="Face Mask Regions",
            elem_id=f"{id_prefix}_ff_mask_regions",
        )
        mask_blur = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            value=get_sd_option("faceswaplab_face_mask_blur", 0.3),
            label="Face Mask Blur",
            elem_id=f"{id_prefix}_ff_mask_blur",
        )
        with gr.Row():
            occluder_model = gr.Dropdown(
                choices=["xseg_3", "xseg_1", "xseg_2", "many"],
                value=get_sd_option("faceswaplab_face_occluder_model", "xseg_3"),
                label="Occluder Model",
                elem_id=f"{id_prefix}_ff_occluder_model",
            )
            parser_model = gr.Dropdown(
                choices=["bisenet_resnet_34", "bisenet_resnet_18"],
                value=get_sd_option("faceswaplab_face_parser_model", "bisenet_resnet_34"),
                label="Parser Model (Region)",
                elem_id=f"{id_prefix}_ff_parser_model",
            )
        with gr.Row():
            pad_top = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_mask_padding_top", 0),
                label="Padding Top (%)",
                elem_id=f"{id_prefix}_ff_pad_top",
            )
            pad_right = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_mask_padding_right", 0),
                label="Padding Right (%)",
                elem_id=f"{id_prefix}_ff_pad_right",
            )
            pad_bottom = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_mask_padding_bottom", 0),
                label="Padding Bottom (%)",
                elem_id=f"{id_prefix}_ff_pad_bottom",
            )
            pad_left = gr.Slider(
                0,
                100,
                step=1,
                value=get_sd_option("faceswaplab_face_mask_padding_left", 0),
                label="Padding Left (%)",
                elem_id=f"{id_prefix}_ff_pad_left",
            )

        _bind_opt(mask_types, "faceswaplab_face_mask_types")
        _bind_opt(mask_areas, "faceswaplab_face_mask_areas")
        _bind_opt(mask_regions, "faceswaplab_face_mask_regions")
        _bind_opt(mask_blur, "faceswaplab_face_mask_blur")
        _bind_opt(occluder_model, "faceswaplab_face_occluder_model")
        _bind_opt(parser_model, "faceswaplab_face_parser_model")
        _bind_opt(pad_top, "faceswaplab_face_mask_padding_top")
        _bind_opt(pad_right, "faceswaplab_face_mask_padding_right")
        _bind_opt(pad_bottom, "faceswaplab_face_mask_padding_bottom")
        _bind_opt(pad_left, "faceswaplab_face_mask_padding_left")
