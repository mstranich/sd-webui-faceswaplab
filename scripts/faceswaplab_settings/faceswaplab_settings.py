from scripts.faceswaplab_utils.models_utils import get_swap_models
from modules import script_callbacks, shared
import gradio as gr


def on_ui_settings() -> None:
    section = ("faceswaplab", "FaceSwapLab")
    models = get_swap_models()
    shared.opts.add_option(
        "faceswaplab_model",
        shared.OptionInfo(
            models[0] if len(models) > 0 else "None",
            "FaceSwapLab FaceSwap Model",
            gr.Dropdown,
            {"interactive": True, "choices": models},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_use_gpu",
        shared.OptionInfo(
            False,
            "Use GPU, only for CUDA on Windows/Linux - experimental and risky, can messed up dependencies (requires restart)",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_keep_original",
        shared.OptionInfo(
            False,
            "keep original image before swapping",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_units_count",
        shared.OptionInfo(
            3,
            "Max faces units (requires restart)",
            gr.Slider,
            {"minimum": 1, "maximum": 10, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_nsfw_threshold",
        shared.OptionInfo(
            0.7,
            "NSFW score threshold. Any image part with a score above this value will be treated as NSFW (use extension responsibly !). 1=Disable filtering",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.01},
            section=section,
        ),
    )

    shared.opts.add_option(
        "faceswaplab_det_size",
        shared.OptionInfo(
            640,
            "det_size : Size of the detection area for face analysis. Higher values may improve quality but reduce speed. Low value may improve detection of very large face.",
            gr.Slider,
            {"minimum": 320, "maximum": 640, "step": 320},
            section=section,
        ),
    )

    shared.opts.add_option(
        "faceswaplab_auto_det_size",
        shared.OptionInfo(
            True,
            "Auto det_size : Will load model twice and test faces on each if needed (old behaviour). Takes more VRAM. Precedence over fixed det_size",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )

    shared.opts.add_option(
        "faceswaplab_detection_threshold",
        shared.OptionInfo(
            0.5,
            "det_thresh : Face Detection threshold",
            gr.Slider,
            {"minimum": 0.1, "maximum": 0.99, "step": 0.001},
            section=section,
        ),
    )

    # DEFAULT UI SETTINGS

    shared.opts.add_option(
        "faceswaplab_pp_default_face_restorer",
        shared.OptionInfo(
            None,
            "UI Default global post processing face restorer (requires restart)",
            gr.Dropdown,
            {
                "interactive": True,
                "choices": ["None"] + [x.name() for x in shared.face_restorers],
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_pp_default_face_restorer_visibility",
        shared.OptionInfo(
            1,
            "UI Default global  post processing face restorer visibility (requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.001},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_pp_default_face_restorer_weight",
        shared.OptionInfo(
            1,
            "UI Default global post processing face restorer weight (requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.001},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_pp_default_upscaler",
        shared.OptionInfo(
            None,
            "UI Default global post processing upscaler (requires restart)",
            gr.Dropdown,
            {
                "interactive": True,
                "choices": [upscaler.name for upscaler in shared.sd_upscalers],
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_pp_default_upscaler_visibility",
        shared.OptionInfo(
            1,
            "UI Default global post processing upscaler visibility(requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.001},
            section=section,
        ),
    )

    # Inpainting

    shared.opts.add_option(
        "faceswaplab_pp_default_inpainting_prompt",
        shared.OptionInfo(
            "Portrait of a [gender]",
            "UI Default inpainting prompt [gender] is replaced by man or woman (requires restart)",
            gr.Textbox,
            {},
            section=section,
        ),
    )

    shared.opts.add_option(
        "faceswaplab_pp_default_inpainting_negative_prompt",
        shared.OptionInfo(
            "blurry",
            "UI Default inpainting negative prompt [gender] (requires restart)",
            gr.Textbox,
            {},
            section=section,
        ),
    )

    # UPSCALED SWAPPER

    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_upscaler",
        shared.OptionInfo(
            None,
            "Default Upscaled swapper upscaler (Recommanded : LDSR but slow) (requires restart)",
            gr.Dropdown,
            {
                "interactive": True,
                "choices": [upscaler.name for upscaler in shared.sd_upscalers],
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_sharpen",
        shared.OptionInfo(
            False,
            "Default Upscaled swapper sharpen",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_fixcolor",
        shared.OptionInfo(
            False,
            "Default Upscaled swapper color corrections (requires restart)",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_improved_mask",
        shared.OptionInfo(
            False,
            "Default Use improved segmented mask (use pastenet to mask only the face) (requires restart)",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_face_restorer",
        shared.OptionInfo(
            None,
            "Default Upscaled swapper face restorer (requires restart)",
            gr.Dropdown,
            {
                "interactive": True,
                "choices": ["None"] + [x.name() for x in shared.face_restorers],
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_face_restorer_visibility",
        shared.OptionInfo(
            1,
            "Default Upscaled swapper face restorer visibility (requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.001},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_face_restorer_weight",
        shared.OptionInfo(
            1,
            "Default Upscaled swapper face restorer weight (codeformer) (requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 1, "step": 0.001},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_default_upscaled_swapper_erosion",
        shared.OptionInfo(
            1,
            "Default Upscaled swapper mask erosion factor, 1 = default behaviour. The larger it is, the more blur is applied around the face. Too large and the facial change is no longer visible. (requires restart)",
            gr.Slider,
            {"minimum": 0, "maximum": 10, "step": 0.001},
            section=section,
        ),
    )

    from scripts.faceswaplab_swapping.facefusion_masker import (
        DEFAULT_FACEFUSION_MODELS_DIR,
        FACE_MASK_AREA_SET,
        FACE_MASK_REGION_SET,
    )

    shared.opts.add_option(
        "faceswaplab_face_mask_types",
        shared.OptionInfo(
            ["occlusion"],
            "Face Mask Types",
            gr.CheckboxGroup,
            {"choices": ["box", "occlusion", "area", "region"]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_areas",
        shared.OptionInfo(
            list(FACE_MASK_AREA_SET.keys()),
            "Face Mask Areas",
            gr.CheckboxGroup,
            {"choices": list(FACE_MASK_AREA_SET.keys())},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_occluder_model",
        shared.OptionInfo(
            "xseg_3",
            "FaceFusion Occluder model",
            gr.Dropdown,
            {"choices": ["xseg_3", "xseg_1", "xseg_2", "many"]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_parser_model",
        shared.OptionInfo(
            "bisenet_resnet_34",
            "FaceFusion Parser model (for region mask)",
            gr.Dropdown,
            {"choices": ["bisenet_resnet_34", "bisenet_resnet_18"]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_regions",
        shared.OptionInfo(
            list(FACE_MASK_REGION_SET.keys()),
            "FaceFusion Mask regions (uncheck mouth/lower-lip to preserve original mouth/tongue)",
            gr.CheckboxGroup,
            {"choices": list(FACE_MASK_REGION_SET.keys())},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_blur",
        shared.OptionInfo(
            0.3,
            "FaceFusion Box mask blur",
            gr.Slider,
            {"minimum": 0.0, "maximum": 1.0, "step": 0.05},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_padding_top",
        shared.OptionInfo(
            0,
            "FaceFusion Box mask padding top (%)",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_padding_right",
        shared.OptionInfo(
            0,
            "FaceFusion Box mask padding right (%)",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_padding_bottom",
        shared.OptionInfo(
            0,
            "FaceFusion Box mask padding bottom (%)",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_mask_padding_left",
        shared.OptionInfo(
            0,
            "FaceFusion Box mask padding left (%)",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_facefusion_models_dir",
        shared.OptionInfo(
            DEFAULT_FACEFUSION_MODELS_DIR,
            "ONNX models directory (fallback if not in models/faceswaplab/)",
            gr.Textbox,
            section=section,
        ),
    )

    from scripts.faceswaplab_swapping.face_detector import DETECTOR_SIZES

    shared.opts.add_option(
        "faceswaplab_face_detector_model",
        shared.OptionInfo(
            "yolo_face",
            "Face Detector Model",
            gr.Dropdown,
            {"choices": ["yolo_face", "retinaface", "scrfd", "yunet", "many"]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_detector_size",
        shared.OptionInfo(
            "640x640",
            "Face Detector Size",
            gr.Dropdown,
            {"choices": DETECTOR_SIZES},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_detector_angles",
        shared.OptionInfo(
            [0],
            "Face Detector Angles",
            gr.CheckboxGroup,
            {"choices": [0, 90, 180, 270]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_detector_score",
        shared.OptionInfo(
            0.5,
            "Face Detector Score",
            gr.Slider,
            {"minimum": 0.0, "maximum": 1.0, "step": 0.05},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_landmarker_model",
        shared.OptionInfo(
            "2dfan4",
            "Face Landmarker Model",
            gr.Dropdown,
            {"choices": ["2dfan4", "peppa_wutz", "many"]},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_landmarker_score",
        shared.OptionInfo(
            0.5,
            "Face Landmarker Score",
            gr.Slider,
            {"minimum": 0.0, "maximum": 1.0, "step": 0.05},
            section=section,
        ),
    )

    from scripts.faceswaplab_swapping.face_selector import (
        FACE_SELECTOR_GENDERS,
        FACE_SELECTOR_MODES,
        FACE_SELECTOR_ORDERS,
    )

    shared.opts.add_option(
        "faceswaplab_face_selector_mode",
        shared.OptionInfo(
            "many",
            "Face Selector Mode",
            gr.Dropdown,
            {"choices": FACE_SELECTOR_MODES},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_selector_order",
        shared.OptionInfo(
            "left-right",
            "Face Selector Order",
            gr.Dropdown,
            {"choices": FACE_SELECTOR_ORDERS},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_selector_gender",
        shared.OptionInfo(
            "none",
            "Face Selector Gender",
            gr.Dropdown,
            {"choices": FACE_SELECTOR_GENDERS},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_selector_age_start",
        shared.OptionInfo(
            0,
            "Face Selector Age Start",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_face_selector_age_end",
        shared.OptionInfo(
            100,
            "Face Selector Age End",
            gr.Slider,
            {"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "faceswaplab_reference_face_distance",
        shared.OptionInfo(
            0.6,
            "Reference Face Distance",
            gr.Slider,
            {"minimum": 0.0, "maximum": 1.5, "step": 0.05},
            section=section,
        ),
    )


script_callbacks.on_ui_settings(on_ui_settings)
