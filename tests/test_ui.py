import inspect
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from watermark_remover.models import Region
from watermark_remover.progress import PipelineProgress
from watermark_remover.scenes import Scene
from watermark_remover.ui import (
    APP_CSS,
    build_pipeline_config,
    launch_app,
    process_video,
    region_from_annotation,
    region_from_points,
    regions_from_annotation,
    update_region_selection,
)
from watermark_remover.ui_media import (
    MaskPreview,
    VideoInfo,
    corrected_mask,
    editor_value,
    painting_area,
)


def test_build_pipeline_config_uses_input_directory_by_default(tmp_path: Path):
    input_path = tmp_path / "clip.mp4"
    config = build_pipeline_config(input_path, tmp_path / "ProPainter")
    assert config.input_path == input_path
    assert config.output_path == tmp_path / "clip_alpha_clean.mp4"
    assert config.report_path == tmp_path / "clip_alpha_quality.csv"
    assert config.region is None
    assert config.mask_dir is None
    assert config.roi_padding == 32


def test_build_pipeline_config_maps_custom_region_and_mask(tmp_path: Path):
    output_dir = tmp_path / "results"
    mask_dir = tmp_path / "masks"
    config = build_pipeline_config(
        tmp_path / "clip.mp4",
        tmp_path / "ProPainter",
        output_dir=output_dir,
        mask_dir=mask_dir,
        custom_region=True,
        x=11,
        y=22,
        width=123,
        height=45,
        temporal_radius=4,
        chunk_size=48,
        motion_compensation=False,
        fp16=True,
        roi_padding=40,
    )
    assert config.output_path == output_dir / "clip_alpha_clean.mp4"
    assert config.report_path == output_dir / "clip_alpha_quality.csv"
    assert config.mask_dir == mask_dir
    assert config.region == Region(11, 22, 123, 45)
    assert config.temporal_radius == 4
    assert config.chunk_size == 48
    assert config.motion_compensation is False
    assert config.fp16 is True
    assert config.roi_padding == 40


def test_build_pipeline_config_reuses_model_validation(tmp_path: Path):
    with pytest.raises(ValueError, match="chunk_size"):
        build_pipeline_config(tmp_path / "clip.mp4", tmp_path / "ProPainter", chunk_size=0)


def test_region_from_points_normalizes_direction_and_clamps() -> None:
    region = region_from_points((90, 70), (-5, 20), frame_width=100, frame_height=80)
    assert region == Region(x=0, y=20, width=91, height=51)


def test_region_from_annotation_maps_dragged_box() -> None:
    annotation = {
        "image": np.zeros((80, 100, 3), dtype=np.uint8),
        "boxes": [{"xmin": 12, "ymin": 17, "xmax": 52, "ymax": 44}],
    }
    assert region_from_annotation(annotation) == Region(x=12, y=17, width=40, height=27)


def test_region_from_annotation_normalizes_and_handles_empty_selection() -> None:
    assert region_from_annotation(None) is None
    assert region_from_annotation({"image": None, "boxes": []}) is None
    annotation = {
        "image": None,
        "boxes": [{"xmin": 50, "ymin": 30, "xmax": 10, "ymax": 5}],
    }
    assert region_from_annotation(annotation) == Region(x=10, y=5, width=40, height=25)


def test_update_region_selection_uses_two_opposite_corner_clicks() -> None:
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    first = update_region_selection(frame, [], (10, 15))
    points = first[0]
    assert points == [[10, 15]]
    assert first[5] is True
    assert "opposite corner" in first[7]
    second = update_region_selection(frame, points, (40, 45))
    assert second[0] == [[10, 15], [40, 45]]
    assert second[1:5] == (10.0, 15.0, 31.0, 31.0)
    assert second[5] is True
    assert second[6].shape == frame.shape
    assert "width=31" in second[7]


def test_update_region_selection_restarts_after_completed_rectangle() -> None:
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    result = update_region_selection(frame, [[1, 2], [8, 9]], (12, 13))
    assert result[0] == [[12, 13]]
    assert result[1:5] == (12.0, 13.0, 1.0, 1.0)


def test_process_video_delegates_progress_and_returns_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    output_dir = tmp_path / "nested" / "results"
    calls = []
    updates: list[PipelineProgress] = []

    class FakePipeline:
        def __init__(self, config, progress_reporter=None, **_):
            self.config = config
            self.progress_reporter = progress_reporter
            calls.append(config)

        def run(self):
            if self.progress_reporter is not None:
                self.progress_reporter(PipelineProgress(0.5, "processing", "Halfway"))
            self.config.report_path.write_text("frame_index\n", encoding="utf-8")
            self.config.output_path.write_bytes(b"video")
            return self.config.output_path

    monkeypatch.setattr("watermark_remover.ui.WatermarkRemovalPipeline", FakePipeline)
    video, report, status = process_video(
        tmp_path / "clip.mp4",
        tmp_path / "ProPainter",
        output_dir=output_dir,
        progress_reporter=updates.append,
        roi_padding=40,
    )
    assert output_dir.is_dir()
    assert Path(video) == output_dir / "clip_alpha_clean.mp4"
    assert Path(report) == output_dir / "clip_alpha_quality.csv"
    assert status == "Processing completed successfully."
    assert len(calls) == 1
    assert calls[0].roi_padding == 40
    assert updates == [PipelineProgress(0.5, "processing", "Halfway")]


class FakeUiError(Exception):
    """Stand-in for gradio's Error type, which the UI raises for bad input."""


def test_process_video_translates_invalid_roi_padding(tmp_path: Path):
    with pytest.raises(FakeUiError, match="roi_padding"):
        process_video(
            tmp_path / "clip.mp4",
            tmp_path / "ProPainter",
            roi_padding=-1,
            error_factory=FakeUiError,
        )


def test_process_video_translates_input_errors_via_error_factory(tmp_path: Path):
    missing_python = tmp_path / "missing-python.exe"
    with pytest.raises(FakeUiError) as excinfo:
        process_video(
            tmp_path / "clip.mp4",
            tmp_path / "ProPainter",
            propainter_python=missing_python,
            error_factory=FakeUiError,
        )
    message = str(excinfo.value)
    assert "propainter_python" in message
    assert str(missing_python) in message
    assert "preflight" in message.lower()


def test_process_video_defaults_to_value_error_for_invalid_inputs(tmp_path: Path):
    with pytest.raises(ValueError, match="propainter_python"):
        process_video(
            tmp_path / "clip.mp4",
            tmp_path / "ProPainter",
            propainter_python=tmp_path / "missing-python.exe",
        )


def test_process_video_does_not_translate_pipeline_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    class ExplodingPipeline:
        def __init__(self, config, progress_reporter=None, **_):
            self.config = config

        def run(self):
            raise ValueError("pipeline exploded")

    monkeypatch.setattr("watermark_remover.ui.WatermarkRemovalPipeline", ExplodingPipeline)
    with pytest.raises(ValueError, match="pipeline exploded"):
        process_video(
            tmp_path / "clip.mp4",
            tmp_path / "ProPainter",
            error_factory=FakeUiError,
        )


def test_build_app_does_not_warn_about_moved_blocks_parameters():
    pytest.importorskip("gradio")
    pytest.importorskip("gradio_image_annotation")
    from watermark_remover.ui import build_app

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_app()

    messages = [str(w.message) for w in caught]
    moved = [m for m in messages if "moved from the Blocks constructor" in m]
    assert moved == []


def test_launch_app_supplies_css_and_theme_at_launch(monkeypatch: pytest.MonkeyPatch):
    gr = pytest.importorskip("gradio")
    recorded: dict[str, object] = {}

    class FakeApp:
        def launch(self, **kwargs: object) -> None:
            recorded.update(kwargs)

    monkeypatch.setattr("watermark_remover.ui.build_app", lambda: FakeApp())
    launch_app(show_error=True)

    assert recorded["css"] == APP_CSS
    assert recorded["theme"] is not None
    assert recorded["show_error"] is True
    # Guard against forwarding options real Gradio would reject.
    accepted = inspect.signature(gr.Blocks.launch).parameters
    assert set(recorded) <= set(accepted)


def test_build_app_prefills_propainter_paths_from_env(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("gradio")
    pytest.importorskip("gradio_image_annotation")
    from watermark_remover import ui
    from watermark_remover.settings import EnvDefaults

    stored = EnvDefaults(
        propainter_dir=r"C:\Work\ProPainter",
        propainter_python=r"C:\envs\propainter\python.exe",
    )
    monkeypatch.setattr(ui, "load_env_defaults", lambda: stored)

    app = ui.build_app()
    values = {
        block.label: block.value
        for block in app.blocks.values()
        if getattr(block, "label", None)
        in {"ProPainter directory", "ProPainter Python executable"}
    }

    assert values["ProPainter directory"] == stored.propainter_dir
    assert values["ProPainter Python executable"] == stored.propainter_python


def test_regions_from_annotation_keeps_every_box() -> None:
    boxes = [
        {"xmin": 1, "ymin": 2, "xmax": 11, "ymax": 22},
        {"xmin": 40, "ymin": 30, "xmax": 20, "ymax": 10},
    ]
    assert regions_from_annotation({"image": None, "boxes": boxes}) == [
        Region(1, 2, 10, 20),
        Region(20, 10, 20, 20),
    ]


def test_existing_results_are_not_overwritten(tmp_path: Path) -> None:
    (tmp_path / "clip_alpha_clean.mp4").write_bytes(b"first")
    (tmp_path / "clip_2_alpha_clean.mp4").write_bytes(b"second")
    config = build_pipeline_config(tmp_path / "clip.mp4", tmp_path, output_dir=tmp_path)
    assert config.output_path.name == "clip_3_alpha_clean.mp4"
    assert config.report_path.name == "clip_3_alpha_quality.csv"


def _control_values(app_controls: dict[str, object], video: VideoInfo) -> dict[str, object]:
    return {
        **app_controls,
        "video": video,
        "annotation": {
            "image": None,
            "boxes": [
                {"xmin": 10, "ymin": 20, "xmax": 40, "ymax": 60},
                {"xmin": 50, "ymin": 60, "xmax": 70, "ymax": 80},
            ],
        },
        "propainter_dir": "ProPainter",
        "propainter_python": "",
    }


@pytest.fixture
def control_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """The values the browser sends for an untouched settings tab and two boxes."""
    pytest.importorskip("gradio")
    pytest.importorskip("gradio_image_annotation")
    from watermark_remover import ui

    captured: dict[str, object] = {}
    connect = ui._connect_events

    def capture(gr, handlers, controls):
        captured.update({name: controls[name].value for name in ui.CONTROL_NAMES})
        connect(gr, handlers, controls)

    monkeypatch.setattr(ui, "_connect_events", capture)
    monkeypatch.setattr(ui, "detect_gpu_name", lambda: None)
    ui.build_app()
    video = VideoInfo(str(tmp_path / "clip.mp4"), 640, 360, 25.0, 100, 1000)
    return _control_values(captured, video)


def test_default_controls_form_a_valid_configuration(control_values, tmp_path: Path) -> None:
    from watermark_remover.ui import _run_settings

    control_values["output_dir"] = str(tmp_path / "out")
    config = build_pipeline_config(**_run_settings(control_values))
    assert config.recovery == "inpaint"
    assert config.selected_regions == (Region(10, 20, 30, 40),)
    assert config.output_path.parent == tmp_path / "out"


def test_multiple_mode_uses_every_box_and_own_masks_replace_sam(control_values) -> None:
    from watermark_remover.ui import MULTIPLE_MODE, SAM_SOURCE, _run_settings

    control_values.update(mode=MULTIPLE_MODE, mask_source=SAM_SOURCE)
    settings = _run_settings(control_values)
    assert len(settings["regions"]) == 2
    assert settings["mask_source"] == "sam"
    control_values["mask_dir"] = "masks"
    assert _run_settings(control_values)["mask_source"] == "region"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"video": None}, "Upload a video"),
        ({"propainter_dir": " "}, "ProPainter directory"),
        ({"annotation": None}, "Drag a box"),
        ({}, None),
        ({"annotation": None, "mask_dir": "masks"}, None),
    ],
)
def test_missing_input_is_explained_before_a_run(control_values, change, message) -> None:
    from watermark_remover.ui import _missing_input

    result = _missing_input({**control_values, **change})
    assert result is None if message is None else message in result


def test_theme_can_be_compared_with_the_built_in_themes() -> None:
    """Gradio does this at launch when analytics are on; plain font names crash there."""
    gr = pytest.importorskip("gradio")
    from watermark_remover.ui_theme import build_theme

    theme = build_theme(gr)
    assert theme.to_dict() != gr.themes.Default().to_dict()


def test_app_sends_no_usage_analytics(control_values, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "True")
    from watermark_remover import ui

    assert ui.build_app().analytics_enabled is False


@pytest.mark.parametrize(
    ("keyframe", "frames", "expected"),
    [(50, 100, (25, 75)), (0, 100, (0, 50)), (99, 100, (50, 100)), (3, 20, (0, 20))],
)
def test_short_test_surrounds_the_keyframe(keyframe, frames, expected) -> None:
    from watermark_remover.ui import range_around_keyframe

    info = VideoInfo("clip.mp4", 640, 360, 25.0, frames, 1)
    assert range_around_keyframe(info, keyframe) == expected


@pytest.fixture
def preview() -> MaskPreview:
    mask = np.zeros((360, 640), np.uint8)
    mask[25:50, 12:38] = 255
    frame = np.zeros((360, 640, 3), np.uint8)
    return MaskPreview(frame, mask, 12, (Region(10, 20, 30, 40),))


def test_editor_shows_the_surroundings_and_returns_the_same_mask(preview: MaskPreview) -> None:
    shown = editor_value(preview)
    area = painting_area(preview)
    assert area.x == 0 and area.width < 640 / 4
    assert shown["background"].shape[1] == shown["layers"][0].shape[1] == 960
    assert (corrected_mask(preview, shown) == preview.mask).all()


def test_painting_and_erasing_change_only_the_shown_area(preview: MaskPreview) -> None:
    preview.mask[300:310, 600:610] = 255
    far = replace(preview, regions=())
    layer = editor_value(far)["layers"][0]
    layer[...] = 0
    assert not corrected_mask(far, {"layers": [layer]}).any()

    preview.mask[300:310, 600:610] = 0
    layer = editor_value(preview)["layers"][0]
    scale = layer.shape[1] / painting_area(preview).width
    layer[: round(10 * scale), : round(20 * scale)] = (47, 139, 255, 153)
    mask = corrected_mask(preview, {"layers": [layer]})
    assert mask[:10, :20].all() and mask[30, 20] == 255
    assert not mask[:, 200:].any()


def test_corrected_mask_is_used_until_the_box_or_keyframe_changes(control_values, preview) -> None:
    from watermark_remover.ui import _missing_input, _run_settings

    control_values.update(keyframe=12, mask_preview=preview)
    assert _run_settings(control_values)["key_mask"] is None
    control_values["mask_preview"] = replace(preview, file="key.png")
    assert _run_settings(control_values)["key_mask"] == "key.png"
    assert _missing_input(control_values) is None
    assert "Confirm the region again" in _missing_input({**control_values, "keyframe": 13})
    assert "Confirm the region again" in _missing_input(
        {**control_values, "annotation": {"boxes": control_values["annotation"]["boxes"][1:]}}
    )
    own_masks = {**control_values, "mask_dir": "masks", "keyframe": 13}
    assert _run_settings(own_masks)["key_mask"] is None
    assert _missing_input(own_masks) is None


@pytest.mark.parametrize(
    ("times", "message"),
    [("", None), ("0:01-0:02, 3-", None), ("later", "Write it like"), ("0:09-0:12", "inside")],
)
def test_times_are_checked_before_a_run(control_values, times, message) -> None:
    from watermark_remover.ui import _missing_input

    result = _missing_input({**control_values, "time_ranges": times})
    assert result is None if message is None else message in result


def test_mask_state_can_be_hashed_by_gradio(preview: MaskPreview) -> None:
    pytest.importorskip("gradio")
    from gradio.utils import deep_hash

    assert deep_hash(preview) != deep_hash(replace(preview, file="key.png"))


@pytest.fixture
def review(preview: MaskPreview, tmp_path: Path) -> SimpleNamespace:
    """A finished check of frames 10 to 59 with one box."""
    span = Scene(10, 60)
    return SimpleNamespace(
        directory=tmp_path / "checked",
        config=SimpleNamespace(
            regions=preview.regions, selected_regions=preview.regions, key_mask=Path("key.png")
        ),
        span=span,
        keyframe=12,
        corrected={20},
        covers=lambda parts: all(span.start <= p.start and p.end <= span.end for p in parts),
        doubtful_places=lambda: [15, 40],
        frame_rgb=lambda index: np.zeros((360, 640, 3), np.uint8),
        mask=lambda index: np.full((360, 640), index, np.uint8),
        close=lambda: None,
    )


def test_checked_masks_are_used_for_the_run(control_values, preview, review) -> None:
    from watermark_remover.ui import _missing_input, _run_settings

    control_values.update(
        keyframe=12, mask_preview=replace(preview, file="key.png"), review=review
    )
    settings = _run_settings(control_values)
    assert settings["mask_dir"] == review.directory
    assert (settings["mask_source"], settings["key_mask"]) == ("region", None)
    assert _missing_input({**control_values, "time_ranges": "0:01-0:02"}) is None
    assert "times changed" in _missing_input({**control_values, "time_ranges": "0:01-0:03"})
    moved = {"boxes": control_values["annotation"]["boxes"][1:]}
    checked = {**control_values, "mask_preview": None, "annotation": moved}
    assert "box changed" in _missing_input(checked)
    own_masks = _run_settings({**control_values, "mask_dir": "masks"})
    assert own_masks["mask_dir"] == "masks"


@pytest.fixture
def mask_handlers():
    gr = pytest.importorskip("gradio")
    from watermark_remover.ui_mask import MaskHandlers
    from watermark_remover.ui_session import SessionStore

    return MaskHandlers(gr, SessionStore(), lambda model: None, lambda values: None)


def test_check_shows_frames_and_the_next_doubtful_place(mask_handlers, review) -> None:
    shown, picture = mask_handlers.show_frame(review, 20, 60)
    assert (shown.keyframe, shown.corrected, shown.reviewed) == (20, True, True)
    assert picture.shape == (360, 640, 3)
    assert mask_handlers.show_frame(review, 999, 60)[0].keyframe == 59
    place, shown, _ = mask_handlers.show_next_place(review, 15, 60)
    assert (place, shown.keyframe, shown.corrected) == (40, 40, False)


def test_confirming_again_drops_the_check(mask_handlers, review, preview) -> None:
    closed: list[bool] = []
    review.close = lambda: closed.append(True)
    checked = replace(preview, reviewed=True)
    assert mask_handlers.describe(checked, review)[4] is review and not closed
    assert mask_handlers.describe(preview, review)[4] is None and closed


def test_checked_frames_are_edited_as_a_whole(preview: MaskPreview) -> None:
    """There the mask can be at a wrong place, far from the watermark."""
    assert painting_area(replace(preview, reviewed=True)) == Region(0, 0, 640, 360)


def test_diffueraser_needs_a_directory_only_when_chosen(control_values) -> None:
    from watermark_remover.ui import DIFFUERASER_ENGINE, _missing_input, _run_settings

    assert _run_settings(control_values)["engine"] == "propainter"
    chosen = {**control_values, "engine": DIFFUERASER_ENGINE, "diffueraser_dir": ""}
    assert "DiffuEraser directory" in _missing_input(chosen)
    chosen["diffueraser_dir"] = "DiffuEraser"
    assert _missing_input(chosen) is None
    config = build_pipeline_config(**_run_settings(chosen))
    assert (config.engine, config.diffueraser_dir) == ("diffueraser", Path("DiffuEraser"))


@pytest.mark.parametrize("label", ["H.264", "H.265:", "H.265 10-bit"])
def test_every_format_in_the_ui_is_valid(control_values, label: str) -> None:
    from watermark_remover.ui import FORMATS, _run_settings

    chosen = next(name for name in FORMATS if name.startswith(label))
    config = build_pipeline_config(**_run_settings({**control_values, "output_format": chosen}))
    assert config.output_format == FORMATS[chosen]


def test_preview_gets_the_strokes_that_stay_in_the_video(monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    from watermark_remover import ui

    logo = Region(334, 10, 136, 46)
    received = {}

    def segment(frame, regions, lasting):
        received["lasting"] = lasting
        return np.zeros(frame.shape[:2], np.uint8)

    handlers = ui._Handlers(gr, None)
    monkeypatch.setattr(ui, "sam_available", lambda: True)
    monkeypatch.setattr(handlers, "segmenter", lambda model: SimpleNamespace(segment=segment))
    monkeypatch.setattr(handlers.mask, "show_mask", lambda preview, opacity: None)
    clip = Path(__file__).parent / "samples" / "static.mp4"
    info = ui.read_video_info(clip)
    handlers.confirm_region(
        info, 3, {"boxes": [ui._box(logo)]}, ui.SINGLE_MODE, ui.SAM_SOURCE, "tiny", 0.5
    )
    (shape,) = received["lasting"]
    assert shape.shape == (info.height, info.width)
    assert shape[16:50, 340:464].mean() > 0.2
