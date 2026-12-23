from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .batch import BatchItem, find_videos, run_batch
from .cancellation import CancelToken
from .cli import config_to_args
from .color import MAX_QUALITY
from .comparison import make_browser_copy, make_comparison
from .infra import SubprocessCommandRunner
from .lasting_shape import SAMPLES, find_lasting_shapes
from .models import PipelineConfig, Region
from .overlay_finder import find_static_overlays, iter_frames, sample_video
from .pipeline import WatermarkRemovalPipeline
from .presets import preset_values
from .progress import PipelineProgress, ProgressReporter
from .review import MaskReview
from .sam21 import DEFAULT_SAM_MODEL, SAM_MODELS, Sam21Segmenter, sam_available
from .settings import (
    DIFFUERASER_DIR_ENV_VAR,
    DIFFUERASER_PYTHON_ENV_VAR,
    DIR_ENV_VAR,
    PYTHON_ENV_VAR,
    load_env_defaults,
    save_env_values,
)
from .subtitle_finder import find_subtitles
from .time_ranges import TimeRange, frames_in_ranges, parse_time_ranges
from .ui_desktop import choose_folder, detect_gpu_name, open_path
from .ui_mask import EDITOR_OUTPUTS, JOB_OUTPUTS, MaskHandlers
from .ui_media import (
    PAINT_COLOR,
    PAINT_OPACITY,
    MaskPreview,
    VideoInfo,
    read_frame_rgb,
    read_thumbnails,
    read_video_info,
)
from .ui_preflight import build_ui_preflight_report
from .ui_render import (
    BATCH_HEADERS,
    REPORT_HEADERS,
    batch_rows,
    read_report_rows,
    render_file_card,
    render_header,
    render_keyframe_total,
    render_log,
    render_mask_title,
    render_progress,
    render_report_summary,
    render_review_summary,
    render_run_status,
    render_step,
)
from .ui_session import RunSnapshot, SessionStore
from .ui_theme import (
    APP_CSS,
    APP_HEAD,
    COMPARE_HTML,
    COMPARE_JS,
    FAVICON,
    build_theme,
)

DEFAULT_OUTPUT_DIR = "./outputs"
TEST_SECONDS = 2.0
VIDEO_TYPES = [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"]
SINGLE_MODE = "Single Watermark (recommended)"
MULTIPLE_MODE = "Multiple Regions (advanced)"
SAM_SOURCE = "SAM 2.1: exact shape, tracked through the video"
REGION_SOURCE = "Rectangle: the whole box in every frame"
FULL_RECOVERY = "Inpaint the full mask (recommended)"
ANALYTIC_RECOVERY = "Alpha recovery first (only for moving or flickering marks)"
PROPAINTER_ENGINE = "ProPainter (recommended)"
DIFFUERASER_ENGINE = "ProPainter, then DiffuEraser (slower, paints more detail)"
FORMATS = {
    "H.264: plays everywhere": "h264",
    "H.265: smaller files": "h265",
    "H.265 10-bit: keeps HDR colours": "h265-10bit",
}


def _optional_path(value: str | Path | None) -> Path | None:
    if value is None or not str(value).strip():
        return None
    return Path(value).expanduser()


def _unused_stem(directory: Path, stem: str) -> str:
    """Number the output name instead of overwriting an earlier result."""
    candidate, number = stem, 2
    while (directory / f"{candidate}_alpha_clean.mp4").exists():
        candidate = f"{stem}_{number}"
        number += 1
    return candidate


def build_pipeline_config(
    input_video: str | Path,
    propainter_dir: str | Path,
    output_dir: str | Path | None = None,
    mask_dir: str | Path | None = None,
    custom_region: bool = False,
    x: float = 0,
    y: float = 0,
    width: float = 1,
    height: float = 1,
    temporal_radius: float = 2,
    chunk_size: float = 24,
    scene_threshold: float = 0.62,
    min_scene_length: float = 10,
    motion_compensation: bool = True,
    alpha_inpaint_threshold: float = 0.55,
    analytic_confidence_min: float = 0.28,
    residual_dilate: float = 3,
    neighbor_length: float = 10,
    ref_stride: float = 10,
    resize_ratio: float = 1.0,
    fp16: bool = False,
    roi_padding: float = 32,
    save_debug: bool = False,
    propainter_python: str | Path | None = None,
    regions: Sequence[Region] = (),
    mask_source: str = "region",
    sam_model: str = DEFAULT_SAM_MODEL,
    keyframe: float = 0,
    recovery: str = "inpaint",
    detail_recovery: bool = True,
    frame_range: tuple[int, int] | None = None,
    key_mask: str | Path | None = None,
    time_ranges: Sequence[TimeRange] = (),
    output_format: str = "h264",
    quality: float = 18,
    resume: bool = False,
    engine: str = "propainter",
    diffueraser_dir: str | Path | None = None,
    diffueraser_python: str | Path | None = None,
) -> PipelineConfig:
    """Translate UI values into the same PipelineConfig used by the CLI."""
    input_path = Path(input_video).expanduser()
    propainter_path = Path(propainter_dir).expanduser()
    destination = _optional_path(output_dir) or input_path.parent
    stem = _unused_stem(destination, input_path.stem)
    output_path = destination / f"{stem}_alpha_clean.mp4"
    report_path = destination / f"{stem}_alpha_quality.csv"

    region = None
    if custom_region:
        region = Region(x=int(x), y=int(y), width=int(width), height=int(height))

    config = PipelineConfig(
        input_path=input_path,
        propainter_dir=propainter_path,
        output_path=output_path,
        report_path=report_path,
        propainter_python=_optional_path(propainter_python),
        mask_dir=_optional_path(mask_dir),
        key_mask=_optional_path(key_mask),
        region=region,
        regions=tuple(regions),
        mask_source=mask_source,
        sam_model=sam_model,
        keyframe=int(keyframe),
        frame_range=frame_range,
        time_ranges=tuple(time_ranges),
        engine=engine,
        diffueraser_dir=_optional_path(diffueraser_dir),
        diffueraser_python=_optional_path(diffueraser_python),
        recovery=recovery,
        detail_recovery=detail_recovery,
        temporal_radius=int(temporal_radius),
        chunk_size=int(chunk_size),
        scene_threshold=float(scene_threshold),
        min_scene_length=int(min_scene_length),
        motion_compensation=motion_compensation,
        alpha_inpaint_threshold=float(alpha_inpaint_threshold),
        analytic_confidence_min=float(analytic_confidence_min),
        residual_dilate=int(residual_dilate),
        neighbor_length=int(neighbor_length),
        ref_stride=int(ref_stride),
        resize_ratio=float(resize_ratio),
        fp16=fp16,
        roi_padding=int(roi_padding),
        output_format=output_format,
        quality=int(quality),
        save_debug=save_debug,
        resume=resume,
    )
    config.validate()
    return config


def extract_preview_frame(input_video: str | Path | None) -> np.ndarray | None:
    """Read the first video frame as RGB for interactive region selection."""
    if input_video is None or not str(input_video).strip():
        return None
    capture = cv2.VideoCapture(str(input_video))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read a preview frame from {input_video}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def region_from_points(
    first: tuple[int, int],
    second: tuple[int, int],
    frame_width: int,
    frame_height: int,
) -> Region:
    """Build a clamped positive rectangle from two opposite-corner clicks."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    x1 = min(max(first[0], 0), frame_width - 1)
    y1 = min(max(first[1], 0), frame_height - 1)
    x2 = min(max(second[0], 0), frame_width - 1)
    y2 = min(max(second[1], 0), frame_height - 1)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return Region(
        x=left,
        y=top,
        width=max(1, right - left + 1),
        height=max(1, bottom - top + 1),
    )


def update_region_selection(
    frame: np.ndarray | None,
    points: list[list[int]] | None,
    point: tuple[int, int],
) -> tuple[list[list[int]], float, float, float, float, bool, np.ndarray, str]:
    """Legacy two-click region helper retained for API compatibility and tests."""
    if frame is None:
        raise ValueError("Upload a video before selecting a watermark region")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Preview frame must be an RGB image")
    frame_height, frame_width = frame.shape[:2]
    px = min(max(int(point[0]), 0), frame_width - 1)
    py = min(max(int(point[1]), 0), frame_height - 1)
    current = [] if not points or len(points) >= 2 else [list(points[0])]
    current.append([px, py])
    overlay = frame.copy()
    if len(current) == 1:
        cv2.drawMarker(
            overlay,
            (px, py),
            (255, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=18,
            thickness=2,
        )
        return (
            current,
            float(px),
            float(py),
            1.0,
            1.0,
            True,
            overlay,
            "First corner selected. Click the opposite corner.",
        )
    region = region_from_points(
        (current[0][0], current[0][1]),
        (current[1][0], current[1][1]),
        frame_width,
        frame_height,
    )
    cv2.rectangle(
        overlay,
        (region.x, region.y),
        (region.x + region.width - 1, region.y + region.height - 1),
        (255, 255, 255),
        2,
    )
    status = (
        f"Selected region: x={region.x}, y={region.y}, "
        f"width={region.width}, height={region.height}."
    )
    return (
        current,
        float(region.x),
        float(region.y),
        float(region.width),
        float(region.height),
        True,
        overlay,
        status,
    )


def regions_from_annotation(annotation: dict[str, Any] | None) -> list[Region]:
    """Convert the selector's bounding boxes into pipeline regions."""
    regions: list[Region] = []
    for box in (annotation or {}).get("boxes") or []:
        left, right = sorted((round(float(box["xmin"])), round(float(box["xmax"]))))
        top, bottom = sorted((round(float(box["ymin"])), round(float(box["ymax"]))))
        regions.append(
            Region(
                x=max(0, left),
                y=max(0, top),
                width=max(1, right - left),
                height=max(1, bottom - top),
            )
        )
    return regions


def region_from_annotation(annotation: dict[str, Any] | None) -> Region | None:
    """Return only the first selected region."""
    regions = regions_from_annotation(annotation)
    return regions[0] if regions else None


def process_video(
    input_video: str | Path,
    propainter_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_reporter: ProgressReporter | None = None,
    cancel: CancelToken | None = None,
    segmenter: Sam21Segmenter | None = None,
    error_factory: Callable[[str], Exception] = ValueError,
    **settings: Any,
) -> tuple[str, str, str]:
    """Run one UI request and return video path, report path, and status text.

    ``settings`` accepts every other option of ``build_pipeline_config``.
    """
    try:
        config = build_pipeline_config(input_video, propainter_dir, output_dir, **settings)
    except ValueError as exc:
        raise error_factory(_describe_input_error(exc)) from exc
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    result = WatermarkRemovalPipeline(
        config,
        progress_reporter=progress_reporter,
        cancel=cancel,
        segmenter=segmenter,
    ).run()
    return str(result), str(config.report_path), "Processing completed successfully."


def _describe_input_error(error: ValueError) -> str:
    """Render a configuration failure as actionable guidance for the UI."""
    return (
        f"Invalid input: {error}. "
        "Correct the setting and run preflight to confirm the ProPainter "
        "environment before processing."
    )


class _Handlers:
    """Event handlers of one app. Per-tab state lives in Gradio states and UI sessions."""

    def __init__(self, gr: Any, annotator: Any) -> None:
        self.gr = gr
        self.annotator = annotator
        self.sessions = SessionStore()
        self._segmenter: Sam21Segmenter | None = None
        self.mask = MaskHandlers(gr, self.sessions, self.segmenter, self._check_config)

    def segmenter(self, model: str) -> Sam21Segmenter:
        """Keep one model loaded, so repeated previews are quick."""
        if self._segmenter is None or self._segmenter.model != model:
            if self._segmenter is not None:
                self._segmenter.close()
            self._segmenter = Sam21Segmenter(model)
        return self._segmenter

    def _check_config(self, values: dict[str, Any]) -> PipelineConfig:
        """Return the configuration for the check of the mask, which needs no ProPainter yet."""
        problem = _missing_input({**values, "propainter_dir": "unused"})
        if problem:
            raise self.gr.Error(problem)
        return build_pipeline_config(**_run_settings({**values, "review": None}))

    # Input video and keyframe

    def load_video(self, path: str | None) -> tuple[Any, ...]:
        gr = self.gr
        if not path:
            return self.clear_video()
        try:
            info = read_video_info(path)
            keyframe = info.frame_count // 3
            thumbnails, selected = read_thumbnails(info, keyframe)
            frame = read_frame_rgb(info.path, keyframe)
        except (RuntimeError, OSError) as exc:
            gr.Warning(f"This file could not be opened as a video. {exc}")
            return self.clear_video()
        return (
            None,
            info,
            render_file_card(info),
            gr.update(maximum=max(1, info.frame_count - 1), value=keyframe, interactive=True),
            render_keyframe_total(info, keyframe),
            gr.update(value=thumbnails, selected_index=selected),
            {"image": frame, "boxes": []},
            None,
            None,
            "",
        )

    def clear_video(self) -> tuple[Any, ...]:
        gr = self.gr
        return (
            None,
            None,
            render_file_card(None),
            gr.update(value=0, interactive=False),
            render_keyframe_total(None),
            gr.update(value=[], selected_index=None),
            None,
            None,
            None,
            "",
        )

    def show_keyframe(
        self,
        info: VideoInfo | None,
        keyframe: float,
        annotation: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        """Show another frame and keep the boxes; the mask must be confirmed again."""
        gr = self.gr
        if info is None:
            return gr.skip(), gr.skip(), None, None, gr.skip()
        index = min(max(0, int(keyframe)), info.frame_count - 1)
        thumbnails, selected = read_thumbnails(info, index)
        boxes = (annotation or {}).get("boxes") or []
        return (
            gr.update(value=thumbnails, selected_index=selected),
            {"image": read_frame_rgb(info.path, index), "boxes": boxes},
            None,
            None,
            render_keyframe_total(info, index),
        )

    # Region and mask

    def set_mode(self, mode: str, annotation: dict[str, Any] | None) -> Any:
        single = mode == SINGLE_MODE
        if annotation and single:
            annotation = {**annotation, "boxes": (annotation.get("boxes") or [])[:1]}
        return self.annotator(value=annotation, single_box=single)

    def find_logo(
        self, info: VideoInfo | None, annotation: dict[str, Any] | None, mode: str
    ) -> tuple[Any, Any, Any]:
        """Suggest boxes for overlays that stay in place; the user can still move them."""
        gr = self.gr
        if info is None or not annotation:
            raise gr.Error("Upload a video first.")
        regions = find_static_overlays(sample_video(Path(info.path)))
        if not regions:
            gr.Info(
                "No fixed logo found. Jumping logos, subtitles and videos without camera "
                "movement need a box drawn by hand."
            )
            return gr.skip(), gr.skip(), gr.skip()
        chosen = regions[:1] if mode == SINGLE_MODE else regions
        return {**annotation, "boxes": [_box(region) for region in chosen]}, None, None

    def find_subtitles(self, info: VideoInfo | None) -> tuple[Any, ...]:
        """Suggest a box around the subtitles and go to a frame that shows some."""
        gr = self.gr
        if info is None:
            raise gr.Error("Upload a video first.")
        found = find_subtitles(Path(info.path))
        if found is None:
            gr.Info(
                "No subtitles found. The search looks for centred text that changes; draw a box "
                "by hand for other text."
            )
            return tuple(gr.skip() for _ in range(6))
        annotation = {"image": None, "boxes": [_box(found.region)]}
        return (found.keyframe, *self.show_keyframe(info, found.keyframe, annotation))

    def confirm_region(
        self,
        info: VideoInfo | None,
        keyframe: float,
        annotation: dict[str, Any] | None,
        mode: str,
        source: str,
        model: str,
        opacity: float,
    ) -> tuple[Any, Any]:
        gr = self.gr
        if info is None:
            raise gr.Error("Upload a video first.")
        selected = _selected_regions(annotation, mode)
        if not selected:
            raise gr.Error("Drag a box around the watermark first.")
        frame = read_frame_rgb(info.path, int(keyframe))
        regions = [region.clamp(info.width, info.height) for region in selected]
        if source == SAM_SOURCE:
            if not sam_available():
                raise gr.Error('SAM 2.1 is not installed. Run: pip install -e ".[sam]"')
            samples = (picture for _, picture in iter_frames(Path(info.path), SAMPLES))
            mask = self.segmenter(model).segment(
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), regions, find_lasting_shapes(samples, regions)
            )
        else:
            mask = np.zeros(frame.shape[:2], np.uint8)
            for region in regions:
                rows = slice(region.y, region.y + region.height)
                mask[rows, region.x : region.x + region.width] = 255
        preview = MaskPreview(frame, mask, int(keyframe), tuple(selected))
        return preview, self.mask.show_mask(preview, opacity)

    def toggle_comparison(self, shown: bool) -> tuple[Any, ...]:
        """Switch between the finished video and the before/after view."""
        gr = self.gr
        label = "Before / After" if shown else "Result Only"
        return (
            not shown,
            gr.update(value=label),
            gr.update(visible=shown),
            gr.update(visible=not shown),
        )


    # Preflight and command line

    def preflight(self, values: dict[str, Any]) -> tuple[Any, str, str]:
        report = build_ui_preflight_report(
            values["video"].path if values["video"] else None,
            values["propainter_dir"],
            values["output_dir"] or DEFAULT_OUTPUT_DIR,
            propainter_python=values["propainter_python"],
            save_debug=values["save_debug"],
            use_sam=values["mask_source"] == SAM_SOURCE and not values["mask_dir"],
            output_format=FORMATS[values["output_format"]],
            diffueraser_dir=values["diffueraser_dir"] or ""
            if values["engine"] == DIFFUERASER_ENGINE
            else None,
            diffueraser_python=values["diffueraser_python"],
        )
        verdict = "All Good" if report.ready else "Needs Attention"
        marker = "preflight-ok" if report.ready else "preflight-bad"
        return (
            self.gr.update(label=f"Preflight Check: {verdict}", open=not report.ready),
            f'<span class="{marker}"></span>',
            report.markdown,
        )

    @staticmethod
    def command_line(values: dict[str, Any]) -> str:
        if not values["video"]:
            return "Upload a video to see the matching command."
        try:
            config = build_pipeline_config(**_run_settings(values))
        except ValueError as exc:
            return f"The current settings are not valid: {exc}"
        return "watermark-remove " + subprocess.list2cmdline(config_to_args(config))

    # Run

    def start(
        self, values: dict[str, Any], session_key: str | None, test: bool = False
    ) -> Iterator[tuple[Any, ...]]:
        """Process the video, or only a short part around the keyframe as a test."""
        gr = self.gr
        session = self.sessions.get(session_key)
        problem = _missing_input(values)
        if problem:
            raise gr.Error(problem)
        settings = _run_settings(values)
        if test:
            info: VideoInfo = values["video"]
            first, last = range_around_keyframe(info, values["keyframe"])
            if not frames_in_ranges(settings["time_ranges"], info.fps, last - first, first):
                raise gr.Error("The keyframe is outside the chosen times. Move it to one of them.")
            settings["frame_range"] = (first, last)
            settings["output_dir"] = Path(tempfile.mkdtemp(prefix="alpha_wm_test_"))
            settings["resume"] = False
        use_sam = settings["mask_source"] == "sam"
        segmenter = self.segmenter(settings["sam_model"]) if use_sam else None
        if not use_sam and self._segmenter is not None:
            self._segmenter.close()

        comparison: list[str] = []
        playable: list[str] = []

        def job(report: ProgressReporter, cancel: CancelToken) -> tuple[str, str, str]:
            result = process_video(
                progress_reporter=report, cancel=cancel, segmenter=segmenter, **settings
            )
            report(PipelineProgress(1.0, "preview", "Preparing the before/after view"))
            folder = Path(tempfile.mkdtemp(prefix="alpha_wm_compare_"))
            runner, video = SubprocessCommandRunner(cancel), Path(result[0])
            try:
                if settings["output_format"] != "h264":
                    copy = make_browser_copy(video, folder / video.name, runner)
                    playable.append(str(copy))
                view = make_comparison(
                    Path(settings["input_video"]),
                    video,
                    folder / "compare.mp4",
                    runner,
                    settings.get("frame_range"),
                )
            except RuntimeError as exc:
                # The result is finished; only the view is missing.
                report(PipelineProgress(1.0, "preview", f"No before/after view: {exc}"))
            else:
                comparison.append(str(view))
            return result

        for snapshot in session.run(job):
            outputs = self._run_outputs(
                snapshot,
                render_log(session.log),
                test,
                resumable=bool(settings["resume"]),
                playable=playable[0] if playable else None,
            )
            if snapshot.state == "done" and comparison:
                yield (*outputs, comparison[0], gr.update(interactive=True))
            else:
                yield (*outputs, gr.skip(), gr.skip())

    def _run_outputs(
        self,
        snapshot: RunSnapshot,
        log: str,
        test: bool,
        *,
        resumable: bool = False,
        playable: str | None = None,
    ) -> tuple[Any, ...]:
        gr = self.gr
        running = snapshot.state == "running"
        progress = render_progress(snapshot.fraction, snapshot.message, snapshot.elapsed, running)
        buttons = [gr.update(interactive=not running)] * 3 + [gr.update(interactive=running)]
        if snapshot.state != "done" or snapshot.video is None or snapshot.report is None:
            titles = {
                "running": "Testing a short part" if test else "Processing",
                "stopped": "Run stopped",
                "failed": "Last run failed",
            }
            # Tool output can be long; the full text is in the log.
            detail = snapshot.message.strip().splitlines()[0][:220]
            if snapshot.state == "stopped" and resumable:
                detail = "Start Processing continues where it stopped, with the same settings."
            status = render_run_status(snapshot.state, titles[snapshot.state], detail)
            return (progress, log, status, *buttons, *[gr.skip()] * 7)

        if test:
            status = render_run_status(
                "done",
                "Test finished",
                "Happy with it? Start Processing runs the whole video with the same settings.",
            )
            shown = playable or snapshot.video
            return (progress, log, status, *buttons, shown, *[gr.skip()] * 6)

        rows = read_report_rows(snapshot.report)
        output = Path(snapshot.video)
        status = render_run_status(
            "done",
            "Last run completed successfully",
            f"Output: {Path(output.parent.name, output.name)}",
            full_detail=snapshot.video,
        )
        return (
            progress,
            log,
            status,
            *buttons,
            playable or _servable_copy(snapshot.video),
            snapshot.video,
            gr.update(interactive=True),
            gr.update(interactive=True),
            render_report_summary(rows),
            rows,
            gr.update(value=_servable_copy(snapshot.report), interactive=True),
        )

    def start_batch(
        self,
        values: dict[str, Any],
        folder: str,
        output: str,
        session_key: str | None,
    ) -> Iterator[tuple[Any, ...]]:
        """Process a folder with the box and the settings of the Main and Settings tabs."""
        gr = self.gr
        problem = _missing_input(values)
        if problem:
            raise gr.Error(f"{problem} The batch uses the box and settings of one example video.")
        if not str(folder or "").strip():
            raise gr.Error("Choose a folder with videos first.")
        source = Path(folder.strip()).expanduser()
        try:
            videos = find_videos(source)
            # Per-frame masks belong to a single video.
            settings = _run_settings({**values, "review": None})
            settings["mask_dir"] = None
            if values["review"] is not None:
                settings["key_mask"] = values["review"].config.key_mask
            template = build_pipeline_config(**settings)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        if not videos:
            raise gr.Error("This folder contains no videos.")
        target = Path(output.strip()).expanduser() if (output or "").strip() else source / "clean"
        example: VideoInfo = values["video"]
        use_sam = template.mask_source == "sam"
        segmenter = self.segmenter(template.sam_model) if use_sam else None
        session = self.sessions.get(session_key)
        latest: dict[str, list[BatchItem]] = {"items": [BatchItem(video) for video in videos]}

        def job(report: ProgressReporter, cancel: CancelToken) -> tuple[str, str, str]:
            def run_one(config: PipelineConfig) -> Path:
                return WatermarkRemovalPipeline(
                    config, progress_reporter=report, cancel=cancel, segmenter=segmenter
                ).run()

            for items in run_batch(
                videos,
                target,
                template,
                run_one,
                drawn_on=(example.width, example.height),
                cancel=cancel,
            ):
                latest["items"] = items
            cancel.raise_if_cancelled()
            failed = sum(item.state == "failed" for item in latest["items"])
            done = len(videos) - failed
            return str(target), "", f"{done} of {len(videos)} videos finished, {failed} failed."

        for snapshot in session.run(job):
            running = snapshot.state == "running"
            yield (
                render_progress(snapshot.fraction, snapshot.message, snapshot.elapsed, running),
                batch_rows(latest["items"]),
                gr.update(interactive=not running),
                gr.update(interactive=running),
            )

    def stop_batch(self, session_key: str | None) -> Any:
        self.sessions.get(session_key).stop()
        return self.gr.update(interactive=False)

    def choose_batch_folder(self, current: str) -> Any:
        return self.browse(current or str(Path.home()))

    def stop(self, session_key: str | None) -> tuple[Any, str]:
        session = self.sessions.get(session_key)
        session.stop()
        return self.gr.update(interactive=False), render_log(session.log)

    def clear_log(self, session_key: str | None) -> str:
        session = self.sessions.get(session_key)
        session.log.clear()
        return render_log(session.log)

    def save_paths(
        self, directory: str, python: str, refiner_directory: str, refiner_python: str
    ) -> None:
        """Remember the paths for the next start."""
        gr = self.gr
        folder, program = _optional_path(directory), _optional_path(python)
        if folder is None or not (folder / "inference_propainter.py").is_file():
            raise gr.Error("This is not a ProPainter directory: inference_propainter.py is missing.")
        if program is not None and not program.is_file():
            raise gr.Error("The Python executable does not exist.")
        paths = {DIR_ENV_VAR: str(folder), PYTHON_ENV_VAR: str(program or "")}
        # Without DiffuEraser, its lines do not clutter the file.
        refiner = _optional_path(refiner_directory)
        if refiner is not None:
            paths[DIFFUERASER_DIR_ENV_VAR] = str(refiner)
            paths[DIFFUERASER_PYTHON_ENV_VAR] = str(_optional_path(refiner_python) or "")
        try:
            file = save_env_values(paths)
        except (OSError, ValueError) as exc:
            raise gr.Error(f"The paths could not be saved. {exc}") from exc
        gr.Info(f"Saved in {file}. The paths are filled in at the next start.")

    # Desktop actions

    def browse(self, current: str) -> Any:
        try:
            chosen = choose_folder(_output_path(current))
        except RuntimeError as exc:
            raise self.gr.Error(str(exc)) from exc
        return self.gr.skip() if chosen is None else str(chosen)

    def open_output(self, current: str) -> None:
        folder = _output_path(current)
        folder.mkdir(parents=True, exist_ok=True)
        open_path(folder)

    def play(self, result: str | None) -> None:
        self._open_result(result, folder=False)

    def open_result_folder(self, result: str | None) -> None:
        self._open_result(result, folder=True)

    def _open_result(self, result: str | None, *, folder: bool) -> None:
        if not result or not Path(result).exists():
            raise self.gr.Error("The output file no longer exists.")
        open_path(Path(result).parent if folder else Path(result))


def _box(region: Region) -> dict[str, Any]:
    """Return a region in the format of the box selector."""
    return {
        "xmin": region.x,
        "ymin": region.y,
        "xmax": region.x + region.width,
        "ymax": region.y + region.height,
        "label": "Watermark",
        "color": (47, 139, 255),
    }


def _output_path(value: str | None) -> Path:
    return Path((value or "").strip() or DEFAULT_OUTPUT_DIR).expanduser().resolve()


def range_around_keyframe(info: VideoInfo, keyframe: float) -> tuple[int, int]:
    """Return about two seconds around the keyframe, kept inside the video."""
    length = min(info.frame_count, max(16, round(TEST_SECONDS * info.fps)))
    start = min(max(0, int(keyframe) - length // 2), info.frame_count - length)
    return start, start + length


def _selected_regions(annotation: dict[str, Any] | None, mode: str) -> list[Region]:
    regions = regions_from_annotation(annotation)
    return regions[:1] if mode == SINGLE_MODE else regions


def _missing_input(values: dict[str, Any]) -> str | None:
    if not values["video"]:
        return "Upload a video first."
    if not str(values["propainter_dir"] or "").strip():
        return "Set the ProPainter directory in the Settings tab first."
    if values["engine"] == DIFFUERASER_ENGINE and not str(values["diffueraser_dir"] or "").strip():
        return "Set the DiffuEraser directory in the Settings tab first, or choose ProPainter."
    if not values["mask_dir"] and not _selected_regions(values["annotation"], values["mode"]):
        return "Drag a box around the watermark first."
    preview: MaskPreview | None = values["mask_preview"]
    if _key_mask(values) and preview is not None:
        regions = tuple(_selected_regions(values["annotation"], values["mode"]))
        if (preview.keyframe, preview.regions) != (int(values["keyframe"]), regions):
            return "The box or the keyframe changed after the correction. Confirm the region again."
    try:
        ranges = parse_time_ranges(values["time_ranges"] or "")
    except ValueError as exc:
        return f"Check the times under Remove Only Between: {exc}."
    info: VideoInfo = values["video"]
    parts = frames_in_ranges(ranges, info.fps, info.frame_count)
    if not parts:
        return "None of the times under Remove Only Between is inside this video."
    review: MaskReview | None = values["review"]
    if review is not None and not values["mask_dir"]:
        regions = tuple(_selected_regions(values["annotation"], values["mode"]))
        if review.config.regions != regions:
            return "The box changed after the check. Confirm the region again."
        # A container can overstate its length by a few frames.
        if ranges and not review.covers(parts):
            return "The times changed after the check. Confirm the region and check again."
    return None


def _key_mask(values: dict[str, Any]) -> str | None:
    """Return the mask corrected by hand, unless the user's own masks replace it."""
    preview: MaskPreview | None = values["mask_preview"]
    return None if preview is None or values["mask_dir"] else preview.file


def _run_settings(values: dict[str, Any]) -> dict[str, Any]:
    """Map the UI controls to the arguments of build_pipeline_config()."""
    passthrough = (
        "propainter_dir",
        "propainter_python",
        "mask_dir",
        "sam_model",
        "keyframe",
        "temporal_radius",
        "chunk_size",
        "scene_threshold",
        "min_scene_length",
        "motion_compensation",
        "detail_recovery",
        "alpha_inpaint_threshold",
        "analytic_confidence_min",
        "residual_dilate",
        "neighbor_length",
        "ref_stride",
        "resize_ratio",
        "fp16",
        "roi_padding",
        "save_debug",
        "quality",
        "resume",
        "diffueraser_dir",
        "diffueraser_python",
    )
    review: MaskReview | None = values["review"]
    mask_dir = values["mask_dir"] or (review.directory if review is not None else None)
    use_sam = values["mask_source"] == SAM_SOURCE and not mask_dir
    return {
        **{name: values[name] for name in passthrough},
        "mask_dir": mask_dir,
        "input_video": values["video"].path,
        "output_dir": _output_path(values["output_dir"]),
        "regions": _selected_regions(values["annotation"], values["mode"]),
        "key_mask": None if mask_dir else _key_mask(values),
        "time_ranges": parse_time_ranges(values["time_ranges"] or ""),
        "mask_source": "sam" if use_sam else "region",
        "recovery": "analytic" if values["recovery"] == ANALYTIC_RECOVERY else "inpaint",
        "output_format": FORMATS[values["output_format"]],
        "engine": "diffueraser" if values["engine"] == DIFFUERASER_ENGINE else "propainter",
    }


def _servable_copy(path: str) -> str:
    """Copy a result into the temp area; Gradio refuses to serve arbitrary folders."""
    folder = Path(tempfile.mkdtemp(prefix="alpha_wm_preview_"))
    return str(shutil.copy2(path, folder))


def _build_input_column(gr: Any, ui: dict[str, Any]) -> None:
    with gr.Column(elem_classes=["card"]):
        gr.HTML(render_step(1, "Input Video"))
        ui["upload"] = gr.File(
            file_types=VIDEO_TYPES, show_label=False, height=122, elem_id="upload"
        )
        with gr.Row(elem_id="file-row"):
            ui["file_card"] = gr.HTML(render_file_card(None))
            ui["clear"] = gr.Button(
                "Remove video", elem_classes=["i-close", "icon-only"], elem_id="clear-video"
            )
        # Outside the accordion, whose content is not rendered while it is closed.
        ui["preflight_state"] = gr.HTML(
            '<span class="preflight-idle"></span>', elem_classes=["state-marker"]
        )
        with gr.Accordion("Preflight Check: Not run yet", open=False, elem_id="preflight") as box:
            ui["preflight_report"] = gr.Markdown(
                "Checks the video, FFmpeg, disk space, SAM 2.1 and ProPainter."
            )
            ui["preflight_run"] = gr.Button("Check again", size="sm")
        ui["preflight_box"] = box

    with gr.Column(elem_classes=["card"]):
        gr.HTML(render_step(2, "Processing Mode"))
        ui["mode"] = gr.Radio(
            [SINGLE_MODE, MULTIPLE_MODE],
            value=SINGLE_MODE,
            show_label=False,
            container=False,
            elem_id="mode",
        )
        with gr.Column(elem_classes=["divider"]):
            ui["keyframe"] = gr.Slider(
                0,
                1,
                value=0,
                step=1,
                label="Keyframe to Prompt",
                interactive=False,
                elem_id="keyframe",
            )
            ui["keyframe_total"] = gr.HTML(render_keyframe_total(None))
            ui["thumbs"] = gr.Gallery(
                columns=5,
                show_label=False,
                container=False,
                allow_preview=False,
                interactive=False,
                buttons=[],
                height="auto",
                elem_id="thumbs",
            )
        with gr.Column(elem_classes=["divider"]):
            ui["time_ranges"] = gr.Textbox(
                label="Remove Only Between (optional)",
                placeholder="0:05-0:12, 1:30-1:45",
                info="Leave blank for the whole video. 1:30- means from there to the end.",
                max_lines=1,
                elem_id="time-ranges",
            )

    with gr.Column(elem_classes=["card"], elem_id="execution"):
        gr.HTML(render_step(4, "Execution"))
        with gr.Row():
            ui["start"] = gr.Button(
                "Start Processing", variant="primary", scale=2, elem_classes=["i-play"]
            )
            ui["stop"] = gr.Button("Stop", scale=1, interactive=False, elem_classes=["i-stop"])
        ui["test"] = gr.Button("Test 2 Seconds First", elem_id="test-run", elem_classes=["i-test"])

    with gr.Accordion("Advanced CLI / Config", open=False, elem_classes=["card"]) as advanced:
        ui["command"] = gr.Textbox(
            "Upload a video to see the matching command.",
            label="Same run on the command line",
            lines=4,
            max_lines=10,
            interactive=False,
            buttons=["copy"],
        )
    ui["advanced"] = advanced


def _build_region_column(gr: Any, annotator: Any, ui: dict[str, Any]) -> None:
    with gr.Column(elem_classes=["card"]):
        with gr.Row(elem_classes=["card-head"]):
            gr.HTML(render_step(5, "Select Watermark Region"))
            ui["reset"] = gr.Button("Reset", size="sm", elem_classes=["i-reset"])
        with gr.Row(elem_id="finders"):
            ui["find"] = gr.Button("Find Logo", size="sm", elem_classes=["i-find"])
            ui["find_subtitles"] = gr.Button("Find Subtitles", size="sm", elem_classes=["i-text"])
        ui["annotation"] = annotator(
            value=None,
            image_type="numpy",
            single_box=True,
            disable_edit_boxes=True,
            show_download_button=False,
            show_clear_button=False,
            show_remove_button=True,
            boxes_alpha=0.12,
            box_thickness=2,
            box_selected_thickness=2,
            box_min_size=4,
            handle_size=9,
            label_list=["Watermark"],
            label_colors=["#2f8bff"],
            use_default_label=True,
            sources=[],
            show_label=False,
            container=False,
            elem_id="region",
        )
        gr.Markdown(
            "Drag the box to enclose the watermark, then click Confirm Region.  \n"
            "You can adjust it on any keyframe.",
            elem_classes=["hint"],
        )
        ui["confirm"] = gr.Button("Confirm Region", elem_id="confirm", elem_classes=["i-check"])
        with gr.Column(elem_classes=["divider"]):
            with gr.Row(elem_classes=["card-head"]):
                ui["mask_title"] = gr.HTML(render_mask_title(None))
                ui["edit_mask"] = gr.Button(
                    "Edit Mask", size="sm", interactive=False, elem_classes=["i-brush"]
                )
            with gr.Column() as view:
                ui["mask_image"] = gr.Image(
                    show_label=False,
                    interactive=False,
                    container=False,
                    buttons=[],
                    elem_id="mask-preview",
                )
                ui["opacity"] = gr.Slider(
                    0,
                    100,
                    value=60,
                    step=1,
                    label="Mask Opacity",
                    elem_id="opacity",
                )
                ui["check"] = gr.Button(
                    "Check Mask in Whole Video", interactive=False, elem_classes=["i-main"]
                )
                with gr.Column(visible=False, elem_id="review") as review:
                    ui["review_frame"] = gr.Slider(
                        0, 1, value=0, step=1, label="Frame", elem_id="review-frame"
                    )
                    with gr.Row(elem_classes=["card-head"]):
                        ui["review_summary"] = gr.HTML(render_review_summary([]))
                        ui["next_place"] = gr.Button("Next Place", size="sm")
                ui["review_box"] = review
            with gr.Column(visible=False) as editor:
                ui["mask_editor"] = gr.ImageEditor(
                    show_label=False,
                    container=False,
                    sources=(),
                    transforms=(),
                    layers=gr.LayerOptions(allow_additional_layers=False),
                    brush=gr.Brush(
                        colors=[(f"rgb{PAINT_COLOR}", PAINT_OPACITY)], color_mode="fixed"
                    ),
                    buttons=[],
                    format="png",
                    height=264,
                    elem_id="mask-editor",
                )
                gr.Markdown(
                    "Paint what is missing, erase what does not belong to the watermark.",
                    elem_classes=["hint"],
                )
                with gr.Row(elem_id="mask-actions"):
                    ui["cancel_mask"] = gr.Button("Cancel")
                    ui["apply_mask"] = gr.Button("Use This Mask", elem_classes=["i-check"])
            ui["mask_view"], ui["mask_edit"] = view, editor


def _build_output_column(gr: Any, ui: dict[str, Any]) -> None:
    with gr.Column(elem_classes=["card"]):
        with gr.Row(elem_classes=["card-head"]):
            gr.HTML(
                render_step(6, "Output Preview", '<span class="pill">Preview (processed)</span>')
            )
            ui["compare"] = gr.Button(
                "Before / After", size="sm", interactive=False, elem_classes=["i-compare"]
            )
        ui["result"] = gr.Video(
            show_label=False, interactive=False, container=False, buttons=[], elem_id="result"
        )
        with gr.Column(visible=False) as view:
            gr.HTML(html_template=COMPARE_HTML, js_on_load=COMPARE_JS, elem_id="comparison")
        ui["compare_view"] = view
        # Drawn by the view above, which needs it in the page but not in sight.
        ui["compare_source"] = gr.Video(
            interactive=False, visible="hidden", buttons=[], elem_id="compare-source"
        )
    with gr.Column(elem_classes=["card"]):
        gr.HTML(render_step(7, "Progress"))
        ui["progress"] = gr.HTML(render_progress(0.0, "Ready", 0.0, running=False))
    with gr.Column(elem_classes=["card"], elem_id="log-card"):
        with gr.Row(elem_classes=["card-head"]):
            gr.HTML(render_step(8, "Log"))
            ui["clear_log"] = gr.Button("Clear", size="sm")
        ui["log"] = gr.HTML(render_log([]))


def _build_footer(gr: Any, ui: dict[str, Any]) -> None:
    with gr.Row(elem_id="footer"):
        with gr.Column(elem_classes=["card"], elem_id="output-card"), gr.Row():
            gr.Markdown("Output Directory", elem_classes=["footer-label"])
            ui["output_dir"] = gr.Textbox(
                DEFAULT_OUTPUT_DIR, show_label=False, container=False, scale=3
            )
            ui["browse"] = gr.Button(
                "Browse", scale=0, min_width=110, elem_classes=["i-folder"]
            )
            ui["open_output"] = gr.Button("Open Output Folder", scale=1, min_width=170)
        with gr.Column(elem_classes=["card"], elem_id="run-card"), gr.Row():
            ui["run_status"] = gr.HTML(
                render_run_status("idle", "No run yet", "The result appears here.")
            )
            ui["play"] = gr.Button(
                "Play", scale=0, min_width=100, interactive=False, elem_classes=["i-play"]
            )
            ui["open_result"] = gr.Button(
                "Open Folder", scale=0, min_width=150, interactive=False, elem_classes=["i-folder"]
            )


def _build_settings_tab(gr: Any, ui: dict[str, Any]) -> None:
    stored = load_env_defaults()
    with gr.Row(equal_height=False):
        with gr.Column():
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### ProPainter")
                ui["propainter_dir"] = gr.Textbox(
                    label="ProPainter directory",
                    value=stored.propainter_dir,
                    placeholder=r"C:\Work\ProPainter",
                )
                ui["propainter_python"] = gr.Textbox(
                    label="ProPainter Python executable",
                    value=stored.propainter_python,
                    placeholder="Leave blank to use the Python that runs this UI",
                    info="Python of the environment where ProPainter's dependencies are installed.",
                )
                ui["save_paths"] = gr.Button("Save Paths", elem_classes=["field-action"])
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### Watermark detection")
                ui["mask_source"] = gr.Radio(
                    [SAM_SOURCE, REGION_SOURCE],
                    value=SAM_SOURCE if sam_available() else REGION_SOURCE,
                    label="Mask",
                )
                ui["sam_model"] = gr.Dropdown(
                    list(SAM_MODELS),
                    value=DEFAULT_SAM_MODEL,
                    label="SAM 2.1 model",
                    info="Downloaded once on first use. Smaller models need less GPU memory.",
                )
                ui["mask_dir"] = gr.Textbox(
                    label="Per-frame mask directory (optional)",
                    placeholder="Your own masks, used instead of SAM 2.1 and the rectangle",
                )
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### Removal")
                ui["recovery"] = gr.Radio(
                    [FULL_RECOVERY, ANALYTIC_RECOVERY], value=FULL_RECOVERY, label="Method"
                )
                ui["detail_recovery"] = gr.Checkbox(
                    label="Recover real detail under translucent overlays",
                    value=True,
                    info="Computes the true picture from the opacity instead of inventing it.",
                )
                ui["engine"] = gr.Radio(
                    [PROPAINTER_ENGINE, DIFFUERASER_ENGINE],
                    value=PROPAINTER_ENGINE,
                    label="Engine",
                    info="DiffuEraser can help under opaque logos and subtitles. It invents "
                    "detail, and needs its own installation and at least 6 GB of free GPU memory.",
                )
                ui["diffueraser_dir"] = gr.Textbox(
                    label="DiffuEraser directory",
                    value=stored.diffueraser_dir,
                    placeholder=r"C:\Work\DiffuEraser",
                    visible=False,
                )
                ui["diffueraser_python"] = gr.Textbox(
                    label="DiffuEraser Python executable",
                    value=stored.diffueraser_python,
                    placeholder="Leave blank to use the Python that runs this UI",
                    visible=False,
                )
                ui["alpha_inpaint_threshold"] = gr.Slider(
                    0.0, 1.0, value=0.55, step=0.01, label="Alpha inpaint threshold", visible=False
                )
                ui["analytic_confidence_min"] = gr.Slider(
                    0.0,
                    1.0,
                    value=0.28,
                    step=0.01,
                    label="Minimum analytic confidence",
                    visible=False,
                )
                ui["motion_compensation"] = gr.Checkbox(
                    label="Optical-flow motion compensation", value=True, visible=False
                )
        with gr.Column():
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### Quality and speed")
                ui["preset"] = gr.Radio(
                    ["Fast", "Balanced", "High Quality"],
                    value="Balanced",
                    label="Processing preset",
                    info="Sets the values below. You can still change each of them.",
                )
                ui["resize_ratio"] = gr.Slider(
                    0.25, 1.0, value=0.75, step=0.05, label="Inpainting resolution"
                )
                ui["neighbor_length"] = gr.Slider(
                    1, 30, value=8, step=1, label="ProPainter neighbor length"
                )
                ui["ref_stride"] = gr.Slider(
                    1, 30, value=10, step=1, label="ProPainter reference stride"
                )
                ui["roi_padding"] = gr.Slider(
                    0,
                    128,
                    value=32,
                    step=4,
                    label="Area padding",
                    info="Pixels around the mask that ProPainter sees as context.",
                )
                ui["residual_dilate"] = gr.Slider(
                    0,
                    15,
                    value=3,
                    step=1,
                    label="Mask growth",
                    info="Raise this when a thin outline of the watermark remains.",
                )
                ui["fp16"] = gr.Checkbox(label="Half precision (less GPU memory)", value=True)
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### Finished video")
                ui["output_format"] = gr.Radio(
                    list(FORMATS), value=next(iter(FORMATS)), label="Format"
                )
                ui["quality"] = gr.Slider(
                    10,
                    MAX_QUALITY - 10,
                    value=18,
                    step=1,
                    label="Compression",
                    info="Lower is better and larger. 18 looks like the source.",
                )
                ui["resume"] = gr.Checkbox(
                    label="Continue stopped runs",
                    value=True,
                    info="Keeps finished parts in the output directory until the run is complete.",
                )
            with gr.Column(elem_classes=["card", "fields"]):
                gr.Markdown("### Scenes and debugging")
                ui["scene_threshold"] = gr.Slider(
                    -1.0, 1.0, value=0.62, step=0.01, label="Scene-cut threshold"
                )
                ui["min_scene_length"] = gr.Slider(
                    1, 120, value=10, step=1, label="Minimum scene length"
                )
                ui["chunk_size"] = gr.Slider(1, 96, value=24, step=1, label="Chunk size")
                ui["temporal_radius"] = gr.Slider(0, 10, value=2, step=1, label="Temporal radius")
                ui["save_debug"] = gr.Checkbox(label="Save debug frames", value=False)


def _build_report_tab(gr: Any, ui: dict[str, Any]) -> None:
    with gr.Column(elem_classes=["card"]):
        with gr.Row(elem_classes=["card-head"]):
            gr.Markdown("### Quality report of the last run")
            ui["report_file"] = gr.DownloadButton("Download CSV", interactive=False, size="sm")
        ui["report_summary"] = gr.HTML(render_report_summary([]))
        ui["report_table"] = gr.Dataframe(
            headers=REPORT_HEADERS, interactive=False, show_label=False, max_height=520
        )


def _build_batch_tab(gr: Any, ui: dict[str, Any]) -> None:
    with gr.Column(elem_classes=["card", "fields"]):
        gr.Markdown("### Process a whole folder")
        gr.Markdown(
            "Load one example video in the Main tab, draw the box and test it. "
            "The batch then uses the same box and settings for every video in the folder. "
            "Finished videos are skipped when you start again.",
            elem_classes=["batch-help"],
        )
        with gr.Row(elem_classes=["folder-row"]):
            ui["batch_folder"] = gr.Textbox(
                label="Folder with videos", placeholder=r"C:\Videos\Season 1", scale=5
            )
            ui["batch_browse"] = gr.Button(
                "Browse", scale=0, min_width=110, elem_classes=["i-folder"]
            )
        ui["batch_output"] = gr.Textbox(
            label="Output folder (optional)", placeholder="A folder named clean next to the videos"
        )
        with gr.Row(elem_classes=["batch-actions"]):
            ui["batch_start"] = gr.Button(
                "Start Batch", variant="primary", scale=0, min_width=200, elem_classes=["i-play"]
            )
            ui["batch_stop"] = gr.Button(
                "Stop", scale=0, min_width=120, interactive=False, elem_classes=["i-stop"]
            )
        ui["batch_progress"] = gr.HTML(render_progress(0.0, "Ready", 0.0, running=False))
        ui["batch_table"] = gr.Dataframe(
            headers=BATCH_HEADERS, interactive=False, show_label=False, max_height=480
        )


ABOUT_TEXT = """
### How it works
1. Upload a video and pick a frame where the watermark is easy to see.
2. Drag a box around the watermark and click **Confirm Region**. SAM 2.1 finds its exact shape.
3. Click **Start Processing**. SAM 2.1 tracks the mask through the whole video, ProPainter
   rebuilds the covered area from neighbouring frames, and the original audio is restored.

Only the masked pixels change. The rest of the picture stays as it was, apart from one
high-quality encoding pass.

### Good to know
- It works on visible watermarks inside the box you select.
- Everything runs on this computer. SAM 2.1 is downloaded once from Hugging Face.
- Use it only on videos you own or have permission to edit.
"""


def build_app() -> Any:
    """Build the optional local Gradio application."""
    try:
        import gradio as gr  # type: ignore[import-not-found, unused-ignore]
        from gradio_image_annotation import (  # type: ignore[import-not-found, import-untyped, unused-ignore]
            image_annotator,
        )
    except ImportError as exc:
        raise RuntimeError(
            'Gradio UI dependencies are not installed. Run: pip install -e ".[ui]"'
        ) from exc

    ui: dict[str, Any] = {}
    with gr.Blocks(
        title="Alpha-Aware Temporal Watermark Remover", analytics_enabled=False
    ) as app:
        gr.HTML(render_header(detect_gpu_name()))
        ui["video"] = gr.State(None)
        ui["mask_preview"] = gr.State(None)
        ui["review"] = gr.State(None, delete_callback=lambda kept: kept and kept.close())
        ui["comparing"] = gr.State(False)
        ui["last_output"] = gr.State(None)
        with gr.Tabs(elem_id="tabs"):
            with gr.Tab("Main"):
                with gr.Row(equal_height=False, elem_id="columns"):
                    with gr.Column(elem_id="col-input"):
                        _build_input_column(gr, ui)
                    with gr.Column(elem_id="col-region"):
                        _build_region_column(gr, image_annotator, ui)
                    with gr.Column(elem_id="col-output"):
                        _build_output_column(gr, ui)
                _build_footer(gr, ui)
            with gr.Tab("Batch", render_children=True):
                _build_batch_tab(gr, ui)
            with gr.Tab("Settings", render_children=True):
                _build_settings_tab(gr, ui)
            with gr.Tab("Quality Report", render_children=True):
                _build_report_tab(gr, ui)
            with gr.Tab("About"), gr.Column(elem_classes=["card", "prose-card"]):
                gr.Markdown(ABOUT_TEXT)
        _connect_events(gr, _Handlers(gr, image_annotator), ui)
    return app


CONTROL_NAMES = (
    "video",
    "annotation",
    "mask_preview",
    "review",
    "time_ranges",
    "mode",
    "keyframe",
    "output_dir",
    "propainter_dir",
    "propainter_python",
    "mask_source",
    "sam_model",
    "mask_dir",
    "recovery",
    "detail_recovery",
    "alpha_inpaint_threshold",
    "analytic_confidence_min",
    "motion_compensation",
    "resize_ratio",
    "neighbor_length",
    "ref_stride",
    "roi_padding",
    "residual_dilate",
    "fp16",
    "scene_threshold",
    "min_scene_length",
    "chunk_size",
    "temporal_radius",
    "save_debug",
    "output_format",
    "quality",
    "resume",
    "engine",
    "diffueraser_dir",
    "diffueraser_python",
)
ANALYTIC_CONTROLS = ("alpha_inpaint_threshold", "analytic_confidence_min", "motion_compensation")


def _connect_events(gr: Any, handlers: _Handlers, ui: dict[str, Any]) -> None:
    controls = {ui[name] for name in CONTROL_NAMES}

    def named(data: dict[Any, Any]) -> dict[str, Any]:
        return {name: data[ui[name]] for name in CONTROL_NAMES}

    def preflight(data: dict[Any, Any]) -> tuple[Any, str, str]:
        return handlers.preflight(named(data))

    def command_line(data: dict[Any, Any]) -> str:
        return handlers.command_line(named(data))

    # Gradio recognizes the request by its annotation, which must be the real class.
    def start(data: dict[Any, Any], request: Any) -> Iterator[tuple[Any, ...]]:
        yield from handlers.start(named(data), request.session_hash)

    def test(data: dict[Any, Any], request: Any) -> Iterator[tuple[Any, ...]]:
        yield from handlers.start(named(data), request.session_hash, test=True)

    def start_batch(data: dict[Any, Any], request: Any) -> Iterator[tuple[Any, ...]]:
        folder, output = data[ui["batch_folder"]], data[ui["batch_output"]]
        yield from handlers.start_batch(named(data), folder, output, request.session_hash)

    def check(data: dict[Any, Any], request: Any) -> Iterator[tuple[Any, ...]]:
        values = {**named(data), "opacity": data[ui["opacity"]]}
        yield from handlers.mask.check(values, request.session_hash)

    def apply_mask(data: dict[Any, Any], request: Any) -> Iterator[tuple[Any, ...]]:
        values = {**named(data), "opacity": data[ui["opacity"]]}
        drawing = data[ui["mask_editor"]]
        yield from handlers.mask.apply_correction(values, drawing, request.session_hash)

    def stop_batch(request: Any) -> Any:
        return handlers.stop_batch(request.session_hash)

    def stop(request: Any) -> tuple[Any, str]:
        return handlers.stop(request.session_hash)

    def clear_log(request: Any) -> str:
        return handlers.clear_log(request.session_hash)

    def leave(request: Any) -> None:
        handlers.sessions.discard(request.session_hash)

    for handler in (start, test, start_batch, check, apply_mask, stop_batch, stop, clear_log, leave):
        handler.__annotations__["request"] = gr.Request

    def pick_thumbnail(event: Any, info: VideoInfo | None) -> Any:
        return gr.skip() if info is None else int(event.value["caption"])

    pick_thumbnail.__annotations__["event"] = gr.SelectData

    video_outputs = [
        ui[name]
        for name in (
            "upload",
            "video",
            "file_card",
            "keyframe",
            "keyframe_total",
            "thumbs",
            "annotation",
            "mask_preview",
            "mask_image",
            "time_ranges",
        )
    ]
    preflight_outputs = [ui["preflight_box"], ui["preflight_state"], ui["preflight_report"]]
    uploaded = ui["upload"].upload(handlers.load_video, ui["upload"], video_outputs)
    uploaded.then(preflight, controls, preflight_outputs)
    ui["clear"].click(handlers.clear_video, None, video_outputs)
    ui["preflight_run"].click(preflight, controls, preflight_outputs)

    keyframe_inputs = [ui["video"], ui["keyframe"], ui["annotation"]]
    keyframe_outputs = [
        ui[name] for name in ("thumbs", "annotation", "mask_preview", "mask_image", "keyframe_total")
    ]
    ui["keyframe"].release(handlers.show_keyframe, keyframe_inputs, keyframe_outputs)
    ui["thumbs"].select(pick_thumbnail, ui["video"], ui["keyframe"]).then(
        handlers.show_keyframe, keyframe_inputs, keyframe_outputs
    )

    ui["mode"].change(
        handlers.set_mode, [ui["mode"], ui["annotation"]], ui["annotation"]
    )
    ui["reset"].click(
        lambda annotation: (
            {**annotation, "boxes": []} if annotation else None,
            None,
            None,
        ),
        ui["annotation"],
        [ui["annotation"], ui["mask_preview"], ui["mask_image"]],
    )
    ui["find"].click(
        handlers.find_logo,
        [ui["video"], ui["annotation"], ui["mode"]],
        [ui["annotation"], ui["mask_preview"], ui["mask_image"]],
    )
    ui["find_subtitles"].click(
        handlers.find_subtitles, ui["video"], [ui["keyframe"], *keyframe_outputs]
    )
    ui["confirm"].click(
        handlers.confirm_region,
        [
            ui[name]
            for name in (
                "video",
                "keyframe",
                "annotation",
                "mode",
                "mask_source",
                "sam_model",
                "opacity",
            )
        ],
        [ui["mask_preview"], ui["mask_image"]],
        concurrency_id="gpu",
        concurrency_limit=1,
    )
    ui["opacity"].release(
        handlers.mask.show_mask, [ui["mask_preview"], ui["opacity"]], ui["mask_image"]
    )

    editor_outputs = [ui[name] for name in EDITOR_OUTPUTS]
    job_outputs = [ui[name] for name in JOB_OUTPUTS]
    frame_inputs = [ui["review"], ui["review_frame"], ui["opacity"]]
    frame_outputs = [ui["mask_preview"], ui["mask_image"]]
    ui["mask_preview"].change(
        handlers.mask.describe,
        [ui["mask_preview"], ui["review"]],
        [
            ui["mask_title"],
            *editor_outputs,
            *(ui[name] for name in ("review", "review_box", "review_summary", "next_place", "check")),
        ],
        show_progress="hidden",
    )
    ui["edit_mask"].click(
        handlers.mask.open_editor, ui["mask_preview"], [ui["mask_editor"], *editor_outputs]
    )
    ui["cancel_mask"].click(handlers.mask.close_editor, ui["mask_preview"], editor_outputs)
    ui["apply_mask"].click(
        apply_mask,
        controls | {ui["mask_editor"], ui["opacity"]},
        job_outputs,
        concurrency_id="gpu",
        concurrency_limit=1,
        show_progress="hidden",
    )
    ui["check"].click(
        check,
        controls | {ui["opacity"]},
        job_outputs,
        concurrency_id="gpu",
        concurrency_limit=1,
        show_progress="hidden",
    )
    # While the slider moves, only the newest position is worth showing.
    ui["review_frame"].input(
        handlers.mask.show_frame,
        frame_inputs,
        frame_outputs,
        trigger_mode="always_last",
        show_progress="hidden",
    )
    ui["next_place"].click(
        handlers.mask.show_next_place,
        frame_inputs,
        [ui["review_frame"], *frame_outputs],
        show_progress="hidden",
    )
    ui["compare"].click(
        handlers.toggle_comparison,
        ui["comparing"],
        [ui["comparing"], ui["compare"], ui["result"], ui["compare_view"]],
        show_progress="hidden",
    )

    run_outputs = [
        ui[name]
        for name in (
            "progress",
            "log",
            "run_status",
            "start",
            "test",
            "check",
            "stop",
            "result",
            "last_output",
            "play",
            "open_result",
            "report_summary",
            "report_table",
            "report_file",
            "compare_source",
            "compare",
        )
    ]
    for button, handler in (("start", start), ("test", test)):
        ui[button].click(
            handler,
            controls,
            run_outputs,
            concurrency_id="gpu",
            concurrency_limit=1,
            show_progress="hidden",
        )
    ui["batch_start"].click(
        start_batch,
        controls | {ui["batch_folder"], ui["batch_output"]},
        [ui[name] for name in ("batch_progress", "batch_table", "batch_start", "batch_stop")],
        concurrency_id="gpu",
        concurrency_limit=1,
        show_progress="hidden",
    )
    ui["batch_stop"].click(stop_batch, None, ui["batch_stop"], show_progress="hidden")
    ui["batch_browse"].click(
        handlers.choose_batch_folder, ui["batch_folder"], ui["batch_folder"]
    )
    ui["stop"].click(stop, None, [ui["stop"], ui["log"]], show_progress="hidden")
    ui["clear_log"].click(clear_log, None, ui["log"], show_progress="hidden")
    ui["advanced"].expand(command_line, controls, ui["command"])

    ui["browse"].click(handlers.browse, ui["output_dir"], ui["output_dir"])
    ui["save_paths"].click(
        handlers.save_paths,
        [
            ui[name]
            for name in (
                "propainter_dir",
                "propainter_python",
                "diffueraser_dir",
                "diffueraser_python",
            )
        ],
        None,
    )
    ui["engine"].change(
        lambda engine: [gr.update(visible=engine == DIFFUERASER_ENGINE)] * 2,
        ui["engine"],
        [ui["diffueraser_dir"], ui["diffueraser_python"]],
    )
    ui["open_output"].click(handlers.open_output, ui["output_dir"], None)
    ui["play"].click(handlers.play, ui["last_output"], None)
    ui["open_result"].click(handlers.open_result_folder, ui["last_output"], None)

    ui["preset"].change(
        preset_values,
        ui["preset"],
        [
            ui[name]
            for name in (
                "temporal_radius",
                "chunk_size",
                "motion_compensation",
                "neighbor_length",
                "ref_stride",
                "resize_ratio",
                "fp16",
                "roi_padding",
            )
        ],
    )
    ui["recovery"].change(
        lambda method: [gr.update(visible=method == ANALYTIC_RECOVERY)] * len(ANALYTIC_CONTROLS),
        ui["recovery"],
        [ui[name] for name in ANALYTIC_CONTROLS],
    )


def launch_app(**launch_options: Any) -> None:
    """Launch the app with the presentation options Gradio 6 expects at launch time."""
    app = build_app()
    import gradio as gr  # type: ignore[import-not-found, unused-ignore]

    app.launch(
        css=APP_CSS,
        head=APP_HEAD,
        theme=build_theme(gr),
        favicon_path=FAVICON,
        **launch_options,
    )


def main() -> None:
    launch_app(show_error=True, inbrowser=True)


if __name__ == "__main__":
    main()
