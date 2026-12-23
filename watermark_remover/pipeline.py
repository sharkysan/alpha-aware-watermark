from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .alpha import (
    blend_analytic,
    estimate_alpha_and_foreground,
    inverse_composite,
    residual_inpaint_mask,
    temporal_median,
)
from .alpha_recovery import fit_overlay, resting_places, sample_frames
from .cancellation import CancelToken
from .checkpoints import CheckpointStore
from .chunks import FrameChunk, iter_scene_chunks, plan_inpaint_segments
from .color import OutputSettings, probe_color
from .disk import ensure_pipeline_disk_space, estimate_disk_space
from .infra import (
    DiffuEraserAdapter,
    ProPainterAdapter,
    SubprocessCommandRunner,
    require_executable,
)
from .mask_providers import (
    DirectoryMaskProvider,
    FixedMaskProvider,
    MaskProvider,
    MultiRegionMaskProvider,
    PartMaskProvider,
    RegionMaskProvider,
)
from .masks import load_key_mask
from .models import PipelineConfig, QualityMetrics, Region
from .motion import aligned_temporal_median
from .ports import CommandRunner
from .progress import PipelineProgress, ProgressReporter, ignore_progress
from .reporting import write_quality_report
from .roi import (
    InpaintedPatch,
    composite_patches,
    crop_sequence,
    find_mask_rois,
    min_roi_side,
)
from .sam21 import Sam21Segmenter
from .scenes import Scene, clip_scenes, detect_scenes
from .time_ranges import frames_in_ranges
from .video import encode_frames, extract_frames, mux_original_audio, probe_video

# Pixels ProPainter may hold on the GPU per run (width x height x frames).
SEGMENT_PIXEL_BUDGET = 24_000_000
SEGMENT_MIN_FRAMES = 40
SEGMENT_MAX_FRAMES = 400
SEGMENT_CONTEXT_FRAMES = 8


@dataclass(frozen=True)
class _Workspace:
    """Directories holding the per-frame artifacts of one run."""

    temp: Path
    analytic: Path
    residual: Path
    debug: Path
    sam_masks: Path


class WatermarkRemovalPipeline:
    """Application service orchestrating the watermark-removal workflow."""

    def __init__(
        self,
        config: PipelineConfig,
        runner: CommandRunner | None = None,
        mask_provider: MaskProvider | None = None,
        progress_reporter: ProgressReporter | None = None,
        cancel: CancelToken | None = None,
        segmenter: Sam21Segmenter | None = None,
    ) -> None:
        self.config = config
        self._cancel = cancel or CancelToken()
        self.runner = runner or SubprocessCommandRunner(self._cancel)
        self._mask_provider = mask_provider
        self._progress_reporter = progress_reporter or ignore_progress
        self._segmenter = segmenter
        self._refiner = (
            DiffuEraserAdapter(config.diffueraser_dir, self.runner, config.diffueraser_python)
            if config.engine == "diffueraser" and config.diffueraser_dir is not None
            else None
        )

    def run(self) -> Path:
        self._report(0.01, "validation", "Validating configuration")
        self.config.validate()
        require_executable("ffmpeg")
        if not self.config.input_path.exists():
            raise FileNotFoundError(self.config.input_path)

        width, height, fps, frame_count = probe_video(self.config.input_path)
        if self.config.frame_range is not None:
            start, end = self.config.frame_range
            frame_count = min(end, frame_count or end) - start
        if frame_count > 0:
            self._parts(fps, frame_count)  # Fail before the slow steps, not after them.
        self._report(0.02, "preflight", "Checking disk space and processing prerequisites")
        self._preflight_disk_space(width, height, frame_count)
        inpainter = self._build_inpainter()
        inpainter.validate()
        if self._refiner is not None:
            self._refiner.validate()

        store = CheckpointStore(self.config) if self.config.resume else None
        if store is not None:
            store.prepare()
            self._report(0.03, "checkpoint", "Prepared resumable chunk checkpoints")

        output = OutputSettings(
            self.config.output_format,
            self.config.quality,
            probe_color(self.config.input_path, height),
        )
        with tempfile.TemporaryDirectory(prefix="alpha_wm_") as temp:
            work = self._workspace(Path(temp), store)
            self._report(0.04, "extracting", "Extracting source frames")
            frame_paths = extract_frames(
                self.config.input_path,
                work.temp / "frames",
                self.runner,
                self.config.frame_range,
                color=output.color,
                deep=output.deep,
            )
            self._report(0.10, "scenes", "Detecting scenes")
            scenes = detect_scenes(
                frame_paths,
                threshold=self.config.scene_threshold,
                min_scene_length=self.config.min_scene_length,
            )
            self._report(0.14, "scenes", f"Scenes detected: {len(scenes)}")

            parts = self._parts(fps, len(frame_paths))
            if self.config.time_ranges:
                covered = sum(part.length for part in parts)
                self._report(
                    0.14, "scenes", f"Removing the watermark in {covered} of {len(frame_paths)} frames"
                )
            mask_provider = self._mask_provider or self._build_mask_provider(
                width, height, frame_paths, parts, work
            )
            if self.config.time_ranges:
                mask_provider = PartMaskProvider(mask_provider, parts)
            metrics = self._prepare_frames(
                frame_paths, scenes, mask_provider, width, height, work, store
            )
            # Frames outside the parts still show the watermark. They must not be used to
            # fill the frames inside, so every part is inpainted on its own.
            pieces = [clip_scenes(scenes, part) for part in parts]
            generated = self._inpaint_and_encode(
                pieces, width, height, fps, work, inpainter, output, store
            )

            self._report(0.96, "muxing", "Restoring original audio and writing output video")
            mux_original_audio(
                generated,
                self.config.input_path,
                self.config.output_path,
                self.runner,
                self._time_range(fps),
            )

        self._report(0.99, "reporting", "Writing quality report")
        write_quality_report(self.config.report_path, metrics)
        if store is not None:
            store.cleanup()
        self._report(1.0, "complete", "Processing completed successfully")
        return self.config.output_path

    def _report(self, fraction: float, stage: str, message: str) -> None:
        """Publish progress; every report is also a point where a stop request takes effect."""
        self._cancel.raise_if_cancelled()
        self._progress_reporter(PipelineProgress(min(1.0, fraction), stage, message))

    @property
    def _first_frame(self) -> int:
        return self.config.frame_range[0] if self.config.frame_range is not None else 0

    def _parts(self, fps: float, frame_count: int) -> list[Scene]:
        """Return the frames in which the watermark is removed."""
        parts = frames_in_ranges(self.config.time_ranges, fps, frame_count, self._first_frame)
        if not parts:
            length = (self._first_frame + frame_count) / fps
            raise ValueError(
                f"None of the chosen times is inside the video, which ends after {length:.1f} s"
            )
        return parts

    def _time_range(self, fps: float) -> tuple[float, float] | None:
        if self.config.frame_range is None:
            return None
        start, end = self.config.frame_range
        return start / fps, (end - start) / fps

    def _build_inpainter(self) -> ProPainterAdapter:
        return ProPainterAdapter(
            repo_dir=self.config.propainter_dir,
            runner=self.runner,
            neighbor_length=self.config.neighbor_length,
            ref_stride=self.config.ref_stride,
            resize_ratio=self.config.resize_ratio,
            fp16=self.config.fp16,
            python_executable=self.config.propainter_python,
        )

    def _workspace(self, temp: Path, store: CheckpointStore | None) -> _Workspace:
        root = store.root if store is not None else temp
        work = _Workspace(
            temp=temp,
            analytic=store.analytic_dir if store is not None else root / "analytic",
            residual=store.residual_dir if store is not None else root / "residual_masks",
            debug=store.debug_dir if store is not None else root / "debug",
            sam_masks=store.sam_mask_dir if store is not None else root / "sam_masks",
        )
        work.analytic.mkdir(parents=True, exist_ok=True)
        work.residual.mkdir(parents=True, exist_ok=True)
        if self.config.save_debug:
            work.debug.mkdir(parents=True, exist_ok=True)
        return work

    def _prepare_frames(
        self,
        frame_paths: list[Path],
        scenes: list[Scene],
        mask_provider: MaskProvider,
        width: int,
        height: int,
        work: _Workspace,
        store: CheckpointStore | None,
    ) -> list[QualityMetrics]:
        """Write the base frame and the ProPainter mask for every source frame."""
        metrics: list[QualityMetrics] = []
        total = max(len(frame_paths), 1)
        for number, scene in enumerate(scenes, start=1):
            message = f"Preparing scene {number}/{len(scenes)} (frames {scene.start}-{scene.end - 1})"
            for chunk in iter_scene_chunks(
                scene,
                chunk_size=self.config.chunk_size,
                temporal_radius=self.config.temporal_radius,
            ):
                self._report(0.35 + 0.15 * len(metrics) / total, "processing", message)
                chunk_metrics = store.load_chunk(chunk) if store is not None else None
                if chunk_metrics is None:
                    if self.config.recovery == "analytic":
                        chunk_metrics = self._process_chunk(
                            loaded=self._load_chunk(frame_paths, chunk),
                            scene=scene,
                            chunk=chunk,
                            mask_provider=mask_provider,
                            frame_width=width,
                            frame_height=height,
                            analytic_dir=work.analytic,
                            residual_dir=work.residual,
                            debug_dir=work.debug,
                        )
                    else:
                        chunk_metrics = self._mask_chunk(
                            frame_paths, chunk, mask_provider, width, height, work
                        )
                    if store is not None:
                        store.save_chunk(chunk, chunk_metrics)
                else:
                    self._report(
                        0.35 + 0.15 * len(metrics) / total,
                        "resuming",
                        f"Reusing checkpointed frames {chunk.process_start}-{chunk.process_end - 1}",
                    )
                metrics.extend(chunk_metrics)
        return metrics

    def _mask_chunk(
        self,
        frame_paths: list[Path],
        chunk: FrameChunk,
        mask_provider: MaskProvider,
        width: int,
        height: int,
        work: _Workspace,
    ) -> list[QualityMetrics]:
        """Hand the whole watermark mask to ProPainter and keep the source frame as base."""
        metrics: list[QualityMetrics] = []
        size = self.config.residual_dilate * 2 + 1
        kernel: np.ndarray = np.ones((size, size), np.uint8)
        for index in range(chunk.process_start, chunk.process_end):
            support = mask_provider.get_mask(index, width, height) > 0
            residual = cv2.dilate(support.astype(np.uint8) * 255, kernel)
            shutil.copyfile(frame_paths[index], work.analytic / f"{index:05d}.png")
            cv2.imwrite(str(work.residual / f"{index:05d}.png"), residual)
            metrics.append(
                QualityMetrics(
                    frame_index=index,
                    support_pixels=int(support.sum()),
                    residual_pixels=int((residual > 0).sum()),
                    mean_alpha=0.0,
                    mean_confidence=0.0,
                )
            )
        return metrics

    def _inpaint_and_encode(
        self,
        pieces: list[list[Scene]],
        width: int,
        height: int,
        fps: float,
        work: _Workspace,
        inpainter: ProPainterAdapter,
        output: OutputSettings,
        store: CheckpointStore | None,
    ) -> Path:
        frames = sorted(work.analytic.glob("*.png"))
        masks = [work.residual / frame.name for frame in frames]
        patches = self._inpaint(frames, masks, pieces, width, height, work, inpainter, store)
        encoded = work.temp / "encoded.mp4"
        if not patches:
            self._report(0.92, "encoding", "Nothing to inpaint; encoding frames")
            return encode_frames(
                work.analytic, encoded, fps, self.runner, pattern="%05d.png", settings=output
            )

        self._report(0.88, "compositing", "Blending inpainted areas into full frames")
        composite_dir = work.temp / "composited"
        composite_patches(frames, masks, patches, composite_dir)
        self._report(0.92, "encoding", "Encoding output video")
        return encode_frames(composite_dir, encoded, fps, self.runner, settings=output)

    def _inpaint(
        self,
        frames: list[Path],
        masks: list[Path],
        pieces: list[list[Scene]],
        width: int,
        height: int,
        work: _Workspace,
        inpainter: ProPainterAdapter,
        store: CheckpointStore | None,
    ) -> list[InpaintedPatch]:
        """Run ProPainter once per watermark area and bounded segment."""
        min_side = min_roi_side(self.config.resize_ratio)
        areas = find_mask_rois(masks, width, height, self.config.roi_padding, min_side)
        if not areas:
            return []
        largest = max(roi.width * roi.height for roi in areas) * self.config.resize_ratio**2
        length = int(SEGMENT_PIXEL_BUDGET / max(1.0, largest))
        length = max(SEGMENT_MIN_FRAMES, min(SEGMENT_MAX_FRAMES, length))
        segments = [
            segment
            for scenes in pieces
            for segment in plan_inpaint_segments(scenes, length, SEGMENT_CONTEXT_FRAMES)
        ]

        patches: list[InpaintedPatch] = []
        for number, segment in enumerate(segments):
            segment_masks = masks[segment.load_start : segment.load_end]
            segment_frames = frames[segment.load_start : segment.load_end]
            rois = find_mask_rois(
                segment_masks, width, height, self.config.roi_padding, min_side
            )
            for area, roi in enumerate(rois):
                name = f"segment_{number:04d}_{area:02d}"
                done = (number + area / len(rois)) / len(segments)
                identity = self._patch_identity(segment, roi)
                saved = store.load_patch(name, identity) if store is not None else None
                if saved is not None:
                    self._report(
                        0.50 + 0.38 * done,
                        "resuming",
                        f"Reusing the finished part {number + 1}/{len(segments)}, "
                        f"area {area + 1}/{len(rois)}",
                    )
                    patches.append(InpaintedPatch(segment.process_start, roi, saved))
                    continue
                frames_dir = work.temp / "roi" / name
                masks_dir = work.temp / "roi_masks" / name
                if not crop_sequence(segment_frames, segment_masks, roi, frames_dir, masks_dir):
                    continue
                share = 1.0 / (len(rois) * len(segments))
                message = (
                    f"Inpainting with ProPainter: part {number + 1}/{len(segments)}, "
                    f"area {area + 1}/{len(rois)} ({roi.width}×{roi.height})"
                )
                result = inpainter.inpaint(
                    frames_dir,
                    masks_dir,
                    work.temp / "inpainted",
                    on_progress=self._inpaint_progress(done, share, message),
                )
                if self._refiner is not None:
                    self._report(
                        0.50 + 0.38 * (done + 0.5 * share),
                        "refining",
                        f"Painting new detail with DiffuEraser: part {number + 1}/{len(segments)}, "
                        f"area {area + 1}/{len(rois)}",
                    )
                    result = self._refiner.refine(
                        frames_dir, masks_dir, result, work.temp / "refined" / name
                    )
                if self.config.detail_recovery and self.config.recovery == "inpaint":
                    self._recover_detail(frames_dir, masks_dir, result, done + share)
                skip = segment.process_start - segment.load_start
                kept = result[skip : skip + segment.process_length]
                if store is not None:
                    kept = store.save_patch(name, identity, kept)
                patches.append(InpaintedPatch(segment.process_start, roi, kept))
        return patches

    def _patch_identity(self, segment: FrameChunk, roi: Region) -> dict[str, Any]:
        """Describe an inpainted part; it is reused only when all of this is the same."""
        config = self.config
        return {
            "segment": asdict(segment),
            "roi": asdict(roi),
            "engine": config.engine,
            "neighbor_length": config.neighbor_length,
            "ref_stride": config.ref_stride,
            "resize_ratio": config.resize_ratio,
            "fp16": config.fp16,
            "detail_recovery": config.detail_recovery,
        }

    def _recover_detail(
        self,
        frames_dir: Path,
        masks_dir: Path,
        inpainted: list[Path],
        done: float,
    ) -> None:
        """Replace inpainted pixels with the real picture where the overlay lets it through."""
        sources = sorted(frames_dir.glob("*.png"))
        masks = [_read_image(masks_dir / path.name, cv2.IMREAD_GRAYSCALE) for path in sources]
        results = [
            self._recover_place(sources, inpainted, mask, present)
            for mask, present in resting_places(masks)
        ]
        recovered = [result for result in results if result is not None]
        if not recovered:
            return
        opacity = float(np.median([value for value, _ in recovered]))
        share = float(np.mean([value for _, value in recovered]))
        self._report(
            0.50 + 0.38 * done,
            "recovery",
            f"Recovered real picture detail under the overlay "
            f"(opacity {opacity:.0%}, {share:.0%} of its area)",
        )

    def _recover_place(
        self,
        sources: list[Path],
        inpainted: list[Path],
        mask: np.ndarray,
        present: list[int],
    ) -> tuple[float, float] | None:
        """Improve the frames of one place; return the opacity and the recovered share."""
        rows, columns = np.where(mask)
        # A little surrounding keeps the smoothing inside the model away from the border.
        area = (
            slice(max(0, int(rows.min()) - 8), int(rows.max()) + 9),
            slice(max(0, int(columns.min()) - 8), int(columns.max()) + 9),
        )
        chosen = [present[position] for position in sample_frames(len(present))]
        model = fit_overlay(
            np.stack([_read_image(sources[index])[area] for index in chosen]),
            np.stack([self._inpainted_like(inpainted[index], mask.shape)[area] for index in chosen]),
            mask[area],
        )
        if model is None:
            return None
        recovered = 0.0
        for index in present:
            self._cancel.raise_if_cancelled()
            frame = self._inpainted_like(inpainted[index], mask.shape)
            improved, weight = model.apply(_read_image(sources[index])[area], frame[area])
            frame[area] = np.where(mask[area][..., None], np.rint(improved), frame[area])
            recovered += float((weight > 0.5)[mask[area]].mean()) / len(present)
            if not cv2.imwrite(str(inpainted[index]), frame):
                raise RuntimeError(f"Could not write image: {inpainted[index]}")
        return model.typical_opacity, recovered

    @staticmethod
    def _inpainted_like(path: Path, shape: tuple[int, ...]) -> np.ndarray:
        frame = _read_image(path)
        if frame.shape[:2] != shape:
            frame = cv2.resize(frame, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        return frame

    def _inpaint_progress(
        self,
        done: float,
        share: float,
        message: str,
    ) -> Callable[[float], None]:
        self._report(0.50 + 0.38 * done, "inpainting", message)

        def report(fraction: float) -> None:
            # Called from the output reader thread, where raising would not stop the run.
            if not self._cancel.cancelled:
                overall = 0.50 + 0.38 * (done + share * fraction)
                self._progress_reporter(PipelineProgress(min(1.0, overall), "inpainting", message))

        return report

    def _preflight_disk_space(self, width: int, height: int, frame_count: int) -> None:
        estimate = estimate_disk_space(
            width=width,
            height=height,
            frame_count=frame_count,
            input_size_bytes=self.config.input_path.stat().st_size,
            save_debug=self.config.save_debug,
            deep=self.config.output_format == "h265-10bit",
        )
        ensure_pipeline_disk_space(
            Path(tempfile.gettempdir()),
            self.config.output_path.parent,
            estimate,
        )

    def _build_mask_provider(
        self,
        width: int,
        height: int,
        frame_paths: list[Path],
        parts: list[Scene],
        work: _Workspace,
    ) -> MaskProvider:
        regions = self._resolve_regions(width, height)
        drawn = (
            load_key_mask(self.config.key_mask, width, height)
            if self.config.key_mask is not None
            else None
        )
        if drawn is not None and not self.config.selected_regions:
            regions = (Region(*cv2.boundingRect(drawn)),)
        fallback: MaskProvider = (
            RegionMaskProvider(regions[0])
            if len(regions) == 1
            else MultiRegionMaskProvider(regions)
        )
        if self.config.mask_dir is not None:
            return DirectoryMaskProvider(
                self.config.mask_dir, fallback=fallback, first_frame=self._first_frame
            )
        if self.config.mask_source == "sam":
            # The masks are needed from the keyframe to the farthest chosen frame.
            keyframe = min(max(0, self.config.keyframe - self._first_frame), len(frame_paths) - 1)
            first = min(keyframe, parts[0].start)
            tracked = frame_paths[first : max(keyframe + 1, parts[-1].end)]
            self._track_with_sam(tracked, keyframe - first, regions, drawn, work.sam_masks)
            return DirectoryMaskProvider(work.sam_masks, first_frame=-first)
        return fallback if drawn is None else FixedMaskProvider(drawn)

    def _track_with_sam(
        self,
        frame_paths: list[Path],
        keyframe: int,
        regions: tuple[Region, ...],
        key_mask: np.ndarray | None,
        output_dir: Path,
    ) -> None:
        total = len(frame_paths)
        if len(list(output_dir.glob("*.png"))) == total:
            self._report(0.35, "tracking", "Reusing checkpointed SAM 2.1 masks")
            return

        self._report(0.15, "tracking", f"Loading SAM 2.1 ({self.config.sam_model})")
        segmenter = self._segmenter or Sam21Segmenter(self.config.sam_model)
        message = f"Tracking watermark in both directions from frame {self.config.keyframe}"
        try:
            result = segmenter.track(
                frame_paths,
                keyframe,
                regions,
                output_dir,
                key_mask=key_mask,
                on_progress=lambda done, count: self._report(
                    0.16 + 0.18 * done / count, "tracking", message
                ),
                cancel=self._cancel,
            )
        finally:
            segmenter.close()
        summary = f"SAM 2.1 masks ready for {total} frames"
        if result.relocated:
            summary += f"; found the watermark again by its look in {result.relocated}"
        if result.reused:
            summary += f"; kept an earlier mask in {result.reused}"
        self._report(0.34, "tracking", summary)

    def _resolve_regions(self, width: int, height: int) -> tuple[Region, ...]:
        selected = self.config.selected_regions
        if selected:
            return tuple(region.clamp(width, height) for region in selected)
        return (
            Region(
                x=int(width * 0.872),
                y=int(height * 0.755),
                width=int(width * 0.095),
                height=int(height * 0.175),
            ).clamp(width, height),
        )

    @staticmethod
    def _load_chunk(
        frame_paths: list[Path],
        chunk: FrameChunk,
    ) -> dict[int, np.ndarray]:
        loaded: dict[int, np.ndarray] = {}
        for index in range(chunk.load_start, chunk.load_end):
            frame = cv2.imread(str(frame_paths[index]))
            if frame is None:
                raise RuntimeError(f"Could not read frame: {frame_paths[index]}")
            loaded[index] = frame
        return loaded

    def _process_chunk(
        self,
        loaded: dict[int, np.ndarray],
        scene: Scene,
        chunk: FrameChunk,
        mask_provider: MaskProvider,
        frame_width: int,
        frame_height: int,
        analytic_dir: Path,
        residual_dir: Path,
        debug_dir: Path,
    ) -> list[QualityMetrics]:
        metrics: list[QualityMetrics] = []

        for index in range(chunk.process_start, chunk.process_end):
            observed = loaded[index]
            neighbor_indices = self._neighbor_indices(index, scene)
            neighbors = [loaded[i] for i in neighbor_indices if i != index]
            background = self._estimate_background(observed, neighbors)
            support = mask_provider.get_mask(
                index,
                frame_width,
                frame_height,
            )

            alpha, foreground = estimate_alpha_and_foreground(
                observed,
                background,
                support,
            )
            recovered, confidence = inverse_composite(
                observed,
                alpha,
                foreground,
            )
            analytic = blend_analytic(
                observed,
                recovered,
                alpha,
                confidence,
            )
            residual = residual_inpaint_mask(
                alpha=alpha,
                confidence=confidence,
                support_mask=support,
                alpha_threshold=self.config.alpha_inpaint_threshold,
                confidence_min=self.config.analytic_confidence_min,
                dilate=self.config.residual_dilate,
            )

            cv2.imwrite(str(analytic_dir / f"{index:05d}.png"), analytic)
            cv2.imwrite(str(residual_dir / f"{index:05d}.png"), residual)

            if self.config.save_debug:
                cv2.imwrite(
                    str(debug_dir / f"{index:05d}_alpha.png"),
                    (np.clip(alpha, 0, 1) * 255).astype(np.uint8),
                )
                cv2.imwrite(
                    str(debug_dir / f"{index:05d}_confidence.png"),
                    (np.clip(confidence, 0, 1) * 255).astype(np.uint8),
                )

            support_pixels = int((support > 0).sum())
            residual_pixels = int((residual > 0).sum())
            metrics.append(
                QualityMetrics(
                    frame_index=index,
                    support_pixels=support_pixels,
                    residual_pixels=residual_pixels,
                    mean_alpha=float(alpha[support > 0].mean())
                    if support_pixels
                    else 0.0,
                    mean_confidence=float(confidence[support > 0].mean())
                    if support_pixels
                    else 0.0,
                )
            )

        return metrics

    def _neighbor_indices(self, index: int, scene: Scene) -> list[int]:
        radius = self.config.temporal_radius
        start = max(scene.start, index - radius)
        end = min(scene.end, index + radius + 1)
        return list(range(start, end))

    def _estimate_background(
        self,
        observed: np.ndarray,
        neighbors: list[np.ndarray],
    ) -> np.ndarray:
        if self.config.motion_compensation:
            return aligned_temporal_median(observed, neighbors)
        return temporal_median([observed, *neighbors])


def _read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image
