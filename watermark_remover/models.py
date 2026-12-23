from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .color import MAX_QUALITY, OUTPUT_FORMATS
from .time_ranges import TimeRange, validate_time_ranges


@dataclass(frozen=True)
class Region:
    """Axis-aligned watermark support region."""

    x: int
    y: int
    width: int
    height: int

    def clamp(self, frame_width: int, frame_height: int) -> Region:
        x = max(0, min(self.x, frame_width - 1))
        y = max(0, min(self.y, frame_height - 1))
        width = max(1, min(self.width, frame_width - x))
        height = max(1, min(self.height, frame_height - y))
        return Region(x, y, width, height)


MASK_SOURCES = ("region", "sam")
RECOVERY_MODES = ("inpaint", "analytic")
ENGINES = ("propainter", "diffueraser")


@dataclass(frozen=True)
class QualityMetrics:
    frame_index: int
    support_pixels: int
    residual_pixels: int
    mean_alpha: float
    mean_confidence: float

    @property
    def residual_fraction(self) -> float:
        return self.residual_pixels / max(1, self.support_pixels)


@dataclass(frozen=True)
class PipelineConfig:
    input_path: Path
    propainter_dir: Path
    output_path: Path
    report_path: Path
    propainter_python: Path | None = None
    mask_dir: Path | None = None
    # White where the watermark is on the keyframe; replaces the shape SAM 2.1 finds.
    key_mask: Path | None = None
    region: Region | None = None
    regions: tuple[Region, ...] = ()
    mask_source: str = "region"
    sam_model: str = "large"
    keyframe: int = 0
    frame_range: tuple[int, int] | None = None
    # Seconds in which the watermark is removed; the rest of the video stays as it is.
    time_ranges: tuple[TimeRange, ...] = ()
    recovery: str = "inpaint"
    # DiffuEraser refines what ProPainter painted, in its own directory and environment.
    engine: str = "propainter"
    diffueraser_dir: Path | None = None
    diffueraser_python: Path | None = None
    detail_recovery: bool = True
    temporal_radius: int = 2
    chunk_size: int = 24
    scene_threshold: float = 0.62
    min_scene_length: int = 10
    motion_compensation: bool = True
    alpha_inpaint_threshold: float = 0.55
    analytic_confidence_min: float = 0.28
    residual_dilate: int = 3
    neighbor_length: int = 10
    ref_stride: int = 10
    resize_ratio: float = 1.0
    fp16: bool = False
    roi_padding: int = 32
    output_format: str = "h264"
    # The encoder's CRF: lower is better and larger.
    quality: int = 18
    save_debug: bool = False
    resume: bool = False
    checkpoint_dir: Path | None = None

    @property
    def selected_regions(self) -> tuple[Region, ...]:
        """Every user-selected region, from either the single or the multi-region setting."""
        return self.regions or ((self.region,) if self.region is not None else ())

    def validate(self) -> None:
        if self.mask_source not in MASK_SOURCES:
            raise ValueError(f"mask_source must be one of: {', '.join(MASK_SOURCES)}")
        if self.recovery not in RECOVERY_MODES:
            raise ValueError(f"recovery must be one of: {', '.join(RECOVERY_MODES)}")
        if self.keyframe < 0:
            raise ValueError("keyframe must be >= 0")
        if self.frame_range is not None:
            start, end = self.frame_range
            if not 0 <= start < end:
                raise ValueError("frame_range must be a start frame before an end frame")
            if self.mask_source == "sam" and not start <= self.keyframe < end:
                raise ValueError("keyframe must be inside frame_range")
        validate_time_ranges(self.time_ranges)
        if self.key_mask is not None:
            if self.mask_dir is not None:
                raise ValueError("key_mask and mask_dir cannot be used together")
            if not self.key_mask.is_file():
                raise ValueError(f"key_mask must point to an existing image: {self.key_mask}")
        if self.propainter_python is not None and not self.propainter_python.is_file():
            raise ValueError(
                f"propainter_python must point to an existing executable file: "
                f"{self.propainter_python}"
            )
        if self.temporal_radius < 0:
            raise ValueError("temporal_radius must be >= 0")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not -1.0 <= self.scene_threshold <= 1.0:
            raise ValueError("scene_threshold must be in [-1, 1]")
        if self.min_scene_length <= 0:
            raise ValueError("min_scene_length must be > 0")
        if not 0.0 <= self.alpha_inpaint_threshold <= 1.0:
            raise ValueError("alpha_inpaint_threshold must be in [0, 1]")
        if not 0.0 <= self.analytic_confidence_min <= 1.0:
            raise ValueError("analytic_confidence_min must be in [0, 1]")
        if self.residual_dilate < 0:
            raise ValueError("residual_dilate must be >= 0")
        if self.neighbor_length <= 0:
            raise ValueError("neighbor_length must be > 0")
        if self.ref_stride <= 0:
            raise ValueError("ref_stride must be > 0")
        if self.resize_ratio <= 0:
            raise ValueError("resize_ratio must be > 0")
        if self.roi_padding < 0:
            raise ValueError("roi_padding must be >= 0")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of: {', '.join(ENGINES)}")
        if self.engine == "diffueraser" and self.diffueraser_dir is None:
            raise ValueError("engine diffueraser needs diffueraser_dir")
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of: {', '.join(OUTPUT_FORMATS)}")
        if self.output_format == "h265-10bit" and self.recovery == "analytic":
            raise ValueError("10-bit output works only with the recovery method inpaint")
        if not 0 <= self.quality <= MAX_QUALITY:
            raise ValueError(f"quality must be in [0, {MAX_QUALITY}]")
        if self.checkpoint_dir is not None and not self.resume:
            raise ValueError("checkpoint_dir requires resume=True")
