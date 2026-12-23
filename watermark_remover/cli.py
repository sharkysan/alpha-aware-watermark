from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .batch import find_videos, run_batch
from .color import OUTPUT_FORMATS
from .models import ENGINES, MASK_SOURCES, RECOVERY_MODES, PipelineConfig, Region
from .overlay_finder import find_static_overlays, sample_video
from .pipeline import WatermarkRemovalPipeline
from .progress import PipelineProgress
from .sam21 import DEFAULT_SAM_MODEL, SAM_MODELS
from .subtitle_finder import SubtitleArea, find_subtitles
from .time_ranges import TimeRange, format_time_range, parse_time_ranges


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Alpha-aware temporal watermark remover."
    )
    parser.add_argument("input", type=Path, help="A video, or a folder with videos.")
    parser.add_argument("--propainter", type=Path, required=True)
    parser.add_argument(
        "--propainter-python",
        type=Path,
        help="Python executable of the environment where ProPainter is installed.",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="propainter",
        help="'diffueraser' paints new detail over ProPainter's result, for opaque overlays. It "
        "is slower and needs much more GPU memory.",
    )
    parser.add_argument(
        "--diffueraser", type=Path, metavar="DIR", help="DiffuEraser directory with its weights."
    )
    parser.add_argument(
        "--diffueraser-python",
        type=Path,
        metavar="FILE",
        help="Python executable of the environment where DiffuEraser is installed.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output video; for a folder of videos, the output folder.",
    )
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument(
        "--key-mask",
        type=Path,
        metavar="IMAGE",
        help="Your own mask of the keyframe, white where the watermark is. SAM 2.1 tracks it; "
        "without SAM 2.1 it is used for every frame.",
    )

    parser.add_argument("--x", type=int)
    parser.add_argument("--y", type=int)
    parser.add_argument("--w", type=int)
    parser.add_argument("--h", type=int)
    parser.add_argument(
        "--region",
        type=int,
        nargs=4,
        action="append",
        metavar=("X", "Y", "W", "H"),
        help="Watermark rectangle; repeat the option for several watermarks.",
    )
    parser.add_argument(
        "--find-logo",
        action="store_true",
        help="Find a logo that stays in place, instead of giving its box with --region.",
    )
    parser.add_argument(
        "--find-subtitles",
        action="store_true",
        help="Find burned-in subtitles and a keyframe that shows some.",
    )
    parser.add_argument(
        "--mask-source",
        choices=MASK_SOURCES,
        default="region",
        help="'sam' finds the exact shape in the rectangle and tracks it with SAM 2.1.",
    )
    parser.add_argument("--sam-model", choices=list(SAM_MODELS), default=DEFAULT_SAM_MODEL)
    parser.add_argument(
        "--keyframe",
        type=int,
        default=0,
        help="Frame the rectangles refer to; SAM 2.1 tracks from there in both directions.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="Process only these frames, for example to test the settings on a short part.",
    )
    parser.add_argument(
        "--only",
        type=_time_ranges,
        action="append",
        metavar="START-END",
        help="Remove the watermark only between these times, for example 0:05-0:12 or 1:30- "
        "for the rest; repeat it for several parts. The output is still the whole video.",
    )
    parser.add_argument(
        "--recovery",
        choices=RECOVERY_MODES,
        default="inpaint",
        help="'analytic' tries alpha recovery first; only useful for moving or flickering marks.",
    )

    parser.add_argument(
        "--no-detail-recovery",
        action="store_true",
        help="Do not compute the real picture under translucent overlays; keep it inpainted.",
    )

    parser.add_argument("--temporal-radius", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--scene-threshold", type=float, default=0.62)
    parser.add_argument("--min-scene-length", type=int, default=10)
    parser.add_argument(
        "--no-motion-compensation",
        action="store_true",
        help="Disable optical-flow alignment before temporal background estimation.",
    )
    parser.add_argument("--alpha-inpaint", type=float, default=0.55)
    parser.add_argument("--analytic-confidence-min", type=float, default=0.28)
    parser.add_argument("--residual-dilate", type=int, default=3)

    parser.add_argument("--neighbor-length", type=int, default=10)
    parser.add_argument("--ref-stride", type=int, default=10)
    parser.add_argument("--resize-ratio", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--roi-padding", type=int, default=32)
    parser.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        default="h264",
        help="h264 plays everywhere, h265 makes smaller files, and h265-10bit keeps the "
        "colours of HDR and 10-bit videos.",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=18,
        metavar="CRF",
        help="Lower is better and larger; 18 looks like the source.",
    )
    parser.add_argument("--save-debug", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Persist completed analytic chunks and reuse them after an interrupted run.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Checkpoint directory; requires --resume.",
    )
    return parser


def _time_ranges(text: str) -> tuple[TimeRange, ...]:
    try:
        return parse_time_ranges(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Translate parsed command-line options into a pipeline configuration."""
    coords = [args.x, args.y, args.w, args.h]
    if any(value is not None for value in coords) and not all(
        value is not None for value in coords
    ):
        raise SystemExit("--x, --y, --w and --h must be supplied together.")
    regions = [Region(*values) for values in args.region or []]
    if args.x is not None:
        regions.insert(0, Region(*coords))

    return PipelineConfig(
        input_path=args.input,
        propainter_dir=args.propainter,
        propainter_python=args.propainter_python,
        engine=args.engine,
        diffueraser_dir=args.diffueraser,
        diffueraser_python=args.diffueraser_python,
        output_path=args.output or args.input.with_name(args.input.stem + "_alpha_clean.mp4"),
        report_path=args.input.with_name(args.input.stem + "_alpha_quality.csv"),
        mask_dir=args.mask_dir,
        key_mask=args.key_mask,
        regions=tuple(regions),
        mask_source=args.mask_source,
        sam_model=args.sam_model,
        keyframe=args.keyframe,
        frame_range=tuple(args.frames) if args.frames else None,
        time_ranges=tuple(part for parts in args.only or [] for part in parts),
        recovery=args.recovery,
        detail_recovery=not args.no_detail_recovery,
        temporal_radius=args.temporal_radius,
        chunk_size=args.chunk_size,
        scene_threshold=args.scene_threshold,
        min_scene_length=args.min_scene_length,
        motion_compensation=not args.no_motion_compensation,
        alpha_inpaint_threshold=args.alpha_inpaint,
        analytic_confidence_min=args.analytic_confidence_min,
        residual_dilate=args.residual_dilate,
        neighbor_length=args.neighbor_length,
        ref_stride=args.ref_stride,
        resize_ratio=args.resize_ratio,
        fp16=args.fp16,
        roi_padding=args.roi_padding,
        output_format=args.format,
        quality=args.quality,
        save_debug=args.save_debug,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
    )


def config_to_args(config: PipelineConfig) -> list[str]:
    """Return the command-line options that reproduce a configuration."""
    args = [str(config.input_path), "--propainter", str(config.propainter_dir)]
    if config.propainter_python is not None:
        args += ["--propainter-python", str(config.propainter_python)]
    if config.engine == "diffueraser":
        args += ["--engine", "diffueraser", "--diffueraser", str(config.diffueraser_dir)]
        if config.diffueraser_python is not None:
            args += ["--diffueraser-python", str(config.diffueraser_python)]
    args += ["--output", str(config.output_path)]
    if config.mask_dir is not None:
        args += ["--mask-dir", str(config.mask_dir)]
    if config.key_mask is not None:
        args += ["--key-mask", str(config.key_mask)]
    for region in config.selected_regions:
        args += ["--region", *map(str, (region.x, region.y, region.width, region.height))]
    if config.mask_source == "sam":
        args += ["--mask-source", "sam", "--sam-model", config.sam_model]
        args += ["--keyframe", str(config.keyframe)]
    if config.frame_range is not None:
        args += ["--frames", *map(str, config.frame_range)]
    for part in config.time_ranges:
        args += ["--only", format_time_range(part)]
    if config.recovery == "analytic":
        args += ["--recovery", "analytic"]
        args += ["--alpha-inpaint", str(config.alpha_inpaint_threshold)]
        args += ["--analytic-confidence-min", str(config.analytic_confidence_min)]
        if not config.motion_compensation:
            args.append("--no-motion-compensation")
    if not config.detail_recovery:
        args.append("--no-detail-recovery")
    args += ["--temporal-radius", str(config.temporal_radius)]
    args += ["--chunk-size", str(config.chunk_size)]
    args += ["--scene-threshold", str(config.scene_threshold)]
    args += ["--min-scene-length", str(config.min_scene_length)]
    args += ["--residual-dilate", str(config.residual_dilate)]
    args += ["--neighbor-length", str(config.neighbor_length)]
    args += ["--ref-stride", str(config.ref_stride)]
    args += ["--resize-ratio", str(config.resize_ratio)]
    args += ["--roi-padding", str(config.roi_padding)]
    args += ["--format", config.output_format, "--quality", str(config.quality)]
    args += [
        flag
        for flag, enabled in (("--fp16", config.fp16), ("--save-debug", config.save_debug))
        if enabled
    ]
    return args


def _find_logo(video: Path) -> tuple[Region, ...]:
    found = find_static_overlays(sample_video(video))
    if not found:
        raise SystemExit("No fixed logo was found. Give its box with --region X Y W H.")
    box = found[0]
    print(f"Logo found: --region {box.x} {box.y} {box.width} {box.height}", flush=True)
    return (box,)


def _find_subtitles(video: Path) -> SubtitleArea:
    found = find_subtitles(video)
    if found is None:
        raise SystemExit("No subtitles were found. Give their box with --region X Y W H.")
    box = found.region
    print(
        f"Subtitles found: --region {box.x} {box.y} {box.width} {box.height} "
        f"--keyframe {found.keyframe}",
        flush=True,
    )
    return found


def _run_with_progress(config: PipelineConfig) -> Path:
    last_message = ""

    def report(update: PipelineProgress) -> None:
        nonlocal last_message
        if update.message != last_message:
            print(f"[{update.fraction:4.0%}] {update.message}", flush=True)
            last_message = update.message

    return WatermarkRemovalPipeline(config, progress_reporter=report).run()


def _run_folder(folder: Path, output_dir: Path, template: PipelineConfig) -> int:
    """Process a folder and return the number of failed videos."""
    videos = find_videos(folder)
    if not videos:
        raise SystemExit(f"No videos found in {folder}")
    items = []
    for items in run_batch(videos, output_dir, template, _run_with_progress):
        for number, item in enumerate(items, start=1):
            if item.state == "running":
                print(f"\nVideo {number} of {len(items)}: {item.source.name}", flush=True)
    print()
    for item in items:
        print(f"{item.state:8} {item.source.name}  {item.message}".rstrip())
    return sum(item.state == "failed" for item in items)


def main() -> None:
    args = build_parser().parse_args()
    config = config_from_args(args)
    if args.find_logo or args.find_subtitles:
        if config.selected_regions or args.input.is_dir() or args.find_logo == args.find_subtitles:
            raise SystemExit(
                "Use either --find-logo or --find-subtitles, on one video and without --region."
            )
        if args.find_logo:
            config = replace(config, regions=_find_logo(args.input))
        else:
            found = _find_subtitles(args.input)
            config = replace(config, regions=(found.region,), keyframe=found.keyframe)
    if args.input.is_dir():
        if args.mask_dir is not None:
            raise SystemExit("--mask-dir belongs to one video and cannot be used with a folder.")
        failed = _run_folder(args.input, args.output or args.input / "clean", config)
        raise SystemExit(1 if failed else 0)
    result = _run_with_progress(config)
    print(f"Done: {result}")
    print(f"Quality report: {config.report_path}")


if __name__ == "__main__":
    main()
