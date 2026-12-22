<img src="watermark_remover/assets/logo.svg" alt="" width="84" align="left">

# Alpha-Aware Watermark

Version **2.0.0** — an alpha-aware temporal watermark removal pipeline for **video you own or have permission to edit**.

The project combines SAM 2.1 watermark tracking, scene-aware temporal analysis, AI inpainting with ProPainter, optional alpha-aware inverse compositing, bounded-memory processing, disk-space preflight checks, resumable checkpoints, and an optional local Gradio UI.

Repository: [`sharkysan/alpha-aware-watermark`](https://github.com/sharkysan/alpha-aware-watermark)

## What’s new in 2.0.0

- **SAM 2.1 tracking**: draw a box on one frame; SAM 2.1 finds the exact watermark shape and follows it through the video in both directions (`--mask-source sam`).
- **Static watermarks are now removed completely.** They used to be part of their own temporal median, so most of the mark was left in place. The full mask is inpainted by default; `--recovery analytic` keeps the previous method.
- **Better picture quality**: only masked pixels are replaced, ProPainter's lossless frames are used, and the video is encoded once instead of twice.
- **Several watermarks** in one run, each processed in its own crop (`--region`, repeatable).
- **Redesigned UI** with a new logo, keyframe selection, mask preview, live progress, log and a Stop button. It adapts from wide screens to phones.
- **Current libraries**: NumPy up to 2.x, OpenCV 5, Gradio 6.34; tested on Python 3.10 and 3.13.

See [`RELEASE_NOTES_2.0.0.md`](RELEASE_NOTES_2.0.0.md) for the full release notes, including changes that affect existing scripts.

## What’s new in 1.3.0

- **Resumable chunk checkpoints** with `--resume` and optional `--checkpoint-dir`.
- **Interactive watermark-region selection** in the Gradio UI using two preview clicks.
- **UI preflight readiness panel** for input, ProPainter and disk checks before processing.
- **Structured progress reporting** surfaced in the Gradio UI.
- **Filesystem-aware disk preflight** when scratch and output paths share capacity.
- **Expanded checkpoint, UI, progress and disk-preflight tests**.
- **Gradio UI overview screenshot** in the README.

See [`RELEASE_NOTES_1.3.0.md`](RELEASE_NOTES_1.3.0.md) for the full release notes.

## Highlights

- **SAM 2.1 masks** — follow the exact shape of the watermark instead of a rectangle.
- **AI inpainting** — ProPainter rebuilds the masked pixels from neighbouring frames and leaves the rest of the picture alone.
- **Optional alpha-aware recovery** — analytically reconstructs pixels of moving or flickering watermarks.
- **Scene-aware processing** — temporal windows stay inside detected visual shots.
- **Optical-flow alignment** — used by the analytic recovery before temporal background estimation.
- **Bounded RAM usage** — processing is chunked instead of loading the full video into memory.
- **Resumable processing** — completed analytic/residual chunks can be reused after interruptions.
- **Flexible masks** — SAM 2.1, your own per-frame masks, or rectangles through the `MaskProvider` strategy.
- **Disk-space preflight** — checks scratch and output capacity before expensive work begins.
- **Local web UI** — optional Gradio interface built as a thin adapter over the same pipeline used by the CLI.
- **Production-oriented CI** — Ruff, mypy, pytest/coverage, Bandit, pip-audit, packaging checks and CodeQL.

## How it works

A translucent watermark can be approximated by:

```text
O = αF + (1 - α)B
```

where `O` is the observed pixel, `α` the watermark opacity, `F` the watermark colour and `B` the hidden background.

When `α` and `F` can be estimated:

```text
B = (O - αF) / (1 - α)
```

The inverse becomes unstable as `α` approaches `1`, so the pipeline calculates confidence and routes uncertain pixels to ProPainter instead of trusting the analytic reconstruction.

```text
Input video
    │
    ▼
Disk-space preflight → FFmpeg frame extraction → scene-cut detection
    │
    ▼
Watermark mask for every frame
    ├── SAM 2.1: box on a keyframe, tracked forwards and backwards
    ├── your own per-frame masks
    └── rectangles
    │
    ├── default: the full mask goes to ProPainter
    └── --recovery analytic: confident pixels are recovered from alpha,
        only the uncertain rest goes to ProPainter
    │
    ▼
ProPainter on cropped, bounded segments
    │
    ▼
Masked pixels blended into the original frames → one encoding pass
    │
    ▼
Original audio restored → cleaned video + CSV report
```

The analytic recovery compares each frame with its neighbours. It can only work for watermarks that move or flicker: a static watermark looks the same in every neighbouring frame, so it cannot be told apart from the background.

## Installation

Python 3.10 or newer is required.

Clone the current repository:

```bash
git clone https://github.com/sharkysan/alpha-aware-watermark.git
cd alpha-aware-watermark
```

Core package:

```bash
pip install -e .
```

Optional UI and SAM 2.1:

```bash
pip install -e ".[ui,sam]"
```

SAM 2.1 needs PyTorch. On Windows, PyPI only offers the CPU build, so install the GPU build first with the command from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

The chosen SAM 2.1 model is downloaded once from Hugging Face on first use.

Development tools:

```bash
pip install -e ".[dev]"
```

Install FFmpeg separately and verify it is available:

```bash
ffmpeg -version
```

Install ProPainter separately according to its upstream instructions and licence terms.

## Local Gradio UI

Launch the optional UI with:

```bash
watermark-remove-ui
```

Upload a video, draw a box around the watermark, confirm the SAM 2.1 mask and start. Progress and log update live, and a run can be stopped at any time.

<p align="center">
  <img src="docs/images/ui-main.png" alt="The main tab after a run: input and keyframe on the left, watermark region and mask in the middle, result, progress and log on the right" width="100%">
</p>

The UI deliberately delegates to `PipelineConfig` and `WatermarkRemovalPipeline`; processing logic is not duplicated.

See [`UI.md`](UI.md) for detailed setup and deployment/security guidance.

## Command-line usage

With per-frame masks:

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --mask-dir ./sam_masks \
  --fp16
```

With SAM 2.1, prompted by a box on frame 120:

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --region 1115 540 125 130 \
  --mask-source sam \
  --keyframe 120 \
  --fp16
```

Repeat `--region X Y W H` for several watermarks. Use `--propainter-python` when ProPainter lives in its own environment.

With a known region:

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --x 1115 --y 540 --w 125 --h 130 \
  --fp16
```

Resume a long-running job after interruption:

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --resume
```

Use a custom checkpoint parent directory:

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --resume \
  --checkpoint-dir /fast/local/checkpoints
```

See [`CHECKPOINTS.md`](CHECKPOINTS.md) for checkpoint lifecycle, invalidation and safety details.

If neither masks nor explicit coordinates are supplied, the pipeline uses its default bottom-right fallback region.

## Key processing controls

```bash
--sam-model large          # tiny, small, base-plus or large
--recovery inpaint         # or analytic
--roi-padding 32
--chunk-size 24
--temporal-radius 2
--scene-threshold 0.62
--min-scene-length 10
--alpha-inpaint 0.55
--analytic-confidence-min 0.28
--residual-dilate 3
--neighbor-length 6
--ref-stride 14
--resize-ratio 0.75
--fp16
--resume
```

Raise `--residual-dilate` when a thin outline of the watermark remains.

The analytic recovery aligns frames with optical flow; disable that with:

```bash
--no-motion-compensation
```

## Disk-space preflight

Before processing, the pipeline estimates scratch and destination requirements. The estimate accounts for materialized source/intermediate frames, optional debug output and a conservative output reserve.

Shared filesystems are accounted for as shared capacity, preventing scratch and output requirements from being double-counted independently when they consume the same disk.

If capacity is insufficient, the run fails early with required and available space reported in human-readable units instead of failing late after extraction or inference.

## Resumable checkpoints

With `--resume`, completed analytic/residual chunks are persisted beneath the output directory by default and reused when the same input, masks/region and relevant processing settings are detected again.

Checkpoint state is fingerprinted and incomplete outputs are rejected. After a fully successful run, the per-input checkpoint data is removed automatically.

SAM 2.1 masks and the prepared frames are checkpointed. Source-frame extraction and the final ProPainter pass are repeated after restart.

## Mask providers

Mask acquisition is separated from orchestration:

```text
MaskProvider
├── RegionMaskProvider
├── MultiRegionMaskProvider
└── DirectoryMaskProvider      # your own masks, or the ones SAM 2.1 wrote
```

`DirectoryMaskProvider` can fall back to a region mask when a per-frame mask is missing.

## Memory characteristics

For each scene chunk the pipeline loads approximately:

```text
process frames + left temporal overlap + right temporal overlap
```

For example, a chunk size of 24 with temporal radius 2 loads roughly 28 decoded frames for a normal interior chunk. RAM use therefore scales with chunk size rather than total video duration. SAM 2.1 works in windows of 160 frames, and ProPainter runs on segments sized to the watermark area, so long videos do not need more GPU memory than short ones.

## Quality report

Each successful run produces a CSV containing frame index, support-mask pixel count, residual inpainting pixel count, mean estimated alpha, mean analytic confidence and residual fraction.

## Package structure

```text
watermark_remover/
├── assets/             # logo, stylesheet and typeface of the UI
├── alpha.py            # alpha estimation and inverse compositing
├── cancellation.py     # stop signal for running jobs
├── checkpoints.py      # resumable analytic/residual chunk checkpoints
├── chunks.py           # bounded scene chunk planning
├── cli.py              # CLI argument handling
├── disk.py             # disk-space estimation and preflight
├── infra.py            # subprocess + ProPainter adapter
├── mask_providers.py   # MaskProvider strategies
├── masks.py            # mask primitives
├── models.py           # typed configuration/value objects
├── motion.py           # optical-flow alignment
├── pipeline.py         # orchestration
├── ports.py            # protocols
├── progress.py         # structured progress events/reporters
├── reporting.py        # CSV quality reporting
├── sam21.py            # SAM 2.1 segmentation and tracking
├── scenes.py           # hard scene-cut detection
├── settings.py         # ProPainter paths from .env
├── ui.py               # optional Gradio UI
├── ui_desktop.py       # folder dialog, opening files, GPU name
├── ui_media.py         # preview frames, thumbnails and mask overlay
├── ui_preflight.py     # UI readiness/preflight reporting
├── ui_render.py        # HTML fragments of the UI
├── ui_session.py       # background runs, live log and Stop
├── ui_theme.py         # stylesheet and theme
└── video.py            # probing, extraction and audio muxing
```

## Tests and quality checks

```bash
pytest
pytest --cov=watermark_remover --cov-report=term-missing
ruff check .
mypy watermark_remover
```

The suite covers alpha math, residual masks, chunk/scene isolation, optical flow, mask providers, reporting, ProPainter adapter validation, pipeline temporal windows, disk preflight, resumable checkpoints, UI preflight, interactive region selection and progress delegation. Synthetic clips in `tests/samples` cover static, jumping and moving logos, two logos and subtitles.

The tests need no GPU. To also run the real SAM 2.1 and ProPainter on the clips, set `WATERMARK_GPU_TESTS=1`, `WATERMARK_PROPAINTER_DIR` and `WATERMARK_PROPAINTER_PYTHON`, then run `pytest tests/test_samples.py`.

## Continuous integration and security

Every push to `main` and pull request is checked with dependency consistency, Ruff, mypy, tests on Python 3.10 and 3.13, branch coverage, Bandit, pip-audit, package build/metadata checks and CodeQL. Dependabot monitors Python dependencies and GitHub Actions.

## Remaining improvements

Useful next steps include checkpointing frame extraction and the final ProPainter phase, structured run manifests/logging, GPU integration tests, and container/lockfile reproducibility.

## Limitations

Alpha and watermark colour cannot generally be uniquely recovered from a single composite image. Optical flow can fail around occlusion, large motion, severe blur, repeated textures and abrupt lighting changes. No inpainting method can guarantee recovery of information that was never visible in any source frame.

Use this tool only on material you own or have permission to modify.

## Demo

The clips are synthetic: an invented scene with an invented logo, so the original picture is known and the result can be measured. Each run used one box on frame 12, SAM 2.1 (`large`) and ProPainter.

**A logo that jumps to another place every 15 frames** ([video](tests/samples/jumping.mp4))

![Before and after: a jumping logo is removed](docs/images/demo-jumping.gif)

**A logo that moves through the picture** ([video](tests/samples/bouncing.mp4))

![Before and after: a moving logo is removed](docs/images/demo-bouncing.gif)

**Subtitles with changing text and pauses** ([video](tests/samples/subtitles.mp4))

![Before and after: changing subtitles are removed](docs/images/demo-subtitles.gif)

Mean difference from the original picture in the covered pixels, on a scale from 0 to 255:

| Clip | Before | After |
|---|---:|---:|
| Jumping logo | 76.6 | 2.5 |
| Moving logo | 74.1 | 3.0 |
| Subtitles | 104.0 | 6.6 |

The scene is soft and simple. Real footage with fine detail is harder, so expect larger differences there.

Repeat a run with:

```bash
watermark-remove tests/samples/jumping.mp4 \
  --propainter ./ProPainter \
  --region 336 13 132 40 \
  --mask-source sam \
  --keyframe 12 \
  --fp16 \
  --output jumping_clean.mp4
```

[`tests/samples/generate.py`](tests/samples/generate.py) creates all clips.

## Licence

The source code in this repository is licensed under the MIT License; see [`LICENSE`](LICENSE).

The UI embeds the typeface Instrument Sans under the SIL Open Font License; see [`instrument-sans-OFL.txt`](watermark_remover/assets/instrument-sans-OFL.txt).

Third-party components are governed by their own licences. ProPainter's licence allows non-commercial use only. Installing or invoking ProPainter, SAM 2/2.1, FFmpeg, Gradio or other external software does **not** make those components MIT-licensed. Review their current licence terms before commercial use, redistribution or deployment.

Security reporting guidance is documented in [`SECURITY.md`](SECURITY.md).
