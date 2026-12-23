# Architecture

How the pipeline is built and how it uses memory, disk and checkpoints. For the method and its evaluation, see the [README](../README.md).

## Disk-space preflight

Before processing, the pipeline estimates scratch and destination requirements. The estimate accounts for materialized source/intermediate frames, optional debug output and a conservative output reserve.

Shared filesystems are accounted for as shared capacity, preventing scratch and output requirements from being double-counted independently when they consume the same disk.

If capacity is insufficient, the run fails early with required and available space reported in human-readable units instead of failing late after extraction or inference.

## Resumable checkpoints

With `--resume`, completed analytic/residual chunks are persisted beneath the output directory by default and reused when the same input, masks/region and relevant processing settings are detected again.

Checkpoint state is fingerprinted and incomplete outputs are rejected. After a fully successful run, the per-input checkpoint data is removed automatically.

SAM 2.1 masks, the prepared frames and finished ProPainter parts are checkpointed. Source-frame extraction is repeated after restart.

## Mask providers

Mask acquisition is separated from orchestration:

```text
MaskProvider
├── RegionMaskProvider
├── MultiRegionMaskProvider
├── FixedMaskProvider          # a mask drawn by hand, without SAM 2.1
├── PartMaskProvider           # wraps another one and is empty outside the chosen times
└── DirectoryMaskProvider      # your own masks, or the ones SAM 2.1 wrote
```

`DirectoryMaskProvider` can fall back to a region mask when a per-frame mask is missing.

A mask corrected by hand is the prompt for SAM 2.1 instead of the box. SAM 2.1 returns to its own idea of the shape after a few frames, so `DrawnMask` moves the drawing to the tracked mask in every frame. It takes the place from the tracked mask only, not from the picture: when the camera pans, the best visual match drifts away with the background.

SAM 2.1 often misses letters of thin, translucent text, and differently in every frame. `lasting_shape.py` therefore compares up to 60 frames and looks inside the box for edges that stay in place while the picture moves. Their strokes complete every mask that shows the overlay at that place. This also keeps the masks steady, which detail recovery needs. Nothing is added when the camera stands still, when the overlay jumps, for changing subtitles, or to a mask drawn by hand.

## Chosen times

`--only` limits the removal to parts of the video. SAM 2.1 then tracks only from the keyframe to the farthest part, and each part is inpainted on its own. Frames outside still show the watermark, so ProPainter must not use them to fill the frames inside. A part always has at least two frames, because ProPainter fails on a single one.

## Checking the mask before a run

`MaskReview` tracks the mask into a temporary folder. Every corrected frame owns the frames up to the middle between it and its neighbours, so a correction only repeats that part. New masks replace the old ones when tracking is complete, which keeps the folder usable after Stop. The run then reads the folder like a directory of the user's own masks.

## Colours

FFmpeg reads untagged video as BT.601, but players show HD video as BT.709. `probe_color()` therefore chooses the matrix from the picture height when the tag is missing. Eight-bit results are always written as BT.709. For 10-bit results, the frames stay in 16 bits until encoding, and only the inpainted pixels come from 8-bit models.

## Subtitles

A small text detector (PP-OCRv3, 2.4 MB, runs on the CPU with OpenCV) reads 48 frames. Subtitles are text on one line that is centred in the picture and changes its width. Logos never change, and text in the scene moves.

## DiffuEraser

`diffueraser_runner.py` runs in DiffuEraser's own environment. It replaces the functions that read and write compressed videos, starts from ProPainter's frames, and loads the weights one by one in half precision, which avoids more than 11 GB of main memory.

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
├── alpha_recovery.py   # real picture under translucent overlays
├── batch.py            # whole folders with one set of settings
├── cancellation.py     # stop signal for running jobs
├── checkpoints.py      # resumable analytic/residual chunk checkpoints
├── chunks.py           # bounded scene chunk planning
├── cli.py              # CLI argument handling
├── color.py            # colour tags and output formats
├── comparison.py       # video behind the before/after view
├── diffueraser_runner.py  # optional step, runs in DiffuEraser's environment
├── disk.py             # disk-space estimation and preflight
├── infra.py            # subprocess + ProPainter adapter
├── lasting_shape.py    # completes masks with strokes that stay in place
├── mask_providers.py   # MaskProvider strategies
├── masks.py            # mask primitives
├── models.py           # typed configuration/value objects
├── motion.py           # optical-flow alignment
├── overlay_finder.py   # suggests boxes for logos that stay in place
├── overlay_locator.py  # finds a lost overlay again, keeps drawn masks in place
├── pipeline.py         # orchestration
├── ports.py            # protocols
├── progress.py         # structured progress events/reporters
├── reporting.py        # CSV quality reporting
├── review.py           # check and correction of the mask before a run
├── sam21.py            # SAM 2.1 segmentation and tracking
├── scenes.py           # hard scene-cut detection
├── settings.py         # ProPainter paths from .env
├── subtitle_finder.py  # finds burned-in subtitles
├── time_ranges.py      # parts of a video given as times
├── ui.py               # optional Gradio UI
├── ui_desktop.py       # folder dialog, opening files, GPU name
├── ui_mask.py          # correction and check of the mask in the UI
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

Useful next steps include checkpointing frame extraction, structured run manifests/logging, GPU integration tests, and container/lockfile reproducibility.
