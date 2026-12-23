# Resumable processing checkpoints

Long videos can opt into persistent chunk checkpoints with `--resume`.

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --resume
```

Completed analytic/residual chunks are written beneath:

```text
<output-directory>/.alpha_wm_checkpoints/<video name>_<hash of its path>/
```

If a run is interrupted, launching the same command again re-extracts the source frames but skips analytic processing for chunks whose checkpoint records and output files are complete.

Use `--checkpoint-dir` to choose a different checkpoint **parent** directory:

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --resume \
  --checkpoint-dir /fast/local/checkpoints
```

The pipeline creates a dedicated child folder for each video inside that parent. It never removes the parent directory itself.

## Safety and invalidation

Checkpoint reuse is guarded by a fingerprint containing:

- source video path, size and samples of its content;
- mask-directory file identities when masks are used;
- the content of a keyframe mask drawn by hand;
- the chosen times;
- selected regions, mask source, SAM 2.1 model and keyframe;
- recovery method;
- scene/chunk/temporal settings;
- motion-compensation setting;
- alpha/confidence/residual-mask settings;
- debug-output mode;
- an internal checkpoint algorithm version.

When the fingerprint changes, stale checkpoint state is discarded before processing begins.

Finished ProPainter parts are kept too. Each one has its own record with its frames, its area and the inpainting settings, so changing these settings repeats only this step.

A chunk is reusable only when its completion record is valid and every expected analytic and residual PNG exists and is non-empty. Partially written chunks are processed again.

## Lifecycle

Checkpoint data is retained when processing fails or is interrupted. After the output video and quality report are written successfully, the per-input checkpoint directory is removed automatically.

SAM 2.1 masks, the prepared frames and masks, and finished ProPainter parts are checkpointed. Source-frame extraction is repeated after a restart, and so is SAM 2.1 tracking that was not finished.

The UI uses checkpoints by default; turn off **Continue stopped runs** in the Settings tab to avoid them.
