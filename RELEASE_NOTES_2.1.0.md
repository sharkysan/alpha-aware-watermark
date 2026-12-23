# Alpha-Aware Watermark Remover 2.1.0

Version 2.1.0 lets you correct the mask by hand and choose when the watermark is removed.

## Highlights

### Correct the mask by hand

If SAM 2.1 misses a part of the watermark or takes too much, click **Edit Mask** after **Confirm Region**. The editor shows the surroundings of the watermark enlarged. Paint what is missing, erase what does not belong to it, and click **Use This Mask**.

The correction follows the watermark through the whole video, also when it jumps, and erased areas stay erased. In tests on real footage with 100 frames, the masks matched the drawing with a typical overlap of 97% for a static logo and 99.7% for a jumping one.

On the command line, give the mask of the keyframe as an image, white where the watermark is:

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --mask-source sam \
  --keyframe 120 \
  --key-mask mask.png
```

### Remove only between chosen times

Fill in **Remove Only Between**, or use `--only`, when the watermark is visible only for a while:

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --region 1115 540 125 130 \
  --only 0:05-0:12 \
  --only 1:30-
```

`1:30-` means from there to the end. The result is still the whole video, and frames outside the times keep their picture. Shorter times also make a run faster.

### Smaller improvements

- The time of the keyframe is shown next to its number.
- In narrow windows, buttons no longer cover the headings.
- The README has new screenshots.

## Changes that affect existing scripts

- An object passed to `WatermarkRemovalPipeline` as `segmenter` must accept the new `key_mask` argument in `track()`.
- Unfinished `--resume` runs from version 2.0.0 start again from the beginning.

Existing commands work as before.

## Known limitations

- A mask corrected by hand needs a watermark that keeps its shape. For subtitles, the correction only counts for the text on the keyframe.
- The limitations of version 2.0.0 still apply.
