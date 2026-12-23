# Alpha-Aware Watermark Remover 2.2.0

Version 2.2.0 lets you check the mask in the whole video before the long run, compare the result with the source, and continue stopped runs.

## Highlights

### Check the mask before the long run

**Check Mask in Whole Video** tracks the watermark without removing anything yet. Move through the frames, or click **Next Place** to jump to frames where the mask may be wrong. **Edit Mask** corrects any frame. A correction counts up to halfway to the next corrected frame, so the rest of the video stays as it was. The run then uses the checked mask.

### Compare before and after

After a run or a test, **Before / After** plays the source and the result with a divider that you can drag.

### Find subtitles

**Find Subtitles**, or `--find-subtitles` on the command line, finds burned-in subtitles and a good keyframe. It uses a small text detection model that is included (PP-OCRv3, 2.4 MB, Apache 2.0). In a test with 14 clips, it found all 3 with subtitles and reported nothing for the other 11.

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --find-subtitles \
  --mask-source sam
```

### Continue stopped runs

Finished ProPainter parts are now kept as well. The user interface continues a stopped run when you click **Start Processing** again; on the command line, use `--resume`.

### Choose the output format

`--format` and **Settings** offer H.264, smaller H.265, and 10-bit H.265 for HDR and 10-bit videos. `--quality` sets the quality.

### Optional: DiffuEraser

`--engine diffueraser` lets [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser) paint new detail over ProPainter's result. It is a separate installation and needs about 6 GB of free GPU memory. In our test with opaque subtitles, the result was sharper but slightly further from the original than with ProPainter alone, so it is off by default. The README has the numbers.

### Smaller improvements

- **Save Paths** stores the paths of ProPainter and DiffuEraser, so nobody has to edit the `.env` file by hand.
- HD videos without colour information no longer come out with slightly shifted colours.
- The check before a run waits longer for a slow start of Python and explains what is wrong.

## Changes that affect existing scripts

- Unfinished `--resume` runs from version 2.1.0 start again from the beginning.
- The user interface keeps the data of a stopped run in `.alpha_wm_checkpoints` next to the output until the run is finished. Turn off **Continue stopped runs** in the Settings tab to avoid this.

Existing commands work as before.

## Known limitations

- Finding subtitles needs centred text that changes. Other text needs a box drawn by hand.
- 10-bit output keeps the colours and their tags, but not Dolby Vision or the brightness data of the mastering display. It was tested with generated clips, not with recordings from a phone.
- When a run stops during SAM 2.1 tracking, the tracking starts again.
- The limitations of versions 2.0.0 and 2.1.0 still apply.
