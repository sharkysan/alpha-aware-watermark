# Alpha-Aware Watermark Remover 2.0.0

Version 2.0.0 removes static watermarks completely, tracks their exact shape with SAM 2.1 and brings a redesigned UI.

## Highlights

### Static watermarks are removed

Earlier versions compared each frame with its neighbours to estimate the watermark. A static watermark looks the same in every neighbour, so most of it stayed in the picture. The full watermark mask now goes to ProPainter by default.

### SAM 2.1 tracking

Draw one box on one frame. SAM 2.1 finds the exact shape and follows it forwards and backwards, including logos that jump or move and subtitles that change.

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --region 1115 540 125 130 \
  --mask-source sam \
  --keyframe 120
```

When tracking loses the watermark, the last good mask stays in use and the log says so.

### Better picture quality

- Only masked pixels are replaced, with a short soft edge.
- ProPainter's lossless frames are used instead of its compressed video.
- The result is encoded once instead of twice, with correct colour tags.
- Frames are no longer cut off when the audio is shorter than the video.

### Several watermarks and long videos

Repeat `--region X Y W H` for several watermarks. Distant ones are processed in separate crops, and long videos in segments that fit into GPU memory.

### Redesigned UI

New logo, keyframe selection, mask preview, live progress and log, a Stop button that also ends ProPainter, and a layout that adapts from wide screens to phones. Results go to `./outputs` and never overwrite earlier ones.

### Sample videos and demo

`tests/samples` contains synthetic clips with static, jumping and moving logos, two logos and subtitles. The README shows before-and-after animations.

## Changes that affect existing scripts

- The default method is now `--recovery inpaint`. Use `--recovery analytic` for the previous method.
- `process_video()` takes every option after `output_dir` by keyword only.
- `CommandRunner.run()` accepts an `on_line` callback, and `VideoInpainter.inpaint()` returns a list of frames instead of a video path.
- `find_mask_union_roi()`, `crop_sequences()` and `composite_roi_video()` were replaced by `find_mask_rois()`, `crop_sequence()` and `composite_patches()`.
- Checkpoints from earlier versions are discarded.
- `.env` is read from the project directory only, not from the current directory.
- The UI no longer has number fields for region coordinates. Use `--region` for exact values.

## Requirements

- Python 3.10 or newer. Tested on 3.10 and 3.13.
- NumPy up to 2.x, OpenCV 4.8 to 5.x, Gradio 6.34 or newer.
- For SAM 2.1: `pip install -e ".[sam]"` and a PyTorch build for your GPU.

## Known limitations

- The measurements in the README come from synthetic clips. Real footage with fine detail is harder.
- If SAM 2.1 loses the watermark exactly when it jumps, the mask stays at the old place until SAM finds it again.
- ProPainter's licence allows non-commercial use only.
