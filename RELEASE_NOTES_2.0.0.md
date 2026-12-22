# Alpha-Aware Watermark Remover 2.0.0

Version 2.0.0 removes static watermarks completely, tracks their exact shape with SAM 2.1 and brings a redesigned UI.

## Highlights

### Static watermarks are removed

Earlier versions compared each frame with its neighbours to estimate the watermark. A static watermark looks the same in every neighbour, so most of it stayed in the picture. The full watermark mask now goes to ProPainter by default.

### Real detail under translucent overlays

Under a translucent logo, the real picture is still there, only mixed with the logo's colour. The program now estimates colour and opacity from the video itself and reverses the mixture, so the real texture returns. It checks itself and keeps the inpainted result where it would not help, for example under opaque subtitles. Turn it off with `--no-detail-recovery` or in the Settings tab.

### SAM 2.1 tracking

Draw one box on one frame. SAM 2.1 finds the exact shape and follows it forwards and backwards, including logos that jump or move and subtitles that change.

```bash
watermark-remove input.mp4 \
  --propainter /path/to/ProPainter \
  --region 1115 540 125 130 \
  --mask-source sam \
  --keyframe 120
```

When SAM 2.1 loses the watermark, for example at a jump in front of a busy background, the program finds it again by its look. If that fails too, the last good mask stays in use. The log reports both cases.

### Better picture quality

- Only masked pixels are replaced, with a short soft edge.
- ProPainter's lossless frames are used instead of its compressed video.
- The result is encoded once instead of twice, with correct colour tags.
- Frames are no longer cut off when the audio is shorter than the video.

### Several watermarks and long videos

Repeat `--region X Y W H` for several watermarks. Distant ones are processed in separate crops, and long videos in segments that fit into GPU memory.

### Find, test and batch

- **Find Logo** (`--find-logo`) suggests the box for a logo that stays in place. It looks for edges that last while the picture moves and needs no extra model.
- **Test 2 Seconds First** (`--frames START END`) shows the result on a short part before a long run.
- **Batch** processes a whole folder with one box and one set of settings. Boxes adapt to other resolutions with the same shape, finished videos are skipped, and a failed video does not stop the rest.

### Redesigned UI

New logo, keyframe selection, mask preview, live progress and log, a Stop button that also ends ProPainter, and a layout that adapts from wide screens to phones. Results go to `./outputs` and never overwrite earlier ones.

### Evaluation, sample videos and demo

`tools/evaluate.py` compares a result with the known original (MAE, PSNR, SSIM and flicker). The README shows results on real footage and a comparison with other methods. `tests/samples` contains synthetic clips for the tests.

### Clearer errors

When a run fails because the computer ran out of memory, the message says so and suggests what to do.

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

- Under opaque overlays the picture is reconstructed. Fine texture is plausible but not identical to the original, and fast motion behind the watermark can look slightly soft.
- An animated or changing watermark that jumps can stay visible until SAM 2.1 finds it again.
- ProPainter's licence allows non-commercial use only.
