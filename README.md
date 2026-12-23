<p align="center">
  <img src="docs/images/hero.jpg" alt="Alpha-Aware Watermark: removes logos and subtitles from your own videos, on your own computer. A video frame of a peacock is split into before and after." width="100%">
</p>

<p align="center">
  <a href="https://github.com/sharkysan/alpha-aware-watermark/actions/workflows/ci.yml"><img src="https://github.com/sharkysan/alpha-aware-watermark/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/version-2.2.1-2257e7" alt="Version 2.2.1">
  <img src="https://img.shields.io/badge/python-3.10%20to%203.13-2257e7" alt="Python 3.10 to 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-2257e7" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#references">References</a>
</p>

Alpha-Aware Watermark removes visible overlays such as logos, channel marks and burned-in subtitles from video. You draw one box on one frame. Segment Anything 2.1 finds the exact shape and tracks it through the video, and ProPainter reconstructs the hidden pixels from neighbouring frames. **Under translucent overlays, the program goes one step further: it computes the real picture instead of inventing it.** Everything outside the overlay stays as it was.

It is made for **video you own or have permission to edit**.

## Results

All three clips use the same real footage with an overlay we added ourselves, so the original picture is known. The line moves between the result and the source.

**Static logo**

<img src="docs/images/demo-static.webp" alt="A static logo in the corner of a peacock video is removed" width="100%">

**Logo that jumps to another corner every second**

<img src="docs/images/demo-jumping.webp" alt="A logo that jumps between the corners is removed" width="100%">

**Changing subtitles**

<img src="docs/images/demo-subtitles.webp" alt="Burned-in subtitles that change over time are removed" width="100%">

Measured error and a comparison with other methods are in the [evaluation](#evaluation).

## Real detail instead of invented detail

<img src="docs/images/detail.jpg" alt="Four crops of the same wooden boards: with the logo, after inpainting alone with smooth invented texture, after detail recovery with the real grain, and the original" width="100%">

Inpainting fills the gap with a plausible texture. Under a translucent logo, however, the real picture is still there, only mixed with the logo's colour. This program works out that mixture from the video itself and reverses it.

On the clip above, structural similarity to the original rises from **0.33** with ProPainter alone to **0.85**. The logo's opacity, which the program does not know, was set to 65%; it estimated 60%. No training and no extra model are needed, and it adds only a few seconds for a 100-frame clip.

The step checks itself and stays out of the way when it cannot help: opaque subtitles and smooth backgrounds keep the inpainted result. It is on by default; `--no-detail-recovery` turns it off. The [method](#method) explains how it works.

## Method

<img src="docs/images/method.png" alt="The five steps: one box on a keyframe, segmentation with SAM 2.1, a mask for every frame, inpainting of the crop with ProPainter, and recovery of the real detail" width="100%">

**Problem.** An overlay with opacity $\alpha$ and colour $F$ hides the background $B$. The observed pixel is

$$O = \alpha F + (1 - \alpha) B$$

For known $\alpha$ and $F$, the background would follow directly:

$$B = \frac{O - \alpha F}{1 - \alpha}$$

In practice both are unknown, and the equation becomes unstable as $\alpha$ approaches 1. A static overlay looks the same in every frame, so neighbouring frames alone cannot tell it apart from the background. The program therefore first inpaints a guess $\hat{B}$ and then uses this guess to estimate $\alpha$ and $F$.

**Procedure.**

1. **Segmentation.** The box prompts SAM 2.1 [1] on the keyframe, which returns the exact shape $M_k$ of the overlay.
2. **Tracking.** SAM 2.1 propagates the shape forwards and backwards in windows of 160 frames and yields a mask $M_t$ for every frame $t$.
3. **Recovery of lost tracks.** An overlay keeps its look while the picture behind it changes. Averaging its fine detail over several frames keeps the overlay and fades the background. When SAM 2.1 loses the overlay, for example after a jump, normalised cross-correlation finds this template again. A match needs a correlation of at least 0.5.
4. **Inpainting.** ProPainter [2] fills the masked area $\hat{B}_t$ from neighbouring frames, guided by optical flow. It only sees a crop around the overlay, in segments sized to the GPU memory.
5. **Detail recovery.** An overlay that stays in place has one colour $F$ and one opacity $\alpha(x)$ per pixel for all frames. Where the background changes, the changes shine through with the factor $1 - \alpha$. A regression over up to 120 frames yields $F$ from the pixels where this is clearest. With $F$ known, the opacity of every pixel follows as a projection that averages out the errors of the guess:

$$\alpha(x) = \frac{\sum_t (O_t - \hat{B}_t) \cdot (F - \hat{B}_t)}{\sum_t \lVert F - \hat{B}_t \rVert^2}$$

Solving the first equation for $B$ gives the real picture $\tilde{B}_t$. Both steps repeat three times with the improved picture as the new guess. The final value is a Wiener-weighted mix

$$B^{*}_t = \hat{B}_t + g_t (\tilde{B}_t - \hat{B}_t) \quad \text{with} \quad g_t = \frac{\max(0, P_t - \sigma_t^2)}{P_t}$$

where $P_t$ is the local power of the correction and $\sigma_t$ the compression noise amplified by $1 / (1 - \alpha)$. The mix keeps the inpainted pixel wherever the solution would only add noise. If the model explains less than 70% of the visible overlay, as with opaque text, the step is skipped.

6. **Compositing.** The result replaces only the masked pixels, with a feathered weight $w_t$ that is 1 inside the mask:

$$R_t = w_t B^{*}_t + (1 - w_t) O_t$$

The video is encoded once, and the original audio is copied unchanged.

**Related work.** Estimating a watermark from its repetition is not a new idea: Dekel et al. [5] recover the watermark, its opacity and the clean images from a collection of images with the same mark. This program applies the principle to a single video. It uses the inpainted video as the first guess of the background and mixes both results per pixel by their expected error.

## Installation

You need Python 3.10 or newer, [FFmpeg](https://ffmpeg.org) and [ProPainter](https://github.com/sczhou/ProPainter) with its own dependencies. An NVIDIA GPU is strongly recommended; the results on this page were computed on an RTX 3080 with 10 GB.

```bash
git clone https://github.com/sharkysan/alpha-aware-watermark.git
cd alpha-aware-watermark
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
pip install -e ".[ui,sam]"
```

The PyTorch line is for NVIDIA GPUs on Windows; choose another build on [pytorch.org](https://pytorch.org/get-started/locally/) if needed. SAM 2.1 is downloaded once from Hugging Face on first use.

## Usage

### User interface

```bash
watermark-remove-ui
```

<img src="docs/images/ui-main.png" alt="The main tab after a run: input and keyframe on the left, watermark region and mask in the middle, and the before/after view, progress and log on the right" width="100%">

Upload a video, click **Find Logo** or **Find Subtitles**, or draw a box around the overlay, and confirm the mask. **Test 2 Seconds First** shows the result on a short part before you start the whole video, and **Before / After** compares it with the source.

- **Check the mask before the long run.** **Check Mask in Whole Video** tracks the mask without removing anything yet. Move through the frames, jump to doubtful places and correct the mask on any frame.
- **Correct the mask by hand.** If SAM 2.1 misses a part or takes too much, click **Edit Mask** and paint or erase. The correction follows the overlay through the whole video, also when it jumps.
- **Choose when to remove.** With times like `0:05-0:12, 1:30-` the watermark is removed only there. All other frames keep their picture.
- **Stop and continue.** A stopped run continues with the parts that are missing.
- **Choose the format.** H.264, smaller H.265, or 10-bit H.265 for HDR videos.

<img src="docs/images/ui-edit-mask.png" alt="The mask editor: the surroundings of the logo are enlarged, the mask is painted blue, with brush and eraser on the left" width="60%">

The **Batch** tab processes a folder with the same box and settings. [`UI.md`](UI.md) describes every setting.

### Command line

```bash
watermark-remove input.mp4 \
  --propainter ./ProPainter \
  --region 1115 540 125 130 \
  --mask-source sam \
  --keyframe 120 \
  --fp16
```

| Option | Purpose |
|---|---|
| `--region X Y W H` | Box around the overlay; repeat it for several overlays |
| `--find-logo` | Finds a logo that stays in place, instead of `--region` |
| `--find-subtitles` | Finds burned-in subtitles and a good keyframe, instead of `--region` |
| `--only START-END` | Removes the overlay only between these times, such as `0:05-0:12` or `1:30-`; repeat it for several parts |
| `--frames START END` | Cuts the output to these frames, for example as a test |
| `--mask-source sam` | Exact shape with SAM 2.1; the default `region` uses the whole box |
| `--keyframe N` | Frame the box refers to |
| `--key-mask IMAGE` | Your own mask of the keyframe, white where the overlay is; SAM 2.1 tracks it |
| `--mask-dir DIR` | Your own mask for every frame |
| `--propainter-python FILE` | Python of ProPainter's own environment |
| `--no-detail-recovery` | Keeps the inpainted picture under translucent overlays |
| `--residual-dilate N` | Grows the mask when a thin outline remains |
| `--resize-ratio R` | Lower values are faster and need less GPU memory |
| `--resume` | Keeps finished parts and continues an interrupted run |
| `--format FORMAT` | `h264`, `h265`, or `h265-10bit` for HDR and 10-bit videos |
| `--quality CRF` | Lower is better and larger; the default is 18 |
| `--engine diffueraser` | Lets DiffuEraser paint new detail over ProPainter's result, see below |

Give a folder instead of a video to process every video in it. Finished videos are skipped when you start again, and one failed video does not stop the others.

`watermark-remove --help` lists all options.

### Optional: more detail with DiffuEraser

Under opaque logos and subtitles, ProPainter can leave soft spots. [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser) [6] paints new detail over them with a diffusion model. Install it with its weights as its README describes, then use `--engine diffueraser --diffueraser DIR --diffueraser-python FILE`, or choose it in the Settings tab.

It is an option and not the default, because sharper is not the same as closer to the original:

| Opaque subtitles, 28 frames | MAE ↓ | PSNR ↑ | Flicker ↓ | Detail (original: 26.2) |
|---|---:|---:|---:|---:|
| ProPainter | **12.7** | **22.5** | **14.2** | 14.9 |
| ProPainter, then DiffuEraser | 13.6 | 21.8 | 15.7 | **16.3** |

Detail is the mean strength of the Laplacian. On an area of 600×200 pixels, DiffuEraser needed 48 seconds for 34 frames and 5.9 GB of GPU memory. While it loads, it also uses up to 12.5 GB of system memory on Windows, so close other large programs first. Under translucent logos, detail recovery already brings back the real picture, so DiffuEraser is not needed there.

## Evaluation

**Protocol.** We add an overlay to real footage, remove it again and compare the result with the untouched original. All metrics use only the pixels the overlay covered. Every run uses one box on one frame and the same settings for all clips.

**Comparison with other methods** on the static logo clip (960×540, 100 frames):

| Method | MAE ↓ | PSNR ↑ | SSIM ↑ | Flicker ↓ |
|---|---:|---:|---:|---:|
| No removal | 57.8 | 12.5 | 0.39 | 7.6 |
| Version 1.3.0 | 98.9 | 7.0 | 0.08 | 58.9 |
| Telea inpainting [3], frame by frame | 19.0 | 19.9 | 0.24 | 11.6 |
| ProPainter with a rectangle | 16.9 | 20.9 | 0.26 | 10.9 |
| ProPainter with SAM 2.1 masks | 15.6 | 21.3 | 0.33 | 10.6 |
| **This version, with detail recovery** | **7.5** | **28.4** | **0.85** | **6.1** |

**Results on all clips** with the final version:

| Clip | Overlay | MAE ↓ | PSNR ↑ | SSIM ↑ | Flicker ↓ |
|---|---|---:|---:|---:|---:|
| Peacock | static logo | 7.5 | 28.4 | 0.85 | 6.1 |
| Peacock | jumping logo | 10.4 | 24.9 | 0.85 | 7.8 |
| Peacock | opaque subtitles | 12.9 | 22.6 | 0.52 | 8.9 |
| BMX rider | static logo | 4.9 | 32.2 | 0.90 | 6.5 |
| Tennis player | jumping logo | 4.3 | 31.9 | 0.91 | 4.5 |
| Car | static logo | 2.3 | 39.1 | 0.99 | 2.1 |

MAE is the mean absolute error from 0 to 255, PSNR is given in dB, and SSIM [4] reaches 1 for identical structure. Flicker is the mean absolute error of the change between frames. Arrows show which direction is better. The logo has 65% opacity on the peacock clips and 60% on the others. The BMX and tennis clips are the ProPainter examples from the DAVIS dataset at 432×240; the car clip is another ProPainter example.

**Reproduce it.** The evaluation needs only the original, the marked video and one or more results:

```bash
python tools/evaluate.py original.mp4 marked.mp4 result.mp4
```

[`tests/samples`](tests/samples) contains small synthetic clips with a static, jumping and moving logo, two logos and subtitles.

## Limitations

- **Under opaque overlays the picture is reconstructed, not recovered.** Fine texture is plausible but does not match the original pixel by pixel. Fast motion behind the overlay can look slightly soft.
- **Detail recovery needs a translucent overlay of one main colour that stays in place** for at least 8 frames while the picture behind it changes.
- **A mask corrected by hand needs an overlay that keeps its shape.** For subtitles, the correction only counts for the text on the keyframe.
- **Large overlays are harder**, because less of the background is visible in neighbouring frames.
- **Re-detection needs a rigid overlay.** If an animated or changing overlay jumps, the mask can stay at the old place until SAM 2.1 finds it again.
- **Finding logos automatically needs a moving picture.** Jumping logos and still shots need a box drawn by hand, and a suggested box should be checked.
- **Finding subtitles needs centred text that changes.** Other text needs a box drawn by hand.
- **HDR metadata is not complete.** 10-bit output keeps the colours and their tags, but not Dolby Vision or the brightness data of the mastering display.
- **The evaluation is small.** Few clips and one logo style are not a benchmark.

## Documentation

| Document | Content |
|---|---|
| [`UI.md`](UI.md) | User interface and settings |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Modules, memory, disk space and tests |
| [`CHECKPOINTS.md`](CHECKPOINTS.md) | Resuming interrupted runs |
| [`RELEASE_NOTES_2.2.1.md`](RELEASE_NOTES_2.2.1.md) | Changes in version 2.2.1 |
| [`RELEASE_NOTES_2.2.0.md`](RELEASE_NOTES_2.2.0.md) | Changes in version 2.2.0 |
| [`RELEASE_NOTES_2.1.0.md`](RELEASE_NOTES_2.1.0.md) | Changes in version 2.1.0 |
| [`RELEASE_NOTES_2.0.0.md`](RELEASE_NOTES_2.0.0.md) | Changes in version 2.0.0 |
| [`SECURITY.md`](SECURITY.md) | Reporting security issues |

## References

1. N. Ravi et al. *SAM 2: Segment Anything in Images and Videos.* 2024. [arXiv:2408.00714](https://arxiv.org/abs/2408.00714)
2. S. Zhou, C. Li, K. C. K. Chan, C. C. Loy. *ProPainter: Improving Propagation and Transformer for Video Inpainting.* ICCV 2023. [arXiv:2309.03897](https://arxiv.org/abs/2309.03897)
3. A. Telea. *An Image Inpainting Technique Based on the Fast Marching Method.* Journal of Graphics Tools, 2004.
4. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing, 2004.
5. T. Dekel, M. Rubinstein, C. Liu, W. T. Freeman. *On the Effectiveness of Visible Watermarks.* CVPR 2017. [Open access](https://openaccess.thecvf.com/content_cvpr_2017/html/Dekel_On_the_Effectiveness_CVPR_2017_paper.html)
6. X. Li, H. Xue, P. Ren, L. Bo. *DiffuEraser: A Diffusion Model for Video Inpainting.* 2025. [arXiv:2501.10018](https://arxiv.org/abs/2501.10018)

Footage in the demos: [*Peacock walking and eating*](https://commons.wikimedia.org/wiki/File:Peacock_walking_and_eating.webm) by Mx. Granger, CC0.

## Licence

The source code is licensed under the [MIT licence](LICENSE). External components have their own terms. In particular, **ProPainter allows non-commercial use only**. SAM 2.1, DiffuEraser and the included [text detection model](https://github.com/opencv/opencv_zoo/tree/main/models/text_detection_ppocr) (PP-OCRv3) are licensed under Apache 2.0. The user interface embeds the typeface Instrument Sans under the [SIL Open Font License](watermark_remover/assets/instrument-sans-OFL.txt).
