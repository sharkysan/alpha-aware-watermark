# Local Gradio UI

The repository includes an optional local web UI that wraps the same `PipelineConfig` and `WatermarkRemovalPipeline` used by the CLI.

## Install

```bash
pip install -e ".[ui,sam]"
```

FFmpeg and ProPainter are still external prerequisites. SAM 2.1 needs a PyTorch build for your GPU; see the README. Without the `sam` extra the UI falls back to rectangles.

## Launch

```bash
watermark-remove-ui
```

Gradio starts a local web application and prints its local address in the terminal.

## Workflow

1. **Input Video**: drop a file. The preflight check runs automatically.
2. **Processing Mode**: choose one watermark or several regions.
3. **Keyframe**: pick a frame where the watermark is easy to see, with the slider or the thumbnails.
4. **Select Watermark Region**: click **Find Logo** or **Find Subtitles** for a suggestion, or drag a box around the watermark. The box can be moved and resized.
5. **Confirm Region**: SAM 2.1 finds the exact shape and shows it as a mask. If the watermark stays in place, letters that SAM 2.1 misses are added from the rest of the video. If the mask misses parts, adjust the box and confirm again, or correct it by hand (see below). Logos that jump are found again automatically.
6. **Test 2 Seconds First**: check the result on a short part around the keyframe. It is shown in the preview and not saved to the output directory.
7. **Start Processing**: SAM 2.1 tracks the mask in both directions, then ProPainter fills the covered pixels.

Confirming is a preview. A run without it uses the same box and gives the same mask.

### Correct the mask by hand

**Edit Mask** shows the surroundings of the watermark enlarged, with the mask in blue. Paint what is missing, erase what does not belong to the watermark, and click **Use This Mask**. The title then says *Corrected*.

SAM 2.1 tracks the corrected mask through the video. As long as the watermark keeps its shape, your drawing is used in every frame at the place where SAM 2.1 sees it, and erased areas stay erased. When the shape changes, for example with the next subtitle, SAM 2.1's own mask is used from there on.

A correction belongs to its box and keyframe. If you change one of them, confirm the region again. With **Rectangle** as the mask in the Settings tab, the drawing is used unchanged for every frame.

### Check the mask in the whole video

**Check Mask in Whole Video** runs only the tracking, which is much faster than a full run. Then:

1. Move the **Frame** slider. The picture shows the mask of each frame.
2. **Next Place** jumps to frames where the mask may be wrong: SAM 2.1 lost the watermark there, or the mask is much smaller or larger than usual.
3. **Edit Mask** corrects the shown frame. The correction is tracked in both directions, up to the middle between it and the next corrected frame.

**Start Processing** then uses exactly these masks. If you move the box, choose another keyframe or confirm the region again, the check starts over.

### Compare before and after

After a run or a test, **Before / After** shows both pictures with a divider that you can drag. The view has no sound and is at most 1280 pixels wide; the saved video is not affected.

### Remove only between certain times

Fill in **Remove Only Between** when the watermark is visible only for a while, or when only some parts matter:

| Input | Meaning |
|---|---|
| `0:05-0:12` | From second 5 to second 12 |
| `0:05-0:12, 1:30-1:45` | Two parts |
| `1:30-` | From 1:30 to the end |
| *(blank)* | The whole video |

Times are seconds, `M:SS` or `H:MM:SS`, with decimals if needed (`0:05.5`). The time of the keyframe is shown next to its number. The result is still the whole video; frames outside the times keep their picture. Shorter times also make a run faster.

**Stop** ends the run, including ProPainter. Closing or reloading the browser tab also stops it.

**Advanced CLI / Config** shows the command that repeats the current run on the command line. Use it when you need exact pixel coordinates or `--resume`.

Results go to `./outputs` unless you choose another directory. Existing results are never overwritten; new ones get a number.

## ProPainter Python environment

The UI can run ProPainter with a Python executable different from the Python that runs Gradio. This is recommended when ProPainter is installed in a dedicated Conda environment or virtual environment.

On Windows, for example:

```text
ProPainter directory:
C:\Work\ProPainter

ProPainter Python executable:
C:\Users\<your-username>\miniconda3\envs\propainter\python.exe
```

Leave **ProPainter Python executable** blank to use the same Python interpreter as the UI.

The preflight runs the selected interpreter from the ProPainter directory and verifies that core runtime imports such as `imageio`, `torch`, `torchvision`, `cv2`, and `numpy` succeed. It also reports the detected Python and PyTorch versions. A missing dependency therefore fails before the expensive video-processing phase starts.

## Remembering your paths

Click **Save Paths** in the Settings tab, and the paths are filled in at the next start. They are stored in the file `.env` in the project root; other lines in it stay as they are. You can also edit the file yourself. Copy `.env.example` to `.env` and set:

```dotenv
WATERMARK_PROPAINTER_DIR=C:\Work\ProPainter
WATERMARK_PROPAINTER_PYTHON=C:\Users\<your-username>\miniconda3\envs\propainter\python.exe
```

Values are read literally to the end of the line, so Windows paths need no
escaping and no surrounding quotes. Blank lines, `#` comments, and an `export`
prefix are all accepted.

Real environment variables win over the file, so you can override either path
for a single session without editing `.env`. Both fields stay editable in the
UI, and preflight still validates whatever ends up in them.

`.env` is gitignored; `.env.example` is the committed template.

## Batch tab

Load one example video in the Main tab, draw the box and test it. Then choose a folder in the Batch tab. Every video in it is processed with the same box, corrected mask, times and settings, and the results go to a folder named `clean` next to the videos unless you choose another one.

Videos must have the same picture shape as the example; other resolutions are fine. You can stop at any time and start again later, because finished videos are skipped.

## Settings tab

- **ProPainter**: directory and Python executable.
- **Watermark detection**: SAM 2.1 or the plain rectangle, the SAM 2.1 model, or a directory with your own per-frame masks, which replaces both.
- **Removal**: inpaint the full mask (recommended), or try alpha recovery first for moving or flickering marks. *Recover real detail under translucent overlays* computes the true picture where the overlay lets it through.
  *Engine* adds DiffuEraser after ProPainter, see the README.
- **Finished video**: format, compression, and whether stopped runs can continue. Finished parts are kept in `.alpha_wm_checkpoints` in the output directory until the run is complete. Delete that folder if you do not want to continue a run.
- **Quality and speed**: presets and the individual ProPainter values. Raise *Mask growth* when a thin outline of the watermark remains.
- **Scenes and debugging**: scene detection, chunk size and debug frames.

The UI does not duplicate processing logic. It translates form values into `PipelineConfig` and delegates the run to `WatermarkRemovalPipeline`, so CLI and UI behaviour stay aligned.

## Security and deployment

The UI is intended for local use. **Browse**, **Play** and the folder buttons act on the computer that runs the server. Do not expose it directly to the public internet without adding appropriate authentication, network controls, upload limits, and deployment hardening.
