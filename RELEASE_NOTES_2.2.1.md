# Alpha-Aware Watermark Remover 2.2.1

Version 2.2.1 fixes thin, translucent text that was only partly removed.

## Fixed

- **Letters no longer stay behind.** SAM 2.1 often misses letters of thin text. The program now compares frames from the whole video, finds the strokes that stay in place inside your box, and adds them to the mask. The mask preview uses this too.
- **Detail recovery works for such text.** The incomplete masks changed from frame to frame, so the program believed that the text was moving and kept the smooth inpainted picture. With steady masks, it recovers the real picture again.

In a test with a thin white text of 55% opacity on four scenes, the part of the text that stayed visible fell from 5–19% to 3–4%. The error under the text fell from 8.9–25.3 to 4.3–5.8 grey levels.

Masks corrected by hand stay as you drew them.

## Changes that affect existing scripts

- Unfinished `--resume` runs from version 2.2.0 start again from the beginning.

## Known limitations

- Nothing is added when the camera stands still, when the watermark jumps, or for changing subtitles. These videos work as before.
- On dark or smooth backgrounds, very faint outlines of the letters can remain.
- The limitations of version 2.2.0 still apply.
