"""Build a README demo: a divider sweeps between the video before and after.

    python tools/make_demo.py before.mp4 after.mp4 docs/images/demo.webp
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parent.parent / "watermark_remover/assets/instrument-sans-latin.woff2"
ACCENT = (91, 184, 255)
INK = (13, 20, 36)


def read_frames(path: Path, width: int, step: int) -> list[Image.Image]:
    capture = cv2.VideoCapture(str(path))
    frames: list[Image.Image] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            capture.release()
            return frames
        if index % step == 0:
            height = round(frame.shape[0] * width / frame.shape[1])
            small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        index += 1


def draw_label(image: Image.Image, text: str, right: bool, font: ImageFont.FreeTypeFont) -> None:
    draw = ImageDraw.Draw(image, "RGBA")
    width = int(draw.textlength(text, font=font)) + 24
    left = image.width - width - 14 if right else 14
    draw.rounded_rectangle((left, 14, left + width, 44), radius=6, fill=(*INK, 225))
    draw.text((left + width / 2, 29), text, font=font, fill="white", anchor="mm")


def sweep(before: Image.Image, after: Image.Image, position: float) -> Image.Image:
    """Show the result left of the divider and the source right of it."""
    x = round(position * before.width)
    image = before.copy()
    image.paste(after.crop((0, 0, x, after.height)), (0, 0))
    draw = ImageDraw.Draw(image)
    middle = image.height // 2
    draw.rectangle((x - 1, 0, x + 1, image.height), fill=ACCENT)
    draw.rounded_rectangle((x - 13, middle - 13, x + 13, middle + 13), radius=6, fill=ACCENT)
    for side in (-1, 1):
        tip = x + side * 8
        draw.polygon([(tip, middle), (tip - side * 5, middle - 5), (tip - side * 5, middle + 5)], INK)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=880)
    parser.add_argument("--step", type=int, default=2, help="keep every n-th frame")
    parser.add_argument("--fps", type=float, default=25.0, help="frame rate of the videos")
    parser.add_argument("--quality", type=int, default=62)
    args = parser.parse_args()

    before = read_frames(args.before, args.width, args.step)
    after = read_frames(args.after, args.width, args.step)
    font = ImageFont.truetype(str(FONT), 16)
    frames = []
    for index, (source, result) in enumerate(zip(before, after, strict=True)):
        # One full sweep per loop, resting a little at both ends.
        phase = -math.cos(2 * math.pi * index / len(before))
        position = 0.5 + 0.5 * float(np.clip(phase * 1.15, -1, 1))
        image = sweep(source, result, 0.03 + 0.94 * position)
        draw_label(image, "After", right=False, font=font)
        draw_label(image, "Before", right=True, font=font)
        frames.append(image)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 * args.step / args.fps),
        loop=0,
        quality=args.quality,
        method=5,
    )
    print(f"{args.output}: {len(frames)} frames, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
