"""Create the synthetic sample videos in this folder.

Every video shows the same invented scene. ``clean.mp4`` is the scene without a logo, so
the result of a run can be compared with the known original. Run from the project root:

    python tests/samples/generate.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FRAMES, FPS = 480, 270, 75, 25
SCENE_CUT = 45
OPACITY = 0.6
LOGO_WIDTH, LOGO_HEIGHT = 124, 34
JUMP_EVERY = 15
CORNERS = [(340, 16), (16, 220), (340, 220), (16, 16), (178, 118)]
# First frame, last frame (exclusive) and text; the gaps between them show no subtitle.
SUBTITLES = [
    (4, 22, "The boat leaves at noon."),
    (25, 43, "Then we have to hurry!"),
    (47, 60, "Wait for me."),
    (60, 73, "I forgot the tickets again."),
]
SUBTITLE_BOX = (60, 218, 360, 40)

Position = tuple[int, int]


def draw_scene(seed: int, base: tuple[int, int, int]) -> np.ndarray:
    """Paint a soft landscape-like picture that is wider than the frame, for panning."""
    rng = np.random.default_rng(seed)
    height, width = HEIGHT + 24, WIDTH + 140
    picture = np.zeros((height, width, 3), np.float32) + np.array(base, np.float32)
    for size, strength in ((90, 38), (30, 14), (9, 5)):
        noise = rng.standard_normal((height // size + 2, width // size + 2, 3))
        picture += cv2.resize(
            noise.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC
        ) * strength
    canvas = np.clip(picture, 0, 255).astype(np.uint8)
    for _ in range(14):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        colour = tuple(int(value) for value in rng.integers(30, 220, 3))
        cv2.circle(canvas, centre, int(rng.integers(10, 38)), colour, -1, cv2.LINE_AA)
    return canvas


def draw_logo() -> np.ndarray:
    """Return the invented logo as an alpha mask from 0 to 1."""
    logo: np.ndarray = np.zeros((LOGO_HEIGHT, LOGO_WIDTH), np.uint8)
    cv2.putText(logo, "SAMPLE", (2, 25), cv2.FONT_HERSHEY_DUPLEX, 0.75, 255, 2, cv2.LINE_AA)
    cv2.circle(logo, (108, 17), 12, 255, 3, cv2.LINE_AA)
    return logo.astype(np.float32) / 255.0


def static(_: int) -> list[Position]:
    return [CORNERS[0]]


def jumping(index: int) -> list[Position]:
    return [CORNERS[index // JUMP_EVERY % len(CORNERS)]]


def bouncing(index: int) -> list[Position]:
    def reflect(value: int, limit: int) -> int:
        value %= 2 * limit
        return value if value <= limit else 2 * limit - value

    return [(reflect(30 + 5 * index, WIDTH - LOGO_WIDTH), reflect(40 + 3 * index, HEIGHT - LOGO_HEIGHT))]


def two_logos(_: int) -> list[Position]:
    return [CORNERS[0], CORNERS[1]]


SAMPLES = {"static": static, "jumping": jumping, "bouncing": bouncing, "two_logos": two_logos}


def add_subtitle(frame: np.ndarray, index: int) -> np.ndarray:
    """Draw opaque white text with a black outline, centred in SUBTITLE_BOX."""
    subtitled = frame.copy()
    x, y, width, height = SUBTITLE_BOX
    for start, end, text in SUBTITLES:
        if start <= index < end:
            font, scale = cv2.FONT_HERSHEY_DUPLEX, 0.72
            (text_width, text_height), _ = cv2.getTextSize(text, font, scale, 1)
            origin = (x + (width - text_width) // 2, y + (height + text_height) // 2)
            letters: np.ndarray = np.zeros(frame.shape[:2], np.uint8)
            cv2.putText(letters, text, origin, font, scale, 255, 1, cv2.LINE_AA)
            # Growing the letters keeps the outline aligned; thicker text would be wider.
            outline = cv2.dilate(letters, np.ones((5, 5), np.uint8))
            for mask, colour in ((outline, 0.0), (letters, 255.0)):
                alpha = mask[..., None].astype(np.float32) / 255.0
                mixed = subtitled.astype(np.float32) * (1 - alpha) + colour * alpha
                subtitled = np.rint(mixed).astype(np.uint8)
    return subtitled


def clean_frame(index: int, scenes: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    scene, step = (scenes[0], index) if index < SCENE_CUT else (scenes[1], index - SCENE_CUT)
    x, y = round(2.6 * step), round(12 + 8 * np.sin(step / 8))
    return scene[y : y + HEIGHT, x : x + WIDTH].copy()


def add_logo(frame: np.ndarray, logo: np.ndarray, positions: list[Position]) -> np.ndarray:
    marked = frame.astype(np.float32)
    for x, y in positions:
        area = marked[y : y + LOGO_HEIGHT, x : x + LOGO_WIDTH]
        alpha = logo[..., None] * OPACITY
        area[:] = area * (1 - alpha) + 255 * alpha
    return np.clip(np.rint(marked), 0, 255).astype(np.uint8)


def encode(path: Path, frames: list[np.ndarray]) -> None:
    command = ["ffmpeg", "-loglevel", "error", "-y"]
    command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS)]
    command += ["-i", "-", "-f", "lavfi", "-t", str(FRAMES / FPS), "-i", "sine=frequency=330"]
    command += ["-c:v", "libx264", "-crf", "20", "-preset", "veryslow", "-pix_fmt", "yuv420p"]
    command += ["-c:a", "aac", "-b:a", "48k", "-bitexact", str(path)]
    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True)


def main() -> None:
    folder = Path(__file__).resolve().parent
    scenes = (draw_scene(3, (150, 140, 95)), draw_scene(8, (80, 115, 165)))
    logo = draw_logo()
    clean = [clean_frame(index, scenes) for index in range(FRAMES)]
    encode(folder / "clean.mp4", clean)
    description: dict[str, object] = {
        "width": WIDTH,
        "height": HEIGHT,
        "frames": FRAMES,
        "logo_size": [LOGO_WIDTH, LOGO_HEIGHT],
        "positions": {},
    }
    positions_by_name: dict[str, list[list[Position]]] = {}
    for name, place in SAMPLES.items():
        positions = [place(index) for index in range(FRAMES)]
        encode(
            folder / f"{name}.mp4",
            [add_logo(frame, logo, spots) for frame, spots in zip(clean, positions, strict=True)],
        )
        positions_by_name[name] = positions
    encode(
        folder / "subtitles.mp4",
        [add_subtitle(frame, index) for index, frame in enumerate(clean)],
    )
    description["positions"] = positions_by_name
    description["subtitle_box"] = SUBTITLE_BOX
    description["subtitles"] = SUBTITLES
    (folder / "samples.json").write_text(json.dumps(description) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
