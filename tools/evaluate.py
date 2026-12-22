"""Compare a result with the known original inside the area the overlay covered.

    python tools/evaluate.py original.mp4 marked.mp4 result.mp4 [more_results.mp4 ...]

The overlay area is where the marked video differs from the original. All metrics use only
those pixels, so an untouched rest of the picture cannot hide errors.

MAE       mean absolute error, 0 to 255, lower is better
PSNR      peak signal-to-noise ratio in dB, higher is better
SSIM      structural similarity, up to 1, higher is better
Flicker   mean absolute error of the change between frames, lower is better
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

THRESHOLD = 24
MIN_PIXELS = 100


def read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            capture.release()
            return frames
        frames.append(frame)


def ssim_map(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the SSIM map of two images (Wang et al., 2004; Gaussian window, sigma 1.5)."""
    a, b = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64) for image in (first, second)
    )

    def blur(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mean_a, mean_b = blur(a), blur(b)
    variance_a = blur(a * a) - mean_a**2
    variance_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)) / (
        (mean_a**2 + mean_b**2 + c1) * (variance_a + variance_b + c2)
    )


def overlay_areas(original: list[np.ndarray], marked: list[np.ndarray]) -> list[np.ndarray]:
    kernel: np.ndarray = np.ones((3, 3), np.uint8)
    areas = []
    for clean, source in zip(original, marked, strict=True):
        visible = np.abs(source.astype(int) - clean).max(axis=2) > THRESHOLD
        opened = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        areas.append(opened > 0)
    return areas


def evaluate(
    original: list[np.ndarray], result: list[np.ndarray], areas: list[np.ndarray]
) -> dict[str, float]:
    absolute, squared, structure, flicker, count, pairs = 0.0, 0.0, 0.0, 0.0, 0, 0
    worst = 0.0
    previous: tuple[np.ndarray, np.ndarray] | None = None
    for clean, output, area in zip(original, result, areas, strict=True):
        error = output.astype(np.float64) - clean
        if area.sum() >= MIN_PIXELS:
            inside = error[area]
            absolute += np.abs(inside).sum() / 3
            squared += (inside**2).sum() / 3
            structure += ssim_map(clean, output)[area].sum()
            count += int(area.sum())
            worst = max(worst, float(np.abs(inside).mean()))
            if previous is not None:
                both = area & previous[1]
                flicker += np.abs(error[both] - previous[0][both]).sum() / 3
                pairs += int(both.sum())
        previous = (error, area)
    return {
        "MAE": absolute / count,
        "PSNR": 10 * np.log10(255**2 / (squared / count)),
        "SSIM": structure / count,
        "Flicker": flicker / max(1, pairs),
        "Worst frame MAE": worst,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("original", type=Path)
    parser.add_argument("marked", type=Path)
    parser.add_argument("results", type=Path, nargs="*")
    args = parser.parse_args()

    original, marked = read_frames(args.original), read_frames(args.marked)
    areas = overlay_areas(original, marked)
    print("| Video | MAE | PSNR (dB) | SSIM | Flicker | Worst frame (MAE) |")
    print("|---|---:|---:|---:|---:|---:|")
    for path in (args.marked, *args.results):
        values = evaluate(original, marked if path == args.marked else read_frames(path), areas)
        print(
            f"| {path.stem} | {values['MAE']:.1f} | {values['PSNR']:.1f} | {values['SSIM']:.3f} "
            f"| {values['Flicker']:.1f} | {values['Worst frame MAE']:.1f} |"
        )


if __name__ == "__main__":
    main()
