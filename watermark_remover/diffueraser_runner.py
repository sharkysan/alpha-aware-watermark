"""Refine ProPainter's result with DiffuEraser.

This file runs in DiffuEraser's own Python environment, with its repository as the current
directory. It hands over single images instead of compressed videos and leaves the files of
the repository unchanged.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Stable Diffusion was trained on 512 pixels and paints badly on much smaller pictures.
WORK_SIDE = 512
# DiffuEraser works on windows of this many frames and needs at least one full window.
WINDOW = 22
FPS = 25


def work_size(width: int, height: int) -> tuple[int, int]:
    """Return the size DiffuEraser works in: multiples of 8 around its training size."""
    factor = max(1.0, WORK_SIDE / max(width, height))
    return round(width * factor / 8) * 8, round(height * factor / 8) * 8


def pad_indices(count: int) -> list[int]:
    """Repeat a short clip forwards and backwards until it fills one window."""
    if count >= WINDOW:
        return list(range(count))
    swing = list(range(count)) + list(range(count - 2, 0, -1)) or [0]
    return [swing[index % len(swing)] for index in range(WINDOW)]


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def lean_loader(model: Any, device: Any) -> Any:
    """Load weights one by one in half precision, straight to the graphics card.

    DiffuEraser reads them in full precision into the main memory first, which takes more
    than 11 GB. If a model does not fit this way of loading, its own one is used.
    """
    import torch  # type: ignore[import-not-found, unused-ignore]
    from safetensors import safe_open  # type: ignore[import-not-found, unused-ignore]

    original = model.from_pretrained

    def load(folder: str, subfolder: str = "", **options: Any) -> Any:
        place = Path(folder) / subfolder
        files = sorted(place.glob("diffusion_pytorch_model.safetensors"))
        if not files:
            return original(folder, subfolder=subfolder, torch_dtype=torch.float16, **options)
        with torch.device("meta"):
            result = model.from_config(model.load_config(str(place)))
        with safe_open(str(files[0]), framework="pt", device=str(device)) as weights:
            state = {name: weights.get_tensor(name).to(torch.float16) for name in weights.keys()}  # noqa: SIM118
        result.load_state_dict(state, strict=False, assign=True)
        tensors = [*result.parameters(), *result.buffers()]
        if any(tensor.is_meta for tensor in tensors):
            del state, result, tensors
            return original(folder, subfolder=subfolder, torch_dtype=torch.float16, **options)
        return result.eval()

    return load


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("frames", "masks", "priori", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))

    import torch  # type: ignore[import-not-found, unused-ignore]
    from diffueraser import diffueraser  # type: ignore[import-not-found, unused-ignore]
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for model in (diffueraser.BrushNetModel, diffueraser.UNetMotionModel):
        model.from_pretrained = lean_loader(model, device)
    pipeline = diffueraser.StableDiffusionDiffuEraserPipeline
    # DiffuEraser never calls the image filter, which would need another 1.2 GB.
    pipeline.from_pretrained = partial(
        pipeline.from_pretrained, safety_checker=None, requires_safety_checker=False
    )

    paths = sorted(args.frames.glob("*.png"))
    order = pad_indices(len(paths))
    first = read_image(paths[0])
    size = work_size(first.shape[1], first.shape[0])

    def pictures(folder: Path) -> list[Any]:
        files = sorted(folder.glob("*.png"))
        scaled = [cv2.resize(read_image(f), size, interpolation=cv2.INTER_CUBIC) for f in files]
        images = [Image.fromarray(image[..., ::-1]) for image in scaled]
        return [images[index] for index in order]

    def read_video(*_: Any) -> tuple[Any, ...]:
        windows = int(np.ceil(len(order) / WINDOW))
        return pictures(args.frames), FPS, size, windows, len(order)

    def read_mask(*values: Any) -> tuple[list[Any], list[Any]]:
        frames = values[-1]
        masks, covered = [], []
        files = sorted(args.masks.glob("*.png"))
        for position, index in enumerate(order):
            mask = read_image(files[index], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            mask = cv2.dilate((mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
            masks.append(Image.fromarray(mask * 255))
            covered.append(Image.fromarray(np.array(frames[position]) * (1 - mask[..., None])))
        return masks, covered

    class Writer:
        """Stands in for OpenCV's video writer and keeps every frame as a PNG."""

        def __init__(self, *_: Any) -> None:
            self.count = 0
            args.output.mkdir(parents=True, exist_ok=True)

        def write(self, frame: np.ndarray) -> None:
            if self.count < len(paths):
                small = cv2.resize(
                    frame, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_AREA
                )
                cv2.imwrite(str(args.output / f"{self.count:05d}.png"), small)
            self.count += 1

        def release(self) -> None:
            """Nothing to close."""

    diffueraser.read_video = read_video
    diffueraser.read_mask = read_mask
    diffueraser.read_priori = lambda *_: pictures(args.priori)
    diffueraser.cv2.VideoWriter = Writer

    weights = Path("weights")
    engine = diffueraser.DiffuEraser(
        device,
        str(weights / "stable-diffusion-v1-5"),
        str(weights / "sd-vae-ft-mse"),
        str(weights / "diffuEraser"),
        ckpt="2-Step",
    )
    engine.forward("", "", "", "", max_img_size=1920, seed=0)
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Highest GPU memory use: {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
