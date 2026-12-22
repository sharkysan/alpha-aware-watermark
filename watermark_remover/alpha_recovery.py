"""Recover the true picture under a translucent overlay that stays in place.

An overlay with opacity a and colour F turns the background B into O = a*F + (1 - a)*B.
Inpainting gives a first guess of B for every frame. Over many frames, that is enough to
estimate F and a from the video itself, and then to solve for the real B. The inpainted
guess stays in use wherever the solution would be worse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

ROUNDS = 3
MIN_FRAMES = 8
MAX_FIT_FRAMES = 120
MIN_PIXELS = 30
# Opacity below this is noise; above this too little of the picture is left to recover.
MIN_OPACITY = 0.03
MAX_OPACITY = 0.9
# A lasting offset from the inpainted guess, in grey levels, means the model does not fit.
MAX_BIAS = 14.0
# Share of the visible overlay the model must explain. Opaque or multicoloured ones fail.
MIN_EXPLAINED = 0.7
VISIBLE_OFFSET = 12.0
# Compression error of the source video in grey levels.
SOURCE_NOISE = 3.0
# Video stores colour at half resolution, so its error covers larger spots than brightness.
COLOUR_BLUR = 1.0
LUMA = np.array([0.114, 0.587, 0.299], np.float32)
# Overlap of a frame's mask with the lasting one that counts as staying in place.
MIN_STABILITY = 0.7


@dataclass(frozen=True)
class OverlayModel:
    """Colour of the overlay (BGR), its opacity per pixel, and where the model fits."""

    colour: np.ndarray
    opacity: np.ndarray
    fit: np.ndarray
    explained: float

    def apply(self, observed: np.ndarray, inpainted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return one improved frame and the per-pixel weight of the solved picture."""
        guess: np.ndarray = inpainted.astype(np.float32)
        solution, left = self._solve(observed)
        correction = solution - guess
        brightness = (correction @ LUMA)[..., None]
        correction = brightness + _smooth(correction - brightness, COLOUR_BLUR)
        # Wiener weight: trust the solution where it explains more than amplified noise.
        power = _smooth((correction**2).mean(axis=2), 2.5)
        noise = (SOURCE_NOISE / left[..., 0]) ** 2
        weight = (np.maximum(power - noise, 0) / (power + 1e-3) * self.fit).astype(np.float32)
        result = np.clip(guess + weight[..., None] * correction, 0, 255)
        return result.astype(np.float32), weight

    @property
    def typical_opacity(self) -> float:
        visible = self.opacity[self.opacity > 0.1]
        return float(np.median(visible)) if visible.size else 0.0

    def _solve(self, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _solve(observed, self.colour, self.opacity)


def lasting_mask(masks: Sequence[np.ndarray]) -> tuple[np.ndarray, list[int]] | None:
    """Return the mask of an overlay that stays in place and the frames that show it.

    Frames without the overlay are left out, so every stop of a jumping logo counts.
    """
    areas = [int(np.count_nonzero(mask)) for mask in masks]
    largest = max(areas, default=0)
    present = [index for index, area in enumerate(areas) if area > 0.5 * largest > 0]
    if len(present) < MIN_FRAMES:
        return None
    share = np.zeros(masks[0].shape, np.float32)
    for index in present:
        share += masks[index] > 0
    lasting = share / len(present) > 0.5
    if not lasting.any():
        return None
    overlaps = []
    for index in present:
        mask = masks[index] > 0
        overlaps.append(float((mask & lasting).sum() / max(1, int((mask | lasting).sum()))))
    return (lasting, present) if float(np.mean(overlaps)) >= MIN_STABILITY else None


def fit_overlay(
    observed: np.ndarray, inpainted: np.ndarray, mask: np.ndarray
) -> OverlayModel | None:
    """Fit the overlay model; return None when no translucent overlay explains the video.

    ``observed`` and ``inpainted`` have the shape (frames, height, width, 3).
    """
    if len(observed) < MIN_FRAMES:
        return None
    source: np.ndarray = observed.astype(np.float32)
    first_guess: np.ndarray = inpainted.astype(np.float32)
    guess, model = first_guess, None
    for _ in range(ROUNDS):
        model = _fit_once(source, guess, first_guess, mask)
        if model is None:
            return None
        guess = np.stack(
            [model.apply(*pair)[0] for pair in zip(source, first_guess, strict=True)]
        )
    return model


def sample_frames(count: int) -> list[int]:
    """Return evenly spaced frames, enough for the fit and bounded in memory."""
    if count <= MAX_FIT_FRAMES:
        return list(range(count))
    return [round(value) for value in np.linspace(0, count - 1, MAX_FIT_FRAMES)]


def _fit_once(
    observed: np.ndarray, guess: np.ndarray, first_guess: np.ndarray, mask: np.ndarray
) -> OverlayModel | None:
    mean_observed, mean_guess = observed.mean(axis=0), guess.mean(axis=0)
    change_observed, change_guess = observed - mean_observed, guess - mean_guess
    # Changes of the background shine through with the factor 1 - a.
    shared = _smooth((change_observed * change_guess).sum(axis=(0, 3)))
    total = _smooth((change_guess**2).sum(axis=(0, 3)))
    transmission = shared / (total + 1e-3)
    offset = np.abs(mean_observed - mean_guess).mean(axis=2)
    limit = max(6.0, float(np.percentile(offset[mask], 60)))
    clear = mask & (transmission > 0.1) & (transmission < 0.85) & (offset > limit)
    if int(clear.sum()) < MIN_PIXELS:
        return None
    through = transmission[clear][:, None]
    colours = (mean_observed[clear] - through * mean_guess[clear]) / (1.0 - through)
    colour = np.clip(np.median(colours, axis=0), 0, 255).astype(np.float32)

    # With the colour known, the opacity is a projection that averages out inpainting errors.
    towards = colour - guess
    opacity = ((observed - guess) * towards).sum(axis=(0, 3)) / (
        (towards**2).sum(axis=(0, 3)) + 1e-3
    )
    opacity = np.where(mask, np.clip(opacity, 0, 1), 0).astype(np.float32)
    opacity[opacity < MIN_OPACITY] = 0

    solution, _ = _solve(observed, colour, opacity)
    bias = np.abs(_smooth((solution - first_guess).mean(axis=0), 1.5)).max(axis=2)
    visible = mask & (np.abs(mean_observed - first_guess.mean(axis=0)).max(axis=2) > VISIBLE_OFFSET)
    explained = float((bias[visible] < MAX_BIAS).mean()) if visible.any() else 0.0
    if explained < MIN_EXPLAINED:
        return None
    fit = 1.0 / (1.0 + (bias / MAX_BIAS) ** 4)
    fit = fit * np.clip((MAX_OPACITY - opacity) / 0.1, 0, 1) * mask
    return OverlayModel(colour, opacity, fit.astype(np.float32), explained)


def _solve(
    observed: np.ndarray, colour: np.ndarray, opacity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    share = opacity[..., None]
    left = np.maximum(1.0 - share, 1.0 - MAX_OPACITY)
    return (observed.astype(np.float32) - share * colour) / left, left


def _smooth(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)
