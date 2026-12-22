import cv2
import numpy as np
import pytest

from watermark_remover.alpha_recovery import (
    MAX_FIT_FRAMES,
    fit_overlay,
    lasting_mask,
    sample_frames,
)

HEIGHT, WIDTH, FRAMES = 48, 120, 40
LOGO: np.ndarray = np.zeros((HEIGHT, WIDTH), np.uint8)
cv2.putText(LOGO, "LOGO", (10, 34), cv2.FONT_HERSHEY_DUPLEX, 1.0, 255, 3, cv2.LINE_AA)
MASK = cv2.dilate(LOGO, np.ones((9, 9), np.uint8)) > 40
COLOUR = np.array([240.0, 250.0, 255.0])


@pytest.fixture(scope="module")
def clean() -> np.ndarray:
    """A detailed picture that moves, like behind a static logo."""
    rng = np.random.default_rng(3)
    size = (HEIGHT, WIDTH + 2 * FRAMES)
    # As in real video, fine detail is brightness, and colour changes more slowly.
    brightness = cv2.GaussianBlur(rng.normal(0, 90, size).astype(np.float32), (0, 0), 1.2)
    colour = cv2.GaussianBlur(rng.normal(0, 120, (*size, 3)).astype(np.float32), (0, 0), 5)
    picture = np.clip(105 + brightness[..., None] * 1.6 + colour, 5, 215)
    return np.stack([picture[:, 2 * i : 2 * i + WIDTH] for i in range(FRAMES)])


def _observed(clean: np.ndarray, opacity: float) -> np.ndarray:
    alpha = LOGO[..., None] / 255 * opacity
    noise = np.random.default_rng(4).normal(0, 1.5, clean.shape)
    return np.clip(clean * (1 - alpha) + COLOUR * alpha + noise, 0, 255).astype(np.uint8)


def _inpainted(clean: np.ndarray) -> np.ndarray:
    """Inpainting gets the rough picture right but not its detail."""
    blurred = np.stack([cv2.GaussianBlur(frame, (0, 0), 3) for frame in clean])
    return np.where(MASK[..., None], blurred, clean).astype(np.uint8)


def _error(frames: np.ndarray, clean: np.ndarray) -> float:
    return float(np.abs(frames[:, MASK].astype(float) - clean[:, MASK]).mean())


def test_real_detail_returns_under_a_translucent_logo(clean: np.ndarray) -> None:
    observed, inpainted = _observed(clean, 0.6), _inpainted(clean)
    model = fit_overlay(observed, inpainted, MASK)
    assert model is not None
    assert model.typical_opacity == pytest.approx(0.6, abs=0.08)
    assert np.abs(model.colour - COLOUR).max() < 20
    result = np.stack(
        [model.apply(*pair)[0] for pair in zip(observed, inpainted, strict=True)]
    )
    assert _error(result, clean) < 0.4 * _error(inpainted, clean)


def test_opaque_logo_is_left_to_inpainting(clean: np.ndarray) -> None:
    observed, inpainted = _observed(clean, 1.0), _inpainted(clean)
    model = fit_overlay(observed, inpainted, MASK)
    if model is not None:
        result = model.apply(observed[0], inpainted[0])[0]
        core = LOGO > 250
        assert np.abs(result[core] - inpainted[0][core]).mean() < 3


def test_opaque_text_with_outline_is_rejected(clean: np.ndarray) -> None:
    outline = cv2.dilate(LOGO, np.ones((5, 5), np.uint8))[..., None] / 255
    letters = LOGO[..., None] / 255
    observed = clean * (1 - outline)
    observed = (observed * (1 - letters) + 255 * letters).astype(np.uint8)
    assert fit_overlay(observed, _inpainted(clean), MASK) is None


def test_smooth_background_is_not_made_noisier() -> None:
    ramp = np.linspace(60, 160, WIDTH + 2 * FRAMES, dtype=np.float32)
    clean = np.stack(
        [
            np.repeat(np.tile(ramp[2 * i : 2 * i + WIDTH], (HEIGHT, 1))[..., None], 3, axis=2)
            for i in range(FRAMES)
        ]
    )
    observed = _observed(clean, 0.6)
    perfect = clean.astype(np.uint8)
    model = fit_overlay(observed, perfect, MASK)
    if model is not None:
        result = np.stack(
            [model.apply(*pair)[0] for pair in zip(observed, perfect, strict=True)]
        )
        assert _error(result, clean) < 2.5


def test_short_clips_are_skipped(clean: np.ndarray) -> None:
    assert fit_overlay(_observed(clean, 0.6)[:4], _inpainted(clean)[:4], MASK) is None


def test_lasting_mask_ignores_frames_without_the_logo() -> None:
    masks = [MASK if index % 3 else np.zeros_like(MASK) for index in range(30)]
    found = lasting_mask(masks)
    assert found is not None
    lasting, present = found
    assert (lasting == MASK).all() and present == [i for i in range(30) if i % 3]


def test_moving_overlay_has_no_lasting_mask() -> None:
    masks = [np.roll(MASK, 6 * index, axis=1) for index in range(20)]
    assert lasting_mask(masks) is None
    assert lasting_mask([np.zeros_like(MASK)] * 20) is None


def test_long_videos_are_sampled() -> None:
    assert sample_frames(5) == [0, 1, 2, 3, 4]
    chosen = sample_frames(1000)
    assert len(chosen) == MAX_FIT_FRAMES and chosen[0] == 0 and chosen[-1] == 999
