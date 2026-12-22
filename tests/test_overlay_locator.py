import cv2
import numpy as np
import pytest

from watermark_remover.overlay_locator import OverlayLocator, overlay_detail
from watermark_remover.sam21 import _OverlayTrack

SIZE = (180, 320)
LOGO: np.ndarray = np.zeros((24, 70), np.uint8)
cv2.putText(LOGO, "LOGO", (2, 19), cv2.FONT_HERSHEY_DUPLEX, 0.7, 255, 2, cv2.LINE_AA)
HOME, AWAY = (230, 140), (20, 12)


def _picture(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 256, (*SIZE, 3), np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 2) // 2 + 60


def _with_logo(seed: int, *places: tuple[int, int]) -> np.ndarray:
    frame = _picture(seed).astype(np.float32)
    for x, y in places:
        alpha = LOGO[..., None] / 255 * 0.6
        area = frame[y : y + LOGO.shape[0], x : x + LOGO.shape[1]]
        area[:] = area * (1 - alpha) + 255 * alpha
    return frame.astype(np.uint8)


def _mask(*places: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(SIZE, bool)
    for x, y in places:
        mask[y : y + LOGO.shape[0], x : x + LOGO.shape[1]] |= LOGO > 60
    return mask


def _covers(mask: np.ndarray, place: tuple[int, int]) -> bool:
    expected = _mask(place)
    return bool((mask & expected).sum() > 0.95 * expected.sum())


@pytest.fixture
def locator() -> OverlayLocator:
    instance = OverlayLocator(_with_logo(0, HOME), _mask(HOME))
    for seed in range(1, 5):
        instance.learn(overlay_detail(_with_logo(seed, HOME)), _mask(HOME))
    return instance


def test_logo_is_found_after_a_jump_on_a_new_background(locator: OverlayLocator) -> None:
    match = locator.locate(overlay_detail(_with_logo(9, AWAY)))
    assert match is not None and _covers(match.mask, AWAY)


def test_picture_without_the_logo_gives_no_match(locator: OverlayLocator) -> None:
    assert all(locator.locate(overlay_detail(_picture(seed))) is None for seed in range(20, 30))


def test_place_taken_by_an_identical_logo_is_skipped(locator: OverlayLocator) -> None:
    detail = overlay_detail(_with_logo(9, AWAY))
    assert locator.locate(detail, taken=_mask(AWAY)) is None


def test_flat_regions_cannot_be_located() -> None:
    flat = np.full((*SIZE, 3), 120, np.uint8)
    assert OverlayLocator(flat, _mask(HOME)).locate(overlay_detail(flat)) is None


@pytest.fixture
def track() -> _OverlayTrack:
    return _OverlayTrack(_with_logo(0, HOME), _mask(HOME))


NOTHING = np.zeros(SIZE, bool)


def test_lost_logo_is_relocated(track: _OverlayTrack) -> None:
    detail = overlay_detail(_with_logo(9, AWAY))
    assert track.update(detail, NOTHING, NOTHING) == "relocated"
    assert _covers(track.mask, AWAY)


def test_tracker_that_stays_at_the_old_place_is_overruled(track: _OverlayTrack) -> None:
    detail = overlay_detail(_with_logo(9, AWAY))
    assert track.update(detail, _mask(HOME), NOTHING) == "relocated"
    assert _covers(track.mask, AWAY)


def test_two_identical_logos_keep_their_own_masks(track: _OverlayTrack) -> None:
    detail = overlay_detail(_with_logo(9, AWAY, HOME))
    assert track.update(detail, _mask(HOME), NOTHING) == "tracked"
    assert _covers(track.mask, HOME)


def test_last_mask_stays_when_nothing_matches(track: _OverlayTrack) -> None:
    assert track.update(overlay_detail(_picture(9)), NOTHING, NOTHING) == "reused"
    assert _covers(track.mask, HOME)
