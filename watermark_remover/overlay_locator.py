"""Find a rigid overlay again after the tracker lost it, for example when a logo jumps."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Correlation with the learned appearance that counts as a safe match.
MIN_SCORE = 0.5
# Pixels around the mask that belong to the template, so edges carry the match.
MARGIN = 4
# A tracked mask must keep roughly the learned size before its frame teaches the template.
AREA_TOLERANCE = 0.25
MIN_TEMPLATE_SIDE = 8
# A tracked mask is overruled only when its own place looks much less like the overlay.
CLEARLY_WORSE = 0.6


@dataclass(frozen=True)
class Match:
    """Best place for the overlay in one frame."""

    mask: np.ndarray
    score: float


class OverlayLocator:
    """Learn how an overlay looks and search whole frames for it.

    An overlay keeps its appearance while the picture behind it changes. Averaging its
    fine detail over several frames therefore keeps the overlay and fades the background.
    """

    def __init__(self, frame: np.ndarray, mask: np.ndarray) -> None:
        self._height, self._width = mask.shape
        rows, columns = np.where(mask)
        self._top = max(0, int(rows.min()) - MARGIN)
        self._left = max(0, int(columns.min()) - MARGIN)
        bottom = min(self._height, int(rows.max()) + 1 + MARGIN)
        right = min(self._width, int(columns.max()) + 1 + MARGIN)
        self._mask = mask[self._top : bottom, self._left : right].copy()
        self._area = int(mask.sum())
        self._sum = self._patch(overlay_detail(frame), self._top, self._left)
        self._count = 1

    @property
    def usable(self) -> bool:
        return min(self._mask.shape) >= MIN_TEMPLATE_SIDE

    def learn(self, detail: np.ndarray, mask: np.ndarray) -> None:
        """Refine the appearance with a frame in which the overlay was tracked well."""
        corner = self._corner_of(mask)
        if corner is not None:
            self._sum += self._patch(detail, *corner)
            self._count += 1

    def locate(self, detail: np.ndarray, taken: np.ndarray | None = None) -> Match | None:
        """Return the best safe match outside the area taken by other overlays."""
        scores = self._scores(detail)
        if scores is None:
            return None
        height, width = self._mask.shape
        if taken is not None and taken.any():
            # An identical overlay elsewhere must not be mistaken for this one.
            occupied = cv2.boxFilter(
                taken.astype(np.float32), -1, (width, height), anchor=(0, 0), normalize=False
            )[: scores.shape[0], : scores.shape[1]]
            scores = np.where(occupied > self._area * 0.3, -1.0, scores).astype(np.float32)
        _, score, _, (left, top) = cv2.minMaxLoc(scores)
        if score < MIN_SCORE:
            return None
        found: np.ndarray = np.zeros((self._height, self._width), dtype=bool)
        found[top : top + height, left : left + width] = self._mask
        return Match(found, float(score))

    def overrules(self, match: Match, detail: np.ndarray, tracked: np.ndarray) -> bool:
        """Tell whether the match is elsewhere and fits far better than the tracked mask."""
        if (match.mask & tracked).sum() > 0.3 * min(match.mask.sum(), tracked.sum()):
            return False
        scores, corner = self._scores(detail), self._corner_of(tracked)
        if scores is None or corner is None:
            return True
        top, left = corner
        nearby = scores[max(0, top - 3) : top + 4, max(0, left - 3) : left + 4]
        return nearby.size == 0 or float(nearby.max()) < match.score * CLEARLY_WORSE

    def _scores(self, detail: np.ndarray) -> np.ndarray | None:
        template = (self._sum / self._count).astype(np.float32)
        if not self.usable or float(template.std()) < 1e-3:
            return None
        return cv2.matchTemplate(detail, template, cv2.TM_CCOEFF_NORMED)

    def _corner_of(self, mask: np.ndarray) -> tuple[int, int] | None:
        """Return where the template would sit for a mask of about the learned size."""
        area = int(mask.sum())
        if area == 0 or abs(area - self._area) > self._area * AREA_TOLERANCE:
            return None
        rows, columns = np.where(mask)
        inner_rows, inner_columns = np.where(self._mask)
        top = round(float(rows.mean() - inner_rows.mean()))
        left = round(float(columns.mean() - inner_columns.mean()))
        height, width = self._mask.shape
        inside = 0 <= top <= self._height - height and 0 <= left <= self._width - width
        return (top, left) if inside else None

    def _patch(self, detail: np.ndarray, top: int, left: int) -> np.ndarray:
        height, width = self._mask.shape
        return detail[top : top + height, left : left + width].astype(np.float64)


def overlay_detail(frame: np.ndarray) -> np.ndarray:
    """Return fine structure without brightness, which depends on the background."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), 0.8) - cv2.GaussianBlur(gray, (0, 0), 5)
