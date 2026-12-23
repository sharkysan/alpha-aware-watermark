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
# Share of the smaller mask that must be covered for two masks to show the same overlay.
SAME_SHAPE = 0.6
# A drawing stays where it is unless another place covers clearly more.
STAY = 0.95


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


class DrawnMask:
    """Keep a mask drawn by hand on an overlay that moves but does not change its shape.

    Only the tracked mask decides about the place. The picture is no safe guide for that:
    when the camera pans, the best match drifts away with the background.
    """

    def __init__(self, mask: np.ndarray, own: np.ndarray) -> None:
        """``own`` is the shape the tracker saw before the user corrected it."""
        self._frame = mask.shape
        left, top, width, height = cv2.boundingRect((mask | own).astype(np.uint8))
        window = (slice(top, top + height), slice(left, left + width))
        self._drawing, own = mask[window].copy(), own[window]
        self._erased = own & ~self._drawing
        # The tracker may follow the correction, forget it, or do so in part.
        shapes = (self._drawing, own, self._drawing & own, self._drawing | own)
        self._shapes: list[np.ndarray] = [
            shape.astype(np.float32) for shape in shapes if shape.any()
        ]
        self._place = (top, left)

    @property
    def mask(self) -> np.ndarray:
        """The drawing at its current place."""
        return self._placed(self._drawing)

    def complete(self, tracked: np.ndarray) -> np.ndarray:
        """Return the drawing with what the tracker adds, except for erased places."""
        erased = cv2.dilate(self._placed(self._erased).astype(np.uint8), np.ones((7, 7), np.uint8))
        return self.mask | (tracked & (erased == 0))

    def follow(self, tracked: np.ndarray) -> bool:
        """Move to the tracked mask; return False when that shows something else."""
        height, width = self._drawing.shape
        x, y, tracked_width, tracked_height = cv2.boundingRect(tracked.astype(np.uint8))
        top, left = max(0, y - height), max(0, x - width)
        area = tracked[top : y + tracked_height + height, left : x + tracked_width + width]
        total = float(area.sum())

        likeness, best, place = 0.0, 0.0, self._place
        for shape in self._shapes:
            covered = cv2.matchTemplate(area.astype(np.float32), shape, cv2.TM_CCORR)
            _, most, _, (column, row) = cv2.minMaxLoc(covered)
            size = float(shape.sum())
            if most / (total + size - most) <= likeness:
                continue
            likeness, best = most / (total + size - most), most / min(total, size)
            place = (top + row, left + column)
            row, column = self._place[0] - top, self._place[1] - left
            inside = 0 <= row < covered.shape[0] and 0 <= column < covered.shape[1]
            if inside and covered[row, column] >= STAY * most:
                place = self._place
        if best < SAME_SHAPE:
            return False
        self._place = place
        return True

    def _placed(self, part: np.ndarray) -> np.ndarray:
        frame: np.ndarray = np.zeros(self._frame, dtype=bool)
        top, left = self._place
        height, width = part.shape
        frame[top : top + height, left : left + width] = part
        return frame


def overlay_detail(frame: np.ndarray) -> np.ndarray:
    """Return fine structure without brightness, which depends on the background."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), 0.8) - cv2.GaussianBlur(gray, (0, 0), 5)
