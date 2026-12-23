from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .masks import load_frame_mask, region_mask
from .models import Region
from .scenes import Scene


class MaskProvider(Protocol):
    """Strategy for providing a watermark support mask for a video frame."""

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Return an uint8 support mask in frame coordinates."""


@dataclass(frozen=True)
class RegionMaskProvider:
    """Provide the same rectangular support region for every frame."""

    region: Region
    feather_sigma: float = 1.0

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        del frame_index
        return region_mask(
            frame_width,
            frame_height,
            self.region,
            feather_sigma=self.feather_sigma,
        )


@dataclass(frozen=True)
class MultiRegionMaskProvider:
    """Provide the union of several rectangular support regions for every frame."""

    regions: tuple[Region, ...]
    feather_sigma: float = 1.0

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        del frame_index
        union: np.ndarray = np.zeros((frame_height, frame_width), np.uint8)
        for region in self.regions:
            mask = region_mask(
                frame_width,
                frame_height,
                region,
                feather_sigma=self.feather_sigma,
            )
            union = np.maximum(union, mask)
        return union


@dataclass(frozen=True)
class FixedMaskProvider:
    """Provide one mask, for example drawn by hand, for every frame."""

    mask: np.ndarray

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        del frame_index, frame_width, frame_height
        return self.mask


@dataclass(frozen=True)
class PartMaskProvider:
    """Provide masks only inside the chosen parts, so other frames stay as they are."""

    inner: MaskProvider
    parts: Sequence[Scene]

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        if any(part.start <= frame_index < part.end for part in self.parts):
            return self.inner.get_mask(frame_index, frame_width, frame_height)
        return np.zeros((frame_height, frame_width), np.uint8)


@dataclass(frozen=True)
class DirectoryMaskProvider:
    """Read per-frame masks from a directory with an optional fallback strategy."""

    mask_dir: Path
    fallback: MaskProvider | None = None
    first_frame: int = 0

    def get_mask(
        self,
        frame_index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        mask = load_frame_mask(
            self.mask_dir,
            frame_index + self.first_frame,
            frame_width,
            frame_height,
        )
        if mask is not None:
            return mask
        if self.fallback is not None:
            return self.fallback.get_mask(
                frame_index,
                frame_width,
                frame_height,
            )
        raise FileNotFoundError(
            f"No mask found for frame {frame_index} in {self.mask_dir}"
        )
