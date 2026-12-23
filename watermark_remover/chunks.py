from __future__ import annotations

from dataclasses import dataclass

from .scenes import Scene


@dataclass(frozen=True)
class FrameChunk:
    """Processing chunk plus the context range needed for temporal operations."""

    process_start: int
    process_end: int
    load_start: int
    load_end: int

    @property
    def process_length(self) -> int:
        return self.process_end - self.process_start

    @property
    def load_length(self) -> int:
        return self.load_end - self.load_start


def iter_scene_chunks(
    scene: Scene,
    chunk_size: int,
    temporal_radius: int,
) -> list[FrameChunk]:
    """Split a scene into bounded chunks with clipped temporal overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if temporal_radius < 0:
        raise ValueError("temporal_radius must be >= 0")

    chunks: list[FrameChunk] = []
    start = scene.start
    while start < scene.end:
        end = min(scene.end, start + chunk_size)
        chunks.append(
            FrameChunk(
                process_start=start,
                process_end=end,
                load_start=max(scene.start, start - temporal_radius),
                load_end=min(scene.end, end + temporal_radius),
            )
        )
        start = end
    return chunks


def plan_inpaint_segments(
    scenes: list[Scene],
    max_length: int,
    context: int,
    min_length: int = 8,
) -> list[FrameChunk]:
    """Group short scenes and split long ones, so each ProPainter run stays bounded.

    Every run reloads the models, hence the grouping. Splits inside a group carry
    context frames on both sides, which keeps the seams between runs steady.
    """
    if max_length < min_length:
        raise ValueError("max_length must be >= min_length")
    groups: list[Scene] = []
    for scene in scenes:
        fits = bool(groups) and scene.end - groups[-1].start <= max_length
        if groups and (fits or scene.length < min_length):
            groups[-1] = Scene(groups[-1].start, scene.end)
        else:
            groups.append(scene)
    if len(groups) > 1 and groups[0].length < min_length:
        groups[:2] = [Scene(groups[0].start, groups[1].end)]
    return [
        chunk for group in groups for chunk in iter_scene_chunks(group, max_length, context)
    ]
