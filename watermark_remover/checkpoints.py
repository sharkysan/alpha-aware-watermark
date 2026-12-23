from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .chunks import FrameChunk
from .models import PipelineConfig, QualityMetrics

CHECKPOINT_ALGORITHM_VERSION = 4
_SAMPLE_BYTES = 1024 * 1024
DEFAULT_FOLDER = ".alpha_wm_checkpoints"


class CheckpointStore:
    """Persistent masks, frames and inpainted parts of interrupted runs."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.root = _checkpoint_root(config)
        self.analytic_dir = self.root / "analytic"
        self.residual_dir = self.root / "residual_masks"
        self.debug_dir = self.root / "debug"
        self.sam_mask_dir = self.root / "sam_masks"
        self.chunk_dir = self.root / "chunks"
        self.patch_dir = self.root / "inpainted"
        self.manifest_path = self.root / "manifest.json"
        self.fingerprint = build_checkpoint_fingerprint(config)

    def prepare(self) -> None:
        """Create a compatible store, discarding stale incompatible state."""
        if self.root.exists() and not self._manifest_matches():
            shutil.rmtree(self.root)

        self.analytic_dir.mkdir(parents=True, exist_ok=True)
        self.residual_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_dir.mkdir(parents=True, exist_ok=True)
        if self.config.save_debug:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        self._write_manifest()

    def load_chunk(self, chunk: FrameChunk) -> list[QualityMetrics] | None:
        """Return saved metrics only when all required chunk outputs exist."""
        record_path = self._chunk_record_path(chunk)
        if not record_path.is_file():
            return None

        for index in range(chunk.process_start, chunk.process_end):
            if not _nonempty_file(self.analytic_dir / f"{index:05d}.png"):
                return None
            if not _nonempty_file(self.residual_dir / f"{index:05d}.png"):
                return None

        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
            raw_metrics = payload["metrics"]
            if not isinstance(raw_metrics, list):
                return None
            metrics = [QualityMetrics(**item) for item in raw_metrics]
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None

        expected = list(range(chunk.process_start, chunk.process_end))
        if [item.frame_index for item in metrics] != expected:
            return None
        return metrics

    def save_chunk(self, chunk: FrameChunk, metrics: list[QualityMetrics]) -> None:
        """Atomically mark a chunk complete after its output files are written."""
        payload = {
            "process_start": chunk.process_start,
            "process_end": chunk.process_end,
            "metrics": [asdict(item) for item in metrics],
        }
        record_path = self._chunk_record_path(chunk)
        temp_path = record_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temp_path.replace(record_path)

    def load_patch(self, name: str, identity: dict[str, Any]) -> list[Path] | None:
        """Return the frames of a finished inpainting part made with the same settings."""
        try:
            record = json.loads((self.patch_dir / f"{name}.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict) or record.get("identity") != identity:
            return None
        frames = [self.patch_dir / name / f"{i:05d}.png" for i in range(record.get("frames", 0))]
        return frames if frames and all(_nonempty_file(frame) for frame in frames) else None

    def save_patch(
        self, name: str, identity: dict[str, Any], frames: Sequence[Path]
    ) -> list[Path]:
        """Keep the frames of a finished part; the record is written last."""
        folder = self.patch_dir / name
        record = self.patch_dir / f"{name}.json"
        record.unlink(missing_ok=True)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        kept = [
            Path(shutil.move(frame, folder / f"{index:05d}.png"))
            for index, frame in enumerate(frames)
        ]
        temporary = record.with_suffix(".tmp")
        payload = {"identity": identity, "frames": len(kept)}
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(record)
        return kept

    def cleanup(self) -> None:
        """Remove checkpoint data after a fully successful pipeline run."""
        if self.root.exists():
            shutil.rmtree(self.root)
        if self.root.parent.name == DEFAULT_FOLDER and not any(self.root.parent.iterdir()):
            self.root.parent.rmdir()

    def _manifest_matches(self) -> bool:
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return payload.get("fingerprint") == self.fingerprint

    def _write_manifest(self) -> None:
        payload = {"version": 1, "fingerprint": self.fingerprint}
        temp_path = self.manifest_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temp_path.replace(self.manifest_path)

    def _chunk_record_path(self, chunk: FrameChunk) -> Path:
        return self.chunk_dir / f"{chunk.process_start:06d}-{chunk.process_end:06d}.json"


def build_checkpoint_fingerprint(config: PipelineConfig) -> str:
    """Hash source identity and settings that affect reusable chunk outputs."""
    input_stat = config.input_path.stat()
    payload: dict[str, Any] = {
        "algorithm_version": CHECKPOINT_ALGORITHM_VERSION,
        "input": {
            "path": str(config.input_path.expanduser().resolve()),
            "size": input_stat.st_size,
            "content": _content_sample(config.input_path, input_stat.st_size),
        },
        "mask_dir": _mask_directory_identity(config.mask_dir),
        "key_mask": hashlib.sha256(config.key_mask.read_bytes()).hexdigest()
        if config.key_mask is not None
        else None,
        "region": asdict(config.region) if config.region is not None else None,
        "regions": [asdict(region) for region in config.regions],
        "mask_source": config.mask_source,
        "sam_model": config.sam_model,
        "keyframe": config.keyframe,
        "frame_range": config.frame_range,
        "time_ranges": config.time_ranges,
        "recovery": config.recovery,
        "temporal_radius": config.temporal_radius,
        "chunk_size": config.chunk_size,
        "scene_threshold": config.scene_threshold,
        "min_scene_length": config.min_scene_length,
        "motion_compensation": config.motion_compensation,
        "alpha_inpaint_threshold": config.alpha_inpaint_threshold,
        "analytic_confidence_min": config.analytic_confidence_min,
        "residual_dilate": config.residual_dilate,
        "save_debug": config.save_debug,
        "deep": config.output_format == "h265-10bit",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_root(config: PipelineConfig) -> Path:
    parent = (
        config.checkpoint_dir.expanduser()
        if config.checkpoint_dir is not None
        else config.output_path.parent / DEFAULT_FOLDER
    )
    # The hash keeps videos with equal names apart, and the name can never leave the parent.
    source = str(config.input_path.expanduser().resolve())
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:10]
    readable = re.sub(r"[^\w-]+", "_", config.input_path.stem).strip("_")[:60] or "video"
    return parent / f"{readable}_{digest}"


def _mask_directory_identity(mask_dir: Path | None) -> list[dict[str, int | str]] | None:
    if mask_dir is None:
        return None
    root = mask_dir.expanduser().resolve()
    if not root.exists():
        return [{"path": str(root), "size": -1, "mtime_ns": -1}]

    entries: list[dict[str, int | str]] = []
    for path in sorted(item for item in root.iterdir() if item.is_file()):
        stat = path.stat()
        entries.append(
            {
                "path": path.name,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return entries


def _content_sample(path: Path, size: int) -> str:
    """Hash the start, middle and end of a file.

    The date is no help here: uploading the same video again gives it a new one.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for position in sorted({0, max(0, size // 2), max(0, size - _SAMPLE_BYTES)}):
            file.seek(position)
            digest.update(file.read(_SAMPLE_BYTES))
    return digest.hexdigest()


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
