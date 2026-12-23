"""HTML fragments for the Gradio UI. Every dynamic value is escaped here."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from .batch import BatchItem
from .time_ranges import format_time
from .ui_media import MaskPreview, VideoInfo
from .ui_theme import LOGO_SVG

REPORT_HEADERS = ["Frame", "Mask pixels", "Inpainted pixels", "Mean alpha", "Mean confidence"]

BATCH_HEADERS = ["Video", "State", "Time", "Note"]


@dataclass(frozen=True)
class LogEntry:
    time: str
    message: str
    level: str = "info"


def render_header(gpu_name: str | None) -> str:
    state = "on" if gpu_name else "off"
    label = f"<b>GPU:</b> {escape(gpu_name)}" if gpu_name else "<b>GPU:</b> not detected"
    return f"""
<div class="app-header">
  <span class="app-logo" aria-hidden="true">{LOGO_SVG}</span>
  <div class="app-title">
    <h1>Alpha-Aware <span>Temporal Watermark Remover</span></h1>
    <p>SAM 2.1 + Bidirectional Propagation + Alpha Recovery + ProPainter</p>
  </div>
  <span class="badge gpu {state}"><i></i><span>{label}</span></span>
  <a class="badge link i-github" href="https://github.com/sharkysan/alpha-aware-watermark"
    target="_blank" rel="noopener">GitHub</a>
</div>"""


def render_step(number: int, title: str, extra: str = "") -> str:
    """Return a card heading with its step number on a tile."""
    return (
        f'<div class="title-row"><span class="step">{number}</span><h3>{escape(title)}</h3>{extra}</div>'
    )


def render_file_card(info: VideoInfo | None) -> str:
    if info is None:
        return '<div class="file-card empty">No video selected yet.</div>'
    name = escape(Path(info.path).name)
    details = " • ".join(
        [
            f"{info.width}×{info.height}",
            format_clock(info.duration_seconds),
            f"{info.fps:.2f} FPS",
            format_size(info.size_bytes),
        ]
    )
    return (
        '<div class="file-card i-file"><div>'
        f'<strong title="{name}">{name}</strong><span>{details}</span></div></div>'
    )


def render_mask_title(preview: MaskPreview | None) -> str:
    title, pill = "SAM 2.1 Mask Preview (Keyframe)", ""
    if preview is not None and preview.reviewed:
        title = f"Mask on Frame {preview.keyframe}"
    if preview is not None and preview.corrected:
        pill = '<span class="pill">Corrected</span>'
    return f'<div class="title-row"><h3>{title}</h3>{pill}</div>'


def render_review_summary(places: Sequence[int]) -> str:
    if not places:
        return '<p class="muted">SAM 2.1 found the watermark in every frame.</p>'
    count = "one place" if len(places) == 1 else f"{len(places)} places"
    return f'<p class="muted">Look at {count} where the mask may be wrong.</p>'


def render_keyframe_total(info: VideoInfo | None, keyframe: int = 0) -> str:
    """Append the last frame number and the keyframe's time to the slider's number field."""
    text = "/ –"
    if info is not None:
        text = f"/ {max(0, info.frame_count - 1)}"
        if info.fps > 0:
            text += f" at {format_time(round(keyframe / info.fps, 2))}"
    return f'<style>#keyframe .head::after {{ content: "{text}"; }}</style>'


def render_progress(fraction: float, message: str, elapsed: float, running: bool) -> str:
    percent = round(min(1.0, max(0.0, fraction)) * 100)
    remaining = "–"
    if running and fraction >= 0.05:
        remaining = format_clock(elapsed * (1.0 - fraction) / fraction)
    elif not running and percent == 100:
        remaining = format_clock(0)
    return f"""
<div class="progress-panel">
  <div class="progress-row"><span>{escape(message)}</span>
    <span class="elapsed">Time Elapsed: <b>{format_clock(elapsed)}</b></span></div>
  <div class="progress-line">
    <div class="track" role="progressbar" aria-label="Processing progress" aria-valuemin="0"
      aria-valuemax="100" aria-valuenow="{percent}"><i style="width:{percent}%"></i></div>
    <b>{percent}%</b></div>
  <div class="muted">Estimated Remaining: {remaining}</div>
</div>"""


def render_log(entries: Sequence[LogEntry]) -> str:
    if not entries:
        return '<div class="log muted">Messages from the next run appear here.</div>'
    # Newest first in the markup; column-reverse then keeps the view pinned to the end.
    lines = "".join(
        f'<div class="{escape(entry.level)}"><time>[{escape(entry.time)}]</time>'
        f"<span>{escape(entry.message)}</span></div>"
        for entry in reversed(entries)
    )
    return f'<div class="log" tabindex="0" aria-label="Processing log">{lines}</div>'


def render_run_status(state: str, title: str, detail: str = "", full_detail: str = "") -> str:
    """Show the last run; ``full_detail`` is the untruncated text for the tooltip."""
    tooltip = f' title="{escape(full_detail)}"' if full_detail else ""
    detail_html = f"<span{tooltip}>{escape(detail)}</span>" if detail else ""
    return (
        f'<div class="run-status {escape(state)}" role="status"><i></i>'
        f"<div><strong>{escape(title)}</strong>{detail_html}</div></div>"
    )


def render_report_summary(rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return '<p class="muted">The report appears here after a successful run.</p>'
    masked = [int(row[1]) for row in rows]
    inpainted = [int(row[2]) for row in rows]
    cards = [
        ("Frames processed", f"{len(rows):,}"),
        ("Frames with a watermark", f"{sum(1 for value in inpainted if value):,}"),
        ("Average mask size", f"{sum(masked) / len(rows):,.0f} px"),
        ("Average inpainted area", f"{sum(inpainted) / len(rows):,.0f} px"),
    ]
    body = "".join(f"<div><span>{name}</span><b>{value}</b></div>" for name, value in cards)
    return f'<div class="stat-row">{body}</div>'


def batch_rows(items: Sequence[BatchItem]) -> list[list[str]]:
    return [
        [
            item.source.name,
            item.state.capitalize(),
            format_clock(item.seconds) if item.seconds else "",
            item.message,
        ]
        for item in items
    ]


def read_report_rows(path: str | Path) -> list[list[str]]:
    with Path(path).open(encoding="utf-8", newline="") as file:
        return [row[: len(REPORT_HEADERS)] for row in list(csv.reader(file))[1:]]


def format_clock(seconds: float) -> str:
    total = max(0, round(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def format_size(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB"):
        if amount < 1024.0:
            return f"{amount:.0f} {unit}" if unit == "B" else f"{amount:.1f} {unit}"
        amount /= 1024.0
    return f"{amount:.1f} GB"
