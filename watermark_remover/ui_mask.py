"""Handlers of the mask section: correction by hand and the check of the whole video."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2

from .cancellation import CancelToken
from .infra import SubprocessCommandRunner
from .models import PipelineConfig
from .progress import ProgressReporter
from .review import MaskReview, next_place
from .sam21 import Sam21Segmenter
from .ui_media import MaskPreview, blend_mask_preview, corrected_mask, editor_value
from .ui_render import (
    render_log,
    render_mask_title,
    render_progress,
    render_review_summary,
    render_run_status,
)
from .ui_session import RunSnapshot, SessionStore

# What a background job of this section updates, in this order.
JOB_OUTPUTS = (
    "progress",
    "log",
    "run_status",
    "start",
    "test",
    "check",
    "stop",
    "review",
    "mask_preview",
    "mask_image",
    "review_frame",
)
EDITOR_OUTPUTS = ("edit_mask", "mask_view", "mask_edit")

ConfigFactory = Callable[[dict[str, Any]], PipelineConfig]


class MaskHandlers:
    def __init__(
        self,
        gr: Any,
        sessions: SessionStore,
        segmenter: Callable[[str], Sam21Segmenter],
        make_config: ConfigFactory,
    ) -> None:
        self.gr = gr
        self.sessions = sessions
        self._segmenter = segmenter
        self._make_config = make_config

    @staticmethod
    def show_mask(preview: MaskPreview | None, opacity: float) -> Any:
        if preview is None:
            return None
        return blend_mask_preview(preview.frame, preview.mask, opacity)

    def describe(self, preview: MaskPreview | None, review: MaskReview | None) -> tuple[Any, ...]:
        """Show the title and the controls that fit the mask, and drop an outdated check."""
        gr = self.gr
        if review is not None and (preview is None or not preview.reviewed):
            review.close()
            review = None
        places = review.doubtful_places() if review is not None else []
        return (
            render_mask_title(preview),
            *self.close_editor(preview),
            review,
            gr.update(visible=review is not None),
            render_review_summary(places),
            gr.update(interactive=bool(places)),
            gr.update(visible=review is None, interactive=preview is not None),
        )

    def close_editor(self, preview: MaskPreview | None) -> tuple[Any, ...]:
        gr = self.gr
        return (
            gr.update(visible=True, interactive=preview is not None),
            gr.update(visible=True),
            gr.update(visible=False),
        )

    def open_editor(self, preview: MaskPreview | None) -> tuple[Any, ...]:
        gr = self.gr
        if preview is None:
            raise gr.Error("Confirm the region first.")
        return (
            editor_value(preview),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )

    def check(
        self, values: dict[str, Any], session_key: str | None
    ) -> Iterator[tuple[Any, ...]]:
        """Track the mask through the video, without removing anything yet."""
        gr = self.gr
        if values["mask_preview"] is None:
            raise gr.Error("Confirm the region first.")
        try:
            config = self._make_config(values)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        if config.mask_source != "sam":
            raise gr.Error("Only SAM 2.1 masks change from frame to frame. Choose it in Settings.")
        review = MaskReview(config)
        segmenter = self._segmenter(config.sam_model)

        def job(report: ProgressReporter, cancel: CancelToken) -> tuple[str, str, str]:
            review.track(segmenter, SubprocessCommandRunner(cancel), report, cancel)
            return "", "", "The masks are ready. Move the slider to check them."

        for snapshot in self.sessions.get(session_key).run(job):
            done = snapshot.state == "done"
            index = review.keyframe if done else None
            yield self._job_outputs(snapshot, session_key, review, index, values["opacity"])
        if not done:
            review.close()

    def apply_correction(
        self,
        values: dict[str, Any],
        drawing: dict[str, Any] | None,
        session_key: str | None,
    ) -> Iterator[tuple[Any, ...]]:
        """Use the painted mask: as the prompt of the run, or for a frame of the check."""
        gr = self.gr
        preview: MaskPreview | None = values["mask_preview"]
        review: MaskReview | None = values["review"]
        if preview is None:
            raise gr.Error("Confirm the region first.")
        mask = corrected_mask(preview, drawing)
        if not mask.any():
            raise gr.Error("The mask is empty. Paint over the watermark first.")
        if review is None or not preview.reviewed:
            file = Path(tempfile.mkdtemp(prefix="alpha_wm_mask_")) / "keyframe_mask.png"
            if not cv2.imwrite(str(file), mask):
                raise gr.Error(f"The mask could not be saved to {file}.")
            result = replace(preview, mask=mask, file=str(file), corrected=True)
            shown = self.show_mask(result, values["opacity"])
            yield (*[gr.skip()] * 8, result, shown, gr.skip())
            return

        checked, index = review, preview.keyframe
        segmenter = self._segmenter(values["sam_model"])

        def job(report: ProgressReporter, cancel: CancelToken) -> tuple[str, str, str]:
            checked.correct(index, mask, segmenter, report, cancel)
            return "", "", f"The correction on frame {index} was applied to the frames around it."

        for snapshot in self.sessions.get(session_key).run(job):
            shown_index = index if snapshot.state == "done" else None
            yield self._job_outputs(
                snapshot, session_key, checked, shown_index, values["opacity"]
            )

    def _job_outputs(
        self,
        snapshot: RunSnapshot,
        session_key: str | None,
        review: MaskReview,
        index: int | None,
        opacity: float,
    ) -> tuple[Any, ...]:
        gr = self.gr
        running = snapshot.state == "running"
        titles = {
            "running": "Checking the mask",
            "stopped": "Check stopped",
            "failed": "The check failed",
            "done": "Mask checked",
        }
        detail = snapshot.message.strip().splitlines()[0][:220]
        buttons = [gr.update(interactive=not running)] * 3 + [gr.update(interactive=running)]
        common = (
            render_progress(snapshot.fraction, snapshot.message, snapshot.elapsed, running),
            render_log(self.sessions.get(session_key).log),
            render_run_status(snapshot.state, titles[snapshot.state], detail),
            *buttons,
        )
        if index is None:
            return (*common, *[gr.skip()] * 4)
        slider = gr.update(
            minimum=review.span.start, maximum=review.span.end - 1, value=index
        )
        return (*common, review, *self.show_frame(review, index, opacity), slider)

    def show_frame(self, review: MaskReview | None, index: float, opacity: float) -> Any:
        """Show the mask of another frame of the checked video."""
        if review is None:
            return self.gr.skip(), self.gr.skip()
        position = min(max(review.span.start, int(index)), review.span.end - 1)
        preview = MaskPreview(
            review.frame_rgb(position),
            review.mask(position),
            position,
            review.config.selected_regions,
            corrected=position in review.corrected,
            reviewed=True,
        )
        return preview, self.show_mask(preview, opacity)

    def show_next_place(self, review: MaskReview | None, index: float, opacity: float) -> Any:
        """Go to the next frame where the mask may be wrong."""
        place = next_place(review.doubtful_places(), int(index)) if review is not None else None
        if place is None:
            return self.gr.skip(), self.gr.skip(), self.gr.skip()
        return place, *self.show_frame(review, place, opacity)
