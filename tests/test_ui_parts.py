import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.batch import BatchItem
from watermark_remover.cancellation import CancelToken
from watermark_remover.progress import PipelineProgress
from watermark_remover.ui_media import (
    VideoInfo,
    blend_mask_preview,
    read_frame_rgb,
    read_thumbnails,
    read_video_info,
    thumbnail_indices,
)
from watermark_remover.ui_render import (
    LogEntry,
    batch_rows,
    format_clock,
    format_size,
    read_report_rows,
    render_file_card,
    render_log,
    render_progress,
    render_report_summary,
    render_run_status,
)
from watermark_remover.ui_session import SessionStore, UiSession


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    for index in range(30):
        writer.write(np.full((48, 64, 3), index * 8, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("keyframe", [0, 1, 50, 98, 99])
def test_thumbnails_surround_the_keyframe(keyframe: int) -> None:
    indices = thumbnail_indices(keyframe, 100)
    assert len(indices) == 5
    assert keyframe in indices
    assert indices == sorted(set(indices))
    assert indices[0] >= 0 and indices[-1] <= 99


def test_thumbnails_handle_very_short_videos() -> None:
    assert thumbnail_indices(0, 1) == [0]
    assert thumbnail_indices(2, 3) == [0, 1, 2]


def test_video_info_and_frames_come_from_the_file(video: Path) -> None:
    info = read_video_info(video)
    assert (info.width, info.height, info.frame_count) == (64, 48, 30)
    assert info.duration_seconds == pytest.approx(3.0)
    assert abs(int(read_frame_rgb(video, 20).mean()) - 160) < 6
    items, selected = read_thumbnails(info, 20)
    assert items[selected][1] == "20"


def test_frame_past_the_end_falls_back_to_the_last_readable_one(video: Path) -> None:
    assert read_frame_rgb(video, 30).shape == (48, 64, 3)


def test_mask_preview_mixes_frame_and_mask() -> None:
    frame = np.full((4, 4, 3), 100, np.uint8)
    mask = np.zeros((4, 4), np.uint8)
    mask[0, 0] = 255
    assert (blend_mask_preview(frame, mask, 0) == frame).all()
    full = blend_mask_preview(frame, mask, 100)
    assert full[0, 0, 0] == 255 and full[3, 3, 0] == 0


def test_dynamic_text_is_escaped() -> None:
    bad = "<script>alert(1)</script>"
    info = VideoInfo(f"{bad}.mp4", 10, 10, 25.0, 10, 10)
    outputs = [
        render_file_card(info),
        render_log([LogEntry("12:00:00", bad)]),
        render_progress(0.5, bad, 3, running=True),
        render_run_status("failed", "Last run failed", bad),
    ]
    assert not any("<script" in output for output in outputs)


def test_progress_estimates_the_remaining_time() -> None:
    assert "Estimated Remaining: 00:00:30" in render_progress(0.25, "Working", 10, running=True)
    assert "Estimated Remaining: –" in render_progress(0.01, "Working", 10, running=True)


def test_formatting() -> None:
    assert format_clock(3725) == "01:02:05"
    assert format_size(36_280_000) == "34.6 MB"


def test_report_rows_feed_the_summary(tmp_path: Path) -> None:
    report = tmp_path / "report.csv"
    report.write_text("frame,a,b,c,d,e\n0,100,150,0,0,1.5\n1,300,0,0,0,0\n", encoding="utf-8")
    rows = read_report_rows(report)
    assert rows[0] == ["0", "100", "150", "0", "0"]
    summary = render_report_summary(rows)
    assert "<b>2</b>" in summary and "<b>1</b>" in summary and "200 px" in summary


def test_session_streams_progress_and_result() -> None:
    session = UiSession()

    def job(report, cancel):
        report(PipelineProgress(0.5, "processing", "Halfway"))
        return "out.mp4", "report.csv", "Done"

    snapshots = list(session.run(job))
    assert snapshots[-1].state == "done"
    assert (snapshots[-1].video, snapshots[-1].fraction) == ("out.mp4", 1.0)
    assert [entry.message for entry in session.log] == ["Halfway", "Saved: out.mp4"]
    assert session.cancel is None


def test_session_reports_failures_without_raising() -> None:
    def job(report, cancel):
        raise RuntimeError("CUDA out of memory")

    session = UiSession()
    assert list(session.run(job))[-1].state == "failed"
    assert session.log[-1] == LogEntry(session.log[-1].time, "CUDA out of memory", "error")


def _wait_for_cancel(released: threading.Event):
    def job(report, cancel: CancelToken):
        while not cancel.cancelled:
            threading.Event().wait(0.01)
        released.set()
        cancel.raise_if_cancelled()
        raise AssertionError("unreachable")

    return job


def test_stop_ends_the_active_run() -> None:
    session = UiSession()
    assert not session.stop()
    run = session.run(_wait_for_cancel(threading.Event()))
    assert next(run).state == "running"
    with pytest.raises(RuntimeError, match="already active"):
        next(session.run(_wait_for_cancel(threading.Event())))
    assert session.stop()
    assert list(run)[-1].state == "stopped"


def test_leaving_the_page_stops_the_run() -> None:
    store, released = SessionStore(), threading.Event()
    run = store.get("tab").run(_wait_for_cancel(released))
    next(run)
    store.discard("tab")
    assert released.wait(5)
    run.close()


def test_batch_table_shows_state_time_and_note() -> None:
    items = [BatchItem(Path("a.mp4"), "done", 65.0, "a_alpha_clean.mp4"), BatchItem(Path("b.mp4"))]
    assert batch_rows(items) == [
        ["a.mp4", "Done", "00:01:05", "a_alpha_clean.mp4"],
        ["b.mp4", "Waiting", "", ""],
    ]
