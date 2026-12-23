from pathlib import Path

import pytest

from watermark_remover.cli import build_parser, config_from_args, config_to_args
from watermark_remover.models import PipelineConfig, Region


def _parse(*args: str) -> PipelineConfig:
    return config_from_args(build_parser().parse_args(["clip.mp4", "--propainter", "PP", *args]))


def test_defaults_keep_the_rectangle_and_inpaint_the_full_mask() -> None:
    config = _parse()
    assert config.output_path == Path("clip_alpha_clean.mp4")
    assert config.selected_regions == ()
    assert (config.mask_source, config.recovery) == ("region", "inpaint")


def test_single_and_repeated_regions_are_combined() -> None:
    config = _parse(*["--x", "1", "--y", "2", "--w", "3", "--h", "4", "--region", "5", "6", "7", "8", "--region", "9", "10", "11", "12"])
    assert config.selected_regions == (
        Region(1, 2, 3, 4),
        Region(5, 6, 7, 8),
        Region(9, 10, 11, 12),
    )


def test_incomplete_coordinates_are_rejected() -> None:
    with pytest.raises(SystemExit, match="together"):
        _parse("--x", "1")


@pytest.mark.parametrize("recovery", ["inpaint", "analytic"])
def test_command_shown_in_the_ui_reproduces_the_run(recovery: str) -> None:
    config = PipelineConfig(
        input_path=Path("my clip.mp4"),
        propainter_dir=Path("Pro Painter"),
        propainter_python=Path("env/python.exe"),
        output_path=Path("out/clean.mp4"),
        report_path=Path("my clip_alpha_quality.csv"),
        regions=(Region(1, 2, 3, 4), Region(5, 6, 7, 8)),
        mask_source="sam",
        sam_model="small",
        keyframe=12,
        key_mask=Path("my mask.png"),
        time_ranges=((5.0, 12.5), (90.0, float("inf"))),
        recovery=recovery,
        detail_recovery=recovery == "analytic",
        motion_compensation=recovery != "analytic",
        resize_ratio=0.75,
        fp16=True,
        roi_padding=40,
        engine="diffueraser",
        diffueraser_dir=Path("Diffu Eraser"),
        diffueraser_python=Path("other/python.exe"),
        output_format="h265",
        quality=22,
        save_debug=True,
    )
    assert config_from_args(build_parser().parse_args(config_to_args(config))) == config


def test_several_times_can_share_or_repeat_the_option() -> None:
    config = _parse("--only", "0:05-0:12,20-30", "--only", "1:30-")
    assert config.time_ranges == ((5, 12), (20, 30), (90, float("inf")))


def test_unreadable_time_is_explained(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _parse("--only", "soon")
    assert "Write it like 0:05-0:12" in capsys.readouterr().err


def test_found_subtitles_set_the_box_and_the_keyframe(monkeypatch, capsys) -> None:
    from watermark_remover import cli
    from watermark_remover.subtitle_finder import SubtitleArea

    configs: list[PipelineConfig] = []
    found = SubtitleArea(Region(10, 200, 300, 40), 77)
    monkeypatch.setattr(cli, "find_subtitles", lambda video: found)
    monkeypatch.setattr(cli, "_run_with_progress", lambda config: configs.append(config))
    monkeypatch.setattr("sys.argv", ["x", "clip.mp4", "--propainter", "PP", "--find-subtitles"])
    cli.main()
    assert (configs[0].regions, configs[0].keyframe) == ((found.region,), 77)
    assert "--region 10 200 300 40 --keyframe 77" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--find-logo"], ["--region", "1", "2", "3", "4"]])
def test_finding_cannot_be_combined(monkeypatch, extra: list[str]) -> None:
    from watermark_remover import cli

    argv = ["x", "clip.mp4", "--propainter", "PP", "--find-subtitles", *extra]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="either"):
        cli.main()
