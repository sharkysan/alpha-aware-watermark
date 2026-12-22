"""Stand-ins shared by the pipeline tests."""

from pathlib import Path

import cv2

from watermark_remover.cancellation import CancelToken
from watermark_remover.infra import SubprocessCommandRunner

FILL = 90


class SimulatedProPainter:
    """Runs FFmpeg for real, but paints ProPainter's masked pixels plain grey (FILL)."""

    def __init__(self, cancel: CancelToken | None = None) -> None:
        self.real = SubprocessCommandRunner(cancel)
        self.commands: list[list[str]] = []

    def run(self, args, cwd=None, on_line=None):
        self.commands.append(args)
        if args[0] == "ffmpeg":
            self.real.run(args, cwd=cwd)
            return
        frames = Path(args[args.index("--video") + 1])
        masks = Path(args[args.index("--mask") + 1])
        output = Path(args[args.index("--output") + 1]) / frames.name / "frames"
        output.mkdir(parents=True)
        for index, path in enumerate(sorted(frames.glob("*.png"))):
            frame = cv2.imread(str(path))
            frame[cv2.imread(str(masks / path.name), 0) > 0] = FILL
            cv2.imwrite(str(output / f"{index:04d}.png"), frame)

    @property
    def inpaint_count(self) -> int:
        return sum(1 for command in self.commands if command[0] != "ffmpeg")
