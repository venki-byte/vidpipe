"""Phase 4 acceptance: kill a chunked job mid-run, restart, the final file is complete and exact.

The job is run through the real CLI. The first process is hard-killed (``Process.kill``, the
worst case: no cleanup code runs) once the checkpoint lists at least two finished chunks.
The restart must redo only the unfinished chunks, and the final file must pass the same
structural checks as the identity suite (frame count, identical increasing timestamps).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PyNvVideoCodec")

from vidpipe.config import clip_filename, default_clip_dir
from vidpipe.quality.video import compare_videos

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
CHUNK_FRAMES = 60
MIN_DONE_BEFORE_KILL = 2


def _cmd(src: Path, dst: Path) -> list[str]:
    cmd = [sys.executable, "-m", "vidpipe", "-v", "run", "-p", "D", "-m", "identity"]
    return [*cmd, "-i", str(src), "-o", str(dst), "--chunk-frames", str(CHUNK_FRAMES)]


def _done(checkpoint: Path) -> int:
    try:
        return len(json.loads(checkpoint.read_text(encoding="utf-8"))["chunks"])
    except (OSError, ValueError, KeyError):
        return 0


def test_kill_mid_run_then_resume_gives_a_complete_exact_file(tmp_path: Path) -> None:
    src = default_clip_dir() / clip_filename("testsrc2", "p1080", "h264")
    if not src.is_file():
        pytest.skip("test clips not generated; run `vidpipe assets make`")
    dst = tmp_path / "out.mp4"
    checkpoint = tmp_path / "out.chunks" / "checkpoint.json"

    first = subprocess.Popen(_cmd(src, dst), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 300
    while _done(checkpoint) < MIN_DONE_BEFORE_KILL:
        assert first.poll() is None, "the job ended before it could be killed mid-run"
        assert time.monotonic() < deadline, "no chunks were checkpointed in time"
        time.sleep(0.05)
    first.kill()
    first.wait(timeout=30)
    finished_before = _done(checkpoint)
    assert MIN_DONE_BEFORE_KILL <= finished_before < 10, finished_before
    assert not dst.exists(), "a killed run must not leave a final file behind"

    second = subprocess.run(
        _cmd(src, dst), capture_output=True, text=True, timeout=600, check=False
    )
    assert second.returncode == 0, second.stderr[-2000:]
    log = second.stderr
    assert f"10 chunks planned, {finished_before} already done" in log, log[-1500:]
    assert f"processed {10 - finished_before} chunk(s) this run" in second.stdout, second.stdout

    cmp = compare_videos(src, dst, stride=60)
    assert cmp.frame_count, cmp.frame_count.message
    assert cmp.timestamps_equal, cmp.timestamps_equal.message
    assert cmp.timestamps_monotonic, cmp.timestamps_monotonic.message
    assert cmp.psnr_y_min_db is not None and cmp.psnr_y_min_db >= 36.0  # identity-suite threshold
