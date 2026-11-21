"""Worker isolation (serialisation), idle-GPU wait, and contended-run handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vidpipe.bench.isolation import record_from_dict, result_to_dict, spec_from_dict, spec_to_dict
from vidpipe.bench.schema import RunResult
from vidpipe.config import load_pipeline_config
from vidpipe.obs.nvml import wait_for_idle
from vidpipe.pipeline.build import JobSpec
from vidpipe.pipeline.executor import RunStats
from vidpipe.report.tables import summarize_all, throughput_table


class Seq:
    """Fake telemetry backend returning a scripted utilisation sequence."""

    def __init__(self, utils: list[float], mem: float = 100.0) -> None:
        self.utils, self.mem, self.calls = list(utils), mem, 0

    def sample(self) -> dict[str, float]:
        u = self.utils[min(self.calls, len(self.utils) - 1)]
        self.calls += 1
        return {"gpu_util": u, "mem_used_mb": self.mem}

    def close(self) -> None:
        pass


def test_wait_for_idle_needs_consecutive_quiet_samples() -> None:
    be = Seq([50, 3, 60, 2, 1, 0])
    state = wait_for_idle(be, util_max=10, settle=3, poll_s=1, timeout_s=60, sleep=lambda s: None)
    assert state.idle and state.waited_s == 5 and be.calls == 6


def test_wait_for_idle_gives_up_and_says_so() -> None:
    state = wait_for_idle(Seq([90]), settle=3, poll_s=1, timeout_s=4, sleep=lambda s: None)
    assert not state.idle and state.gpu_util == 90 and state.waited_s == 4


def test_spec_round_trip(tmp_path: Path) -> None:
    spec = JobSpec(
        load_pipeline_config("experiments/E_q4"), "srvgg_x4", tmp_path / "in.mp4",
        tmp_path / "out.mp4", warmup_frames=5, max_frames=50, start_frame=3,
    )  # fmt: skip
    back = spec_from_dict(spec_to_dict(spec))
    assert back == spec and back.pipeline.queue_depth == 4


def test_result_round_trip_keeps_everything_the_harness_reads(tmp_path: Path) -> None:
    stats = RunStats(frames_out=3, wall_s=1.5, completions=[(0, 1.0), (1, 1.1), (2, 1.2)])
    stats.group_s = {"infer": 0.3}
    stats.group_cumulative = [{"infer": 0.1}, {"infer": 0.2}, {"infer": 0.3}]
    job = SimpleNamespace(stats=stats, fallbacks=["f"], frames_in=3, torch_peak_mb=12.5,
                          output_path=tmp_path / "o.mp4")  # fmt: skip
    rec = record_from_dict(result_to_dict(job, "blocking"))
    assert rec.stats.completions == stats.completions
    assert rec.stats.group_cumulative == stats.group_cumulative
    assert rec.fallbacks == ["f"] and rec.torch_peak_mb == 12.5
    assert rec.notes["sync_mode"] == "blocking"


def _run(fps: float, contended: bool, index: int) -> RunResult:
    return RunResult(
        pipeline="D", model="identity", precision="fp16", preset="p1080", clip="c",
        input_codec="h264", output_codec="hevc", run_index=index, frames=100, fps=fps,
        frame_ms_p50=1000 / fps, frame_ms_p95=1000 / fps, notes={"contended": contended},
    )  # fmt: skip


def test_contended_runs_are_excluded_and_counted() -> None:
    runs = [_run(110.0, False, 0), _run(50.0, True, 1), _run(112.0, False, 2)]
    (summary,) = summarize_all(runs)
    assert summary.runs == 2 and summary.contended_excluded == 1
    assert summary.fps.median == pytest.approx(111.0)
    assert "2 (+1 contended)" in throughput_table([summary])


def test_all_contended_runs_are_kept_rather_than_dropping_the_configuration() -> None:
    (summary,) = summarize_all([_run(50.0, True, 0), _run(52.0, True, 1)])
    assert summary.runs == 2 and summary.contended_excluded == 0


def test_contention_rule_matches_the_measured_behaviour(tmp_path: Path) -> None:
    from vidpipe.bench.harness import Harness
    from vidpipe.obs.nvml import IdleState

    h = Harness(run_job=None, sampler_factory=None, environment_fn=None, clip_dir=tmp_path,  # type: ignore[arg-type]
                out_dir=tmp_path, work_dir=tmp_path)  # fmt: skip
    held_but_idle = _run(100.0, False, 0)
    h._note_contention(held_but_idle, IdleState(True, 0.0, 2087.0, 3.0), 4096)
    assert held_but_idle.notes["contended"] is False  # memory held by other apps is not contention
    busy = _run(100.0, False, 1)
    h._note_contention(busy, IdleState(False, 63.0, 2087.0, 120.0), 4096)
    assert busy.notes["contended"] is True
    pressure = _run(100.0, False, 2).model_copy(update={"vram_peak_mb": 3990})
    h._note_contention(pressure, IdleState(True, 0.0, 2087.0, 3.0), 4096)
    assert pressure.notes["vram_pressure"] is True and pressure.notes["contended"] is True


def test_a_run_with_a_long_frame_gap_is_flagged_and_contended(tmp_path: Path) -> None:
    from vidpipe.bench.harness import Harness
    from vidpipe.obs.nvml import IdleState

    h = Harness(run_job=None, sampler_factory=None, environment_fn=None, clip_dir=tmp_path,  # type: ignore[arg-type]
                out_dir=tmp_path, work_dir=tmp_path)  # fmt: skip
    slept = _run(100.0, False, 0)
    slept.notes["stalled"] = True  # set by _result when a frame gap exceeds STALL_GAP_S
    h._note_contention(slept, IdleState(True, 0.0, 100.0, 3.0), 4096)
    assert slept.notes["contended"] is True
