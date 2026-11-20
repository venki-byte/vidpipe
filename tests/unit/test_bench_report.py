"""Matrix, harness (fake job/sampler), schema and report. All data here is synthetic."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from vidpipe.bench.harness import Harness
from vidpipe.bench.matrix import MatrixConfig, RunSpec, expand, load_matrix, schedule
from vidpipe.bench.schema import (
    Environment,
    ResultsFile,
    git_commit,
    read_results,
    write_results,
)
from vidpipe.config import clip_filename
from vidpipe.obs.nvml import Telemetry
from vidpipe.pipeline.executor import RunStats
from vidpipe.report.readme import BEGIN, END, render_block, replace_block, update_readme
from vidpipe.report.tables import stage_table, summarize_all, throughput_table

ENV = Environment(os="TestOS", python="3.12", gpu="FakeGPU", vram_mb=4096, driver="0.0")


def test_default_matrix_matches_plan() -> None:
    m = load_matrix("default")
    assert m.pipelines == list("ABCDE") and (m.runs, m.warmup_frames, m.measured_frames) == (
        5,
        60,
        600,
    )
    cfgs = expand(m)
    # (identity@p1080 + srvgg@p540) x 2 clips x 2 codecs x 5 pipelines
    assert len(cfgs) == 2 * 2 * 2 * 5
    assert {c.model: c.preset for c in cfgs} == {"identity": "p1080", "srvgg_x4": "p540"}
    assert len(expand(m, pipelines=["A"], models=["identity"])) == 4
    with pytest.raises(ValueError, match="removed every"):
        expand(m, pipelines=["Z"])
    with pytest.raises(FileNotFoundError):
        load_matrix("nope")


def test_schedule_is_interleaved() -> None:
    a, b = (RunSpec(p, "identity", "p1080", "testsrc2", "h264", "hevc") for p in "AB")
    order = [(c.pipeline, r) for c, r in schedule([a, b], 3)]
    assert order == [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2)]
    with pytest.raises(ValueError, match="at least 1"):
        schedule([a], 0)


def test_schema_roundtrip_alias_and_strictness(tmp_path: Path) -> None:
    res = ResultsFile(created="2026-01-01T00:00:00+00:00", git_commit="abc", environment=ENV)
    path = write_results(res, tmp_path / "r.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema"] == 1 and "schema_version" not in raw
    assert read_results(path).git_commit == "abc"
    raw["schema"] = 2
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="schema 2"):
        read_results(path)
    with pytest.raises(ValidationError):
        Environment(os="x", python="y", gpu="g", vram_mb=1, driver="d", bogus=1)  # type: ignore[call-arg]
    assert isinstance(git_commit(tmp_path), str)


class FakeSampler:
    def start(self) -> None:
        pass

    def stop(self) -> Telemetry:
        return Telemetry(
            samples=3, power_w_mean=30.0, temp_c_max=70, mem_used_max_mb=2000, throttled=False
        )


def _fake_job_factory(fail_on: str | None = None) -> Any:
    def run_job(spec: Any) -> Any:
        if fail_on and spec.pipeline.id == fail_on:
            raise RuntimeError("synthetic failure")
        n = spec.max_frames
        t0 = 100.0
        comps = [(i, t0 + i * 0.01) for i in range(n)]  # synthetic: 100 fps
        stats = RunStats(frames_out=n, wall_s=n * 0.01, completions=comps, mode="sequential")
        stats.group_s = {"decode": 0.1 * n / 100, "infer": 0.5 * n / 100}
        return SimpleNamespace(stats=stats, fallbacks=["synthetic fallback"], torch_peak_mb=512.0)

    return run_job


def _matrix() -> MatrixConfig:
    return MatrixConfig(
        name="t", pipelines=["A", "B"], workloads=[{"model": "identity", "presets": ["p540"]}],  # type: ignore[list-item]
        input_codecs=["h264"], output_codec="hevc", clips=["testsrc2"], runs=3,
        warmup_frames=5, measured_frames=20,
    )  # fmt: skip


def _harness(tmp_path: Path, fail_on: str | None = None) -> Harness:
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / clip_filename("testsrc2", "p540", "h264")).write_bytes(b"x")
    return Harness(
        run_job=_fake_job_factory(fail_on), sampler_factory=FakeSampler, environment_fn=lambda: ENV,
        clip_dir=clips, out_dir=tmp_path / "results", work_dir=tmp_path / "work",
        cooldown_s=0.0, sleep=lambda s: None,
    )  # fmt: skip


def test_harness_runs_interleaved_and_computes_metrics(tmp_path: Path) -> None:
    m = _matrix()
    path = _harness(tmp_path).run(m, expand(m))
    res = read_results(path)
    assert [(r.pipeline, r.run_index) for r in res.runs] == [
        ("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2),
    ]  # fmt: skip
    r = res.runs[0]
    assert (
        r.frames == 20 and r.fps == pytest.approx(100.0) and r.frame_ms_p50 == pytest.approx(10.0)
    )
    assert (
        r.vram_peak_mb == 2000 and r.torch_peak_mb == 512 and r.fallbacks == ["synthetic fallback"]
    )
    assert r.precision == "fp32" and res.runs[1].precision == "fp16"  # A is fp32, B is fp16
    assert r.stage_ms.infer == pytest.approx(5.0)  # 0.5 s per 100 frames
    assert r.quality.psnr_vs_reference_db is None  # not measured stays null
    assert r.notes["stage_ms_basis"] == "all_frames_including_warmup"


def test_failed_run_is_recorded_not_averaged_and_does_not_stop_matrix(tmp_path: Path) -> None:
    m = _matrix()
    res = read_results(_harness(tmp_path, fail_on="B").run(m, expand(m)))
    assert {r.pipeline for r in res.runs} == {"A"} and len(res.runs) == 3
    assert len(res.failures) == 3 and "synthetic failure" in res.failures[0]["error"]


def test_missing_clip_names_the_fix(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    (h.clip_dir / clip_filename("testsrc2", "p540", "h264")).unlink()
    m = _matrix()
    with pytest.raises(FileNotFoundError, match="vidpipe assets make"):
        h.run(m, expand(m))


def test_report_tables_and_readme(tmp_path: Path) -> None:
    m = _matrix()
    h = _harness(tmp_path)
    path = h.run(m, expand(m))
    res = read_results(path)
    summaries = summarize_all(res.runs)
    assert len(summaries) == 2 and summaries[0].runs == 3
    table = throughput_table(summaries)
    assert "100.0 (100.0-100.0)" in table and "| A | identity | p540 |" in table
    assert "not measured" not in table.split("\n")[2]  # VRAM and power were measured
    st = stage_table(summaries)
    assert "+" in st or "-" in st  # gap column present for sequential runs
    block = render_block((path, res))
    assert path.name in block and "FakeGPU" in block and "synthetic fallback" in block

    readme = tmp_path / "README.md"
    readme.write_text(f"# t\n{BEGIN}\nold\n{END}\ntail\n", encoding="utf-8")
    assert update_readme(readme, tmp_path / "results") is True
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and text.endswith("tail\n") and path.name in text
    assert update_readme(readme, tmp_path / "results") is False  # idempotent


def test_readme_without_results_or_markers(tmp_path: Path) -> None:
    assert "Not measured yet" in render_block(None)
    with pytest.raises(ValueError, match="markers"):
        replace_block("no markers", "x")
    readme = tmp_path / "R.md"
    readme.write_text(f"{BEGIN}\nx\n{END}", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    update_readme(readme, tmp_path / "empty")
    assert "Not measured yet" in readme.read_text(encoding="utf-8")


def test_latest_per_kind_picks_newest_of_each(tmp_path: Path) -> None:
    from vidpipe.report.readme import latest_per_kind

    res = ResultsFile(created="2026-01-01T00:00:00+00:00", git_commit="c", environment=ENV)
    for name in (
        "20260101T000000Z-quick",
        "20260102T000000Z-quick",
        "20260101T000000Z-model-only-x",
    ):
        write_results(res, tmp_path / f"{name}.json")
    picked = [f.name for f, _ in latest_per_kind(tmp_path)]
    assert picked == ["20260101T000000Z-model-only-x.json", "20260102T000000Z-quick.json"]


def test_stage_ms_over_the_measured_window_excludes_warmup_and_flush() -> None:
    from vidpipe.bench.harness import STAGE_MS_BASIS, stage_ms_measured

    # 5 frames, 1 warm-up: stage time per frame is 10 ms decode for frames 0..4,
    # but frame 0 (warm-up) costs an extra 100 ms and the flush adds 50 ms encode.
    cum, total = [], {"decode": 0.0, "encode": 0.0}
    for k in range(5):
        total["decode"] += 0.010 + (0.100 if k == 0 else 0.0)
        total["encode"] += 0.002
        cum.append(dict(total))
    total["encode"] += 0.050  # end-of-stream flush, after the last completion
    stats = RunStats(frames_out=5, completions=[(k, k * 0.012) for k in range(5)])
    stats.group_s, stats.group_cumulative = dict(total), cum
    stage, basis = stage_ms_measured(stats, warmup=1)
    assert basis == STAGE_MS_BASIS
    assert stage["decode"] == pytest.approx(10.0) and stage["encode"] == pytest.approx(2.0)


def test_sequential_executor_records_one_snapshot_per_completion() -> None:
    from collections.abc import Iterable
    from fractions import Fraction

    from vidpipe.pipeline.executor import Executor
    from vidpipe.pipeline.stage import Item, Source, Stage

    class Src(Source):
        def items(self) -> Iterable[Item]:
            for i in range(4):
                yield Item(i, i, Fraction(1, 30), i)

    class Pass(Stage):
        name = "pass"
        group = "infer"

        def process(self, item: Item) -> Iterable[Item]:
            return [item]

    stats = Executor(Src(), [Pass()]).run("sequential")
    assert len(stats.group_cumulative) == stats.frames_out == 4
    infer = [c["infer"] for c in stats.group_cumulative]
    assert infer == sorted(infer) and infer[-1] <= stats.group_s["infer"]
