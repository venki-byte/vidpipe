"""Tables from results files. Every number printed here comes from a results JSON.

Runs are grouped by configuration. Throughput is summarised across runs with the
median, a bootstrap 95% CI and the coefficient of variation (``bench.stats``). For
sequential pipelines the "gap" column compares the sum of per-stage times with the
frame time ``1000 / fps`` (Phase 5 acceptance: within 5%); the stage times include
warm-up frames (see ``harness``), so the gap is approximate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from vidpipe.bench.schema import RunResult
from vidpipe.bench.stats import Summary, median, summarize

STAGES = ("decode", "to_rgb", "infer", "to_nv12", "encode", "queue_wait")
NOT_MEASURED = "not measured"


@dataclass
class ConfigSummary:
    """Across-run summary of one configuration."""

    key: tuple[str, str, str, str, str, str, str]
    runs: int
    fps: Summary
    p95_ms: float
    stage_ms: dict[str, float]
    vram_peak_mb: int | None
    vram_added_mb: int | None
    power_w: float | None
    temp_c_max: int | None
    throttled: bool | None
    fallbacks: list[str]
    mode: str
    gap_pct: float | None
    contended_excluded: int = 0


def group_runs(runs: list[RunResult]) -> dict[tuple[str, ...], list[RunResult]]:
    """Group runs by (pipeline, model, preset, clip, input codec, output codec, precision)."""
    groups: dict[tuple[str, ...], list[RunResult]] = defaultdict(list)
    for r in runs:
        groups[
            (r.pipeline, r.model, r.preset, r.clip, r.input_codec, r.output_codec, r.precision)
        ].append(r)
    return dict(sorted(groups.items()))


def _opt_max(values: list[int | None]) -> int | None:
    xs = [v for v in values if v is not None]
    return max(xs) if xs else None


def _opt_median(values: list[float | None]) -> float | None:
    xs = [v for v in values if v is not None]
    return median(xs) if xs else None


def _added(run: RunResult) -> int | None:
    """Device memory the run added above its starting baseline (None if not recorded)."""
    base = run.notes.get("vram_baseline_mb")
    if run.vram_peak_mb is None or not isinstance(base, int | float):
        return None
    return int(run.vram_peak_mb - base)


def _run_gap_pct(run: RunResult) -> float:
    """Stage-time sum versus frame time for one run, in percent of the frame time."""
    frame_ms = 1000.0 / run.fps
    stages = sum(float(getattr(run.stage_ms, s)) for s in STAGES if s != "queue_wait")
    return 100.0 * (stages - frame_ms) / frame_ms


def summarize_config(key: tuple[str, ...], runs: list[RunResult]) -> ConfigSummary:
    """Summarise the runs of one configuration.

    The stage-sum gap (sequential runs only) is computed per run, then the median is
    taken, so a stage time is only ever compared with the frame time of the same run.
    """
    fps = summarize([r.fps for r in runs])
    stage = {s: median([getattr(r.stage_ms, s) for r in runs]) for s in STAGES}
    throttle = [r.throttled for r in runs if r.throttled is not None]
    mode = str(runs[0].notes.get("mode", "sequential"))
    gap = None
    if mode == "sequential" and all(r.fps > 0 for r in runs):
        gap = median([_run_gap_pct(r) for r in runs])
    return ConfigSummary(
        key=key,  # type: ignore[arg-type]
        runs=len(runs),
        fps=fps,
        p95_ms=median([r.frame_ms_p95 for r in runs]),
        stage_ms=stage,
        vram_peak_mb=_opt_max([r.vram_peak_mb for r in runs]),
        vram_added_mb=_opt_max([_added(r) for r in runs]),
        power_w=_opt_median([r.power_w_mean for r in runs]),
        temp_c_max=_opt_max([r.temp_c_max for r in runs]),
        throttled=any(throttle) if throttle else None,
        fallbacks=sorted({f for r in runs for f in r.fallbacks}),
        mode=mode,
        gap_pct=gap,
    )


def _clean(runs: list[RunResult]) -> tuple[list[RunResult], int]:
    """Drop runs flagged ``contended`` (GPU shared with other applications) if clean runs exist."""
    clean = [r for r in runs if not r.notes.get("contended")]
    if not clean:
        return runs, 0
    return clean, len(runs) - len(clean)


def summarize_all(runs: list[RunResult]) -> list[ConfigSummary]:
    """Summaries of every configuration, sorted by key.

    Runs flagged ``contended`` are excluded from a configuration's statistics when it has
    at least one clean run; the number excluded is reported, never hidden.
    """
    out = []
    for key, group in group_runs(runs).items():
        kept, dropped = _clean(group)
        summary = summarize_config(key, kept)
        summary.contended_excluded = dropped
        out.append(summary)
    return out


def _fmt(value: float | int | None, spec: str = ".1f") -> str:
    return NOT_MEASURED if value is None else format(value, spec)


def _yes_no(value: bool | None) -> str:
    return NOT_MEASURED if value is None else ("yes" if value else "no")


def _runs(s: ConfigSummary) -> str:
    return f"{s.runs} (+{s.contended_excluded} contended)" if s.contended_excluded else str(s.runs)


def _vram(s: ConfigSummary) -> str:
    if s.vram_peak_mb is None:
        return NOT_MEASURED
    if s.vram_added_mb is None:
        return str(s.vram_peak_mb)
    return f"{s.vram_peak_mb} ({s.vram_added_mb})"


def throughput_table(summaries: list[ConfigSummary]) -> str:
    """GitHub-flavoured Markdown table of throughput and hardware figures."""
    head = (
        "| Pipeline | Model | Preset | Clip | In codec | Runs | FPS median (95% CI) | CV | "
        "p95 frame ms | Peak VRAM MB (added by run) | Power W | Max temp C | Throttled |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    rows = []
    for s in summaries:
        pid, model, preset, clip, icodec, _ocodec, _prec = s.key
        rows.append(
            f"| {pid} | {model} | {preset} | {clip} | {icodec} | {_runs(s)} | "
            f"{s.fps.median:.1f} ({s.fps.ci_low:.1f}-{s.fps.ci_high:.1f}) | {100 * s.fps.cv:.1f}% | "
            f"{s.p95_ms:.1f} | {_vram(s)} | {_fmt(s.power_w)} | "
            f"{_fmt(s.temp_c_max, 'd')} | {_yes_no(s.throttled)} |"
        )
    return "\n".join([head, *rows])


def stage_table(summaries: list[ConfigSummary]) -> str:
    """Per-stage milliseconds per frame (median across runs) and the sequential gap."""
    head = (
        "| Pipeline | Model | Preset | Clip | "
        + " | ".join(f"{s} ms" for s in STAGES)
        + " | Stage sum vs frame time |\n|"
        + "---|" * (5 + len(STAGES))
    )
    rows = []
    for s in summaries:
        pid, model, preset, clip, *_ = s.key
        gap = "n/a (overlapped)" if s.gap_pct is None else f"{s.gap_pct:+.1f}%"
        cells = " | ".join(f"{s.stage_ms[g]:.2f}" for g in STAGES)
        rows.append(f"| {pid} | {model} | {preset} | {clip} | {cells} | {gap} |")
    return "\n".join([head, *rows])


def fallback_notes(summaries: list[ConfigSummary]) -> str:
    """Bullet list of fallbacks recorded in the runs (empty string if none)."""
    lines = [f"- Pipeline {s.key[0]} / {s.key[1]}: {f}" for s in summaries for f in s.fallbacks]
    return "\n".join(lines)
