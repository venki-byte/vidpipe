"""Benchmark harness: runs the interleaved schedule and writes one results file.

Per run: start the telemetry sampler, run the job, stop the sampler, then compute
metrics from the frame-completion times with the first ``warmup_frames`` discarded.
A run that raises is recorded in ``failures`` and never averaged in; it does not
stop the matrix. All collaborators are injected so the harness is testable
without a GPU.

``stage_ms`` basis: the executor snapshots cumulative stage time at every frame
completion, so ``stage_ms`` covers exactly the frames of the measured window (the same
intervals FPS is computed from), excluding warm-up and the encoder's end-of-stream flush
(``notes["stage_ms_basis"] = "measured_window"``). In overlapped mode stage times are
per-thread busy time and do not add up to the frame time; ``queue_wait`` is the total
time threads spent blocked on queues divided by frames, also not additive.
``notes["vram_baseline_mb"]`` is device memory in use when the run started, so the
memory a run itself added is ``vram_peak_mb - vram_baseline_mb``.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from vidpipe import cuda_setup
from vidpipe.bench.matrix import MatrixConfig, RunSpec, schedule
from vidpipe.bench.schema import (
    Environment,
    Quality,
    ResultsFile,
    RunResult,
    StageMs,
    git_commit,
    now_iso,
    write_results,
)
from vidpipe.bench.stats import frame_time_stats
from vidpipe.config import clip_filename, load_pipeline_config
from vidpipe.obs.nvml import throttle_names

log = logging.getLogger(__name__)

STAGE_GROUPS = ("decode", "to_rgb", "infer", "to_nv12", "encode", "queue_wait")
STALL_GAP_S = 5.0  # a gap between two frames this long means the run was interrupted
VRAM_PRESSURE_FRACTION = 0.95  # device memory in use, as a fraction of the card, that pages
STAGE_MS_BASIS = "measured_window"
STAGE_MS_BASIS_FALLBACK = "all_frames_including_warmup"


def stage_ms_measured(stats: Any, warmup: int) -> tuple[dict[str, float], str]:
    """Per-frame stage time over the measured window, and the basis used.

    Uses the cumulative snapshots between completion ``warmup`` and the last completion,
    i.e. the same ``n - 1`` intervals the FPS figure is computed from. Falls back to
    totals divided by all frames (and says so) when snapshots are unavailable.
    """
    cum = getattr(stats, "group_cumulative", None) or []
    completed = len(stats.completions)
    if len(cum) == completed and completed - warmup >= 2:
        first, last = cum[warmup], cum[-1]
        intervals = completed - warmup - 1
        stage = {
            g: 1000.0 * (last.get(g, 0.0) - first.get(g, 0.0)) / intervals
            for g in STAGE_GROUPS
            if g != "queue_wait"
        }
        stage["queue_wait"] = 1000.0 * stats.group_s.get("queue_wait", 0.0) / max(completed, 1)
        return stage, STAGE_MS_BASIS
    n = max(stats.frames_out, 1)
    return {
        g: 1000.0 * stats.group_s.get(g, 0.0) / n for g in STAGE_GROUPS
    }, STAGE_MS_BASIS_FALLBACK


def vram_baseline(tel: Any) -> int | None:
    """Device memory in use at the first telemetry sample (before the run allocated)."""
    series = getattr(tel, "series", None) or {}
    values = series.get("mem_used_mb") or []
    return int(values[0]) if values else None


class Sampler(Protocol):
    """Telemetry sampler (``vidpipe.obs.nvml.NvmlSampler``)."""

    def start(self) -> None:
        """Begin sampling."""

    def stop(self) -> Any:
        """Stop and return a ``Telemetry``."""


QualityFn = Callable[[Path, Path], float | None]


class Harness:
    """Runs a matrix. See the module docstring."""

    def __init__(
        self,
        run_job: Callable[..., Any],
        sampler_factory: Callable[[], Sampler],
        environment_fn: Callable[[], Environment],
        clip_dir: Path,
        out_dir: Path,
        work_dir: Path,
        cooldown_s: float = 20.0,
        between_runs_hook: Callable[[], None] | None = None,
        quality_fn: QualityFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        job_spec_cls: Any = None,
        idle_check: Callable[[], Any] | None = None,
    ) -> None:
        self.run_job, self.sampler_factory = run_job, sampler_factory
        self.environment_fn = environment_fn
        self.clip_dir, self.out_dir, self.work_dir = clip_dir, out_dir, work_dir
        self.cooldown_s, self.hook = cooldown_s, between_runs_hook
        self.quality_fn, self.sleep = quality_fn, sleep
        self.job_spec_cls = job_spec_cls
        self.idle_check = idle_check

    def input_path(self, spec: RunSpec) -> Path:
        """Path of the clip a configuration reads."""
        return self.clip_dir / clip_filename(spec.clip, spec.preset, spec.input_codec)

    def check_inputs(self, configs: list[RunSpec]) -> None:
        """Fail early, naming the fix, if any input clip is missing."""
        missing = sorted(
            {str(self.input_path(c)) for c in configs if not self.input_path(c).is_file()}
        )
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} input clip(s) missing, first: {missing[0]}. "
                "Generate them with `vidpipe assets make`."
            )

    def _spec(self, cfg: RunSpec, index: int, matrix: MatrixConfig) -> Any:
        cls = self.job_spec_cls
        if cls is None:
            from vidpipe.pipeline.build import JobSpec as cls
        out = self.work_dir / f"{cfg.label()}_r{index}.mp4"
        return cls(
            pipeline=load_pipeline_config(cfg.pipeline),
            model=cfg.model,
            input_path=self.input_path(cfg),
            output_path=out,
            warmup_frames=matrix.warmup_frames,
            max_frames=matrix.warmup_frames + matrix.measured_frames,
        )

    def _result(
        self, cfg: RunSpec, index: int, matrix: MatrixConfig, spec: Any, job: Any, tel: Any
    ) -> RunResult:
        stats = job.stats
        warm = matrix.warmup_frames
        times = [t for _, t in stats.completions[warm:]]
        if len(times) < 2:
            raise ValueError(
                f"only {len(times)} measured frames after {warm} warm-up frames; "
                "the clip is too short for this matrix."
            )
        fps, p50, p95 = frame_time_stats(times)
        longest_gap = max(b - a for a, b in itertools.pairwise(times))
        stage, basis = stage_ms_measured(stats, warm)
        quality = Quality()
        if self.quality_fn is not None:
            psnr = self.quality_fn(spec.input_path, spec.output_path)
            quality = Quality(psnr_vs_reference_db=psnr)
        return RunResult(
            pipeline=cfg.pipeline,
            model=cfg.model,
            precision=spec.pipeline.precision,
            preset=cfg.preset,
            clip=cfg.clip,
            input_codec=cfg.input_codec,
            output_codec=cfg.output_codec,
            run_index=index,
            frames=len(times),
            warmup_frames=warm,
            fps=fps,
            frame_ms_p50=p50,
            frame_ms_p95=p95,
            wall_s=stats.wall_s,
            stage_ms=StageMs(**stage),
            vram_peak_mb=tel.mem_used_max_mb,
            torch_peak_mb=int(job.torch_peak_mb) if job.torch_peak_mb is not None else None,
            power_w_mean=tel.power_w_mean,
            temp_c_max=tel.temp_c_max,
            gpu_util_mean=tel.gpu_util_mean,
            dec_util_mean=tel.dec_util_mean,
            enc_util_mean=tel.enc_util_mean,
            throttled=tel.throttled,
            fallbacks=list(job.fallbacks),
            quality=quality,
            notes={
                "stage_ms_basis": basis,
                "longest_frame_gap_s": round(longest_gap, 3),
                "stalled": longest_gap > STALL_GAP_S,
                "vram_baseline_mb": vram_baseline(tel),
                "mode": stats.mode,
                "sync_mode": getattr(job, "notes", {}).get("sync_mode") or cuda_setup.APPLIED_MODE,
                "throttle_reasons": throttle_names(getattr(tel, "throttle_bits", 0)),
            },
        )

    def _note_contention(self, result: RunResult, idle: Any, card_mb: int | None) -> None:
        """Record the GPU state before the run and flag runs that shared the GPU.

        Measured on this laptop: memory merely *held* by other applications (2 GB by a
        browser) did not change throughput, while their *activity* halved it. A run is
        therefore ``contended`` if the GPU was not idle before it started, if device
        memory reached ``VRAM_PRESSURE_FRACTION`` of the card during the run (WDDM then
        pages to system memory), or if two consecutive frames were more than
        ``STALL_GAP_S`` apart (the machine slept or was otherwise interrupted). Activity that starts mid-run cannot be attributed; the
        pre-run check, interleaving and medians limit its effect.
        """
        if idle is None:
            if result.notes.get("stalled"):
                result.notes["contended"] = True
            return
        result.notes["pre_run_gpu_util"] = float(idle.gpu_util)
        result.notes["pre_run_vram_mb"] = float(idle.mem_used_mb)
        result.notes["idle_wait_s"] = float(idle.waited_s)
        pressure = (
            card_mb is not None
            and result.vram_peak_mb is not None
            and result.vram_peak_mb >= VRAM_PRESSURE_FRACTION * card_mb
        )
        result.notes["vram_pressure"] = bool(pressure)
        stalled = bool(result.notes.get("stalled"))
        result.notes["contended"] = bool(not idle.idle or pressure or stalled)

    def run(self, matrix: MatrixConfig, configs: list[RunSpec], runs: int | None = None) -> Path:
        """Run the interleaved schedule and write the results file; return its path."""
        self.check_inputs(configs)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        environment = self.environment_fn()
        card_mb = environment.vram_mb or None
        results: list[RunResult] = []
        failures: list[dict[str, str]] = []
        plan = schedule(configs, runs or matrix.runs)
        for step, (cfg, index) in enumerate(plan):
            log.info("run %d/%d: %s #%d", step + 1, len(plan), cfg.label(), index)
            if self.hook is not None:
                self.hook()
            if step and self.cooldown_s:
                self.sleep(self.cooldown_s)
            idle = self.idle_check() if self.idle_check is not None else None
            sampler = self.sampler_factory()
            spec = self._spec(cfg, index, matrix)
            sampler.start()
            try:
                job = self.run_job(spec)
            except Exception as exc:
                sampler.stop()
                log.exception("run failed: %s #%d", cfg.label(), index)
                failures.append(
                    {
                        "config": cfg.label(),
                        "run": str(index),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            tel = sampler.stop()
            try:
                result = self._result(cfg, index, matrix, spec, job, tel)
                self._note_contention(result, idle, card_mb)
                results.append(result)
            except Exception as exc:
                failures.append(
                    {
                        "config": cfg.label(),
                        "run": str(index),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        file = ResultsFile(
            created=now_iso(),
            git_commit=git_commit(),
            command=f"vidpipe bench --matrix {matrix.name}",
            environment=environment,
            runs=results,
            failures=failures,
        )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = write_results(file, self.out_dir / f"{stamp}-{matrix.name}.json")
        log.info("wrote %s (%d runs, %d failures)", path, len(results), len(failures))
        return path
