"""Command-line interface: ``vidpipe doctor | assets | export | run | bench | report | trace``.

Heavy dependencies are imported inside commands, so ``vidpipe --help`` and
``vidpipe doctor`` work with only typer installed. Expected errors print their cause
and fix and exit non-zero; unexpected ones show a traceback with ``-v``.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from vidpipe.pipeline.build import JobSpec

app = typer.Typer(help="GPU video inference pipeline and benchmark.", no_args_is_help=True)
assets_app = typer.Typer(help="Test clips and pinned downloads.", no_args_is_help=True)
app.add_typer(assets_app, name="assets")
log = logging.getLogger("vidpipe.cli")

VERBOSE = False
EXPECTED_ERRORS = (FileNotFoundError, ValueError, RuntimeError, TypeError, ImportError)


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    """Global options."""
    global VERBOSE
    from vidpipe.logging_setup import setup_logging

    VERBOSE = verbose
    setup_logging(verbose)


def fail(exc: BaseException) -> typer.Exit:
    """Print an expected error (cause + fix) and return an Exit(1) to raise."""
    if VERBOSE:
        log.exception("failed")
    typer.echo(f"error: {exc}", err=True)
    return typer.Exit(1)


@app.command()
def doctor(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Test this machine: GPU, drivers, codecs, libraries. Exit 1 if a required check fails."""
    from vidpipe.doctor.checks import default_checks
    from vidpipe.doctor.core import format_table, overall_ok, run_checks

    results = run_checks(default_checks())
    if as_json:
        typer.echo(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        typer.echo(format_table(results))
    raise typer.Exit(0 if overall_ok(results) else 1)


@assets_app.command("make")
def assets_make(
    presets: Annotated[str, typer.Option(help="Comma-separated presets.")] = "p540,p720,p1080",
    force: Annotated[bool, typer.Option(help="Regenerate existing clips.")] = False,
    seconds: Annotated[int, typer.Option(help="Clip length in seconds.")] = 20,
) -> None:
    """Generate the synthetic test clips and record them in assets/manifest.toml."""
    from vidpipe.assets import make_clips
    from vidpipe.config import default_clip_dir

    try:
        records = make_clips(default_clip_dir(), presets.split(","), seconds=seconds, force=force)
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc
    typer.echo(f"generated {len(records)} clip(s) in {default_clip_dir()}")


@assets_app.command("fetch")
def assets_fetch() -> None:
    """Download the public super-resolution weights (anonymous) and show their SHA-256."""
    from vidpipe.models.weights import fetch_weights, sha256_file

    try:
        path = fetch_weights()
    except (*EXPECTED_ERRORS, OSError) as exc:
        raise fail(exc) from exc
    typer.echo(f"{path}\nsha256 {sha256_file(path)}\nPin this value in assets/manifest.toml.")


@assets_app.command("verify")
def assets_verify() -> None:
    """Check every generated clip against its manifest hash."""
    from vidpipe.assets import load_manifest, verify_clip
    from vidpipe.config import default_clip_dir

    clips = load_manifest().get("clips", {})
    bad = [n for n in clips if not verify_clip(default_clip_dir() / n)]
    typer.echo(f"{len(clips) - len(bad)}/{len(clips)} clips verified")
    for n in bad:
        typer.echo(f"  MISMATCH or missing: {n}", err=True)
    raise typer.Exit(1 if bad else 0)


@app.command()
def export(
    model: Annotated[str, typer.Option(help="identity or srvgg_x4.")] = "srvgg_x4",
    height: Annotated[int, typer.Option(help="Example input height.")] = 540,
    width: Annotated[int, typer.Option(help="Example input width.")] = 960,
    out: Annotated[Path, typer.Option(help="Output .onnx path.")] = Path(
        "artifacts/models/model.onnx"
    ),
) -> None:
    """Export a model to ONNX with dynamic height and width."""
    from vidpipe.models import build_model
    from vidpipe.models.export import export_onnx

    try:
        net, notes = build_model(model)
        for n in notes:
            typer.echo(f"note: {n}")
        typer.echo(str(export_onnx(net, out, height, width)))
    except (*EXPECTED_ERRORS, OSError) as exc:
        raise fail(exc) from exc


def _prepare_cuda() -> None:
    """Apply the CUDA sync mode (blocking by default) before any CUDA context exists."""
    from vidpipe.cuda_setup import apply_sync_mode

    log.info("CUDA sync mode: %s", apply_sync_mode())


def _run_one(
    pipeline: str,
    model: str,
    source: Path,
    output: Path,
    max_frames: int | None,
    trace: Path | None,
    chunk_frames: int | None = None,
) -> None:
    from vidpipe.config import load_pipeline_config
    from vidpipe.pipeline.build import JobSpec, run_job
    from vidpipe.pipeline.overlap import install_sigint_handler

    _prepare_cuda()
    spec = JobSpec(
        load_pipeline_config(pipeline),
        model,
        source,
        output,
        max_frames=max_frames,
        trace_path=trace,
    )
    cancel = threading.Event()
    with install_sigint_handler(cancel):
        if chunk_frames:
            _run_chunks(spec, chunk_frames, cancel)
            return
        res = run_job(spec, cancel)
    fps = res.stats.frames_out / res.stats.wall_s if res.stats.wall_s else 0.0
    typer.echo(
        f"{res.stats.frames_out} frames in {res.stats.wall_s:.2f}s ({fps:.1f} fps, includes startup "
        f"work); cancelled={res.stats.cancelled}; peak torch VRAM {res.torch_peak_mb:.0f} MB -> {output}"
    )
    for f in res.fallbacks:
        typer.echo(f"fallback: {f}")
    if trace is not None:
        typer.echo(f"trace: {trace} (open at https://ui.perfetto.dev)")


def _run_chunks(spec: "JobSpec", chunk_frames: int, cancel: threading.Event) -> None:  # noqa: UP037
    from vidpipe.io.mux import concat_chunks
    from vidpipe.pipeline.chunked import keyframe_indices, make_chunk_runner, run_chunked

    keys, total = keyframe_indices(spec.input_path)
    work = spec.output_path.parent / f"{spec.output_path.stem}.chunks"
    done = run_chunked(
        spec.input_path,
        spec.output_path,
        work,
        chunk_frames,
        keys,
        total,
        make_chunk_runner(spec, cancel),
        concat_chunks,
        {"pipeline": spec.pipeline.id, "model": spec.model},
    )
    typer.echo(f"processed {len(done)} chunk(s) this run -> {spec.output_path}")


@app.command()
def run(
    pipeline: Annotated[str, typer.Option("--pipeline", "-p", help="Variant id A-E.")],
    model: Annotated[str, typer.Option("--model", "-m")],
    input: Annotated[Path, typer.Option("--input", "-i", help="Input video.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output video.")],
    max_frames: Annotated[int | None, typer.Option(help="Stop after N frames.")] = None,
    trace: Annotated[Path | None, typer.Option(help="Write a Chrome trace JSON here.")] = None,
    chunk_frames: Annotated[
        int | None, typer.Option(help="Process in resumable chunks of about N frames.")
    ] = None,
) -> None:
    """Run one pipeline on one video. Ctrl-C finishes in-flight frames and closes the file."""
    try:
        _run_one(pipeline, model, input, output, max_frames, trace, chunk_frames)
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc


@app.command("trace")
def trace_cmd(
    pipeline: Annotated[str, typer.Option("--pipeline", "-p")],
    model: Annotated[str, typer.Option("--model", "-m")],
    input: Annotated[Path, typer.Option("--input", "-i")],
    out: Annotated[Path, typer.Option(help="Trace JSON path.")] = Path(
        "artifacts/traces/trace.json"
    ),
    frames: Annotated[int, typer.Option(help="Frames to trace.")] = 120,
) -> None:
    """Run a short traced job and print how to open the trace in Perfetto."""
    try:
        _run_one(pipeline, model, input, out.with_suffix(".mp4"), frames, out)
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc


@app.command()
def bench(
    matrix: Annotated[str, typer.Option(help="Matrix name or YAML path.")] = "default",
    pipelines: Annotated[str | None, typer.Option(help="Comma-separated ids, e.g. A,B.")] = None,
    models: Annotated[str | None, typer.Option(help="Comma-separated models.")] = None,
    runs: Annotated[int | None, typer.Option(help="Override runs per configuration.")] = None,
    cooldown: Annotated[float, typer.Option(help="Seconds between runs.")] = 20.0,
    in_process: Annotated[
        bool, typer.Option(help="Run every job in this process instead of a fresh worker.")
    ] = False,
) -> None:
    """Run the benchmark matrix (interleaved) and write a results JSON into results/.

    By default every run executes in a fresh worker process and waits for an idle GPU first;
    runs that shared the GPU with other applications are flagged ``contended``.
    """
    from vidpipe.bench.harness import Harness
    from vidpipe.bench.matrix import expand, load_matrix
    from vidpipe.config import artifacts_dir, default_clip_dir, repo_root
    from vidpipe.obs.env import capture_environment
    from vidpipe.obs.nvml import NvmlSampler
    from vidpipe.obs.power import on_mains_power
    from vidpipe.pipeline.build import run_job

    try:
        if on_mains_power() is False:
            raise RuntimeError("running on battery; plug in the charger before benchmarking.")
        from vidpipe.bench.isolation import run_job_isolated
        from vidpipe.obs.nvml import wait_for_idle

        if in_process:
            _prepare_cuda()
        m = load_matrix(matrix)
        configs = expand(
            m, pipelines.split(",") if pipelines else None, models.split(",") if models else None
        )
        harness = Harness(
            run_job=run_job if in_process else run_job_isolated,
            sampler_factory=NvmlSampler,
            environment_fn=capture_environment,
            clip_dir=default_clip_dir(),
            out_dir=repo_root() / "results",
            work_dir=artifacts_dir() / "bench",
            cooldown_s=cooldown,
            between_runs_hook=_free_gpu_memory if in_process else None,
            idle_check=wait_for_idle,
        )
        from vidpipe.obs.power import keep_awake

        with keep_awake():
            typer.echo(str(harness.run(m, configs, runs)))
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc


def _free_gpu_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.command("bench-model")
def bench_model(
    model: Annotated[str, typer.Option(help="identity or srvgg_x4.")] = "srvgg_x4",
    preset: Annotated[str, typer.Option(help="p540, p720 or p1080.")] = "p540",
    precision: Annotated[str, typer.Option(help="fp16 or fp32.")] = "fp16",
    runners: Annotated[
        str, typer.Option(help="Comma-separated: torch,ort,ort_numpy,ort_trt,trt.")
    ] = "torch,ort,trt",
    runs: Annotated[int, typer.Option(help="Interleaved runs per runner.")] = 5,
    iters: Annotated[int, typer.Option(help="Timed inferences per run.")] = 200,
    batch: Annotated[int, typer.Option(help="Batch size (frames per inference).")] = 1,
    cooldown: Annotated[float, typer.Option(help="Seconds between runs.")] = 15.0,
) -> None:
    """Model-only ceiling FPS per runner (no I/O). Writes a results JSON into results/."""
    from vidpipe.bench.model_only import run_model_only
    from vidpipe.config import repo_root
    from vidpipe.obs.env import capture_environment
    from vidpipe.obs.nvml import NvmlSampler
    from vidpipe.obs.power import on_mains_power

    try:
        if on_mains_power() is False:
            raise RuntimeError("running on battery; plug in the charger before benchmarking.")
        _prepare_cuda()
        from vidpipe.obs.power import keep_awake

        with keep_awake():
            path = run_model_only(
                model, preset, precision, tuple(runners.split(",")), runs, iters,
                lambda: NvmlSampler(0.25), capture_environment, repo_root() / "results",
                cooldown_s=cooldown, batch=batch,
            )  # fmt: skip
        typer.echo(str(path))
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc


@app.command("int8")
def int8_cmd(
    keep_fp: Annotated[int, typer.Option(help="Most sensitive convs kept in float.")] = 3,
    calib_per_clip: Annotated[int, typer.Option(help="Calibration crops per clip.")] = 16,
    method: Annotated[str, typer.Option(help="minmax or percentile.")] = "minmax",
) -> None:
    """INT8 study: calibrate on the test clips, scan per-layer sensitivity, write Q/DQ models."""
    from vidpipe.config import artifacts_dir, clip_filename, default_clip_dir
    from vidpipe.models import build_model
    from vidpipe.models.int8 import run_study

    try:
        _prepare_cuda()
        model, notes = build_model("srvgg_x4")
        for n in notes:
            typer.echo(f"note: {n}")
        clips = [
            default_clip_dir() / clip_filename(c, "p540", "h264")
            for c in ("testsrc2", "mandelbrot", "smptehdbars")
        ]
        study = run_study(
            model, clips, artifacts_dir() / "int8", keep_fp, calib_per_clip, method=method
        )
    except (*EXPECTED_ERRORS, OSError) as exc:
        raise fail(exc) from exc
    typer.echo(
        f"full INT8 PSNR {study.psnr_full_db:.2f} dB; mixed (kept {study.kept_fp}) {study.psnr_mixed_db:.2f} dB"
    )
    typer.echo(f"report: {artifacts_dir() / 'int8'} (int8_study_{method}_keep{keep_fp}.json)")


@app.command("bench-worker", hidden=True)
def bench_worker(spec_path: Path, result_path: Path) -> None:
    """Internal: run one benchmark job in this (fresh) process; used by `bench`."""
    from vidpipe.bench.isolation import worker_main

    worker_main(spec_path, result_path)


@app.command()
def report() -> None:
    """Regenerate the README results block (and charts) from results/*.json."""
    from vidpipe.config import repo_root
    from vidpipe.report.readme import update_readme

    root = repo_root()
    try:
        changed = update_readme(root / "README.md", root / "results", root / "docs" / "img")
    except EXPECTED_ERRORS as exc:
        raise fail(exc) from exc
    typer.echo("README results updated" if changed else "README results already up to date")


if __name__ == "__main__":  # pragma: no cover
    app()
    sys.exit(0)
