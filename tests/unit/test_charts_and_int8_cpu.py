"""CPU-testable parts of the chart rendering and the INT8 study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vidpipe.bench.schema import RunResult, StageMs
from vidpipe.report.tables import summarize_all


def _run(pid: str, fps: float, i: int) -> RunResult:
    return RunResult(
        pipeline=pid, model="identity", precision="fp16", preset="p1080", clip="c",
        input_codec="h264", output_codec="hevc", run_index=i, frames=100, fps=fps,
        frame_ms_p50=1000 / fps, frame_ms_p95=1100 / fps,
        stage_ms=StageMs(decode=1.0, to_rgb=2.0, infer=3.0, to_nv12=2.0, encode=1.0),
    )  # fmt: skip


def test_charts_are_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from vidpipe.report.charts import fps_chart, stacked_stage_chart

    summaries = summarize_all(
        [_run(p, f + i, i) for p, f in (("A", 2.0), ("D", 100.0)) for i in range(3)]
    )
    for path in (
        stacked_stage_chart(summaries, tmp_path / "s.png"),
        fps_chart(summaries, tmp_path / "f.png"),
    ):
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 5000


def test_readme_update_writes_charts_and_links_them(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from vidpipe.bench.schema import Environment, ResultsFile, write_results
    from vidpipe.report.readme import BEGIN, END, update_readme

    env = Environment(os="t", python="3.12", gpu="g", vram_mb=1, driver="d")
    runs = [_run("D", 100.0 + i, i) for i in range(3)]
    write_results(ResultsFile(created="c", git_commit="x", environment=env, runs=runs),
                  tmp_path / "results" / "20260101T000000Z-quick.json")  # fmt: skip
    readme = tmp_path / "README.md"
    readme.write_text(f"{BEGIN}\n{END}\n", encoding="utf-8")
    docs_img = tmp_path / "docs" / "img"
    assert update_readme(readme, tmp_path / "results", docs_img)
    assert (docs_img / "stages.png").is_file() and (docs_img / "fps.png").is_file()
    assert "docs/img/fps.png" in readme.read_text(encoding="utf-8")


def test_int8_graph_helpers_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from vidpipe.models.export import export_onnx
    from vidpipe.models.int8 import _Reader, conv_nodes
    from vidpipe.models.srvgg import SRVGGNetCompact

    model = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=2)
    onnx_path = export_onnx(model, tmp_path / "m.onnx", 16, 16)
    nodes = conv_nodes(onnx_path)
    assert len(nodes) == 4 and all("Conv" in n for n in nodes)  # first + 2 body + last
    reader = _Reader([np.zeros((1, 3, 8, 8), np.float32)] * 2)
    assert reader.get_next() is not None and reader.get_next() is not None
    assert reader.get_next() is None


def test_int8_quantize_writes_qdq_graph_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnx

    from vidpipe.models.export import export_onnx
    from vidpipe.models.int8 import quantize
    from vidpipe.models.srvgg import SRVGGNetCompact

    model = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=2)
    fp32 = export_onnx(model, tmp_path / "m.onnx", 16, 16)
    rng = np.random.default_rng(0)
    calib = [rng.random((1, 3, 16, 16), dtype=np.float32) for _ in range(4)]
    out = quantize(fp32, tmp_path / "q.onnx", calib, tmp_path / "c.cache", method="percentile")
    ops = [n.op_type for n in onnx.load(str(out)).graph.node]
    assert "QuantizeLinear" in ops and "DequantizeLinear" in ops
    # Biases stay float: TensorRT 11 rejects INT32 DequantizeLinear (ADR 0010).
    graph = onnx.load(str(out)).graph
    int32_inits = [i.name for i in graph.initializer if i.data_type == onnx.TensorProto.INT32]
    assert not int32_inits


def test_readme_sections_put_the_matrix_first_and_attach_charts_to_it(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from vidpipe.bench.schema import Environment, ResultsFile, write_results
    from vidpipe.report.readme import BEGIN, END, update_readme

    env = Environment(os="t", python="3.12", gpu="g", vram_mb=1, driver="d")
    matrix = [_run("D", 100.0 + i, i) for i in range(3)]
    model_only = [r.model_copy(update={"pipeline": "model:trt", "clip": "none"}) for r in matrix]
    res = tmp_path / "results"
    write_results(ResultsFile(created="c", git_commit="x", environment=env, runs=matrix),
                  res / "20260101T000000Z-quick.json")  # fmt: skip
    write_results(ResultsFile(created="c", git_commit="x", environment=env, runs=model_only),
                  res / "20260102T000000Z-model-only-x.json")  # fmt: skip
    readme = tmp_path / "README.md"
    readme.write_text(f"{BEGIN}\n{END}\n", encoding="utf-8")
    update_readme(readme, res, tmp_path / "docs" / "img")
    text = readme.read_text(encoding="utf-8")
    assert text.index("### quick") < text.index("### model-only-x")
    charts_at = text.index("docs/img/fps.png")
    assert text.index("### quick") < charts_at < text.index("### model-only-x")


def test_highlights_pick_slowest_and_fastest_pipeline_per_model(tmp_path: Path) -> None:
    from vidpipe.bench.schema import Environment, ResultsFile
    from vidpipe.report.readme import highlights

    env = Environment(os="t", python="3.12", gpu="g", vram_mb=1, driver="d")
    a = [_run("A", 2.0 + 0.1 * i, i) for i in range(3)]
    d = [_run("D", 100.0 + i, i) for i in range(3)]
    k = [_run("experiments/D_kernel", 300.0 + i, i) for i in range(3)]
    m = [r.model_copy(update={"pipeline": "model:trt", "clip": "none", "fps": 999.0}) for r in d]
    files = [
        (
            tmp_path / "1-quick.json",
            ResultsFile(created="c", git_commit="x", environment=env, runs=a + d),
        ),
        (
            tmp_path / "2-exp-color.json",
            ResultsFile(created="c", git_commit="x", environment=env, runs=k),
        ),
        (
            tmp_path / "3-model-only.json",
            ResultsFile(created="c", git_commit="x", environment=env, runs=m),
        ),
    ]
    text = highlights(files)
    assert "A: 2.1 (`1-quick.json`)" in text
    assert "experiments/D_kernel: 301.0 (`2-exp-color.json`)" in text
    assert "143.3x" in text and "999" not in text  # model-only files are not pipelines
