"""fetch_weights through a file:// URL (no network), and ONNX export when onnx is installed."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from vidpipe.models import build_model
from vidpipe.models.weights import WeightsSpec, fetch_weights


def _spec(src: Path, sha: str) -> WeightsSpec:
    return WeightsSpec("w", src.as_uri(), sha, "w.pth")


def test_fetch_verifies_and_renames(tmp_path: Path) -> None:
    src = tmp_path / "remote.bin"
    src.write_bytes(b"weights-bytes")
    good = hashlib.sha256(b"weights-bytes").hexdigest()
    path = fetch_weights(tmp_path / "dl", _spec(src, good))
    assert path.read_bytes() == b"weights-bytes" and not list((tmp_path / "dl").glob("*.part"))


def test_fetch_mismatch_deletes_the_download(tmp_path: Path) -> None:
    src = tmp_path / "remote.bin"
    src.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match the pinned"):
        fetch_weights(tmp_path / "dl", _spec(src, "0" * 64))
    assert list((tmp_path / "dl").iterdir()) == []  # nothing left behind to be trusted


def test_fetch_unpinned_downloads_but_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    src = tmp_path / "remote.bin"
    src.write_bytes(b"x")
    with caplog.at_level("WARNING"):
        path = fetch_weights(tmp_path / "dl", _spec(src, ""))
    assert path.is_file() and "not pinned yet" in caplog.text


def test_build_model_uses_pinned_real_weights_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from vidpipe.models import weights as w
    from vidpipe.models.srvgg import seeded_random_srvgg

    ref = seeded_random_srvgg(7)
    f = tmp_path / "real.pth"
    torch.save({"params_ema": ref.state_dict()}, f)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    monkeypatch.setattr(
        w, "weights_spec", lambda manifest=None: WeightsSpec("n", "u", sha, "real.pth")
    )
    model, notes = build_model("srvgg_x4", weights_dir=tmp_path)
    assert notes == []  # real weights: no fallback recorded
    x = torch.rand(1, 3, 8, 8)
    with torch.inference_mode():
        assert torch.equal(model(x), ref(x))


def test_onnx_export_and_verify_at_other_shapes(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from vidpipe.models.export import export_onnx, operator_list, verify_onnx
    from vidpipe.models.srvgg import seeded_random_srvgg

    model = seeded_random_srvgg(0)
    path = export_onnx(model, tmp_path / "m.onnx", 16, 16)
    assert operator_list(path)  # non-empty graph
    assert verify_onnx(model, path, [(24, 40), (32, 32)]) < 1e-4
