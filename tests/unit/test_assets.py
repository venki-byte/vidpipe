"""Manifest TOML emitter and helpers (pure); clip generation only when PyAV is installed."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from vidpipe.assets import (
    ClipRecord,
    emit_toml,
    load_manifest,
    sha256_file,
    verify_clip,
    write_manifest,
)

WEIGHTS = {"weights": {"w": {"url": "http://x/w.pth", "sha256": "", "license": "BSD"}}}


def test_emit_toml_round_trips_awkward_values() -> None:
    data = {"clips": {'a "b".mp4': {"s": 'say "hi" \\ ok', "n": 3, "f": 0.5, "b": True}}}
    parsed = tomllib.loads(emit_toml(data, "line1\n\nline3"))
    assert parsed == data
    with pytest.raises(TypeError, match="cannot write"):
        emit_toml({"clips": {"x": {"k": [1]}}})


def test_manifest_merge_preserves_weights_and_other_clips(tmp_path: Path) -> None:
    mf = tmp_path / "m.toml"
    mf.write_text(emit_toml(WEIGHTS), encoding="utf-8")
    write_manifest([ClipRecord("a.mp4", "aa", {"width": 960})], mf)
    write_manifest(
        [ClipRecord("b.mp4", "bb", {"width": 1280}), ClipRecord("a.mp4", "a2", {"width": 960})], mf
    )
    data = load_manifest(mf)
    assert data["weights"] == WEIGHTS["weights"]
    assert data["clips"]["a.mp4"]["sha256"] == "a2" and data["clips"]["b.mp4"]["width"] == 1280
    assert list(data["clips"]) == ["a.mp4", "b.mp4"]  # sorted, stable diffs


def test_verify_clip(tmp_path: Path) -> None:
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"data")
    mf = tmp_path / "m.toml"
    write_manifest([ClipRecord("c.mp4", sha256_file(clip), {})], mf)
    assert verify_clip(clip, mf)
    clip.write_bytes(b"changed")
    assert not verify_clip(clip, mf)
    assert not verify_clip(tmp_path / "other.mp4", mf)


def test_repository_manifest_has_the_weights_entry() -> None:
    w = load_manifest()["weights"]["realesr-general-x4v3"]
    assert w["url"].startswith("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/")
    assert w["license"] == "BSD-3-Clause"


def test_make_clip_with_pyav(tmp_path: Path) -> None:
    pytest.importorskip("av")
    from vidpipe.assets import make_clip

    rec = make_clip(tmp_path, "testsrc2", "p540", "h264", seconds=1)
    assert (tmp_path / rec.filename).is_file() and rec.params["gop"] == 30
