"""Synthetic test clips and the asset manifest (``assets/manifest.toml``).

Clips come from FFmpeg's built-in sources (``testsrc2``, ``smptehdbars``,
``mandelbrot``) through PyAV's libavfilter graph, so no FFmpeg binary and no download
are needed. Each clip is H.264 8-bit and HEVC 8-bit, plus one HEVC 10-bit clip, tagged
BT.709 limited range, with a fixed key frame every ``GOP`` frames (chunk boundaries).

UNTESTED UNTIL PyAV IS INSTALLED: ``make_clips`` has never run. The manifest/TOML
helpers are unit-tested. Reproducibility note: the SHA-256 of a clip is stable only
for the same PyAV/FFmpeg build (the build versions are recorded per clip); the
generation parameters, not the hash, are the portable definition of a clip.
"""

from __future__ import annotations

import hashlib
import logging
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from vidpipe.config import PRESETS, clip_filename, repo_root

log = logging.getLogger(__name__)

SOURCES = ("testsrc2", "smptehdbars", "mandelbrot")
FPS = 30
SECONDS = 20
GOP = 30
TICKS_PER_FRAME = 512  # time base 1/15360 at 30 fps
TIME_BASE = Fraction(1, FPS * TICKS_PER_FRAME)
CRF = {"h264": 18, "hevc": 20}
TEN_BIT_CLIP = ("testsrc2", "p1080", "hevc", 10)


@dataclass(frozen=True)
class ClipRecord:
    """A generated clip: file name, hash and the parameters that define it."""

    filename: str
    sha256: str
    params: dict[str, Any]


def manifest_path() -> Path:
    """Location of ``assets/manifest.toml``."""
    return repo_root() / "assets" / "manifest.toml"


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def emit_toml(data: dict[str, dict[str, dict[str, Any]]], header: str = "") -> str:
    """Write a two-level ``{section: {name: {key: value}}}`` mapping as TOML.

    Python's stdlib only reads TOML; this covers exactly the manifest's shape.
    """
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    for section, entries in data.items():
        for name, table in entries.items():
            lines += ["", f"[{section}.{_toml_value(name)}]"]
            lines += [f"{k} = {_toml_value(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def load_manifest(path: Path | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Read the manifest (empty mapping if the file does not exist)."""
    p = path or manifest_path()
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


MANIFEST_HEADER = (
    "Pinned downloads and generated clips. Every file is identified by URL / parameters and SHA-256.\n"
    "Clip entries are written by `vidpipe assets make`."
)


def write_manifest(clips: Sequence[ClipRecord], path: Path | None = None) -> Path:
    """Merge ``clips`` into the manifest, preserving the weights table and other clips."""
    p = path or manifest_path()
    data = load_manifest(p)
    section = dict(data.get("clips", {}))
    for rec in clips:
        section[rec.filename] = {"sha256": rec.sha256, **rec.params}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if "weights" in data:
        out["weights"] = data["weights"]
    if section:
        out["clips"] = dict(sorted(section.items()))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(emit_toml(out, MANIFEST_HEADER), encoding="utf-8")
    return p


def verify_clip(path: Path, manifest: Path | None = None) -> bool:
    """True if ``path`` exists and its SHA-256 matches the manifest entry."""
    entry = load_manifest(manifest).get("clips", {}).get(path.name)
    if not entry or not path.is_file():
        return False
    return bool(sha256_file(path) == entry["sha256"])


def _ffmpeg_command(source: str, w: int, h: int, codec: str, bit_depth: int) -> str:
    lib = "libx265" if codec == "hevc" else "libx264"
    pix = "yuv420p" if bit_depth == 8 else "yuv420p10le"
    return (
        f"ffmpeg -f lavfi -i {source}=size={w}x{h}:rate={FPS} -t {SECONDS} -c:v {lib} -crf {CRF[codec]} "
        f"-pix_fmt {pix} -g {GOP} -colorspace bt709 -color_primaries bt709 -color_trc bt709 "
        f"-color_range tv out.mp4"
    )


def _filter_frames(source: str, w: int, h: int, pix_fmt: str, n: int) -> Any:
    """Yield ``n`` frames of an FFmpeg source filter converted to ``pix_fmt``."""
    import av

    graph = av.filter.Graph()
    src = graph.add(source, f"size={w}x{h}:rate={FPS}")
    fmt = graph.add("format", f"pix_fmts={pix_fmt}")
    sink = graph.add("buffersink")
    src.link_to(fmt)
    fmt.link_to(sink)
    graph.configure()
    for _ in range(n):
        yield sink.pull()


def make_clip(
    out_dir: Path, source: str, preset: str, codec: str, bit_depth: int = 8, seconds: int = SECONDS
) -> ClipRecord:
    """Generate one clip and return its record."""
    import av

    from vidpipe.io.encode import open_video_output

    w, h = PRESETS[preset]
    name = clip_filename(source, preset, codec, bit_depth)
    path = out_dir / name
    pix = "yuv420p" if bit_depth == 8 else "yuv420p10le"
    container, stream = open_video_output(
        path, w, h, Fraction(FPS), TIME_BASE, codec, None, CRF[codec], bit_depth,
        "bt709", "limited", gop=GOP,
    )  # fmt: skip
    try:
        for i, frame in enumerate(_filter_frames(source, w, h, pix, FPS * seconds)):
            frame.pts = i * TICKS_PER_FRAME
            frame.time_base = TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    params = {
        "source": source, "width": w, "height": h, "fps": FPS, "seconds": seconds,
        "codec": codec, "pix_fmt": pix, "crf": CRF[codec], "gop": GOP, "color": "bt709 limited",
        "pyav": av.__version__, "ffmpeg_command": _ffmpeg_command(source, w, h, codec, bit_depth),
    }  # fmt: skip
    return ClipRecord(name, sha256_file(path), params)


def make_clips(
    out_dir: Path,
    presets: Sequence[str] = tuple(PRESETS),
    sources: Sequence[str] = SOURCES,
    seconds: int = SECONDS,
    force: bool = False,
) -> list[ClipRecord]:
    """Generate all clips (skipping existing ones unless ``force``) and update the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p, c, 8) for p in presets for s in sources for c in ("h264", "hevc")]
    if TEN_BIT_CLIP[1] in presets and TEN_BIT_CLIP[0] in sources:
        jobs.append(TEN_BIT_CLIP)
    records: list[ClipRecord] = []
    for source, preset, codec, depth in jobs:
        path = out_dir / clip_filename(source, preset, codec, depth)
        if path.is_file() and not force:
            log.info("skip existing %s", path.name)
            continue
        log.info("generating %s", path.name)
        records.append(make_clip(out_dir, source, preset, codec, depth, seconds))
    if records:
        write_manifest(records)
    return records
