"""Weight files: manifest lookup, checksum, anonymous fetch, safe loading.

Only the public Real-ESRGAN ``realesr-general-x4v3.pth`` (BSD-3-Clause) is used.
No login is needed. The file is pinned by SHA-256 in ``assets/manifest.toml``;
a file whose hash does not match is never loaded. While the hash is still
unpinned (empty), ``fetch_weights`` downloads but only *reports* the hash, and
``build_model`` falls back to seeded random weights, recorded as a fallback.

Device: CPU. Ownership: returned state dicts are owned by the caller.
"""

from __future__ import annotations

import hashlib
import logging
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidpipe.config import artifacts_dir, repo_root

log = logging.getLogger(__name__)

WEIGHTS_NAME = "realesr-general-x4v3"
DEFAULT_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
)
DOWNLOAD_TIMEOUT_S = 120
_CHUNK = 1 << 20


@dataclass(frozen=True)
class WeightsSpec:
    """Manifest entry of a weight file. ``sha256`` is empty while unpinned."""

    name: str
    url: str
    sha256: str
    filename: str


def default_weights_dir() -> Path:
    """Where weights are stored (git-ignored)."""
    return artifacts_dir() / "weights"


def manifest_path() -> Path:
    """Location of ``assets/manifest.toml``."""
    return repo_root() / "assets" / "manifest.toml"


def weights_spec(manifest: Path | None = None) -> WeightsSpec:
    """Read the weights entry from the manifest, falling back to built-in defaults."""
    path = manifest or manifest_path()
    entry: dict[str, Any] = {}
    if path.is_file():
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        entry = data.get("weights", {}).get(WEIGHTS_NAME, {})
    return WeightsSpec(
        name=WEIGHTS_NAME,
        url=str(entry.get("url", DEFAULT_URL)),
        sha256=str(entry.get("sha256", "")).lower(),
        filename=str(entry.get("filename", f"{WEIGHTS_NAME}.pth")),
    )


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_weights(dest_dir: Path | None = None, spec: WeightsSpec | None = None) -> Path:
    """Download the weights anonymously to ``dest_dir`` and return the path.

    The download goes to a ``.part`` file and is renamed only when complete, so
    an interrupted download can never be mistaken for a good file. If the
    manifest hash is pinned and does not match, the file is deleted and
    ``ValueError`` is raised. If it is unpinned, the computed hash is logged so
    it can be pinned after inspection.
    """
    spec = spec or weights_spec()
    folder = dest_dir or default_weights_dir()
    folder.mkdir(parents=True, exist_ok=True)
    final, part = folder / spec.filename, folder / (spec.filename + ".part")
    log.info("downloading %s", spec.url)
    with (
        urllib.request.urlopen(spec.url, timeout=DOWNLOAD_TIMEOUT_S) as resp,
        part.open("wb") as out,
    ):
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
    digest = sha256_file(part)
    if spec.sha256 and digest != spec.sha256:
        part.unlink()
        raise ValueError(
            f"downloaded weights hash {digest} does not match the pinned {spec.sha256}. "
            "The file was deleted. Check the URL, or re-pin deliberately in assets/manifest.toml."
        )
    part.replace(final)
    if not spec.sha256:
        log.warning("weights are not pinned yet; sha256 of this download is %s", digest)
    return final


def load_srvgg_weights(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Load a state dict from ``path`` after verifying its checksum.

    Accepts the ``params_ema``, ``params`` or plain state-dict layouts. Uses
    ``torch.load(weights_only=True)`` so a malicious pickle cannot execute code.
    """
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"weights file {path} not found. Run `vidpipe assets fetch`.")
    if not expected_sha256:
        raise ValueError("refusing to load weights with no pinned SHA-256 in the manifest.")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(
            f"{path} has sha256 {digest}, expected {expected_sha256}. "
            "Delete it and run `vidpipe assets fetch`."
        )
    raw = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if isinstance(raw, dict) and key in raw:
            return dict(raw[key])
    return dict(raw)
