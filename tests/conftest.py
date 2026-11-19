"""Shared pytest configuration.

``gpu`` tests need the NVIDIA GPU of the development machine. On a machine
without CUDA (CI) they are skipped with an explicit reason even if someone
forgets ``-m "not gpu"``, so the CPU suite can never fail for lack of a GPU.
"""

from __future__ import annotations

import contextlib

import pytest

with contextlib.suppress(ImportError):
    # torch must be imported before PyNvVideoCodec: its bundled cudart64_12.dll otherwise wins
    import torch  # noqa: F401  (see docs/versions.md)


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``gpu``-marked tests when no CUDA device is available."""
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="needs an NVIDIA GPU with CUDA (not available here)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
