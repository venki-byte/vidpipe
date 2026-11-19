"""The real, pinned Real-ESRGAN weights reproduce a stored output hash on a fixed input.

Skipped when the weights file has not been fetched (CI has no weights).
"""

from __future__ import annotations

import hashlib

import pytest
import torch

from vidpipe.models import build_model
from vidpipe.models.weights import default_weights_dir, weights_spec

pytestmark = pytest.mark.skipif(
    not (default_weights_dir() / weights_spec().filename).is_file(),
    reason="weights not fetched; run `vidpipe assets fetch`",
)

# CPU, FP32, torch 2.14.1; output quantised to 1/1000 so the hash survives tiny float noise.
EXPECTED_HASH = "002d92f47d2d3953f384bf41d97314c2eee52696df68925934996bfcb09b5714"


def _fixed_input() -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.rand(1, 3, 24, 32, generator=g)


def test_real_weights_load_without_fallback() -> None:
    _, notes = build_model("srvgg_x4")
    assert notes == []


def test_real_model_output_hash_is_stable() -> None:
    model, _ = build_model("srvgg_x4")
    with torch.inference_mode():
        y = model(_fixed_input())
    assert y.shape == (1, 3, 96, 128)
    q = (y.clamp(-4, 4) * 1e3).round().to(torch.int32).numpy().tobytes()
    assert hashlib.sha256(q).hexdigest() == EXPECTED_HASH


def test_real_model_is_a_sensible_upscaler() -> None:
    model, _ = build_model("srvgg_x4")
    x = _fixed_input()
    smooth = torch.nn.functional.interpolate(
        torch.nn.functional.avg_pool2d(x, 4), size=(24, 32), mode="bilinear"
    )
    with torch.inference_mode():
        y = model(smooth)
    ref = torch.nn.functional.interpolate(smooth, scale_factor=4, mode="bilinear")
    assert torch.isfinite(y).all()
    assert float((y - ref).abs().mean()) < 0.05  # close to a plain upscale of a smooth image
