"""Model definitions and weights."""

from __future__ import annotations

import logging
from pathlib import Path

from torch import nn

log = logging.getLogger(__name__)

MODEL_NAMES = ("identity", "srvgg_x4")


def build_model(name: str, weights_dir: Path | None = None) -> tuple[nn.Module, list[str]]:
    """Build a model in eval mode. Returns ``(model, fallback_notes)``.

    ``identity`` needs nothing. ``srvgg_x4`` uses the pinned public weights when
    the file is present and verified; otherwise it uses seeded random weights and
    says so in the returned notes (never silently): the compute cost is identical,
    the picture is meaningless.
    """
    from vidpipe.models.identity import Identity
    from vidpipe.models.srvgg import GENERAL_X4V3, SRVGGNetCompact, seeded_random_srvgg
    from vidpipe.models.weights import default_weights_dir, load_srvgg_weights, weights_spec

    if name == "identity":
        return Identity().eval(), []
    if name != "srvgg_x4":
        raise ValueError(f"unknown model {name!r}. Choose one of {MODEL_NAMES}.")

    spec = weights_spec()
    path = (weights_dir or default_weights_dir()) / spec.filename
    if spec.sha256 and path.is_file():
        model = SRVGGNetCompact(**GENERAL_X4V3)  # type: ignore[arg-type]
        model.load_state_dict(load_srvgg_weights(path, spec.sha256))
        return model.eval(), []
    reason = "weights hash is not pinned" if not spec.sha256 else f"{path} is missing"
    note = f"srvgg_x4 uses seeded random weights ({reason}); output is not a real upscale"
    log.warning(note)
    return seeded_random_srvgg(), [note]
