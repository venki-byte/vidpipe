"""SRVGGNetCompact: a small, purely convolutional 4x super-resolution network.

Attribution: the architecture is from Real-ESRGAN by Xintao Wang et al.
(https://github.com/xinntao/Real-ESRGAN, BSD-3-Clause), file
``realesrgan/archs/srvgg_arch.py``. It is re-implemented here so the repository
has no dependency on the ``realesrgan`` / ``basicsr`` packages. The attribute
names ``body`` and ``upsampler`` are kept identical to the original so that the
public ``realesr-general-x4v3.pth`` state dict loads without key remapping.

Shape of the computation (why it suits a 4 GB GPU): every convolution runs at
the *input* resolution with ``num_feat`` channels. The last convolution emits
``3 * upscale**2`` channels and a pixel-shuffle rearranges them into the
upscaled image. A nearest-neighbour upsample of the input is added as a
residual, so the network only has to learn the detail.

Input:  ``(N, 3, H, W)`` float, RGB in ``[0, 1]``, any device.
Output: ``(N, 3, H*upscale, W*upscale)``, same dtype and device. The output is
not clamped; values can slightly leave ``[0, 1]``.
Ownership: the output is a new tensor owned by the caller; the input is not
modified.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Configuration of the public realesr-general-x4v3 weights.
GENERAL_X4V3 = {"num_feat": 64, "num_conv": 32, "upscale": 4, "act_type": "prelu"}


def _activation(act_type: str, num_feat: int) -> nn.Module:
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "prelu":
        return nn.PReLU(num_parameters=num_feat)
    if act_type == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    raise ValueError(f"unknown act_type {act_type!r}. Use 'relu', 'prelu' or 'leakyrelu'.")


class SRVGGNetCompact(nn.Module):
    """Compact VGG-style super-resolution network (see the module docstring)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
        act_type: str = "prelu",
    ) -> None:
        super().__init__()
        if upscale < 1:
            raise ValueError(f"upscale must be >= 1, got {upscale}.")
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.upscale = upscale

        body: list[nn.Module] = [
            nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
            _activation(act_type, num_feat),
        ]
        for _ in range(num_conv):
            body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            body.append(_activation(act_type, num_feat))
        body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upscale ``x`` by ``self.upscale``."""
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


def seeded_random_srvgg(seed: int = 0) -> SRVGGNetCompact:
    """Build the general-x4v3 architecture with deterministic random weights.

    This is the documented fallback when the public weights cannot be
    downloaded. The output is not a meaningful image, but the compute cost is
    identical, so it is valid for performance measurement. Every result that
    uses it must say so in its ``fallbacks`` list.
    """
    generator = torch.Generator().manual_seed(seed)
    model = SRVGGNetCompact(**GENERAL_X4V3)  # type: ignore[arg-type]
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                # He initialisation keeps the activation scale roughly constant through
                # 33 layers, so activations stay finite in FP16 and are not all zero.
                fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                std = (2.0 / fan_in) ** 0.5
                module.weight.copy_(torch.randn(module.weight.shape, generator=generator) * std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.PReLU):
                module.weight.fill_(0.1)
        # Scale the last layer down so the residual output stays near the input range.
        last = model.body[-1]
        assert isinstance(last, nn.Conv2d)
        last.weight.mul_(0.1)
    model.eval()
    return model
