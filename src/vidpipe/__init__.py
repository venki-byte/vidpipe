"""vidpipe: a zero-copy GPU video inference pipeline and its benchmark.

Importing this package never imports a GPU library. Every GPU dependency
(torch, tensorrt, PyNvVideoCodec, cupy, onnxruntime) is imported inside the
module that needs it, so the CPU-only parts work on a machine with no GPU.
"""

__version__ = "0.0.1"
