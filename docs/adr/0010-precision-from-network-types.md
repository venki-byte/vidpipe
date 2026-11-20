# ADR 0010: Precision comes from the model graph (TensorRT 11 strongly typed networks)

Status: accepted (Phase 2 and 6).

## Context
TensorRT 11.5 has no `FP16` or `INT8` builder flags; `NetworkDefinitionCreationFlag` offers only `STRONGLY_TYPED`. Older guidance ("set the FP16 flag, add an INT8 calibrator") does not apply to the installed version.

## Decision
- FP16 engines are built from an FP16 ONNX export (`export_onnx(dtype=torch.float16)`, traced on CUDA).
- INT8 engines are built from Q/DQ ONNX graphs written by ONNX Runtime's static quantiser: symmetric INT8 activations, per-channel symmetric weights, Conv only, biases left in float (TensorRT 11 rejects INT32 `DequantizeLinear`).
- The engine-cache key includes a precision *label* (`fp16`, `int8`, `mixed`), not just the input dtype, because a Q/DQ graph has FP32 inputs.
- Mixed precision is expressed by excluding the most sensitive Conv nodes from quantisation, chosen by a per-layer sensitivity scan.

## Alternatives
- **Weakly typed network plus flags.** Not available in TensorRT 11.
- **TensorRT's own implicit INT8 calibration.** Removed along with the flag; Q/DQ is the supported path and is also what ONNX Runtime and other runtimes understand.

## Consequences
- One ONNX file per precision; the ONNX cache is keyed by a fingerprint of the weights so stale graphs are never reused.
- Q/DQ graphs run non-quantised ops in FP32, which affects INT8 speed; the INT8 experiment reports what that costs.
