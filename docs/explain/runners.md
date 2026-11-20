# Runners (`vidpipe.runners`)

## How it works
A `Runner` takes a CUDA tensor `(N, 3, H, W)` in its dtype and returns `(N, 3, H*s, W*s)` on the same device. Three implementations:

- **`TorchRunner`**: the `nn.Module` in eager mode under `inference_mode`, FP32 or FP16.
- **`OrtRunner`**: ONNX Runtime with IO binding. Input and output are bound by device pointer (`tensor.data_ptr()`), so nothing goes through the host. The active provider is asserted after the session is created. Options for experiments: `io_binding=False` (through NumPy) and `provider="tensorrt"` (ORT's TensorRT EP).
- **`TrtRunner`**: TensorRT 11 engine built with the Python API from an ONNX export, cached on disk by a key of ONNX hash, GPU, compute capability, TensorRT version, precision label, optimisation profile, workspace limit and optimisation level (ADR 0005). It runs with `set_tensor_address` and `execute_async_v3` on the current torch stream. The engine inspector's per-layer JSON is written to `artifacts/reports/`.

## Facts established by running it
- TensorRT 11 has no FP16 or INT8 builder flags; precision comes from the network's types (strongly typed). FP16 needs an FP16 ONNX export; INT8 needs Q/DQ nodes.
- ORT 1.32 is built for CUDA 13; next to PyTorch cu126 it needs `onnxruntime-gpu[cuda,cudnn]` and `preload_dlls()`. Its TensorRT EP needs TensorRT 10, loaded from an isolated directory (`docs/blockers.md`).
- FP32 TensorRT differs from FP32 PyTorch by up to about 2.5e-3 on this model: Ampere uses TF32 tensor cores for FP32 convolutions.
- Building a p540 engine fits easily in the 4 GB card (builder peak about 1.1 GB with a 1 GB workspace).

## Why it is built this way
One interface lets the same stages run all five variants and lets the benchmark compare runners on the same input.

## What breaks if done the obvious way
- Passing NumPy arrays to ORT copies to and from the host every frame, the cost the GPU variants exist to remove (measured in experiment 2).
- Trusting `get_available_providers()`: the provider can be "available" and still fail to load, and ORT then quietly runs on the CPU. Only the session's active providers count.
- An engine cache keyed by file name: a driver, TensorRT or weight change reuses a stale engine.
- Running TensorRT on the default stream from a pipeline that uses other streams adds hidden synchronisation (TensorRT warns about it).

## Interview questions
1. **What does IO binding avoid?** Host round trips: ORT reads and writes our CUDA buffers directly.
2. **Why export FP16 ONNX for TensorRT 11?** Strongly typed networks take precision from tensor types; there is no FP16 flag to flip.
3. **What goes in the engine cache key and why?** Everything that can change the engine: model bytes, GPU and compute capability, TensorRT version, precision, profile, workspace, optimisation level.
4. **How do you know FP16 is safe for this model?** Outputs are finite and PSNR against FP32 is measured per runner (test floor 45 dB; measured values in the results files).
5. **Why did INT8 lose so much quality here?** The deep layers are sensitive (the per-layer scan shows the last third dominating), and MinMax calibration lets outliers waste the range. Percentile calibration and keeping the most sensitive layers in float help, measured in the INT8 study.
