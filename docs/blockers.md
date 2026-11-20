# Blockers and deviations

Problems met while building the project, what was tried, the evidence, and what was done.
Each one is either resolved (with how) or still open (with the fallback taken).

## 1. ONNX Runtime CUDA provider would not load (resolved)

- **Signal:** `InferenceSession` silently ran on `CPUExecutionProvider`. Log: `onnxruntime_providers_cuda.dll` depends on `cublasLt64_13.dll`, which is missing.
- **Cause:** `onnxruntime-gpu` 1.32.0 is built for CUDA 13 and cuDNN 9; PyTorch 2.14.1 here is the CUDA 12.6 build.
- **Fix:** `pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"` (installs the CUDA 13 runtime libraries as pip packages) and call `onnxruntime.preload_dlls()` before creating a session. The CUDA 12 and CUDA 13 libraries have different DLL names and coexist in one process. `OrtRunner` asserts the active provider, so a silent CPU fallback is now an error.
- **Residual:** `preload_dlls` prints a version warning and Windows reports a handled loader exception for an optional library (cuFFT/NVRTC). pytest's `faulthandler` was disabled (`-p no:faulthandler`) to stop it printing those handled exceptions as crashes.

## 2. ONNX Runtime's TensorRT provider needs TensorRT 10 (resolved)

- **Signal:** `onnxruntime_providers_tensorrt.dll` depends on `nvinfer_10.dll`, which is missing; ORT falls back to the CUDA provider on its own.
- **Cause:** ORT 1.32's TensorRT EP is built against TensorRT 10; the project uses TensorRT 11.5 (`tensorrt-cu12`) for the native runner.
- **Attempts:** (1) a side-by-side install was first refused by the agent's permission classifier; (2) after the repository owner asked for it explicitly, `pip install --no-deps --target artifacts/trt10 --index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.16.1.11` succeeded (public, no login).
- **Fix:** `OrtRunner(provider="tensorrt")` preloads `nvinfer_10.dll`, `nvinfer_plugin_10.dll`, `nvonnxparser_10.dll` and the per-architecture builder resource (`nvinfer_builder_resource_sm86_10.dll`) from `artifacts/trt10/tensorrt_libs`. Without the last one the engine build fails with error 126. TensorRT 10 and 11 libraries have different names and coexist.
- **Reproduce:** the command above; `artifacts/` is git-ignored.

## 3. TensorRT 11 has no FP16 / INT8 builder flags (design change, resolved)

- **Signal:** `BuilderFlag` lists no `FP16` or `INT8`; only `NetworkDefinitionCreationFlag.STRONGLY_TYPED` exists.
- **Consequence:** precision comes from the network's types. FP16 engines are built from an FP16 ONNX export; INT8 from Q/DQ nodes. ORT's quantiser writes INT32 `DequantizeLinear` for biases, which TensorRT 11 rejects, so biases stay in float (`QuantizeBias=False`).

## 4. PyNvVideoCodec import order breaks PyTorch (resolved by rule)

- **Signal:** `OSError: [WinError 127] ... c10_cuda.dll` when importing torch.
- **Cause:** PyNvVideoCodec ships its own `cudart64_12.dll`; whichever is loaded first wins.
- **Fix:** torch is always imported first (`vidpipe.io.nvcodec` does so at module top; `tests/conftest.py` imports torch before any test module).

## 5. PyNvVideoCodec does not accept a torch tensor for encoding (worked around)

- **Signal:** `Tensor.__dlpack__() takes 1 positional argument but 2 were given`, then "incorrect usage of CPU input buffer" for a raw `__cuda_array_interface__` object.
- **Fix:** NVENC takes an object whose `cuda()` returns the luma and chroma plane views; `_PlaneFrame` wraps the torch tensor that way, zero-copy.

## 6. NVENC colour tags and minimum size (resolved)

- The `colorspace` option is accepted but no colour tags reach the bitstream; the MP4 `colr` box is written by the muxer instead.
- NVENC minimum frame size is 129x33 (HEVC) and 145x49 (H.264) on this card; `NvEncoder` checks the capabilities and raises a clear error.

## 7. Plan criteria that are not attainable as written (deviation, documented)

- **"Colour bars survive a round trip within +-2 levels per channel."** With 8-bit limited-range coding one Cb code step moves blue by `2(1-Kb)*255/224 = 2.1` RGB levels, so the colour conversion alone can reach 3 levels; measured maximum 3. With a lossy codec in the loop the error is codec-limited (p99.9 3 levels). The suite checks the conversion at <= 3 and end-to-end p99.9 <= 4.
- **Identity PSNR on `testsrc2`.** Its saturated colours lie outside the RGB cube; the RGB clamp alone costs about 38 dB, so the identity threshold for that clip is 36 dB, not a codec-only figure.
- **"No CPU core is saturated."** With CUDA's default spin-wait synchronisation one core sits at 100% while waiting for the GPU. Blocking synchronisation (`vidpipe.cuda_setup`, default for the CLI) fixes it; the criterion is judged on the steady state (start-up is a single-threaded burst).

## 8. FFmpeg binary not installed (fallback taken)

No FFmpeg on PATH and installing it needs no code change: PyAV (which bundles FFmpeg libraries) generates the clips and does all CPU muxing. `vidpipe doctor` reports the row as an optional failure with that fallback.

## 9. Full default matrix not executed

`configs/matrix/default.yaml` (PLAN section 7) is 40 configurations x 5 runs x 660 frames. Variant A runs at about 1 fps at 1080p, so the full matrix is many hours of laptop GPU time. The reduced `quick` matrix (same pipelines, models, presets and codecs; one clip, 3 runs, 200 measured frames) was run twice instead. The default matrix runs unchanged with `vidpipe bench --matrix default`.
