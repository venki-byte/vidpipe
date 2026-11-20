# INT8 quantisation (`vidpipe.models.int8`)

## How it works
1. **Calibration data.** Random 128x128 crops from evenly spaced frames of the three generated clips (testsrc2, mandelbrot, smptehdbars at p540), converted to RGB with the NumPy reference. The model is fully convolutional, so crops see the same activation statistics as whole frames. 48 calibration crops, 12 held-out crops for evaluation.
2. **Quantisation.** ONNX Runtime's `quantize_static` writes a Q/DQ graph: per-channel symmetric INT8 weights, symmetric INT8 activations, only `Conv` nodes, biases left in float. Ranges are computed once and cached so every variant uses identical ranges.
3. **Sensitivity scan.** For each of the 34 convolutions, a model with *only that layer* quantised is run with ORT CUDA on the held-out crops; its PSNR against the FP32 output ranks the layers.
4. **Mixed precision.** Quantise everything except the `k` most sensitive layers.
5. **Engine.** TensorRT 11 builds INT8 kernels from the Q/DQ nodes (strongly typed network); the model-only benchmark measures speed.

## What was measured (`results/int8/*.json`, PSNR vs FP32, peak 1.0)

| Calibration | All convs INT8 | 3 most sensitive kept in float | 8 kept in float |
| --- | --- | --- | --- |
| MinMax | 26.19 dB | 26.87 dB | 30.44 dB |
| Percentile 99.999 | 31.76 dB | 32.43 dB | 33.73 dB |

The sensitivity scan puts the deep end of the network first: with MinMax, quantising layer 30 alone gives 34.1 dB and layers 28-32 are all below 36 dB, while early layers stay above 40 dB.

## Why it is built this way
- Q/DQ is the only INT8 path in TensorRT 11 (no calibrator flag), and the same file runs in ONNX Runtime, so quality can be checked without building engines.
- Measuring one layer at a time separates "this layer is fragile" from "errors accumulate".
- Percentile calibration ignores rare activation outliers that would otherwise stretch the INT8 range; MinMax lets one outlier waste most of the 256 levels.

## What breaks if done the obvious way
- Asymmetric activation quantisation (the ORT default for activations): TensorRT requires zero-point 0.
- Quantising biases (the ORT default): TensorRT 11 rejects INT32 `DequantizeLinear`.
- Recalibrating per variant: ranges differ between variants and the comparison is no longer about the excluded layers.
- Judging INT8 on random noise: noise is harsher than images; the study evaluates real crops.

## Interview questions
1. **Why per-channel weights but per-tensor activations?** Weight ranges differ a lot across output channels and are known offline; per-channel activation scales would need per-channel rescaling at run time that convolution kernels do not support cheaply.
2. **Why did MinMax lose about 5.6 dB against percentile?** Outliers set the range, so typical values get few levels.
3. **Why are the last layers most sensitive?** They produce the 48 channels that the pixel-shuffle turns directly into output pixels; their error is not averaged away by later layers.
4. **When is INT8 worth it for this model?** Only if the speed-up matters more than a 20+ dB drop from FP16 quality; the benchmark gives the speed side.
5. **What would you try next?** Quantisation-aware fine-tuning, or entropy calibration with more data, keeping the last few layers in FP16.
