# ADR 0001: PyTorch CUDA tensors are the common GPU memory substrate

Status: accepted (Phase 0-1). The DLPack hand-offs to the decoder, CuPy, ONNX Runtime and TensorRT are **not verified yet** (libraries not installed).

## Context
Frames must move decode -> colour conversion -> model -> colour conversion -> encode without a CPU copy. Four libraries each have their own GPU buffer type. Without one agreed owner of memory, every boundary becomes a copy or an ownership bug.

## Decision
Every GPU buffer in the pipeline is a `torch.Tensor` on the CUDA device. Other libraries borrow it through DLPack (`torch.from_dlpack` / `tensor.__dlpack__`) or through its raw device pointer (`tensor.data_ptr()`), which is zero-copy. Tensors are the unit that buffer pools hand out.

## Alternatives
- **CuPy arrays as the substrate.** Equally zero-copy, but PyTorch is needed anyway for the model and its allocator already pools memory; two allocators on a 4 GB card fragment each other.
- **Raw device pointers + our own allocator.** Maximum control, but we would re-implement lifetime tracking that tensors give for free and lose `torch.cuda.max_memory_allocated` for VRAM accounting.

## Consequences
- VRAM is measured with `torch.cuda.max_memory_allocated()` plus the NVML figure (per project guidelines).
- A borrowed pointer is only valid while the tensor is alive: a stage handing a tensor to a library must keep the tensor referenced until the library is done (stream-ordered; see ADR 0002).
- FP16 and layout (planar `(N,3,H,W)`) are chosen once, in the colour stage.
