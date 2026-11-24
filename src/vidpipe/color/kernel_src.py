"""CUDA C source for the fused colour-conversion kernels (compiled by CuPy/NVRTC).

Both kernels are single-pass and use 64-bit (``long long``) arithmetic for every index and
byte offset (engineering standards). Constants are passed as arguments from
``vidpipe.color.spec.ycbcr_to_rgb_affine`` / ``rgb_to_ycbcr_affine``, so the kernel and
the NumPy reference share one definition of the maths.

``nv12_to_rgb`` (thread per pixel)
    reads one luma sample and the chroma pair covering its 2x2 block, applies the 3x3
    affine map, clamps to [0, 1] and writes three planar channels. Memory pattern: luma
    reads are coalesced along a row; chroma reads are 2-byte pairs shared by neighbouring
    threads (served by L1); writes are coalesced per plane.

``rgb_to_nv12`` (thread per 2x2 block)
    reads the four RGB pixels of a block, writes four luma samples and the mean-chroma pair.
    One block of threads covers a tile of the picture; luma writes are 2-wide per row.

Compile-time macros: ``PIXEL_T`` (``unsigned char`` NV12 or ``unsigned short`` P010),
``SHIFT`` (0 or 6, MSB alignment of P010), ``RGB_T`` (``__half`` or ``float``),
``MAXCODE`` (255 or 1023 as float), and the legal code ranges ``Y_LO/Y_HI/C_LO/C_HI``.

Rounding is ``floorf(x + 0.5f)`` as in the reference. Geometry: ``pitch`` is the row pitch
in elements of ``PIXEL_T`` of the (H*3/2)-row frame.
"""

from __future__ import annotations

COMMON = r"""
#include <cuda_fp16.h>
typedef long long ll;

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void from_f(float v, float* out) { *out = v; }
__device__ __forceinline__ void from_f(float v, __half* out) { *out = __float2half(v); }
"""

NV12_TO_RGB = (
    COMMON
    + r"""
extern "C" __global__ void nv12_to_rgb(
    const PIXEL_T* __restrict__ frame, RGB_T* __restrict__ rgb,
    ll height, ll width, ll pitch,
    const float* __restrict__ m,      // 9 floats row-major: rgb = M * [Y Cb Cr] + b
    const float* __restrict__ b)      // 3 floats
{
    ll x = (ll)blockIdx.x * blockDim.x + threadIdx.x;
    ll y = (ll)blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const ll plane = height * width;
    const float Y  = (float)(frame[y * pitch + x] >> SHIFT);
    const ll uv = (height + (y >> 1)) * pitch + (x & ~(ll)1);
    const float Cb = (float)(frame[uv] >> SHIFT);
    const float Cr = (float)(frame[uv + 1] >> SHIFT);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = m[c * 3 + 0] * Y + m[c * 3 + 1] * Cb + m[c * 3 + 2] * Cr + b[c];
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        from_f(v, &rgb[(ll)c * plane + y * width + x]);
    }
}
"""
)

RGB_TO_NV12 = (
    COMMON
    + r"""
extern "C" __global__ void rgb_to_nv12(
    const RGB_T* __restrict__ rgb, PIXEL_T* __restrict__ frame,
    ll height, ll width, ll pitch,
    const float* __restrict__ m,      // 9 floats: [Y Cb Cr] = M * rgb + b, in code values
    const float* __restrict__ b)
{
    ll bx = (ll)blockIdx.x * blockDim.x + threadIdx.x;   // block column (x / 2)
    ll by = (ll)blockIdx.y * blockDim.y + threadIdx.y;   // block row (y / 2)
    if (bx * 2 >= width || by * 2 >= height) return;
    const ll plane = height * width;
    float cb = 0.0f, cr = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const ll x = bx * 2 + dx, y = by * 2 + dy;
            float r = fminf(fmaxf(to_f(rgb[0 * plane + y * width + x]), 0.0f), 1.0f);
            float g = fminf(fmaxf(to_f(rgb[1 * plane + y * width + x]), 0.0f), 1.0f);
            float bl = fminf(fmaxf(to_f(rgb[2 * plane + y * width + x]), 0.0f), 1.0f);
            float Y = m[0] * r + m[1] * g + m[2] * bl + b[0];
            Y = fminf(fmaxf(floorf(Y + 0.5f), Y_LO), Y_HI);
            frame[y * pitch + x] = (PIXEL_T)(((unsigned int)Y) << SHIFT);
            cb += m[3] * r + m[4] * g + m[5] * bl + b[1];
            cr += m[6] * r + m[7] * g + m[8] * bl + b[2];
        }
    }
    cb = fminf(fmaxf(floorf(cb * 0.25f + 0.5f), C_LO), C_HI);
    cr = fminf(fmaxf(floorf(cr * 0.25f + 0.5f), C_LO), C_HI);
    const ll uv = (height + by) * pitch + bx * 2;
    frame[uv] = (PIXEL_T)(((unsigned int)cb) << SHIFT);
    frame[uv + 1] = (PIXEL_T)(((unsigned int)cr) << SHIFT);
}
"""
)
