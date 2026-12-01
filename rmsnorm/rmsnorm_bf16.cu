// RMSNorm, bfloat16. One block per row.
//
// y_i = x_i * rsqrt(mean(x^2) + eps) * w_i
//
// Data in memory is bf16; every value is converted to float32 on load and
// back to bf16 on store, so the reduction and the scaling happen in float32.
//
// Each thread loads its packs of x once, keeps them in `cache`, and reuses
// them when writing y, so x is read from global memory only once. For the
// compiler to actually keep `cache` in registers the indexing must be known
// at compile time, which is why both loops are `#pragma unroll`ed over a
// fixed bound (MAX_PACKS) instead of striding with a runtime index.
//
// The launcher must guarantee the row fits:
//     N % 8 == 0  and  N / 8 <= MAX_PACKS * blockDim.x
// and blockDim.x must be a power of two, at most 1024.

#include <cuda_bf16.h>

union Pack16 {
    float4 raw;             // 16 bytes, for one vectorized load or store
    __nv_bfloat16 h[8];     // the same 16 bytes, read as 8 bf16 values
};

constexpr int MAX_PACKS = 4;

__global__ void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                             __nv_bfloat16* y, int N, float eps) {
    int row = blockIdx.x;

    const float4* x4 = reinterpret_cast<const float4*>(x + row * N);

    Pack16 cache[MAX_PACKS];
    float partial_sum = 0.0f;

    #pragma unroll
    for (int j = 0; j < MAX_PACKS; j++) {
        int i = j * blockDim.x + threadIdx.x;
        if (i < N / 8) {
            cache[j].raw = x4[i];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float f = __bfloat162float(cache[j].h[k]);
                partial_sum += f * f;
            }
        }
    }

    __shared__ float s[1024];
    s[threadIdx.x] = partial_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s[threadIdx.x] += s[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float sum = s[0];
    float inv_rms = rsqrtf(sum / N + eps);

    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + row * N);

    #pragma unroll
    for (int j = 0; j < MAX_PACKS; j++) {
        int i = j * blockDim.x + threadIdx.x;
        if (i < N / 8) {
            Pack16 g, out;
            g.raw = w4[i];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                out.h[k] = __float2bfloat16(
                    __bfloat162float(cache[j].h[k]) * inv_rms * __bfloat162float(g.h[k]));
            }
            y4[i] = out.raw;
        }
    }
}
