// RMSNorm, bfloat16, first version. One block per row, up to 1024 threads.
//
// Same algorithm as the float32 kernel, with two differences:
//   - data in memory is bf16 (2 bytes), so one 16-byte load carries 8 values
//     and N must be a multiple of 8
//   - all arithmetic stays in float32; values are converted at the boundary
//     (__bfloat162float on the way in, __float2bfloat16 on the way out)
//
// This version reads x twice: once to accumulate the sum of squares, once to
// write the output. rmsnorm_bf16.cu removes the second read.
//
// Superseded by rmsnorm_bf16.cu. Kept so the two can be timed against each
// other on the same GPU.

#include <cuda_bf16.h>

// Only the current kernel defines this. When benchmarking this older version
// on its own, the test passes -DMAX_PACKS=1024 so the row-length check passes
// for every thread count.
#ifndef MAX_PACKS
constexpr int MAX_PACKS = 1024;
#endif

union Pack16 {
    float4 raw;             // 16 bytes, for one vectorized load or store
    __nv_bfloat16 h[8];     // the same 16 bytes, read as 8 bf16 values
};

__global__ void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                             __nv_bfloat16* y, int N, float eps) {
    int row = blockIdx.x;

    const float4* x4 = reinterpret_cast<const float4*>(x + row * N);

    float partial_sum = 0.0f;
    for (int i = threadIdx.x; i < N / 8; i += blockDim.x) {
        Pack16 v;
        v.raw = x4[i];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float f = __bfloat162float(v.h[k]);
            partial_sum += f * f;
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

    for (int i = threadIdx.x; i < N / 8; i += blockDim.x) {
        Pack16 v, g, out;
        v.raw = x4[i];
        g.raw = w4[i];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            out.h[k] = __float2bfloat16(
                __bfloat162float(v.h[k]) * inv_rms * __bfloat162float(g.h[k]));
        }
        y4[i] = out.raw;
    }
}
