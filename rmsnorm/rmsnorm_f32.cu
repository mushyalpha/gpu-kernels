// RMSNorm, float32. One block per row, up to 1024 threads.
//
// y_i = x_i * rsqrt(mean(x^2) + eps) * w_i
//
// Loads and stores are vectorized: each thread moves 4 floats (16 bytes)
// per instruction, so N must be a multiple of 4 and the row must be
// 16-byte aligned (true for any contiguous torch tensor with N % 4 == 0).
// The shared array is sized for the maximum block size, so smaller blocks
// are fine; the launch must use a power-of-two thread count.

__global__ void rmsnorm(const float* x, const float* w, float* y, int N, float eps) {
    int row = blockIdx.x;

    const float4* x4 = reinterpret_cast<const float4*>(x + row * N);

    float partial_sum = 0.0f;
    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) {
        float4 v = x4[i];
        partial_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    // One slot per thread. Only thread 0..blockDim.x-1 are used.
    __shared__ float s[1024];
    s[threadIdx.x] = partial_sum;
    __syncthreads();

    // Tree reduction. Active threads are always the first `stride` ones, so
    // whole warps drop out together instead of diverging inside a warp.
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

    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) {
        float4 v = x4[i];
        float4 g = w4[i];
        float4 out;
        out.x = v.x * inv_rms * g.x;
        out.y = v.y * inv_rms * g.y;
        out.z = v.z * inv_rms * g.z;
        out.w = v.w * inv_rms * g.w;
        y4[i] = out;
    }
}
