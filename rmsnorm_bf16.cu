#include <cuda_bf16.h>

union Pack16 {
    float4 raw;
    __nv_bfloat16 h[8];
};

constexpr int MAX_PACKS = 4;

__global__ void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int N, float eps){  // still wondering what the * in float* x is? what happens without the star?  

    int row = blockIdx.x;   

    const float4* x4 = reinterpret_cast<const float4*>(x + row * N);

    Pack16 cache[MAX_PACKS];
    float partial_sum = 0.0f;
    
    #pragma unroll
    for (int j = 0 ; j < MAX_PACKS ; j ++) {  
        int i = j * blockDim.x + threadIdx.x;

        if (i < N/8) {
            cache[j].raw = x4[i];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float f = __bfloat162float(cache[j].h[k]);
                partial_sum += f * f;
            }
        }
    }

    __shared__ float s[1024]; 
    s[threadIdx.x] = partial_sum;  // put partial sum into its own slot
    __syncthreads();    

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {        // need to spend time on this logic because its important. also what is stride /= 2? what does the /=
        if (threadIdx.x < stride) {
            s[threadIdx.x] += s[threadIdx.x + stride];  // 

        }
        __syncthreads();
}

    float sum = s[0];

    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + row * N);

    float inv_rms = rsqrtf(sum/N + eps); 
    
    #pragma unroll
    for (int j = 0; j < MAX_PACKS; j++) {
        int i = j * blockDim.x + threadIdx.x;

        if (i < N / 8) {

            Pack16 g, out;
            g.raw = w4[i]; 
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                out.h[k] = __float2bfloat16(__bfloat162float(cache[j].h[k]) * inv_rms * __bfloat162float(g.h[k]));
            }
            y4[i] = out.raw;
        }
    }
}