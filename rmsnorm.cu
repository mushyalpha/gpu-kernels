__global__ void rmsnorm(const float* x, const float* w, float* y, int N, float eps){  // still wondering what the * in float* x is? what happens without the star?  

    int row = blockIdx.x;   

    const float4* x4 = reinterpret_cast<const float4*>(x + row * N);

    float partial_sum = 0.0f;   
    for (int i = threadIdx.x; i < N/4; i += blockDim.x) {     
        float4 v = x4[i];  
        partial_sum += v.w * v.w + v.x * v.x + v.y * v.y + v.z * v.z;  
    }
// a private variable, a thread can only access its own partial sum and not the partial sums from other threads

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