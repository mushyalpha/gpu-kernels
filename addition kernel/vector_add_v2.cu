// this is a simple addition kernel
#include <iostream>
#include <cmath>

__global__ void SimpleCudaAdd(int N, float* sum, float* x, float* y) {

    int index = threadIdx.x + blockDim.x * blockIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = index; i < N; i = i + stride) {

        sum[i] = x[i] + y[i];

    }
}

void checkError(int N, float* sum) {
    float maxError = 0.0f;
    for (int i = 0; i < N; i++)
        maxError = std::fmax(maxError, std::fabs(sum[i] - 3.0f));
    std::cout << "Max error: " << maxError << std::endl;
}

int main() {

    int N = 1 << 20;
    float *x, *y, *sum;

    cudaMallocManaged(&x, N * sizeof(float));
    cudaMallocManaged(&y, N * sizeof(float));
    cudaMallocManaged(&sum, N * sizeof(float));

    for (int i = 0; i < N; i ++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    SimpleCudaAdd<<<numBlocks, blockSize>>>(N, sum, x, y);

    cudaDeviceSynchronize();

    checkError(N, sum);

    // free memory
    cudaFree(x);
    cudaFree(y);
    cudaFree(sum);

    return 0;
}