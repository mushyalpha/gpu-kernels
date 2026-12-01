// A minimal shared-memory reduction: one block sums its input array.
//
// This is the "stride grows" pattern. Only threads whose index is a multiple
// of the stride add anything, so within each warp half the threads (then
// three quarters, then more) sit idle while the warp still runs. The RMSNorm
// kernels use the other pattern, where the stride shrinks and the active
// threads stay packed at the front, so whole warps drop out instead.
//
// Not part of the benchmarked code. Kept as the starting point the RMSNorm
// reduction was built from.

__global__ void SimpleReductionSumKernel(float* input, float* output) {
    unsigned int left_slot_index = 2 * threadIdx.x;

    for (unsigned int stride = 1; stride <= blockDim.x; stride = stride * 2) {
        if (threadIdx.x % stride == 0) {
            input[left_slot_index] = input[left_slot_index] + input[left_slot_index + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *output = input[0];
    }
}
