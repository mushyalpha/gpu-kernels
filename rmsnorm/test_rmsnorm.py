"""Correctness checks and a benchmark for the float32 RMSNorm kernel.

Needs an NVIDIA GPU, PyTorch with CUDA, and ninja (`pip install ninja`).
The first run compiles the kernel and takes up to a minute.

Usage: python test_rmsnorm.py
"""

from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline
from triton.testing import do_bench


kernel_src = Path(__file__).with_name("rmsnorm_f32.cu").read_text()

cuda_src = "#include <torch/extension.h>\n" + kernel_src + r"""
torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor w, double eps, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kFloat32);
    int rows = x.size(0), N = x.size(1);
    TORCH_CHECK(N % 4 == 0);
    TORCH_CHECK(threads <= 1024 && (threads & (threads - 1)) == 0,
                "threads must be a power of 2 <= 1024");
    auto y = torch::empty_like(x);
    rmsnorm<<<rows, threads>>>(x.data_ptr<float>(), w.data_ptr<float>(),
                               y.data_ptr<float>(), N, (float)eps);
    return y;
}
"""
cpp_src = "torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor w, double eps, int64_t threads);"

ext = load_inline(name="rmsnorm_ext", cpp_sources=cpp_src,
                  cuda_sources=cuda_src, functions=["rmsnorm_cuda"])

eps = 1e-6
for threads in [64, 128, 256, 512, 1024]:
    for rows, N in [(64, 4096), (1, 4096), (8, 1000), (8, 100)]:
        x = torch.randn(rows, N, device="cuda")
        w = torch.randn(N, device="cuda")
        y = ext.rmsnorm_cuda(x, w, eps, threads)
        ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
        print(threads, rows, N, torch.allclose(y, ref, atol=1e-5, rtol=1e-5),
              (y - ref).abs().max().item())


rows, N = 4096, 4096
x = torch.randn(rows, N, device="cuda")
w = torch.randn(N, device="cuda")
gb = (2 * rows * N + N) * 4 / 1e9          # read x + w, write y, 4 bytes per float

for name, fn in [
    ("ours 64",       lambda: ext.rmsnorm_cuda(x, w, eps, 64)),
    ("ours 128",      lambda: ext.rmsnorm_cuda(x, w, eps, 128)),
    ("ours 256",      lambda: ext.rmsnorm_cuda(x, w, eps, 256)),
    ("ours 512",      lambda: ext.rmsnorm_cuda(x, w, eps, 512)),
    ("ours 1024",     lambda: ext.rmsnorm_cuda(x, w, eps, 1024)),
    ("torch formula", lambda: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w),
    ("F.rms_norm",    lambda: torch.nn.functional.rms_norm(x, (N,), w, eps)),
    ("torch.compile", torch.compile(lambda: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w)),
]:
    ms = do_bench(fn)
    print(f"{name:14s} {ms*1000:8.1f} us   {gb / (ms / 1e3):7.1f} GB/s")
