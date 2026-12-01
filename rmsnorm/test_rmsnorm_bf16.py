"""Correctness checks and a benchmark for the bf16 RMSNorm kernel.

Needs an NVIDIA GPU, PyTorch with CUDA, and ninja (`pip install ninja`).
The first run compiles the kernel and takes up to a minute.

Set KERNEL=rmsnorm_bf16_v1.cu to time the earlier version that reads x twice,
so the two can be compared in one session on the same GPU.

Usage: python test_rmsnorm_bf16.py
"""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline
from triton.testing import do_bench


kernel_file = os.environ.get("KERNEL", "rmsnorm_bf16.cu")
kernel_src = Path(__file__).with_name(kernel_file).read_text()

cuda_src = "#include <torch/extension.h>\n" + kernel_src + r"""
torch::Tensor rmsnorm_bf16_cuda(torch::Tensor x, torch::Tensor w, double eps, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16);
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dtype() == torch::kBFloat16);
    int rows = x.size(0), N = x.size(1);
    TORCH_CHECK(N % 8 == 0, "N must be a multiple of 8");
    TORCH_CHECK(threads <= 1024 && (threads & (threads - 1)) == 0, "threads must be a power of 2 <= 1024");
    TORCH_CHECK(N / 8 <= MAX_PACKS * threads, "row too long for this thread count: need N/8 <= MAX_PACKS * threads");
    auto y = torch::empty_like(x);
    rmsnorm_bf16<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        N, (float)eps);
    return y;
}
"""
cpp_src = "torch::Tensor rmsnorm_bf16_cuda(torch::Tensor x, torch::Tensor w, double eps, int64_t threads);"

ext = load_inline(name="rmsnorm_bf16_ext_" + Path(kernel_file).stem, cpp_sources=cpp_src,
                  cuda_sources=cuda_src, functions=["rmsnorm_bf16_cuda"],
                  extra_cuda_cflags=["-DMAX_PACKS=1024"])

eps = 1e-6


def reference(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)


for threads in [128, 256, 512, 1024]:
    for rows, N in [(64, 4096), (1, 4096), (16, 2560), (8, 1000), (8, 104)]:
        x = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
        y = ext.rmsnorm_bf16_cuda(x, w, eps, threads)
        ref = reference(x, w)
        ok = torch.allclose(y.float(), ref.float(), atol=1e-2, rtol=1e-2)
        print(threads, rows, N, ok, (y.float() - ref.float()).abs().max().item())


rows, N = 4096, 4096
x = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
gb = (2 * rows * N + N) * 2 / 1e9          # read x + w, write y, 2 bytes per bf16

compiled_reference = torch.compile(reference)

for name, fn in [
    ("ours 128",      lambda: ext.rmsnorm_bf16_cuda(x, w, eps, 128)),
    ("ours 256",      lambda: ext.rmsnorm_bf16_cuda(x, w, eps, 256)),
    ("ours 512",      lambda: ext.rmsnorm_bf16_cuda(x, w, eps, 512)),
    ("ours 1024",     lambda: ext.rmsnorm_bf16_cuda(x, w, eps, 1024)),
    ("torch formula", lambda: reference(x, w)),
    ("F.rms_norm",    lambda: torch.nn.functional.rms_norm(x, (N,), w, eps)),
    ("torch.compile", lambda: compiled_reference(x, w)),
]:
    ms = do_bench(fn)
    print(f"{name:14s} {ms*1000:8.1f} us   {gb / (ms / 1e3):7.1f} GB/s")
