# Results

All numbers are **single runs** on one shape, 4096 x 4096, timed with
`triton.testing.do_bench`. The two GPUs were rented on different days, so a
number from one card cannot be compared with a number from the other. GB/s
counts the bytes the algorithm must move (read x, read w, write y), not what
the hardware counters report, so a kernel that touches data twice can show a
lower number than its real traffic.

Correctness was checked on every run against a PyTorch reference, including
awkward sizes: rows shorter than the block, and row lengths that do not divide
evenly by the vector width. Every configuration in the tables below passed.

## RTX 3090, 1 December 2026 (bf16, current kernel)

Peak memory bandwidth of a 3090 is about 936 GB/s, so 811 GB/s is roughly 87%
of the card. This is the register-cached kernel (`rmsnorm_bf16.cu`).

| Version | Time | GB/s |
| --- | --- | --- |
| this kernel, 128 threads | 82.7 us | 811 |
| this kernel, 256 threads | 83.4 us | 805 |
| this kernel, 512 threads | 84.4 us | 796 |
| this kernel, 1024 threads | 129.7 us | 518 |
| torch.compile | 87.3 us | 769 |
| PyTorch formula (several kernels) | 823.1 us | 82 |
| F.rms_norm | 821.8 us | 82 |

At 128 threads this is about **5% faster than `torch.compile`** on this one
shape. That is the only comparison I am claiming, and only on this GPU.

1024 threads is the worst result here, and it is worth explaining. A row of
4096 bf16 values is 512 vector loads. With 1024 threads, half of them have
nothing to load, and a block that large is the only one that fits on a
streaming multiprocessor, so rows cannot overlap. Both show up in the time.

## RTX 4090, 25 November 2026 (bf16, first version)

This is the earlier bf16 kernel (`rmsnorm_bf16_v1.cu`), which reads x twice.
Peak bandwidth of a 4090 is about 1008 GB/s.

| Version | Time | GB/s |
| --- | --- | --- |
| v1, 128 threads | 86.2 us | 779 |
| v1, 256 threads | 81.8 us | 821 |
| v1, 512 threads | 78.9 us | 850 |
| v1, 1024 threads | 85.2 us | 788 |
| torch.compile | 74.6 us | 899 |
| PyTorch formula | 666.6 us | 101 |
| F.rms_norm | 668.6 us | 100 |

Here the kernel is about 5% **slower** than `torch.compile`, and the best
thread count is 512 rather than 128.

## RTX 4090, 1 December 2026 (bf16, register-cached kernel)

Same kernel as the 3090 table above (`rmsnorm_bf16.cu`). The pod output did
not include `nvidia-smi`. The card is a 4090 because `torch.compile` and the
float32 kernel at 256 threads and above land on the same times as the 4090
runs from November.

| Version | Time | GB/s |
| --- | --- | --- |
| this kernel, 128 threads | 81.7 us | 822 |
| this kernel, 256 threads | 80.4 us | 835 |
| this kernel, 512 threads | 79.0 us | 849 |
| this kernel, 1024 threads | 89.2 us | 752 |
| torch.compile | 75.5 us | 889 |
| PyTorch formula | 668.5 us | 100 |
| F.rms_norm | 671.3 us | 100 |

At 512 threads this is 79.0 us, against 78.9 us for the older kernel on a
4090. Keeping x in registers did not move the best time. `torch.compile` took
75.5 us, so on this card the kernel is about 5% slower, not 5% faster. The
5% win is the 3090 run, where `torch.compile` itself took 87.3 us.

The float32 kernel was timed in the same session. At 256, 512 and 1024
threads it reproduced the 22 November 4090 run (159, 155 and 150 us). At 64
and 128 threads it reported about 300 GB/s, roughly half the earlier 4090
run. That gap is too large to be noise and the code did not change, so those
two numbers are not recorded.

## RTX 4090, 22 November 2026 (float32)

| Version | Time | GB/s |
| --- | --- | --- |
| scalar loads, 256 threads | 160.5 us | 836 |
| float4 loads, 256 threads | 157.7 us | 851 |
| float4 loads, 512 threads | 153.3 us | 876 |
| float4 loads, 1024 threads | 149.1 us | 900 |
| torch.compile | 147.2 us | 912 |
| PyTorch formula | 464.2 us | 289 |
| F.rms_norm | 464.4 us | 289 |

The float32 kernel ends within about 1% of `torch.compile` on this card, but
only at 1024 threads per row. At 64 threads it manages 627 GB/s. With one
float4 per load, fewer threads means fewer loads in flight, and the memory
system is not kept busy.

## RTX 3090, 1 December 2026 (float32, same kernel as above)

| Version | Time | GB/s |
| --- | --- | --- |
| float4 loads, 64 threads | 246.1 us | 546 |
| float4 loads, 256 threads | 240.4 us | 558 |
| float4 loads, 512 threads | 196.1 us | 685 |
| float4 loads, 1024 threads | 165.2 us | 812 |
| torch.compile | 172.2 us | 779 |

The same kernel that was close to `torch.compile` at every thread count on the
4090 falls well behind at low thread counts on the 3090. My best guess is the
L2 cache: 72 MB on the 4090, 6 MB on the 3090. The float32 kernel reads x
twice, and on the 4090 the second read is served from cache while on the 3090
the row has already been evicted. I have not confirmed this with profiling.

## What I would measure next

- Three runs of each, reported as a median, instead of the single runs above.
- A shape other than 4096, since every kernel here is tuned for that width.
- The warp-shuffle reduction, against this table. The shared-memory tree is
  the part of the kernel that has not been changed since the first version.
