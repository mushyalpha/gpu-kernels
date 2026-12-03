# gpu-kernels

Hand written CUDA kernels, built to learn GPU performance. One kernel so far:
RMSNorm in float32 and bfloat16.

## Results

4096 x 4096, single runs. Full tables, with the runs where the kernel lost,
are in [rmsnorm/RESULTS.md](rmsnorm/RESULTS.md).

| Kernel | GPU | Time | Bandwidth | Against torch.compile |
| --- | --- | --- | --- | --- |
| RMSNorm bf16, 128 threads | RTX 3090 | 82.7 us | 811 GB/s | 5% faster |
| RMSNorm float32, 1024 threads | RTX 4090 | 149.1 us | 900 GB/s | within 1% |

The 5% figure is for that one shape on that one GPU. On an RTX 4090 the same
bf16 kernel is about 5% slower than `torch.compile` (79.0 us against 75.5 us
at 512 threads, 1 December 2026). At 1024 threads the 3090 bf16 kernel drops
to 518 GB/s because half the threads have no data to load. Bandwidths from
the two cards are not comparable with each other.

## Run it

Any NVIDIA GPU, with PyTorch built for CUDA.

```bash
pip install ninja
cd rmsnorm
python test_rmsnorm_bf16.py     # prints correctness lines, then timings
python test_rmsnorm.py          # the float32 kernel
```

The first run compiles the kernel and takes up to a minute. To time the
earlier bf16 version, which reads x twice, run:

```bash
KERNEL=rmsnorm_bf16_v1.cu python test_rmsnorm_bf16.py
```

## What I learned writing this

- **The reduction sets the shape of the kernel.** Each output element depends
  on the sum of squares of its whole row, and no thread can see the whole
  row. Threads combine partial sums in shared memory, halving the number of
  active threads each round. The active threads stay packed at the front, so
  whole warps drop out together instead of diverging inside a warp.
- **Vectorized loads.** Moving 16 bytes per instruction instead of 4 cuts the
  number of memory instructions per byte. In float32 that is a `float4`. In
  bf16 there is no 8-wide type, so a union reads the same 16 bytes as eight
  `__nv_bfloat16` values.
- **Where the arithmetic happens.** bf16 is only stored. Every value is
  converted to float32 on the way in and back to bf16 on the way out, because
  adding thousands of squares needs more precision than bf16 keeps.
- **Thread count is a measured choice, not a rule.** With scalar loads, more
  threads per row was always faster, because more loads could be in flight.
  Once each thread keeps its values in registers and issues several loads up
  front, 128 threads beat 1024.
- **The second read is not free on every card.** The float32 kernel reads x
  once to sum and again to write. That second read was cheap on a 4090 and
  expensive on a 3090, which is a good reason to remove it rather than rely
  on the cache.

## Layout

```
rmsnorm/
  rmsnorm_f32.cu        float32 kernel, float4 loads
  rmsnorm_bf16.cu       bf16 kernel, values kept in registers
  rmsnorm_bf16_v1.cu    earlier bf16 kernel, reads x twice
  test_rmsnorm.py
  test_rmsnorm_bf16.py
  RESULTS.md
reduction/
  simple_reduction_kernel.cu   the reduction I started from
notes/
  handwritten pages from working this out
```

## Notes

I work through each change by hand before and after writing it. A few of
those pages:

- [What a vectorized load actually is](notes/01-vectorized-loads.jpg)
- [Why the loop bound becomes N/4](notes/02-why-float4.jpg)
- [Bytes, and why the sum is not computed in bf16](notes/03-bytes-and-unions.jpg)
- [Reading the Pack16 union line by line](notes/04-pack16.jpg)
- [The two conversion intrinsics](notes/05-conversions.jpg)

The Python copy of the reduction, which I used to see exactly which values
each thread touches, is in
[notes/reduction_in_python.py](notes/reduction_in_python.py).

## Next

- Warp-shuffle reductions, to replace the shared-memory tree.
- Softmax, which has the same shape as this kernel but needs two reductions,
  a max and a sum.
- Measure both bf16 versions on the same GPU, and report medians instead of
  single runs.
