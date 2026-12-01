"""A one-block CUDA reduction, rewritten in plain Python.

Each pass of the outer loop stands in for one thread. There are no warps and
nothing runs at the same time, so this shows which values each thread touches
and nothing about speed. Run it and compare s[0] with (x * x).sum().
"""

import numpy as np

N = 16
threads = 4

x = np.arange(N, dtype=np.float32)

partial_sum = [0.0] * threads
for t in range(threads):
    for i in range(t, N, threads):
        partial_sum[t] += x[i] * x[i]

s = list(partial_sum)

stride = threads // 2
while stride > 0:
    for t in range(threads):
        if t < stride:
            s[t] += s[t + stride]
    print(f"stride {stride}: {s}")
    stride //= 2

print(s[0], (x * x).sum())
