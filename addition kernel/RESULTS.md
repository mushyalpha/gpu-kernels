# Results

Both numbers are **single runs** of `SimpleCudaAdd` on `N = 1 << 20` floats
(1,048,576). Same RTX 4090, 2 December 2026, driver 595.112.07, CUDA 13.2.
Timed with `nsys_easy` and the `cuda_gpu_sum` report. The time below is the
kernel row, not the Unified Memory copies.

Correctness on both runs was `Max error: 0`. Every `sum[i]` was 3, from
`x[i] = 1` and `y[i] = 2`.

GB/s counts the bytes the kernel must move: read `x`, read `y`, write `sum`.
That is 12.6 MB. It uses the kernel time only. The copy rows are page
migrations, and a lot of that waiting is already inside the kernel time, so
adding the rows together would count it twice.

Peak bandwidth of a 4090 is about 1008 GB/s.

| Version | Launch | Kernel time | GB/s |
| --- | --- | --- | --- |
| v1, one thread | `<<<1, 1>>>` | 38.9 ms | 0.32 |
| v2, grid-stride | `<<<4096, 256>>>` | 9.62 ms | 1.31 |

v2 is **4.0×** the one-thread kernel on this card. That is the whole gain
from going to 4096 blocks of 256. It is still about 0.1% of the card.

The copies, from the same profiles:

| Version | Host to device | Device to host |
| --- | --- | --- |
| v1 | 0.53 ms, 48 copies | 0.24 ms, 24 copies |
| v2 | 0.69 ms, 163 copies | 0.23 ms, 24 copies |

v2's kernel is still milliseconds because the arrays are filled on the CPU.
The pages are in CPU memory when the kernel starts, and each thread that
touches a new page stalls while it is moved. Those stalls sit inside the
9.62 ms. More threads fault at once, which is why the host-to-device count
went from 48 copies to 163. The device-to-host copies are the CPU reading
`sum` back for the check, and that barely changed.

## What I would measure next

Prefetch `x`, `y`, and `sum` to the GPU before the launch. On a T4 in the
Harris writeup, that is what takes this same kernel from a few milliseconds
to about 48 us. I have not run that yet.
