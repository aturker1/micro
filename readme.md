# micro

Linux x86_64 and CUDA required. Build and run (B300):

```bash
./bazel.sh build --config=b300 --cuda_archs=sm_103a \
  --repo_env=CUDA_PATH="$HOME/.local/micro-cuda/nvidia/cu13" \
  //:exp2_bench //:tmem_bench //:mma_bench
bazel-bin/exp2_bench
bazel-bin/tmem_bench
bazel-bin/mma_bench [seconds per shape, default 1]
```

Set `CUDA_PATH` to your toolkit. For B200 use `--config=b200 --cuda_archs=sm_100a`.

## B300 results

B300 SXM6 AC, CUDA 13.2.86, 2026-11-13.

| Operation | Calls / SM clock |
| --- | ---: |
| Exp2 | 31.988 |
| FP32 add | 124.106 |
| FP32 subtract | 124.115 |
| FP32 multiply | 124.123 |
| FP32 FMA | 124.111 |

TMEM clocks per transfer; full tile = 128×128 FP32, four warps.

| Transfer | Load | Store |
| --- | ---: | ---: |
| One warp, x1 | 24.03 | 12.14 |
| One warp, x8 | 27.02 | 15.11 |
| One warp, x16 | 31.01 | 19.08 |
| One warp, x32 | 39.01 | 27.02 |
| Full tile, wait each x32 | 156.00 | 113.00 |
| Full tile, queue four x32 | 93.75 | 80.00 |

FP8 E4M3 MMA → FP32, SMEM operands, one CTA on each of the 148 SMs, queued back to back;
M=128, N and K up to 192; random-normal operands, ~1 s per shape (power-capped clock).
Shapes above 3 PFLOP/s:

| M×N×K | MHz | PFLOP/s |
| --- | ---: | ---: |
| 128×80×96 | 1672 | 3.09 |
| 128×80×128 | 1668 | 3.09 |
| 128×80×160 | 1666 | 3.09 |
| 128×80×192 | 1665 | 3.09 |
| 128×96×32 | 1741 | 3.01 |
| 128×96×64 | 1605 | 3.31 |
| 128×96×96 | 1591 | 3.27 |
| 128×96×128 | 1593 | 3.28 |
| 128×96×160 | 1587 | 3.25 |
| 128×96×192 | 1589 | 3.26 |
| 128×112×32 | 1661 | 3.35 |
| 128×112×64 | 1532 | 3.43 |
| 128×112×96 | 1526 | 3.41 |
| 128×112×128 | 1522 | 3.41 |
| 128×112×160 | 1519 | 3.40 |
| 128×112×192 | 1519 | 3.40 |
| 128×128×32 | 1545 | 3.54 |
| 128×128×64 | 1469 | 3.53 |
| 128×128×96 | 1462 | 3.51 |
| 128×128×128 | 1464 | 3.51 |
| 128×128×160 | 1456 | 3.49 |
| 128×128×192 | 1454 | 3.50 |
| 128×144×32 | 1503 | 3.62 |
| 128×144×64 | 1468 | 3.53 |
| 128×144×96 | 1462 | 3.52 |
| 128×144×128 | 1459 | 3.52 |
| 128×144×160 | 1459 | 3.52 |
| 128×144×192 | 1458 | 3.51 |
| 128×160×32 | 1494 | 3.59 |
| 128×160×64 | 1467 | 3.54 |
| 128×160×96 | 1462 | 3.53 |
| 128×160×128 | 1462 | 3.53 |
| 128×160×160 | 1460 | 3.52 |
| 128×160×192 | 1462 | 3.52 |
| 128×176×32 | 1487 | 3.57 |
| 128×176×64 | 1470 | 3.54 |
| 128×176×96 | 1464 | 3.53 |
| 128×176×128 | 1464 | 3.53 |
| 128×176×160 | 1461 | 3.53 |
| 128×176×192 | 1462 | 3.53 |
| 128×192×32 | 1488 | 3.58 |
| 128×192×64 | 1471 | 3.55 |
| 128×192×96 | 1464 | 3.53 |
| 128×192×128 | 1461 | 3.52 |
| 128×192×160 | 1466 | 3.54 |
| 128×192×192 | 1463 | 3.53 |

Wait each completes each transfer; queued mode waits after the batch.
Tile timings use 256/512-repeat slopes and include waits and loop overhead.
All output checks passed; no spills. FMA counts as two FLOPs per call.
