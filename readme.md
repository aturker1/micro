# micro

Linux x86_64 and CUDA required. Build and run (B300):

```bash
./bazel.sh build --config=b300 --cuda_archs=sm_103a \
  --repo_env=CUDA_PATH="$HOME/.local/micro-cuda/nvidia/cu13" \
  //:exp2_bench //:tmem_bench //:mma_bench //:mma_nvfp4_bench
bazel-bin/exp2_bench
bazel-bin/tmem_bench
bazel-bin/mma_bench [seconds per shape, default 1]
bazel-bin/mma_nvfp4_bench [seconds per shape, default 1]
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
Shapes above 3 PFLOP/s; ns/MMA = time per M×N×K MMA on one SM, queued back to back:

| M×N×K | MHz | PFLOP/s | ns/MMA |
| --- | ---: | ---: | ---: |
| 128×80×96 | 1674 | 3.09 | 94.0 |
| 128×80×128 | 1671 | 3.12 | 124.5 |
| 128×80×160 | 1665 | 3.11 | 156.2 |
| 128×80×192 | 1666 | 3.11 | 187.2 |
| 128×96×32 | 1739 | 3.02 | 38.5 |
| 128×96×64 | 1594 | 3.31 | 70.3 |
| 128×96×96 | 1585 | 3.29 | 106.0 |
| 128×96×128 | 1580 | 3.28 | 141.8 |
| 128×96×160 | 1576 | 3.28 | 177.6 |
| 128×96×192 | 1574 | 3.27 | 213.5 |
| 128×112×32 | 1644 | 3.32 | 40.9 |
| 128×112×64 | 1509 | 3.41 | 79.5 |
| 128×112×96 | 1494 | 3.38 | 120.5 |
| 128×112×128 | 1502 | 3.40 | 159.8 |
| 128×112×160 | 1502 | 3.40 | 199.8 |
| 128×112×192 | 1502 | 3.40 | 239.6 |
| 128×128×32 | 1524 | 3.53 | 44.0 |
| 128×128×64 | 1461 | 3.54 | 87.6 |
| 128×128×96 | 1451 | 3.52 | 132.4 |
| 128×128×128 | 1455 | 3.53 | 176.0 |
| 128×128×160 | 1459 | 3.54 | 219.4 |
| 128×128×192 | 1454 | 3.52 | 264.2 |
| 128×144×32 | 1497 | 3.63 | 48.1 |
| 128×144×64 | 1460 | 3.54 | 98.7 |
| 128×144×96 | 1455 | 3.53 | 148.5 |
| 128×144×128 | 1454 | 3.52 | 198.3 |
| 128×144×160 | 1453 | 3.52 | 247.9 |
| 128×144×192 | 1454 | 3.52 | 297.3 |
| 128×160×32 | 1488 | 3.61 | 53.8 |
| 128×160×64 | 1459 | 3.53 | 109.8 |
| 128×160×96 | 1457 | 3.53 | 164.8 |
| 128×160×128 | 1456 | 3.53 | 220.0 |
| 128×160×160 | 1455 | 3.52 | 275.2 |
| 128×160×192 | 1452 | 3.52 | 330.7 |
| 128×176×32 | 1483 | 3.60 | 59.3 |
| 128×176×64 | 1459 | 3.54 | 120.7 |
| 128×176×96 | 1455 | 3.53 | 181.4 |
| 128×176×128 | 1456 | 3.53 | 241.8 |
| 128×176×160 | 1456 | 3.53 | 302.5 |
| 128×176×192 | 1457 | 3.53 | 362.5 |
| 128×192×32 | 1478 | 3.58 | 65.0 |
| 128×192×64 | 1457 | 3.53 | 131.8 |
| 128×192×96 | 1454 | 3.53 | 198.1 |
| 128×192×128 | 1458 | 3.53 | 263.7 |
| 128×192×160 | 1457 | 3.53 | 329.7 |
| 128×192×192 | 1454 | 3.52 | 396.3 |

NVFP4 MMA (E2M1, E4M3 scale per 16, `kind::mxf4nvf4`, K = 64 per instruction) → FP32, same setup;
random scale factors in [0.5, 2). Shapes above 7 PFLOP/s; ns/MMA = time per M×N×K MMA on one SM, queued back to back:

| M×N×K | MHz | PFLOP/s | ns/MMA |
| --- | ---: | ---: | ---: |
| 128×112×128 | 1578 | 7.14 | 76.0 |
| 128×112×192 | 1582 | 7.16 | 113.9 |
| 128×128×64 | 1628 | 7.32 | 42.4 |
| 128×128×128 | 1525 | 7.40 | 83.9 |
| 128×128×192 | 1539 | 7.46 | 124.8 |
| 128×144×64 | 1575 | 7.64 | 45.7 |
| 128×144×128 | 1530 | 7.42 | 94.1 |
| 128×144×192 | 1534 | 7.44 | 140.8 |
| 128×160×64 | 1570 | 7.62 | 50.9 |
| 128×160×128 | 1541 | 7.47 | 103.8 |
| 128×160×192 | 1532 | 7.43 | 156.7 |
| 128×176×64 | 1567 | 7.60 | 56.2 |
| 128×176×128 | 1538 | 7.46 | 114.4 |
| 128×176×192 | 1543 | 7.48 | 171.1 |
| 128×192×64 | 1553 | 7.53 | 61.8 |
| 128×192×128 | 1534 | 7.44 | 125.2 |
| 128×192×192 | 1533 | 7.43 | 187.9 |

Wait each completes each transfer; queued mode waits after the batch.
Tile timings use 256/512-repeat slopes and include waits and loop overhead.
All output checks passed; no spills. FMA counts as two FLOPs per call.
