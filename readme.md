# micro

Linux x86_64 and CUDA required. Build and run (B300):

```bash
./bazel.sh build --config=b300 --cuda_archs=sm_103a \
  --repo_env=CUDA_PATH="$HOME/.local/micro-cuda/nvidia/cu13" \
  //:exp2_bench //:tmem_bench //:mma_bench //:mma_nvfp4_bench //:softmax_bench
bazel-bin/exp2_bench
bazel-bin/tmem_bench
bazel-bin/mma_bench [seconds per shape, default 1]
bazel-bin/mma_nvfp4_bench [seconds per shape, default 1]
bazel-bin/softmax_bench [iterations per sample, default 262144] [SM count, default all]
```

Set `CUDA_PATH` to your toolkit. For B200 use `--config=b200 --cuda_archs=sm_100a`.

`softmax_bench` alternates two 128×128 FP32 TMEM tiles and writes packed FP8 E4M3 weights.
The tile-max baseline uses the current tile's max. The FA4 path carries the max and
FP32 sum across tiles and publishes the correction scale. Timings include the TMEM
store. B300 uses fused TMEM load and max. B200 reduces in registers.

## B300 results

B300 SXM6 AC, CUDA 13.2.86, 2026-12-01. Full outputs (every shape) are in [`benchmarks/readme.md`](benchmarks/readme.md).

| Operation | Calls / SM clock |
| --- | ---: |
| Exp2 | 31.99 |
| FP32 add / multiply / FMA | 124.1 |

TMEM clocks per transfer; full tile = 128×128 FP32, four warps.

| Transfer | Load | Store |
| --- | ---: | ---: |
| One warp, x1 | 24.02 | 12.14 |
| One warp, x32 | 39.01 | 27.02 |
| Full tile, wait each x32 | 156.00 | 109.25 |
| Full tile, queue four x32 | 93.75 | 76.25 |

MMA → FP32, SMEM operands, one CTA on each of the 148 SMs, queued back to back, random-normal operands,
~1 s per shape (power-capped clock). NVFP4: E2M1 with an E4M3 scale per 16, K=64 per instruction;
ultra: sm_103 K=96 per instruction.

| Type | M×N×K | MHz | PFLOP/s | ns/MMA |
| --- | --- | ---: | ---: | ---: |
| FP8 | 128×128×128 | 1453 | 3.52 | 176.2 |
| FP8 | 128×128×192 | 1454 | 3.53 | 264.1 |
| FP8 | 128×192×128 | 1452 | 3.52 | 264.4 |
| FP8 | 128×192×192 | 1455 | 3.53 | 395.8 |
| NVFP4 | 128×128×128 | 1522 | 7.38 | 84.1 |
| NVFP4 | 128×128×192 | 1517 | 7.36 | 126.6 |
| NVFP4 | 128×192×128 | 1534 | 7.42 | 125.5 |
| NVFP4 | 128×192×192 | 1529 | 7.37 | 189.5 |
| NVFP4 ultra | 128×128×192 | 1657 | 8.03 | 116.0 |
| NVFP4 ultra | 128×192×192 | 1498 | 8.70 | 160.6 |

All output checks passed; no spills. FMA counts as two FLOPs per call.
