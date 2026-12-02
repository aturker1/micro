# Benchmarks

B300 SXM6 AC, sm_103a, CUDA 13.2.86, 2026-12-01. Full output of every benchmark; random operands, all 148 SMs unless noted.

## exp2 / FP32 ALU

```
Calls per SM clock
exp2: 31.987
FP32 add: 124.095
FP32 subtract: 124.103
FP32 multiply: 124.112
FP32 FMA: 124.085 (248.170 FLOPs)
```

## TMEM

```
NVIDIA B300 SXM6 AC: serialized 32x32b transfers, one warp
Clocks/transfer include completion wait and loop overhead; allocation excluded.
Regs/thread  Bytes/warp   TMEM -> regs     Regs -> TMEM
1            128          24.02            12.14
8            1024         27.01            15.11
16           2048         31.01            19.08
32           4096         39.01            27.02
128x128 FP32 tile: 4 warps, 64 KiB, four x32 instructions/warp
Clocks/tile: earliest warp start to latest completion, wait included.
Timer baseline: 16 clocks
TMEM -> regs: 313 clocks
Regs -> TMEM: 228 clocks
128x128 tile, 256/512-repeat slopes, waits included:
Mode                Load clocks/tile  Store clocks/tile
Wait each x32       156.00            109.25
Queue 4 x32         93.75             76.25
```

## TMEM softmax

B300 SXM6 AC, CUDA 13.2.86, 2026-12-02. Each run took the median of five samples with 262144 tiles per SM per sample, alternating two resident 128×128 tiles of deterministic pseudo-random logits. The 148-SM rows are medians of three runs. Packed FP8 output and online statistics passed CPU reference validation.

| SMs | Mode | Clocks/tile | ns/tile | Gvalues/s |
| ---: | --- | ---: | ---: | ---: |
| 148 | Tile max + exp2 | 740.0 | 364.6 | 6650.08 |
| 148 | FA4 online softmax | 810.0 | 399.1 | 6076.20 |
| 1 | Tile max + exp2 | 740.0 | 364.6 | 44.94 |
| 1 | FA4 online softmax | 810.0 | 399.1 | 41.05 |

## FP8 MMA

```
NVIDIA B300 SXM6 AC: FP8 MMA on 148 SMs, random operands, ~1.0 s per shape
M x  N x  K    MHz  PFLOP/s  ns/MMA
128x 16x 32   1905     0.55     35.2
128x 16x 64   1905     0.67     58.3
128x 16x 96   1905     0.72     81.4
128x 16x128   1905     0.74    104.5
128x 16x160   1905     0.75    128.6
128x 16x192   1905     0.77    150.7
128x 32x 32   1905     1.10     35.2
128x 32x 64   1905     1.31     59.3
128x 32x 96   1905     1.43     81.4
128x 32x128   1905     1.49    104.5
128x 32x160   1905     1.51    128.6
128x 32x192   1904     1.54    150.7
128x 48x 32   1905     1.65     35.2
128x 48x 64   1905     1.96     59.3
128x 48x 96   1904     2.14     81.4
128x 48x128   1904     2.23    104.5
128x 48x160   1903     2.26    128.8
128x 48x192   1894     2.30    151.5
128x 64x 32   1905     2.21     35.2
128x 64x 64   1849     2.54     61.1
128x 64x 96   1788     2.69     86.7
128x 64x128   1764     2.75    112.8
128x 64x160   1755     2.78    139.6
128x 64x192   1741     2.81    165.5
128x 80x 32   1845     2.67     36.3
128x 80x 64   1729     2.97     65.4
128x 80x 96   1672     3.12     93.3
128x 80x128   1669     3.11    124.7
128x 80x160   1662     3.10    156.5
128x 80x192   1666     3.11    187.3
128x 96x 32   1746     3.03     38.4
128x 96x 64   1598     3.29     70.7
128x 96x 96   1584     3.29    106.1
128x 96x128   1578     3.28    142.0
128x 96x160   1585     3.29    176.6
128x 96x192   1582     3.29    212.4
128x112x 32   1653     3.35     40.5
128x112x 64   1519     3.44     79.0
128x112x 96   1514     3.43    118.9
128x112x128   1516     3.43    158.3
128x112x160   1507     3.41    199.0
128x112x192   1510     3.42    238.4
128x128x 32   1540     3.57     43.5
128x128x 64   1466     3.56     87.3
128x128x 96   1459     3.54    131.6
128x128x128   1453     3.52    176.2
128x128x160   1457     3.53    219.6
128x128x192   1454     3.53    264.1
128x144x 32   1488     3.61     48.4
128x144x 64   1458     3.54     98.7
128x144x 96   1456     3.53    148.3
128x144x128   1452     3.52    198.3
128x144x160   1453     3.52    247.8
128x144x192   1454     3.53    297.1
128x160x 32   1480     3.59     54.1
128x160x 64   1459     3.54    109.6
128x160x 96   1456     3.53    164.9
128x160x128   1456     3.53    219.8
128x160x160   1455     3.53    274.9
128x160x192   1453     3.52    330.4
128x176x 32   1479     3.59     59.5
128x176x 64   1457     3.53    120.8
128x176x 96   1458     3.54    181.0
128x176x128   1454     3.53    242.0
128x176x160   1454     3.53    302.6
128x176x192   1454     3.53    363.0
128x192x 32   1471     3.57     65.3
128x192x 64   1455     3.53    131.9
128x192x 96   1454     3.53    198.1
128x192x128   1452     3.52    264.4
128x192x160   1453     3.52    330.3
128x192x192   1455     3.53    395.8
```

## NVFP4 MMA (standard and ultra)

```
NVIDIA B300 SXM6 AC: NVFP4 MMA on 148 SMs, random operands, ~1.0 s per shape
Type   M x  N x  K    MHz  PFLOP/s  ns/MMA
NVFP4  128x 16x 64   1905     1.10     35.2
NVFP4  128x 16x128   1905     1.33     58.3
NVFP4  128x 16x192   1905     1.41     82.4
NVFP4  128x 32x 64   1905     2.21     35.2
NVFP4  128x 32x128   1905     2.66     58.3
NVFP4  128x 32x192   1905     2.82     82.4
NVFP4  128x 48x 64   1905     3.31     35.2
NVFP4  128x 48x128   1905     4.00     58.3
NVFP4  128x 48x192   1905     4.24     82.4
NVFP4  128x 64x 64   1905     4.41     35.2
NVFP4  128x 64x128   1889     5.28     58.8
NVFP4  128x 64x192   1846     5.44     85.7
NVFP4  128x 80x 64   1892     5.48     35.4
NVFP4  128x 80x128   1772     6.16     63.0
NVFP4  128x 80x192   1718     6.37     91.4
NVFP4  128x 96x 64   1796     6.19     37.6
NVFP4  128x 96x128   1669     6.90     67.5
NVFP4  128x 96x192   1655     6.86    101.8
NVFP4  128x112x 64   1711     6.92     39.2
NVFP4  128x112x128   1586     7.15     76.0
NVFP4  128x112x192   1583     7.14    114.1
NVFP4  128x128x 64   1610     7.45     41.7
NVFP4  128x128x128   1522     7.38     84.1
NVFP4  128x128x192   1517     7.36    126.6
NVFP4  128x144x 64   1562     7.58     46.1
NVFP4  128x144x128   1524     7.39     94.5
NVFP4  128x144x192   1519     7.36    142.2
NVFP4  128x160x 64   1568     7.56     51.3
NVFP4  128x160x128   1534     7.44    104.3
NVFP4  128x160x192   1527     7.41    157.2
NVFP4  128x176x 64   1558     7.55     56.5
NVFP4  128x176x128   1533     7.44    114.8
NVFP4  128x176x192   1529     7.39    173.2
NVFP4  128x192x 64   1551     7.50     62.1
NVFP4  128x192x128   1534     7.42    125.5
NVFP4  128x192x192   1529     7.37    189.5
ultra  128x 16x 96   1895     1.59     36.5
ultra  128x 16x192   1905     1.88     62.0
ultra  128x 32x 96   1905     3.21     36.2
ultra  128x 32x192   1905     3.70     63.0
ultra  128x 48x 96   1905     4.82     36.2
ultra  128x 48x192   1905     5.04     69.3
ultra  128x 64x 96   1888     6.10     38.1
ultra  128x 64x192   1857     6.00     77.5
ultra  128x 80x 96   1819     6.75     43.1
ultra  128x 80x192   1788     6.66     87.4
ultra  128x 96x 96   1753     7.28     48.0
ultra  128x 96x192   1734     7.20     96.9
ultra  128x112x 96   1715     7.72     52.8
ultra  128x112x192   1703     7.66    106.3
ultra  128x128x 96   1668     8.09     57.5
ultra  128x128x192   1657     8.03    116.0
ultra  128x144x 96   1620     8.31     63.1
ultra  128x144x192   1612     8.28    126.5
ultra  128x160x 96   1574     8.48     68.6
ultra  128x160x192   1566     8.44    137.9
ultra  128x176x 96   1534     8.60     74.4
ultra  128x176x192   1527     8.58    149.3
ultra  128x192x 96   1496     8.69     80.3
ultra  128x192x192   1498     8.70    160.6
```

## Attention micro, FP8

```
NVIDIA B300 SXM6 AC: (Q K^T) V, FP8, M=N=D=128, 148 SMs, random operands, ~1.0 s per row
Mode                            MHz  PFLOP/s  ns/block clk/block clk/conv
mma only                       1494     3.62     342.8     512.0 1899999898
no waits 2 buf 4w              1410     3.42     363.1     512.0       447
convert 3 buf 4w 2 issuers     1456     3.16     392.6     571.7       572
FA4-style 2 Q tiles            1483     3.09     401.5     595.6
FA4-style 2 Q tiles split      1609     2.97     418.4     673.1
```

## Attention micro, NVFP4 QK + FP8 PV

```
NVIDIA B300 SXM6 AC: (Q K^T) V, NVFP4 QK + FP8 PV, M=N=128, Dv=128, 148 SMs, random operands, ~1.0 s per row
Mode                       MHz  PFLOP/s  ns/block clk/block  ideal
mma only, QK D=128        1707     5.52     225.0     384.0    384
convert, QK D=128         1576     4.22     294.3     463.7    384
2 converts, QK D=128      1524     4.34     286.1     436.1    384
mma only, QK D=192        1519     5.26     295.0     448.0    448
convert, QK D=192         1459     4.88     317.8     463.6    448
2 converts, QK D=192      1463     4.90     316.6     463.0    448
all-NVFP4 mma only        1587     7.69     161.3     256.0    256
all-NVFP4 2 converts      1900     2.57     482.2     916.3    256
all-NVFP4 cvt-log2        1904     3.62     343.2     653.5    256
```
