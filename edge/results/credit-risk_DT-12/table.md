### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 693 nodes, 26 features, 500 background rows; git 671b9f2.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 376 [376-376] | 1.56 | 1.62 | 1.62 | 1.57 | 7.94 | 0 | 0 | 100.00 | - |
| compiled | 1089 [1088-1088] | 4.54 | 6.53 | 8.00 | 4.55 | 9.21 | 0 | 352 | 100.00 | 3 |
| online | 2271721 [2271472-2271682] | 9465.50 | 19775.64 | 20794.02 | 9375.41 | 61.17 | 0 | 704 | 100.00 | 3 |
| shap | 5167328 [5167338-5167352] | 21530.53 | 21759.64 | 21859.46 | 21529.39 | 14.68 | 1896 | 1696 | 100.00 | - |
| axp | 12940 [12940-12940] | 53.92 | 91.27 | 101.34 | 56.82 | 9.05 | 0 | 672 | 100.00 | 6 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 693 nodes, 26 features, 500 background rows; git 671b9f2.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 53 [53-53] | 0.42 | 0.42 | 0.42 | 0.42 | n/a | n/a | 0 | - | - |
| predict | 1585 [1585-1585] | 12.68 | 13.14 | 14.32 | 15.16 | 7.99 | 0 | 0 | 100.00 | - |
| compiled | 2952 [2952-2952] | 23.62 | 30.10 | 37.94 | 26.22 | 9.35 | 0 | 248 | 100.00 | 3 |
| online | 1985733 [1984799-1986683] | 15885.86 | 29484.13 | 30884.42 | 16210.46 | 61.27 | 0 | 456 | 100.00 | 3 |
| shap | 21716463 [21716004-21717351] | 173731.70 | 177293.87 | 177607.65 | 173753.64 | 14.73 | 1896 | 1224 | 100.00 | - |
| axp | 23421 [23332-23420] | 187.37 | 299.65 | 344.21 | 194.46 | 9.15 | 0 | 504 | 100.00 | 6 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

