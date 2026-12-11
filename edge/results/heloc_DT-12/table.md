### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1187 nodes, 23 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 380 [380-380] | 1.58 | 1.62 | 1.63 | 1.61 | 13.49 | 0 | 0 | 100.00 | - |
| compiled | 1234 [1234-1234] | 5.14 | 7.43 | 8.47 | 5.97 | 15.24 | 0 | 352 | 100.00 | 4 |
| online | 2797286 [2797252-2797292] | 11655.36 | 15149.89 | 15908.03 | 11982.05 | 60.86 | 0 | 704 | 100.00 | 4 |
| shap | 8216344 [8216283-8216474] | 34234.77 | 34672.56 | 34677.82 | 34244.11 | 24.08 | 1872 | 1696 | 100.00 | - |
| axp | 16766 [16756-16756] | 69.86 | 82.30 | 87.83 | 75.03 | 14.60 | 0 | 672 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1187 nodes, 23 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 1587 [1587-1587] | 12.70 | 13.57 | 15.51 | 17.50 | 13.53 | 0 | 0 | 100.00 | - |
| compiled | 3222 [3222-3228] | 25.78 | 32.65 | 36.41 | 31.14 | 15.38 | 0 | 248 | 100.00 | 4 |
| online | 2500122 [2500803-2501121] | 20000.98 | 29647.73 | 29682.71 | 20154.63 | 60.96 | 0 | 456 | 100.00 | 4 |
| shap | 33658930 [33657874-33659202] | 269271.44 | 273629.51 | 274607.34 | 269284.46 | 24.14 | 1872 | 1232 | 100.00 | - |
| axp | 29788 [29778-29787] | 238.31 | 283.66 | 305.40 | 252.72 | 14.69 | 0 | 504 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

