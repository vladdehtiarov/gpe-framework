### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 113 nodes, 10 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 203 [203-203] | 0.85 | 0.87 | 0.87 | 0.85 | 1.43 | 0 | 0 | 100.00 | - |
| compiled | 717 [717-717] | 2.99 | 3.31 | 3.33 | 2.99 | 2.07 | 0 | 208 | 100.00 | 3 |
| online | 196262 [196262-196262] | 817.76 | 1108.41 | 1166.77 | 817.76 | 23.41 | 0 | 656 | 100.00 | 3 |
| shap | 305631 [305634-305634] | 1273.46 | 1282.86 | 1285.13 | 1273.62 | 3.63 | 664 | 1024 | 100.00 | - |
| axp | 5348 [5348-5348] | 22.28 | 34.08 | 42.71 | 23.80 | 2.54 | 0 | 624 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 113 nodes, 10 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 827 [827-827] | 6.62 | 6.66 | 7.86 | 7.79 | 1.47 | 0 | 0 | 100.00 | - |
| compiled | 1779 [1779-1779] | 14.23 | 15.38 | 17.00 | 15.13 | 2.22 | 0 | 248 | 100.00 | 3 |
| online | 868524 [868412-868601] | 6948.19 | 9900.31 | 10396.70 | 7003.08 | 23.51 | 0 | 456 | 100.00 | 3 |
| shap | 1199482 [1199466-1199482] | 9595.85 | 9800.13 | 9856.52 | 9598.97 | 3.69 | 664 | 600 | 100.00 | - |
| axp | 9870 [9848-9895] | 78.96 | 127.79 | 141.94 | 81.64 | 2.63 | 0 | 432 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

