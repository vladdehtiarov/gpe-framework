### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 73 nodes, 26 features, 500 background rows; git 671b9f2.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 200 [200-200] | 0.83 | 0.85 | 0.86 | 0.83 | 0.98 | 0 | 0 | 100.00 | - |
| compiled | 632 [632-632] | 2.63 | 2.97 | 2.98 | 2.63 | 1.60 | 0 | 208 | 100.00 | 2 |
| online | 1073244 [1073105-1073244] | 4471.85 | 10157.94 | 11781.19 | 4728.51 | 54.21 | 0 | 704 | 100.00 | 2 |
| shap | 246871 [246871-246871] | 1028.63 | 1041.13 | 1044.35 | 1033.23 | 2.87 | 792 | 1024 | 100.00 | - |
| axp | 4815 [4815-4815] | 20.06 | 27.60 | 29.95 | 20.06 | 2.09 | 0 | 624 | 100.00 | 4 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 73 nodes, 26 features, 500 background rows; git 671b9f2.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 53 [53-53] | 0.42 | 0.42 | 0.42 | 0.42 | n/a | n/a | 0 | - | - |
| predict | 827 [827-827] | 6.62 | 7.00 | 7.83 | 7.42 | 1.02 | 0 | 0 | 100.00 | - |
| compiled | 1632 [1632-1632] | 13.06 | 14.96 | 15.80 | 14.10 | 1.75 | 0 | 248 | 100.00 | 2 |
| online | 1040476 [1040362-1040511] | 8323.81 | 11230.10 | 11612.13 | 8505.54 | 54.31 | 0 | 464 | 100.00 | 2 |
| shap | 1012225 [1012225-1012266] | 8097.80 | 8277.20 | 8302.72 | 8104.76 | 2.93 | 792 | 600 | 100.00 | - |
| axp | 8493 [8493-8493] | 67.94 | 91.17 | 96.42 | 70.05 | 2.18 | 0 | 456 | 100.00 | 4 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

