### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 103 nodes, 37 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 200 [200-200] | 0.83 | 0.87 | 0.87 | 0.85 | 1.32 | 0 | 0 | 100.00 | - |
| compiled | 554 [554-554] | 2.31 | 2.98 | 2.98 | 2.31 | 1.96 | 0 | 208 | 100.00 | 1 |
| online | 1961385 [1961374-1961388] | 8172.44 | 9295.41 | 9979.29 | 7931.52 | 76.03 | 0 | 704 | 100.00 | 1 |
| shap | 327853 [327853-327853] | 1366.05 | 1387.78 | 1392.68 | 1370.50 | 3.44 | 880 | 1024 | 100.00 | - |
| axp | 6171 [6171-6171] | 25.71 | 52.75 | 55.95 | 27.48 | 2.42 | 0 | 624 | 100.00 | 4 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 103 nodes, 37 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 829 [827-829] | 6.63 | 7.04 | 8.61 | 8.24 | 1.36 | 0 | 12 | 100.00 | - |
| compiled | 1595 [1595-1630] | 12.76 | 14.98 | 16.62 | 14.42 | 2.10 | 0 | 264 | 100.00 | 1 |
| online | 1244786 [1244308-1245650] | 9958.29 | 12709.40 | 12733.93 | 10118.88 | 76.13 | 0 | 480 | 100.00 | 1 |
| shap | 1349588 [1349563-1349605] | 10796.71 | 10896.51 | 10902.75 | 10800.16 | 3.50 | 880 | 616 | 100.00 | - |
| axp | 10775 [10775-10775] | 86.20 | 173.48 | 181.69 | 87.89 | 2.52 | 0 | 432 | 100.00 | 4 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

