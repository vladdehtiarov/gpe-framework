### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 247 nodes, 57 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 371 [371-371] | 1.55 | 1.58 | 3.12 | 6.51 | 2.93 | 0 | 0 | 100.00 | - |
| compiled | 1196 [1196-1196] | 4.98 | 5.98 | 7.37 | 9.34 | 3.76 | 0 | 400 | 100.00 | 3 |
| online | 5601151 [5601048-5601176] | 23338.13 | 39572.76 | 41580.30 | 23854.12 | 116.71 | 0 | 704 | 100.00 | 3 |
| shap | 1871686 [1871668-1871721] | 7798.69 | 7890.27 | 7924.34 | 7809.54 | 6.18 | 2144 | 1696 | 100.00 | - |
| axp | 18560 [18560-18560] | 77.33 | 99.82 | 103.11 | 86.27 | 4.04 | 0 | 672 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 247 nodes, 57 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 1581 [1581-1581] | 12.65 | 14.25 | 15.15 | 16.30 | 2.98 | 0 | 0 | 100.00 | - |
| compiled | 3127 [3127-3127] | 25.02 | 28.63 | 31.46 | 28.72 | 3.91 | 0 | 256 | 100.00 | 3 |
| online | 3338289 [3338119-3338423] | 26706.31 | 37506.56 | 40863.09 | 27069.29 | 116.81 | 0 | 552 | 100.00 | 3 |
| shap | 8248528 [8248346-8248556] | 65988.22 | 67331.15 | 67652.07 | 66036.14 | 6.24 | 2144 | 1232 | 100.00 | - |
| axp | 30112 [30112-30112] | 240.90 | 318.94 | 324.23 | 247.62 | 4.14 | 0 | 432 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

