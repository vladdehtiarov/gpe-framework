### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1281 nodes, 37 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 383 [383-383] | 1.60 | 1.62 | 1.64 | 5.43 | 14.54 | 0 | 0 | 100.00 | - |
| compiled | 1198 [1198-1198] | 4.99 | 6.00 | 8.92 | 8.28 | 16.39 | 0 | 400 | 100.00 | 3 |
| online | 3107972 [3107972-3107990] | 12949.88 | 31945.41 | 32105.31 | 12979.34 | 89.26 | 0 | 704 | 100.00 | 3 |
| shap | 9981539 [9981494-9981571] | 41589.75 | 42111.31 | 43125.10 | 41602.05 | 25.87 | 1984 | 1696 | 100.00 | - |
| axp | 19496 [19496-19496] | 81.23 | 119.86 | 134.28 | 88.80 | 15.65 | 0 | 624 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1281 nodes, 37 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 1589 [1589-1589] | 12.71 | 13.90 | 14.74 | 17.15 | 14.59 | 0 | 40 | 100.00 | - |
| compiled | 3144 [3144-3144] | 25.15 | 29.12 | 37.97 | 29.68 | 16.53 | 0 | 256 | 100.00 | 3 |
| online | 2598042 [2597234-2597838] | 20784.33 | 37881.97 | 39884.53 | 20980.30 | 89.36 | 0 | 480 | 100.00 | 3 |
| shap | 41907413 [41908266-41909786] | 335259.30 | 338628.68 | 339292.78 | 335157.29 | 25.93 | 1984 | 1232 | 100.00 | - |
| axp | 35800 [35742-35836] | 286.40 | 410.57 | 466.21 | 299.40 | 15.75 | 0 | 432 | 100.00 | 9 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

