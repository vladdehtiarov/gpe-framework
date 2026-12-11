### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 69 nodes, 57 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 197 [197-197] | 0.82 | 0.83 | 0.85 | 2.33 | 0.93 | 0 | 0 | 100.00 | - |
| compiled | 633 [633-633] | 2.64 | 2.98 | 2.98 | 4.28 | 1.56 | 0 | 352 | 100.00 | 2 |
| online | 1981280 [1981255-1981380] | 8255.33 | 12036.81 | 14188.41 | 8276.79 | 114.71 | 0 | 656 | 100.00 | 2 |
| shap | 243620 [243604-243604] | 1015.09 | 1023.94 | 1026.32 | 1025.04 | 2.79 | 1040 | 1024 | 100.00 | - |
| axp | 6431 [6431-6431] | 26.80 | 27.63 | 29.24 | 32.66 | 2.04 | 0 | 624 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 69 nodes, 57 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 825 [825-825] | 6.60 | 7.42 | 7.83 | 8.22 | 0.98 | 0 | 0 | 100.00 | - |
| compiled | 1768 [1768-1768] | 14.14 | 14.58 | 15.88 | 15.16 | 1.70 | 0 | 256 | 100.00 | 2 |
| online | 1262364 [1262096-1262414] | 10098.91 | 11103.18 | 12416.32 | 10287.74 | 114.81 | 0 | 480 | 100.00 | 2 |
| shap | 1020098 [1020044-1020129] | 8160.79 | 8303.78 | 8312.17 | 8169.65 | 2.85 | 1040 | 656 | 100.00 | - |
| axp | 10590 [10590-10639] | 84.72 | 93.81 | 95.42 | 88.06 | 2.14 | 0 | 456 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

