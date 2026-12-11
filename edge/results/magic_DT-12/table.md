### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1187 nodes, 10 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 383 [383-383] | 1.60 | 1.63 | 1.65 | 1.60 | 13.49 | 0 | 0 | 100.00 | - |
| compiled | 1205 [1205-1205] | 5.02 | 6.53 | 8.44 | 5.03 | 15.24 | 0 | 352 | 100.00 | 3 |
| online | 373804 [373435-373834] | 1557.52 | 2844.90 | 2988.57 | 1598.66 | 35.47 | 0 | 704 | 100.00 | 3 |
| shap | 6011858 [6011844-6011871] | 25049.41 | 25231.40 | 25284.75 | 25050.10 | 24.08 | 1768 | 1696 | 100.00 | - |
| axp | 12280 [12259-12274] | 51.17 | 73.35 | 87.97 | 52.58 | 14.60 | 0 | 672 | 100.00 | 8 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 12, 1187 nodes, 10 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 1589 [1589-1589] | 12.71 | 13.54 | 14.78 | 15.88 | 13.53 | 0 | 32 | 100.00 | - |
| compiled | 3150 [3148-3150] | 25.20 | 31.08 | 36.45 | 28.12 | 15.38 | 0 | 256 | 100.00 | 3 |
| online | 1768115 [1767905-1768161] | 14144.92 | 26310.10 | 27863.22 | 14253.35 | 35.57 | 0 | 528 | 100.00 | 3 |
| shap | 23655472 [23654764-23656817] | 189243.78 | 194217.57 | 194885.49 | 189209.04 | 24.14 | 1768 | 1216 | 100.00 | - |
| axp | 22468 [22460-22477] | 179.75 | 253.03 | 322.43 | 187.87 | 14.69 | 0 | 432 | 100.00 | 8 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

