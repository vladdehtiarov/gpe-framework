### esp32s3-supermini
Counter CCOUNT at 240 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 111 nodes, 23 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 30 [30-30] | 0.12 | 0.12 | 0.12 | 0.12 | n/a | n/a | 0 | - | - |
| predict | 203 [203-203] | 0.85 | 0.88 | 0.88 | 0.85 | 1.41 | 0 | 0 | 100.00 | - |
| compiled | 632 [632-632] | 2.63 | 3.35 | 3.99 | 2.63 | 2.05 | 0 | 208 | 100.00 | 2 |
| online | 1373772 [1373784-1374010] | 5724.05 | 7953.35 | 8083.90 | 5651.60 | 48.78 | 0 | 704 | 100.00 | 2 |
| shap | 306848 [306847-306850] | 1278.54 | 1287.97 | 1290.22 | 1282.31 | 3.59 | 768 | 1024 | 100.00 | - |
| axp | 4645 [4645-4645] | 19.35 | 27.31 | 27.31 | 20.47 | 2.51 | 0 | 624 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

### rpi-pico-rp2040
Counter SysTick at 125 MHz (32 bits), 5 runs, 200 instances x 3 calls per run, tree depth 6, 111 nodes, 23 features, 500 background rows; git bd08ded.

| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | Matches reference, % | Literals, median |
|---|---|---|---|---|---|---|---|---|---|---|
| empty call (counter cost, subtracted) | 54 [54-54] | 0.43 | 0.43 | 0.43 | 0.43 | n/a | n/a | 0 | - | - |
| predict | 828 [828-828] | 6.62 | 7.46 | 9.05 | 8.21 | 1.45 | 0 | 0 | 100.00 | - |
| compiled | 1635 [1635-1635] | 13.08 | 16.66 | 17.94 | 14.22 | 2.19 | 0 | 176 | 100.00 | 2 |
| online | 1103722 [1103476-1103819] | 8829.78 | 11642.19 | 11665.86 | 8953.82 | 48.88 | 0 | 456 | 100.00 | 2 |
| shap | 1211888 [1211852-1211920] | 9695.10 | 9787.59 | 9809.69 | 9703.81 | 3.65 | 768 | 608 | 100.00 | - |
| axp | 8299 [8282-8298] | 66.39 | 90.07 | 90.10 | 68.75 | 2.61 | 0 | 432 | 100.00 | 5 |

Cycles are counter ticks of the first line, net of the empty call except in its own row; the median and the percentiles pool the calls of all runs, the bracket is the interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree it needs; test vectors and result buffers are not counted. Stack is the painted-stack figure minus the same figure for an empty call.

