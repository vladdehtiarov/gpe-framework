# Measurements on the boards, 2026-11-29 and 2026-12-11

Time, stack and agreement with the Python package for the five methods of `edge/README.md`, on two boards: two credit-risk trees on 2026-11-29 (the sections below), eight more trees on 2026-12-11 (the last section). Flash and static RAM of the same firmware images are in `sizes/`.

## What ran

- **Trees:** bench2026 run `credit-risk`, seed 0, DT-6 (73 nodes, 37 leaves) and DT-12 (693 nodes, 347 leaves); 26 features after preprocessing, 2 classes, `min_precision` 0.95, literal merging on. Exported with `python -m edge.export_c --bench credit-risk DT-6 0 --n-background 500 --n-test 200` (and `DT-12`): 500 background rows from the run's B split, the run's 200 picked instances.
- **Firmware:** commit `671b9f2` (the id the firmware prints; `f216fc9` in this repository, see `../../COMMIT_IDS.md`), built in containers with `GPE_GIT_SHA` passed in: `espressif/idf:v6.1` (ESP-IDF v6.1, xtensa-esp-elf-gcc 15.2.0, `-O2`) and the image of `edge/docker/pico.Dockerfile` (Pico SDK 2.3.1, arm-none-eabi-gcc 15.2.1, `-O2`). On the Mac the host build of the firmware loop gave `ok` = 1 on all 600 calls of every method, both trees, before flashing.
- **Per board and tree:** one flash, then `python -m edge.collect capture --runs 5`: five consecutive passes of the benchmark loop without a reset between them. One pass is 200 instances x 3 calls for the empty call and each method, so 3000 calls per method, board and tree.
- **Host:** MacBook, boards on USB, one at a time.

SHA-256 of the flashed images:

| Image | SHA-256 |
|---|---|
| ESP32-S3, DT-6, `gpe_edge_bench.bin` | `056a80327231bc645bc96ba73baaed129795ebd69be735d49b7a521ab6c55caf` |
| ESP32-S3, DT-12, `gpe_edge_bench.bin` | `48808100aea128557f607cbaa8bfef69bd08ebdd79002412f1287c9137b547e7` |
| RP2040, DT-6, `gpe_edge_bench.uf2` | `b320273025d5259506935c2dcf2c10c74eeaa57bd726a4c383e5d38d5e6bdee0` |
| RP2040, DT-12, `gpe_edge_bench.uf2` | `cc60bd2a9418f62780b6c339a3e91d0650d90e1f3d2abab4cdd7ebbeb4866ec7` |

## The boards

- **ESP32-S3 SuperMini** (not an Espressif board). `esptool` reports ESP32-S3 (QFN56) revision v0.2, embedded flash 4 MB (XMC), embedded PSRAM 2 MB, 40 MHz crystal, USB-Serial/JTAG: `esp32s3-supermini_chip.txt`. PSRAM is off in the build. Core clock 240 MHz.
- **RP2040 board in the Raspberry Pi Pico layout, USB Type-C socket.** The silkscreen reads "Raspberry Pi Pico (c) 2020", but the Raspberry Pi Pico has a micro-USB socket, so this is another maker's board. The chip carries the Raspberry Pi logo; the boot ROM reports "UF2 Bootloader v3.0, Model: Raspberry Pi RP2" (`rpi-pico-rp2040_bootrom.txt`). The flash chip was not identified. The firmware read the system clock back as 125 MHz. The files keep the identifier `rpi-pico-rp2040`.

## Results

Median over the 2000 warm calls (repetitions 1 and 2 of 200 instances, 5 passes), net of the empty call, in microseconds. Full tables with cycles, p95, p99, first-call medians, flash and stack: `credit-risk_DT-6/table.md`, `credit-risk_DT-12/table.md`.

| Method | ESP32-S3, DT-6 | ESP32-S3, DT-12 | RP2040, DT-6 | RP2040, DT-12 |
|---|---:|---:|---:|---:|
| predict | 0.83 | 1.56 | 6.62 | 12.68 |
| compiled | 2.63 | 4.54 | 13.06 | 23.62 |
| axp | 20.06 | 53.92 | 67.94 | 187.37 |
| shap | 1028.63 | 21530.53 | 8097.80 | 173731.70 |
| online | 4471.85 | 9465.50 | 8323.81 | 15885.86 |

- **Agreement:** 3000 of 3000 calls of every method equal the Python reference, on both boards and both trees (rule hash for `compiled`, `online`, `axp`; within 1e-4 of `shap.TreeExplainer` for `shap`; class for `predict`).
- **Run to run:** the per-pass medians of `predict`, `compiled` and `axp` differ by at most half a cycle between the five passes on the ESP32-S3 and by at most 101 cycles on the RP2040 board (`axp` on DT-12, 0.43 %; zero for the other five method and tree pairs); for `online` and `shap` they differ by at most 0.12 %.
- **Counter against the microsecond timer:** for the methods that take a millisecond or more per call, the mean call time from the cycle counts and the wall time of the method's loop divided by the calls agree within 1 %. For the short methods the loop time also holds the result checks and bookkeeping between calls, so it is larger.
- **Stack above an empty call, largest of the five passes, bytes:** ESP32-S3 `compiled` 208 and 400, `online` 704 and 704, `shap` 1024 and 1696, `axp` 672 and 672 (DT-6, DT-12); RP2040 `compiled` 272 and 296, `online` 480 and 480, `shap` 768 and 1224, `axp` 600 and 604. The figure moves between passes by up to 192 bytes on the ESP32-S3 and 276 on the RP2040 board, and `predict` on the RP2040 board reads between -96 and 80 bytes: interrupt frames land in the painted region, so the figure is good to a few hundred bytes and is not a bound. The tables print the median over the passes.

## What went wrong first

- **The 24-bit counter on the RP2040.** The first firmware (commit `425e790`) read SysTick alone, 24 bits, 134 ms at 125 MHz. TreeSHAP on DT-12 takes 174 ms per call there, so the counter wrapped once and the call read as 39.5 ms; the microsecond timer over the loop gave 173.5 ms per call, which is how it was seen. The capture is kept in `first_attempt_24bit_counter/` and is not a result. Commit `671b9f2` counts SysTick reloads in its interrupt; all four board and tree pairs were then flashed and captured at that commit (the captures of the other three pairs made at `425e790` were not kept).
- **Flash size of the ESP32-S3 image.** `sdkconfig.defaults` named the 4 MB option wrongly, the build ignored it and wrote 2 MB into the image header. Fixed in `425e790` before any kept capture.

## Not measured

Energy; a cold instruction cache; clock accuracy against an external reference; trees deeper than 12, forests, other boards. Interrupts stayed enabled, so p95 and p99 can hold timer and USB interrupts.

# Second series, 2026-12-11: eight more trees

The same two boards, measured again on eight more bench2026 trees so that the results do not rest on one dataset: DT-6 and DT-12 of runs `adult`, `heloc`, `magic` and `spambase`, seed 0.

- **Trees:** exported as above, `python -m edge.export_c --bench <dataset> <DT-6|DT-12> 0 --n-background 500 --n-test 200`: 500 background rows from the run's B split, the run's 200 picked instances, `min_precision` 0.95, literal merging on. From 10 to 57 features after preprocessing and from 69 to 1281 nodes (table below).
- **Firmware:** commit `bd08ded`, built in the same two containers with `GPE_GIT_SHA=bd08ded`. Between `f216fc9` and `bd08ded` nothing under `edge/c/`, `edge/firmware/` or `edge/export_c.py` changed except one comment line in `edge/firmware/esp32s3/main/main.c`. Before flashing, the host build of every header gave `ok` = 1 on all calls.
- **Per board and tree:** one flash, then `python -m edge.collect capture --runs 5`, as in the first series. The ESP32-S3 SuperMini ran first, then the RP2040 board, one board on USB at a time.
- **File names:** the captures were taken from a working tree with untracked build outputs, so `edge.collect` first tagged them `bd08ded7ca-dirty`; the tag was shortened to `bd08ded` afterwards. The firmware itself prints `git=bd08ded` in every `# begin` line.
- **Agreement:** every call of every method on every one of the 16 board and tree pairs equals the Python reference (`ok` = 1 in all `*_calls.csv`; 16 200 or 16 800 rows per capture including the empty call).

Median of the warm calls, net of the empty call, microseconds. Full tables: `<dataset>_<DT>/table.md`; flash and static RAM: `sizes/`.

| Tree | Nodes | Features | Board | predict | compiled | axp | shap | online |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `adult_DT-6` | 103 | 37 | ESP32-S3 | 0.83 | 2.31 | 25.71 | 1366.05 | 8172.44 |
| `adult_DT-6` | 103 | 37 | RP2040 | 6.63 | 12.76 | 86.20 | 10796.71 | 9958.29 |
| `adult_DT-12` | 1281 | 37 | ESP32-S3 | 1.60 | 4.99 | 81.23 | 41589.75 | 12949.88 |
| `adult_DT-12` | 1281 | 37 | RP2040 | 12.71 | 25.15 | 286.40 | 335259.30 | 20784.33 |
| `heloc_DT-6` | 111 | 23 | ESP32-S3 | 0.85 | 2.63 | 19.35 | 1278.54 | 5724.05 |
| `heloc_DT-6` | 111 | 23 | RP2040 | 6.62 | 13.08 | 66.39 | 9695.10 | 8829.78 |
| `heloc_DT-12` | 1187 | 23 | ESP32-S3 | 1.58 | 5.14 | 69.86 | 34234.77 | 11655.36 |
| `heloc_DT-12` | 1187 | 23 | RP2040 | 12.70 | 25.78 | 238.31 | 269271.44 | 20000.98 |
| `magic_DT-6` | 113 | 10 | ESP32-S3 | 0.85 | 2.99 | 22.28 | 1273.46 | 817.76 |
| `magic_DT-6` | 113 | 10 | RP2040 | 6.62 | 14.23 | 78.96 | 9595.85 | 6948.19 |
| `magic_DT-12` | 1187 | 10 | ESP32-S3 | 1.60 | 5.02 | 51.17 | 25049.41 | 1557.52 |
| `magic_DT-12` | 1187 | 10 | RP2040 | 12.71 | 25.20 | 179.75 | 189243.78 | 14144.92 |
| `spambase_DT-6` | 69 | 57 | ESP32-S3 | 0.82 | 2.64 | 26.80 | 1015.09 | 8255.33 |
| `spambase_DT-6` | 69 | 57 | RP2040 | 6.60 | 14.14 | 84.72 | 8160.79 | 10098.91 |
| `spambase_DT-12` | 247 | 57 | ESP32-S3 | 1.55 | 4.98 | 77.33 | 7798.69 | 23338.13 |
| `spambase_DT-12` | 247 | 57 | RP2040 | 12.65 | 25.02 | 240.90 | 65988.22 | 26706.31 |

Over all ten trees of both series: `compiled` takes 2.31-5.14 us on the ESP32-S3 and 12.76-25.78 us on the RP2040 board; `shap` goes from 1.0 ms (spambase DT-6, ESP32-S3) to 335 ms (adult DT-12, RP2040); `online` from 0.82 ms (magic DT-6, ESP32-S3) to 26.7 ms (spambase DT-12, RP2040). The ratio of `online` time between the boards, near 1.7-1.9 on the credit-risk trees, is 1.1-1.6 on adult, heloc and spambase and 8.5-9.1 on magic; why magic is so much faster on the ESP32-S3 was not looked into. The largest stack above an empty call in the tables is still 1696 bytes (`shap`, credit-risk DT-12, ESP32-S3).

SHA-256 of the flashed images:

| Tree | ESP32-S3, `gpe_edge_bench.bin` | RP2040, `gpe_edge_bench.uf2` |
|---|---|---|
| `adult_DT-6` | `c48f4d1633d08ecaec39df169db56d218836bca4a6a70325a70304d657a1af87` | `2986a6347ff9c9a0aca6830bd891c5016f08096fc6183d66b0ab7f62e4655254` |
| `adult_DT-12` | `71d0eedebb3ae0324bcb6212130ae1af05e08086e34646d1c972517390173f58` | `70aacd26eeb1f1f347261fbc2b50c1e294e6264542cc1b24623c869201fe3bed` |
| `heloc_DT-6` | `c4ec4bd99d80673f7a7845186ea283ef8658e677fd0a10e14b26433e238e4009` | `952a44909e32d65eaa18401d204bd9c40a18a66a90d08718e8253216d9de2b9a` |
| `heloc_DT-12` | `05368f35c0585d08e8af8b0f70b95ac92bee131803a2d896df37e65c16b97694` | `71a92690a8b9b19bb4bb6d37360943f49a1629d646a83293f6b3559904958d3f` |
| `magic_DT-6` | `c2cad92ff5b883bb8718c9901a7027bc0363c9019bfca1a33a7101ae6bf4eee4` | `22ee38c0abfecee6b46a3940643d60021619a0d6c26a2640cf626150343ef5a8` |
| `magic_DT-12` | `b01748e063348a5c9efb016c5e158731676345af87e5021c285f0eb100081bfb` | `241b2990591855681ee68bec736a06dce7e34a082a12f5030238580f26744f58` |
| `spambase_DT-6` | `b6d91b4f523d40b720ee6cdc662ac670f3a836ccdd821ae4807b87f99ef9c009` | `1a9cef4311d1c66cfc9d86cab333e4e257b33a21604206cff5d458733d5ebad1` |
| `spambase_DT-12` | `fcd4292d4fa0c491615d8a0aa5933ad6d168a49559c5aee26f46120aec968082` | `98b55fc4d84556e033a4416701e67250956d70d947a92e1fc8ab3b7d5752758b` |
