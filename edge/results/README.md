# Measurements on the boards, 2026-11-29

Time, stack and agreement with the Python package for the five methods of `edge/README.md`, on two boards and two trees. Flash and static RAM of the same firmware images are in `sizes/`.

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

Energy; a cold instruction cache; clock accuracy against an external reference; other trees, datasets or boards. Interrupts stayed enabled, so p95 and p99 can hold timer and USB interrupts.
