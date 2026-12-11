# Flash and static RAM, from the linked firmware (no board)

From the symbol tables of the two firmwares. First built 2026-11-22 at `b88a3c9`, before any board; rebuilt 2026-11-29 at `671b9f2`, the images that were flashed and measured (`../README.md`). Every figure in the table below is the same in both builds; of the image totals in the JSON only those of the RP2040 firmware moved, by 8 bytes of text and 4 of bss. "Raspberry Pi Pico" in the table is the RP2040 board described in `../README.md`. Time and stack are in `../README.md`; energy was not measured.

- **Model:** the tree of bench2026 run `credit-risk`, seed 0, DT-6 and DT-12 (same data, split, preprocessing and model as `experiments/bench2026/run.py`). 26 features after preprocessing, 2 classes, `min_precision` 0.95, literal merging on.
- **Data on the device:** 500 background rows drawn from the run's B split (for `online`), 200 instances from the run's picked instances (test data, excluded below).
- **Header:** `python -m edge.export_c --bench credit-risk DT-6 0 --n-background 500 --n-test 200 --out edge/firmware/generated/gpe_model.h` (and `DT-12`). On the Mac the host build of the firmware loop gave `ok` = 1 on all 600 calls of every method, both trees.
- **ESP32-S3:** ESP-IDF v6.1 (`espressif/idf:v6.1` image), xtensa-esp-elf-gcc 15.2.0, `-O2`.
- **RP2040:** Pico SDK 2.3.1, Arm GNU Toolchain 15.2.Rel1 (arm-none-eabi-gcc 15.2.1), image from `edge/docker/pico.Dockerfile`.
- **Counted by** `python -m edge.collect sizes`; method definitions are in `edge/README.md`, "What is measured". Raw JSON next to this file.

| Board | Tree | Method | Flash, B | of it code, B | of it const data, B | Static RAM, B |
|---|---|---|---:|---:|---:|---:|
| ESP32-S3 SuperMini | DT-6: 73 nodes, 37 leaves | predict | 1002 | 114 | 888 | 0 |
| ESP32-S3 SuperMini | DT-6: 73 nodes, 37 leaves | compiled | 1642 | 717 | 925 | 0 |
| ESP32-S3 SuperMini | DT-6: 73 nodes, 37 leaves | online | 55513 | 1107 | 54406 | 0 |
| ESP32-S3 SuperMini | DT-6: 73 nodes, 37 leaves | shap | 2938 | 1462 | 1476 | 792 |
| ESP32-S3 SuperMini | DT-6: 73 nodes, 37 leaves | axp | 2138 | 1250 | 888 | 0 |
| ESP32-S3 SuperMini | DT-12: 693 nodes, 347 leaves | predict | 8132 | 114 | 8018 | 0 |
| ESP32-S3 SuperMini | DT-12: 693 nodes, 347 leaves | compiled | 9429 | 717 | 8712 | 0 |
| ESP32-S3 SuperMini | DT-12: 693 nodes, 347 leaves | online | 62643 | 1107 | 61536 | 0 |
| ESP32-S3 SuperMini | DT-12: 693 nodes, 347 leaves | shap | 15028 | 1462 | 13566 | 1896 |
| ESP32-S3 SuperMini | DT-12: 693 nodes, 347 leaves | axp | 9268 | 1250 | 8018 | 0 |
| Raspberry Pi Pico | DT-6: 73 nodes, 37 leaves | predict | 1048 | 160 | 888 | 0 |
| Raspberry Pi Pico | DT-6: 73 nodes, 37 leaves | compiled | 1791 | 866 | 925 | 0 |
| Raspberry Pi Pico | DT-6: 73 nodes, 37 leaves | online | 55612 | 1206 | 54406 | 0 |
| Raspberry Pi Pico | DT-6: 73 nodes, 37 leaves | shap | 2998 | 1522 | 1476 | 792 |
| Raspberry Pi Pico | DT-6: 73 nodes, 37 leaves | axp | 2236 | 1348 | 888 | 0 |
| Raspberry Pi Pico | DT-12: 693 nodes, 347 leaves | predict | 8178 | 160 | 8018 | 0 |
| Raspberry Pi Pico | DT-12: 693 nodes, 347 leaves | compiled | 9578 | 866 | 8712 | 0 |
| Raspberry Pi Pico | DT-12: 693 nodes, 347 leaves | online | 62742 | 1206 | 61536 | 0 |
| Raspberry Pi Pico | DT-12: 693 nodes, 347 leaves | shap | 15088 | 1522 | 13566 | 1896 |
| Raspberry Pi Pico | DT-12: 693 nodes, 347 leaves | axp | 9366 | 1348 | 8018 | 0 |

Reading the table:

- `online` carries the background: 500 rows × 26 features × 4 bytes = 52 000 bytes of its const data. It scales with the number of background rows; the tree adds little.
- `compiled` costs the tree plus one mask per leaf: 37 and 925 bytes over `predict` on DT-6 (ESP32-S3), 694 bytes on DT-12.
- `shap` needs the node covers and leaf values (about 1.7 times the tree) and the only static RAM, a workspace sized by the depth limit `GPE_MAX_DEPTH` = 16.
- Code sizes do not depend on the tree; differences between the boards are the instruction sets (Xtensa LX7, Cortex-M0+).
- Flash is per method, symbol sizes from `nm -S`: code the compiler inlined into another function counts there. Firmware images as a whole (ESP-IDF, FreeRTOS, USB, Pico SDK) are not in the table.

## Second series, 2026-12-11

The eight trees of the second series in `../README.md` (DT-6 and DT-12 of bench2026 runs `adult`, `heloc`, `magic`, `spambase`, seed 0), built at `bd08ded` with the same containers and counted the same way. Flash per method in bytes; static RAM is zero for every method except `shap`. Per-symbol detail is in the JSON files `<board>_<dataset>_<DT>.json`.

| Board | Tree | predict | compiled | online | shap | axp | shap static RAM, B |
|---|---|---:|---:|---:|---:|---:|---:|
| ESP32-S3 SuperMini | `adult_DT-6` | 1347 | 2002 | 77858 | 3523 | 2483 | 880 |
| Raspberry Pi Pico | `adult_DT-6` | 1393 | 2151 | 77957 | 3583 | 2581 | 880 |
| ESP32-S3 SuperMini | `adult_DT-12` | 14894 | 16779 | 91405 | 26494 | 16030 | 1984 |
| Raspberry Pi Pico | `adult_DT-12` | 14940 | 16928 | 91504 | 26554 | 16128 | 1984 |
| ESP32-S3 SuperMini | `heloc_DT-6` | 1439 | 2098 | 49950 | 3679 | 2575 | 768 |
| Raspberry Pi Pico | `heloc_DT-6` | 1485 | 2247 | 50049 | 3739 | 2673 | 768 |
| ESP32-S3 SuperMini | `heloc_DT-12` | 13813 | 15604 | 62324 | 24661 | 14949 | 1872 |
| Raspberry Pi Pico | `heloc_DT-12` | 13859 | 15753 | 62423 | 24721 | 15047 | 1872 |
| ESP32-S3 SuperMini | `magic_DT-6` | 1462 | 2122 | 23973 | 3718 | 2598 | 664 |
| Raspberry Pi Pico | `magic_DT-6` | 1508 | 2271 | 24072 | 3778 | 2696 | 664 |
| ESP32-S3 SuperMini | `magic_DT-12` | 13813 | 15604 | 36324 | 24661 | 14949 | 1768 |
| Raspberry Pi Pico | `magic_DT-12` | 13859 | 15753 | 36423 | 24721 | 15047 | 1768 |
| ESP32-S3 SuperMini | `spambase_DT-6` | 956 | 1594 | 117467 | 2860 | 2092 | 1040 |
| Raspberry Pi Pico | `spambase_DT-6` | 1002 | 1743 | 117566 | 2920 | 2190 | 1040 |
| ESP32-S3 SuperMini | `spambase_DT-12` | 3003 | 3854 | 119514 | 6331 | 4139 | 2144 |
| Raspberry Pi Pico | `spambase_DT-12` | 3049 | 4003 | 119613 | 6391 | 4237 | 2144 |

Over all ten trees `compiled` adds 638-1885 bytes to `predict` on the ESP32-S3 and 741-1988 on the RP2040; `online` takes 24-120 KB, nearly all of it the 500 background rows, whose size grows with the number of features (10 on magic, 57 on spambase).
