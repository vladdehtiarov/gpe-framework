# GPE on microcontrollers

Code to measure what one explanation of a decision-tree prediction costs on a microcontroller: time, flash, RAM and stack, for GPE and the two methods it is compared with.

**Status.** Both firmwares ran on boards on 2026-11-29: an ESP32-S3 SuperMini and an RP2040 board in the Raspberry Pi Pico layout, with the bench2026 credit-risk trees DT-6 and DT-12, at commit `671b9f2` (`f216fc9` in this repository, see `../COMMIT_IDS.md`). Every call of every method returned the value of the Python package. The measurements, the boards as identified and what went wrong on the first attempt are in `results/README.md`. Firmware: ESP-IDF v6.1 (`-O2`, warnings as errors) and Pico SDK 2.3.1 with arm-none-eabi-gcc 15.2.1, built in containers. Any number printed by the host tools (`board=host`) is a sanity check of the pipeline and is never an Edge result. Energy is out of scope.

## What is here

| Path | Content |
|---|---|
| `c/` | The library, C99, no `malloc`, no libm, no static state. `gpe_edge.h` is the API. |
| `export_c.py` | Fitted `DecisionTreeClassifier` + `compile_explanations` table + background rows -> `gpe_model.h` |
| `reference.py` | Python references the C code is checked against (rule hash, float32 rounding, abductive explanation) |
| `host/` | `harness.c` (run a method over a file of instances), `bench_host.c` (the firmware logic with host hooks), `Makefile` |
| `firmware/common/bench.c` | The benchmark loop shared by both boards |
| `firmware/esp32s3/` | ESP-IDF project for the ESP32-S3 SuperMini |
| `firmware/pico/` | Pico SDK project for the Raspberry Pi Pico |
| `collect.py` | `capture` the serial output, `sizes` from the ELF, `summary` table |
| `../tests/test_edge_ports.py` | Differential tests |

Methods, all on the same tree arrays:

| Method | What it does | Needs on the device |
|---|---|---|
| `predict` | Tree inference; the baseline | the tree |
| `compiled` | GPE-compiled: walk to the leaf, read the leaf's mask, return the kept literals | tree + one mask per leaf |
| `online` | GPE-online: greedy prune of the path on a background array, with the tie-breaking of `GPEExplainer._prune_phase` | tree + background rows, their classes, a small count table |
| `shap` | TreeSHAP, path-dependent, one tree (Lundberg et al., Algorithm 2) | tree + node covers + leaf values + a workspace |
| `axp` | Abductive explanation along the path (Ignatiev et al. 2019; Izza et al. 2020): drop a feature while every leaf reachable with the rest fixed keeps the class | the tree |

Details that matter when reading the numbers:

- Thresholds are stored as the largest float32 not above scikit-learn's float64 threshold, so `float32(x) <= stored` takes the branch scikit-learn takes. NaN follows `missing_go_to_left` per node. No float64 and no division of precisions occur on the device: GPE-online compares counts with a table `need[m]`, the least count `c` for which `c / m >= min_precision` holds in float64, and compares two precisions by cross multiplication.
- `online` does not compute the classes of the background rows; the exporter stores them (`gpe_bg_pred`). Computing them on the device would add one `predict` per background row once, at start.
- `axp` tries features in ascending index order and returns one subset-minimal sufficient set. It is not the rule GPE returns and has no precision threshold.
- `shap` returns float32 attributions for every class and the expected value. On a Cortex-M0+ (RP2040) all float arithmetic is software.
- The `ok` column of the results compares with the Python value stored in the header: rule hash equal for `compiled`, `online`, `axp`; within 1e-4 of `shap.TreeExplainer` for `shap`.

Limits: depth up to `GPE_MAX_DEPTH` (32 by default, 16 in both firmware projects), at most 65535 nodes, 32767 features, 65534 background rows, one output, at most 255 classes. The exporter refuses a tree outside these.

## 1. Set up the Mac

From the repository root, once:

```bash
cd GPE-Framework
.venv/bin/pip install pyserial          # shap and scikit-learn are already in the venv
brew install --cask gcc-arm-embedded    # arm-none-eabi-gcc, -nm, -size (Pico)
brew install cmake ninja picotool
git clone --depth 1 --recurse-submodules https://github.com/raspberrypi/pico-sdk ~/pico-sdk
export PICO_SDK_PATH=~/pico-sdk
brew tap espressif/eim && brew install eim && eim install   # ESP-IDF; see admin/Edge_закупівля_і_стенд.md
```

The commands for the ESP-IDF install follow `admin/Edge_закупівля_і_стенд.md`; activate it in each shell with the `export.sh` that `eim` reports.

## 2. Check the toolchain on the Mac, no board needed

```bash
cd GPE-Framework
.venv/bin/python -m pytest tests/test_edge_ports.py -q
```

It compiles the library with the host C compiler and compares it with Python (about 30 s). The tests skip when no C compiler exists.

## 3. Export the model

The model and the test instances must be the ones the results will be reported for. `--demo` uses synthetic data and exists only to try the toolchain; do not report it.

```bash
cd GPE-Framework
.venv/bin/python -m edge.export_c --dataset <name> --depth 6 --tau 0.95 \
    --n-background 500 --n-test 200 --out edge/firmware/generated/gpe_model.h
```

For the tree of a bench2026 run, with its data, split, preprocessing and instances, use `--bench <dataset> <model> <seed>` instead of `--dataset`, e.g. `--bench credit-risk DT-6 0`; the results in `results/sizes/` use it.

`<name>` is any name `experiments.datasets.loaders.get_dataset` knows. For another dataset save `X_train`, `y_train`, `X_test` with `np.savez` and pass `--npz file.npz`. Use `--no-simplify` to turn off merging of literals on one feature (it must then match the explainer you compare with).

The command prints the const data each method needs, in bytes, counted from the arrays written. The header also lists every array and its size. `--n-test` sets how many instances the board times; each is called 3 times per method. The plan asks for 1000 or more, which fits flash (1000 instances of 20 features is 80 KB) but lengthens a run.

Optionally check the header on the Mac: `make -C edge/host MODEL_DIR=../firmware/generated harness bench`, then `./edge/host/bench` runs the firmware logic with host hooks and every `ok` must be 1.

### Without installing the toolchains: Docker

Both firmwares build in containers, which is how `results/sizes/` was made:

```bash
docker run --rm -v "$PWD/edge":/w/edge espressif/idf:v6.1 bash -lc \
    'cd /w/edge/firmware/esp32s3 && idf.py set-target esp32s3 && idf.py build'
docker build -t pico-build:2.3.1 -f edge/docker/pico.Dockerfile edge/docker
docker run --rm -v "$PWD/edge":/w/edge pico-build:2.3.1 bash -c \
    'cd /w/edge/firmware/pico && cmake -S . -B build -G Ninja && cmake --build build'
```

The container has no `.git`, so pass the commit in: add `-e GPE_GIT_SHA=$(git rev-parse --short HEAD)` to both `docker run` commands, with no uncommitted changes to tracked files. Without it the SHA baked into the build reads `unknown`. The measured runs were flashed from such container builds: the ESP32-S3 with `esptool write-flash` and the files and offsets of `build/flasher_args.json`, the RP2040 board by copying the `.uf2` to the `RPI-RP2` drive. `collect sizes` runs in the same containers with `--nm xtensa-esp-elf-nm --size xtensa-esp-elf-size` (after `python3 -m pip install numpy` in the IDF image) or `--nm arm-none-eabi-nm --size arm-none-eabi-size`.

## 4. Unboxing: identify the boards

- **ESP32-S3 SuperMini.** It is not an Espressif board. Plug it in with a data USB-C cable; `ls /dev/cu.usb*` should show a new `usbmodem` port. Check the chip: `esptool chip-id --port /dev/cu.usbmodemXXXX` (or `esptool.py chip_id` on older versions). Write down the flash size, and whether PSRAM is present; PSRAM is not used. If no port appears, hold BOOT, press RESET, release BOOT, and try again.
- **Raspberry Pi Pico.** Hold BOOTSEL while plugging the micro-USB cable in; a drive `RPI-RP2` appears. The cable must carry data. The board measured on 2026-11-29 has a USB Type-C socket, which the Raspberry Pi Pico does not: it is another maker's RP2040 board in the Pico layout, and the results name it so. The firmware and the result files keep the identifier `rpi-pico-rp2040`.

Photograph each board and note the markings: the thesis text has to name the exact boards.

## 5. Build, flash, capture, ESP32-S3 SuperMini

```bash
. <path printed by eim>/export.sh            # ESP-IDF environment
cd GPE-Framework/edge/firmware/esp32s3
idf.py set-target esp32s3
idf.py build                                 # clean tree: the git SHA is read at configure time
idf.py -p /dev/cu.usbmodemXXXX flash
cd ../../..
.venv/bin/python -m edge.collect capture --port /dev/cu.usbmodemXXXX \
    --board esp32s3-supermini --runs 5
.venv/bin/python -m edge.collect sizes --elf edge/firmware/esp32s3/build/gpe_edge_bench.elf \
    --nm xtensa-esp32s3-elf-nm --size xtensa-esp32s3-elf-size \
    --board esp32s3-supermini --out edge/results/esp32s3-supermini_sizes.json
```

The firmware runs forever: it waits two seconds and repeats the whole benchmark, so connecting late loses nothing. `capture` keeps the first 5 complete runs and ignores boot messages and cut-off runs. Close `idf.py monitor` first; two programs cannot hold the port. For runs that are independent in the strict sense, run `capture --runs 1` five times, resetting the board between, and give all five stems to `summary`.

Build settings that are part of the measurement: 240 MHz fixed, `-O2`, PSRAM off, Wi-Fi and Bluetooth never started, code and tables executed from flash through the cache, benchmark task pinned to core 1, interrupts enabled.

## 6. Build, flash, capture, Raspberry Pi Pico

```bash
cd GPE-Framework/edge/firmware/pico
cmake -S . -B build -G Ninja && cmake --build build
# hold BOOTSEL, plug in, then:
picotool load -x build/gpe_edge_bench.uf2          # or copy the .uf2 to the RPI-RP2 drive
cd ../../..
.venv/bin/python -m edge.collect capture --port /dev/cu.usbmodemXXXX \
    --board rpi-pico-rp2040 --runs 5
.venv/bin/python -m edge.collect sizes --elf edge/firmware/pico/build/gpe_edge_bench.elf \
    --nm arm-none-eabi-nm --size arm-none-eabi-size \
    --board rpi-pico-rp2040 --out edge/results/rpi-pico-rp2040_sizes.json
```

The RP2040 has no DWT cycle counter, so time is read from SysTick on the processor clock. SysTick has 24 bits and reloads every 2^24 cycles, about 134 ms at 125 MHz; its interrupt counts the reloads and the firmware returns a 32-bit count, so a single call can last up to about 34 s. With the 24-bit counter alone, as first flashed, TreeSHAP on the depth-12 tree (174 ms per call) read as 39.5 ms. To flash again without touching the board, open the port at 1200 baud and close it: the Pico SDK USB console reboots into BOOTSEL. The 1 MHz timer runs independently and its reading over each method's loop is stored as `wall_us`, a cross-check of the clock. Code runs from flash through the XIP cache.

If the Pico build fails, two things are likely: the SysTick register names in `hardware/structs/systick.h`, and the linker symbol `__StackBottom` used for stack painting. Both are in `firmware/pico/main.c`.

## 7. The table

```bash
.venv/bin/python -m edge.collect summary edge/results/esp32s3-supermini_<sha>_<time> \
    edge/results/rpi-pico-rp2040_<sha>_<time> \
    --sizes esp32s3-supermini=edge/results/esp32s3-supermini_sizes.json \
            rpi-pico-rp2040=edge/results/rpi-pico-rp2040_sizes.json --out edge/results/table.md
```

Raw files written by `capture` in `edge/results/`:

- `<board>_<sha>_<time>.log` - the serial lines as received
- `..._calls.csv` - `git_sha, board, run, method, instance, rep, cycles, ok, literals`, one row per timed call
- `..._runs.csv` - per run and method: peak stack, `wall_us` of the independent timer, the log header (counter, clock, model size)

The table has, per board and method: median cycles with the interquartile range of the per-run medians, microseconds at the median, p95 and p99 (pooled over all runs), the median of the first call on an instance, flash, static RAM, stack, the share of results equal to the Python reference, and the number of literals. The empty-call row is the cost of reading the counter; it is subtracted from every other row.

## What is measured

- **Time**: the library call only, in counter ticks. Repetition 0 of an instance is its first call (the data was not touched just before), repetitions 1 and 2 follow at once and run on warm caches; the table reports hot medians and the first-call median. A true cold cache is not measured.
- **Flash**: the size of the symbols of a method (its code and the const arrays it reads) from `nm -S` of the linked ELF. Code the compiler inlined into another function counts there. Test vectors and result buffers are excluded. The exporter's own count of const data (printed at export, listed in the header) is a lower bound for it.
- **Static RAM**: the workspace of TreeSHAP; the other methods keep their state on the stack.
- **Stack**: the unused stack is filled with a pattern before a method runs, and the lowest overwritten byte is found afterwards. The figure is reported minus the same figure for an empty call, which removes the fixed offset of the method but not interrupt frames that landed in the painted region. Treat it as accurate to a few tens of bytes.
- **Fidelity**: the `ok` column, per call.

## What is not measured

- Energy (out of scope), and anything with Wi-Fi, Bluetooth or PSRAM.
- Clock accuracy beyond the cross-check: no logic analyzer or GPIO check of the counter.
- Interrupt-free timing: interrupts stay on, so p95 and p99 can show the tick and USB interrupts.
- Quality of explanations (precision and coverage on held-out data): that is the Python package's job; here only agreement with it is checked.
- A cold start of the instruction cache, other trees than one CART tree, and ensembles.
- A reference board (NUCLEO-L4R5ZI) and a Raspberry Pi: not part of this set.

## What was verified, on the Mac

`tests/test_edge_ports.py`, with the host C compiler, on four trained trees (plain, with missing values, without literal merging, three classes) and a depth-14 tree built with the firmware's depth limit:

- tree inference equals scikit-learn on every instance;
- `compiled` rule of every instance equals `CompiledExplanations.explain` (feature, side, NaN flag, float32 threshold bits);
- `online` rule equals `GPEExplainer.explain` on the same background for over a thousand instances per tree, including ties; and equals `compiled` on every instance;
- instances include NaN and float32 values on, one step above and one step below each threshold, and the float32 rounding of the float64 threshold; infinities are checked against the largest finite floats because scikit-learn rejects them;
- `shap` equals `shap.TreeExplainer(feature_perturbation='tree_path_dependent')` to well within 1e-5 on rows without NaN, and satisfies additivity (expected value + attributions = class probability) on all rows including those with NaN;
- `axp` equals the Python reference, and on a tree small enough to enumerate every cell of the feature space it is checked by brute force to be sufficient and subset-minimal;
- sizes counted by the exporter equal `sizeof` of the C arrays;
- the firmware loop (`bench.c`) runs on the host with all embedded reference values passing, and the `collect.py` parser and table are exercised on its output and on malformed input;
- the tests were also run against deliberately broken versions of the C code (tie rule, count table, NaN direction, `<=`, merged flags, TreeSHAP weights, AXp order) and each one fails.

## What was not verified

- Clock accuracy, beyond the agreement of the cycle counter with the microsecond timer over each method's loop.
- The stack figure to better than a few hundred bytes: between runs it moved by up to 192 bytes on the ESP32-S3 and up to 276 on the RP2040 board, where `predict` came out between -96 and 80 bytes against the empty call. Interrupt frames land in the painted region. Read it as an estimate good to a few hundred bytes, not as a bound.
- Trees deeper than 12, other datasets, other boards of the same chips.
- Host timing, available with `./harness time:<method> instances.f32 20` and in the `host` rows, is a sanity check of the pipeline.
