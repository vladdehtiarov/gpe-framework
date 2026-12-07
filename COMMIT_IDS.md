# Commit ids in result files

Result files, firmware logs and the notes next to them record the commit the code was at when it ran.
Before this history was published, one line of `experiments/bench2026/requirements.lock` was replaced in every
commit that contains the file. The line pointed to a wheel file on the development machine; it now names the same
package version and keeps the file name and hash of that wheel in a comment. Nothing else was changed, but the ids
of all commits from `21e5081` on are different from the recorded ones.

## Ids recorded in results

| Recorded id | Id in this repository | What ran or was built at it |
|---|---|---|
| `78d7fba` | `78d7fba` (same) | E1 simulation started (`experiments/results_e1/SOURCE.txt`) |
| `1c66d5e` | `32f48f4` | E1 simulation finished (`experiments/results_e1/environment.json`) |
| `28769d7` | `e89c905` | bench2026, 660 runs on three servers (`DONE_bench-*.txt`, `environment_bench-*.json`) |
| `4a8d787` | `69b7b37` | bench2026 timing run (`timing_environment.txt`) |
| `b88a3c9` | `69e5fff` | first build of both firmwares for the size table (`edge/results/sizes/`) |
| `425e790` | `ccfc725` | first firmware flashed, 24-bit counter on the RP2040 (`edge/results/first_attempt_24bit_counter/`) |
| `671b9f2` | `f216fc9` | firmware that was flashed and measured (`edge/results/`, id printed in every log) |

## All commits of that history

| Recorded id | Id in this repository | Commit |
|---|---|---|
| `f1a466c` | `f1a466c` | Fix missing values, empty precision, JSON output and baseline conversions |
| `78d7fba` | `78d7fba` | Add E1 simulation with exact population precision |
| `ace93c6` | `ace93c6` | Add bench2026, edge C ports, greedy counterexample search and tests for mutation gaps |
| `2e068a8` | `21e5081` | Add unattended benchmark script, case studies, dataset lock and requirements |
| `1c66d5e` | `32f48f4` | Add Lending Club case study and keep the dataset cache away from source files |
| `88ecac9` | `1a18681` | Add E1 results and run Lending Club as the last benchmark stage |
| `c4d7001` | `d67c081` | Add counterexamples for the assumptions and results of the greedy search |
| `8ce98e3` | `3eff711` | Create the output folder when timing runs alone |
| `ca11a21` | `4f1a9d7` | Fix simplify_conditions on hand-made conditions and cover tree_utils |
| `de7f048` | `8ed3782` | Add a counterexample to the k-squared level under exhaustive search and a staircase attack on … |
| `66f0ba2` | `2bc29e7` | Fix firmware compile errors found by building for ESP32-S3 and Pico |
| `01c60b1` | `100f8ab` | Update the 1.3.1 changelog |
| `45a87b8` | `a6301f0` | Walk the decision path directly: scikit-learn 1.7 routes missing values differently in decision_path |
| `419a181` | `9de5a77` | Add bipartite, hub and k = 4 attacks on greedy search at the k-squared level |
| `478cbfd` | `ecd9cdc` | Match anchor names to features with repeated bounds removed; the third condition was lost |
| `acb452c` | `c42e864` | Build the edge host harness on glibc; compare PyXAI minimal reasons in its own literals |
| `b71977f` | `83cd398` | Add a counterexample to the k-squared level under greedy search: 5.86% at k = 40, the decision rule … |
| `28769d7` | `e89c905` | Survive workers killed for memory in the benchmark: stop and resume instead of hanging; size … |
| `b88a3c9` | `69e5fff` | Export the tree of a bench2026 run for the boards; flash and static RAM of both firmwares on the … |
| `1b43895` | `8743d9f` | bench2026 results: 660 runs (15 datasets x 4 models x 10 seeds, case studies on credit risk, card … |
| `4a8d787` | `69b7b37` | timing: each block in its own process and saved as it finishes, so an out-of-memory kill costs one … |
| `34dad88` | `f9a1162` | bench2026 timing: 180 blocks (15 datasets x 4 models x 3 seeds), one thread on a dedicated c-4 … |
| `b7f510f` | `3cd637b` | Edge firmware: take the git SHA from GPE_GIT_SHA when set, so a container build records the commit … |
| `425e790` | `ccfc725` | ESP32-S3 firmware: the 4 MB flash option had a misspelt name and was ignored, so the image header … |
| `671b9f2` | `f216fc9` | Pico firmware: count SysTick reloads so the cycle counter is 32 bits wide; with 24 bits TreeSHAP on … |
| `96f1f99` | `d49ece5` | Edge: time, stack and agreement measured on the ESP32-S3 SuperMini and an RP2040 board (credit-risk … |
| `d8812e9` | `f81f9d0` | Edge notes after review: stack figure is an estimate, not a bound; which captures were kept; drop … |
| `9b95a9f` | `64285ab` | Tests: a merged condition accepts a missing value only if every source does; merged path selects … |
| `a245c0c` | `5ace881` | Release 1.3.2: the chain certificate says its bound is not a confidence bound; rules read back from … |
| `2277806` | `c4b49ac` | compile_explanations skips leaves that no input reaches |
| `ea05f7c` | `d9514c4` | Greedy counterexample at k = 40 on the real code |
