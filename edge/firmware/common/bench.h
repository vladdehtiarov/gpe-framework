/*
 * bench.h - the part of the firmware that is the same on every board.
 *
 * bench.c times each method on the test instances embedded in the model header and
 * prints CSV lines. A board supplies the hooks below; the host build in
 * edge/host/bench_host.c supplies them for a test run on the Mac.
 *
 * Author: Vladyslav Dehtiarov
 */
#ifndef GPE_BENCH_H
#define GPE_BENCH_H

#include <stdint.h>

/* Repeated calls per instance. Repetition 0 is the first call on that instance, the
 * others follow it directly and run on warmer caches. */
#ifndef BENCH_REPS
#define BENCH_REPS 3
#endif

/* ---- hooks, one set per board ---- */

/* Free-running counter that counts up; only its low BENCH_COUNTER_MASK bits are used. */
uint32_t bench_counter(void);
#ifndef BENCH_COUNTER_MASK
#define BENCH_COUNTER_MASK 0xFFFFFFFFu
#endif

/* Counter ticks per second, the unit of the cycles column. */
uint32_t bench_counter_hz(void);

/* Name of what the counter is, for the log: "DWT", "CCOUNT", "SysTick", "host-ns". */
const char *bench_counter_name(void);

/* Board name for the log. */
const char *bench_board_name(void);

/* Write a string to the serial port, without adding anything. */
void bench_puts(const char *s);

/* Microseconds since boot from an independent timer, to cross-check the counter. */
uint32_t bench_wall_us(void);

/* Fill the unused stack below the caller with a pattern. `ref` is the address of a
 * local variable of the caller, the depth that peak use is measured from. */
void bench_stack_paint(const void *ref);

/* Bytes of stack used below `ref` since bench_stack_paint(ref), found by looking for the
 * lowest address the pattern was overwritten at. The figure includes the interrupt frames
 * that landed there and the part of the caller's own frame below `ref`; -1 if the board
 * cannot tell. */
int32_t bench_stack_peak(const void *ref);

/* ---- the benchmark ---- */

/* One pass over every method. Prints "# begin run=N" ... "# end run=N". */
void bench_run(uint32_t run);

#endif /* GPE_BENCH_H */
