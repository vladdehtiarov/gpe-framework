/*
 * main.c - Raspberry Pi Pico (RP2040) side of the explanation benchmark.
 *
 * Time base: SysTick on the processor clock, a 24-bit down counter read as an up
 * counter, so one call can be timed up to 2^24 cycles (about 134 ms at 125 MHz); the
 * Cortex-M0+ of the RP2040 has no DWT cycle counter. The microsecond timer of the chip
 * runs independently and is printed per method as a cross-check. Output: USB CDC.
 * The core runs at the clock the SDK sets at startup (125 MHz by default); the value is
 * read back and printed, not assumed. Interrupts stay enabled.
 *
 * Not built or run on a board when this was written. Two things to look at if the
 * build fails: the SysTick register names (hardware/structs/systick.h) and __StackBottom,
 * the linker symbol at the bottom of the core 0 stack (memmap_default.ld).
 *
 * Author: Vladyslav Dehtiarov
 */
#include <stdint.h>
#include <stdio.h>

#include "hardware/clocks.h"
#include "hardware/regs/m0plus.h"
#include "hardware/structs/systick.h"
#include "pico/stdlib.h"
#include "pico/time.h"

#include "bench.h"

#define STACK_MARGIN 64 /* bytes under the painting function's frame left alone */
#define STACK_PATTERN 0xA5u

extern uint8_t __StackBottom; /* linker symbol: lowest address of the core 0 stack */

uint32_t bench_counter(void) {
    return 0x00FFFFFFu - (systick_hw->cvr & 0x00FFFFFFu);
}

uint32_t bench_counter_hz(void) {
    return clock_get_hz(clk_sys);
}

const char *bench_counter_name(void) {
    return "SysTick";
}

const char *bench_board_name(void) {
    return "rpi-pico-rp2040";
}

void bench_puts(const char *s) {
    fputs(s, stdout);
}

uint32_t bench_wall_us(void) {
    return time_us_32();
}

void bench_stack_paint(const void *ref) {
    (void)ref;
    volatile uint8_t marker = 0;
    uint8_t *limit = (uint8_t *)&marker - STACK_MARGIN;
    uint8_t *bottom = &__StackBottom;
    for (uint8_t *p = bottom; p < limit; p++) {
        *p = STACK_PATTERN;
    }
}

int32_t bench_stack_peak(const void *ref) {
    uint8_t *p = &__StackBottom;
    while (p < (uint8_t *)ref && *p == STACK_PATTERN) {
        p++;
    }
    return (int32_t)((uint8_t *)ref - p);
}

int main(void) {
    stdio_init_all();
    systick_hw->rvr = 0x00FFFFFFu;
    systick_hw->cvr = 0;
    systick_hw->csr = M0PLUS_SYST_CSR_CLKSOURCE_BITS | M0PLUS_SYST_CSR_ENABLE_BITS;
    sleep_ms(2000); /* let the host open the port; the runs repeat, so nothing is lost for good */
    for (uint32_t run = 0;; run++) {
        bench_run(run);
        sleep_ms(500);
    }
}
