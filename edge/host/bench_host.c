/*
 * bench_host.c - hooks that run firmware/common/bench.c on the host.
 *
 * Used by tests/test_edge_ports.py to run the benchmark logic, the CSV output and the
 * reference checks on the Mac. The counter is nanoseconds from clock_gettime. This is
 * a host run: its numbers are a sanity check and never a device measurement.
 *
 * Author: Vladyslav Dehtiarov
 */
/* clock_gettime and struct timespec are POSIX, hidden by -std=c99 on glibc; on macOS the define would hide
   clock_gettime_nsec_np instead */
#ifndef __APPLE__
#define _POSIX_C_SOURCE 199309L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "bench.h"

static uint64_t host_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); /* CLOCK_MONOTONIC ticks in whole microseconds here */
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}

uint32_t bench_counter(void) {
    return (uint32_t)host_ns();
}

uint32_t bench_counter_hz(void) {
    return 1000000000u;
}

const char *bench_counter_name(void) {
    return "host-ns";
}

const char *bench_board_name(void) {
    return "host";
}

void bench_puts(const char *s) {
    fputs(s, stdout);
}

uint32_t bench_wall_us(void) {
    return (uint32_t)(host_ns() / 1000u);
}

void bench_stack_paint(const void *ref) {
    (void)ref;
}

int32_t bench_stack_peak(const void *ref) {
    (void)ref;
    return -1;
}

/* Usage: bench [runs]; the number of passes defaults to 1. */
int main(int argc, char **argv) {
    int runs = argc > 1 ? atoi(argv[1]) : 1;
    for (int run = 0; run < runs; run++) {
        bench_run((uint32_t)run);
    }
    return 0;
}
