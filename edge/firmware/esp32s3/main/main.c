/*
 * main.c - ESP32-S3 side of the explanation benchmark.
 *
 * Time base: the CPU cycle counter, esp_cpu_get_cycle_count(), 32 bits, cycles at the
 * CPU clock (240 MHz here). Output: console over USB Serial/JTAG. The benchmark runs in
 * its own task on core 1 with a static stack, so the stack can be painted whole. Wi-Fi
 * and Bluetooth are not started. Interrupts stay enabled: the 100 Hz tick and the USB
 * interrupt add rare long samples, which the median ignores and p95 and p99 show.
 *
 * First run on a board on 2026-11-29 (edge/results/README.md).
 *
 * Author: Vladyslav Dehtiarov
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "esp_cpu.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "bench.h"

#define BENCH_STACK_BYTES 8192
#define STACK_MARGIN 64 /* bytes under the painting function's frame left alone */
#define STACK_PATTERN 0xA5u

static StackType_t bench_task_stack[BENCH_STACK_BYTES / sizeof(StackType_t)];
static StaticTask_t bench_task_tcb;

uint32_t bench_counter(void) {
    return (uint32_t)esp_cpu_get_cycle_count();
}

uint32_t bench_counter_hz(void) {
    return (uint32_t)CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1000000u;
}

const char *bench_counter_name(void) {
    return "CCOUNT";
}

const char *bench_board_name(void) {
    return "esp32s3-supermini";
}

void bench_puts(const char *s) {
    fputs(s, stdout);
}

uint32_t bench_wall_us(void) {
    return (uint32_t)esp_timer_get_time();
}

void bench_stack_paint(const void *ref) {
    (void)ref;
    volatile uint8_t marker = 0;
    uint8_t *limit = (uint8_t *)((uintptr_t)&marker - STACK_MARGIN);
    uint8_t *bottom = (uint8_t *)bench_task_stack;
    for (uint8_t *p = bottom; p < limit; p++) {
        *p = STACK_PATTERN;
    }
}

int32_t bench_stack_peak(const void *ref) {
    uint8_t *bottom = (uint8_t *)bench_task_stack;
    uint8_t *p = bottom;
    while (p < (uint8_t *)ref && *p == STACK_PATTERN) {
        p++;
    }
    return (int32_t)((uint8_t *)ref - p);
}

static void bench_task(void *arg) {
    (void)arg;
    for (uint32_t run = 0;; run++) {
        bench_run(run);
        fflush(stdout);
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

void app_main(void) {
    /* Pinned to core 1 so the idle task of core 0, which watches for starvation, keeps running. */
    xTaskCreateStaticPinnedToCore(bench_task, "bench", sizeof(bench_task_stack) / sizeof(StackType_t), NULL, 5,
                                  bench_task_stack, &bench_task_tcb, 1);
}
