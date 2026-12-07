/*
 * bench.c - time every explanation method on the embedded test instances.
 *
 * For each method and instance the call is made BENCH_REPS times, each timed with the
 * board counter. Timing covers the library call only: the check of the result against
 * the Python value stored in the header is done after the clock is read. Results go to
 * RAM and are printed after the method has finished, so the serial port does not
 * disturb the measurement.
 *
 * Output, one record per line (fields separated by commas):
 *   # ...                                  log line
 *   R,run,method,instance,rep,cycles,ok,literals
 *   S,run,method,peak_stack_bytes          -1: not measured
 *   T,run,method,wall_us,calls             independent timer over the method loop
 * ok is 1 when the result equals the Python reference, 0 when it does not and -1 when
 * the header holds no reference. For TreeSHAP "equal" means within 1e-4 of shap.
 * "nop" times an empty call and shows the cost of reading the counter.
 *
 * Author: Vladyslav Dehtiarov
 */
#include <string.h>

#include "bench.h"
#include "gpe_edge.h"

#ifndef GPE_MODEL_HEADER
#define GPE_MODEL_HEADER "gpe_model.h"
#endif
#include GPE_MODEL_HEADER

/* gpe_build_info.h is written by the firmware's CMake file: #define BENCH_GIT_SHA "abc1234" */
#if defined(__has_include)
#if __has_include("gpe_build_info.h")
#include "gpe_build_info.h"
#endif
#endif
#ifndef BENCH_GIT_SHA
#define BENCH_GIT_SHA "unknown"
#endif

#ifndef GPE_TEST_N
#error "the model header holds no test instances: export with X_test"
#endif

typedef enum { M_NOP, M_PREDICT, M_COMPILED, M_ONLINE, M_SHAP, M_AXP, M_COUNT } bench_method_t;

static const char *const bench_names[M_COUNT] = {"nop", "predict", "compiled", "online", "shap", "axp"};

/* Results of one method, kept until printed. */
static uint32_t bench_cycles_buf[GPE_TEST_N * BENCH_REPS];
static int8_t bench_ok_buf[GPE_TEST_N * BENCH_REPS];
static uint8_t bench_lits_buf[GPE_TEST_N * BENCH_REPS];

static gpe_shap_elem_t bench_shap_ws[GPE_SHAP_WS_ELEMS(GPE_MODEL_DEPTH)];
static float bench_phi[GPE_MODEL_FEATURES * GPE_MODEL_CLASSES + GPE_MODEL_CLASSES];

static volatile uint32_t bench_sink;

static void bench_put_u32(uint32_t v) {
    char buf[11];
    int i = 10;
    buf[i] = '\0';
    do {
        buf[--i] = (char)('0' + v % 10u);
        v /= 10u;
    } while (v != 0u);
    bench_puts(buf + i);
}

static void bench_put_i32(int32_t v) {
    if (v < 0) {
        bench_puts("-");
        bench_put_u32((uint32_t)(-(v + 1)) + 1u);
    } else {
        bench_put_u32((uint32_t)v);
    }
}

static void bench_comma(void) {
    bench_puts(",");
}

static int bench_available(bench_method_t m) {
    switch (m) {
    case M_COMPILED:
        return GPE_HAS_TABLE;
    case M_ONLINE:
        return GPE_HAS_BG;
    case M_SHAP:
        return GPE_HAS_SHAP;
    default:
        return 1;
    }
}

/* The call under test, not inlined so that the compiler cannot move it out of the timed region. */
static void __attribute__((noinline)) bench_nop(const float *x) {
    bench_sink += (uint32_t)(x != 0);
}

static uint8_t __attribute__((noinline)) bench_call_predict(const float *x) {
    return gpe_tree_predict(&gpe_model, x);
}

static int __attribute__((noinline)) bench_call_rule(bench_method_t m, const float *x, gpe_rule_t *rule) {
    switch (m) {
    case M_COMPILED:
        return gpe_compiled_explain(&gpe_model, x, rule);
#if GPE_HAS_BG
    case M_ONLINE:
        return gpe_online_explain(&gpe_model, &gpe_background, x, rule);
#endif
    default:
        return gpe_axp_explain(&gpe_model, x, rule);
    }
}

static int __attribute__((noinline)) bench_call_shap(const float *x) {
    return gpe_shap_explain(&gpe_model, x, bench_shap_ws, sizeof bench_shap_ws / sizeof bench_shap_ws[0], bench_phi);
}

/* Whether the result for instance i equals the reference stored in the header. */
static int8_t bench_check(bench_method_t m, uint32_t i, uint8_t pred, gpe_rule_t *rule) {
    switch (m) {
    case M_PREDICT:
        return pred == gpe_test_pred[i];
    case M_COMPILED:
#if GPE_TEST_HAS_COMPILED
        return gpe_rule_hash(rule) == gpe_test_hash_compiled[i];
#else
        return -1;
#endif
    case M_ONLINE:
#if GPE_TEST_HAS_ONLINE
        return gpe_rule_hash(rule) == gpe_test_hash_online[i];
#else
        return -1;
#endif
    case M_AXP:
        return gpe_rule_hash(rule) == gpe_test_hash_axp[i];
    case M_SHAP:
#if GPE_TEST_HAS_PHI
    {
        for (uint32_t f = 0; f < GPE_MODEL_FEATURES; f++) {
            float d = bench_phi[f * GPE_MODEL_CLASSES + GPE_TEST_PHI_CLASS] - gpe_test_phi[i * GPE_MODEL_FEATURES + f];
            if (d > 1e-4f || d < -1e-4f) {
                return 0;
            }
        }
        return 1;
    }
#else
        return -1;
#endif
    default:
        return -1;
    }
}

static void __attribute__((noinline)) bench_method(uint32_t run, bench_method_t m) {
    gpe_rule_t rule = {0};
    uint8_t pred = 0;
    uint32_t calls = 0;

    bench_stack_paint(&rule);
    uint32_t wall0 = bench_wall_us();
    for (uint32_t i = 0; i < GPE_TEST_N; i++) {
        const float *x = gpe_test_x + (size_t)i * GPE_MODEL_FEATURES;
        for (uint32_t r = 0; r < BENCH_REPS; r++) {
            uint32_t t0, t1;
            int err = GPE_OK;
            rule.n = 0;
            t0 = bench_counter();
            switch (m) {
            case M_NOP:
                bench_nop(x);
                break;
            case M_PREDICT:
                pred = bench_call_predict(x);
                break;
            case M_SHAP:
                err = bench_call_shap(x);
                break;
            default:
                err = bench_call_rule(m, x, &rule);
                break;
            }
            t1 = bench_counter();
            uint32_t k = i * BENCH_REPS + r;
            bench_cycles_buf[k] = (t1 - t0) & BENCH_COUNTER_MASK;
            bench_ok_buf[k] = err == GPE_OK ? bench_check(m, i, pred, &rule) : 0;
            bench_lits_buf[k] = rule.n;
            calls++;
        }
    }
    uint32_t wall = bench_wall_us() - wall0;
    int32_t stack = bench_stack_peak(&rule);

    for (uint32_t i = 0; i < GPE_TEST_N; i++) {
        for (uint32_t r = 0; r < BENCH_REPS; r++) {
            uint32_t k = i * BENCH_REPS + r;
            bench_puts("R,");
            bench_put_u32(run);
            bench_comma();
            bench_puts(bench_names[m]);
            bench_comma();
            bench_put_u32(i);
            bench_comma();
            bench_put_u32(r);
            bench_comma();
            bench_put_u32(bench_cycles_buf[k]);
            bench_comma();
            bench_put_i32(bench_ok_buf[k]);
            bench_comma();
            bench_put_u32(bench_lits_buf[k]);
            bench_puts("\n");
        }
    }
    bench_puts("S,");
    bench_put_u32(run);
    bench_comma();
    bench_puts(bench_names[m]);
    bench_comma();
    bench_put_i32(stack);
    bench_puts("\nT,");
    bench_put_u32(run);
    bench_comma();
    bench_puts(bench_names[m]);
    bench_comma();
    bench_put_u32(wall);
    bench_comma();
    bench_put_u32(calls);
    bench_puts("\n");
}

void bench_run(uint32_t run) {
    bench_puts("# begin run=");
    bench_put_u32(run);
    bench_puts(" git=");
    bench_puts(BENCH_GIT_SHA);
    bench_puts(" board=");
    bench_puts(bench_board_name());
    bench_puts(" counter=");
    bench_puts(bench_counter_name());
    bench_puts(" counter_hz=");
    bench_put_u32(bench_counter_hz());
    bench_puts(" counter_bits=");
    bench_put_u32(BENCH_COUNTER_MASK == 0xFFFFFFFFu ? 32u : 24u);
    bench_puts(" instances=");
    bench_put_u32(GPE_TEST_N);
    bench_puts(" reps=");
    bench_put_u32(BENCH_REPS);
    bench_puts(" max_depth=");
    bench_put_u32(GPE_MAX_DEPTH);
    bench_puts(" model_depth=");
    bench_put_u32(GPE_MODEL_DEPTH);
    bench_puts(" nodes=");
    bench_put_u32(GPE_MODEL_NODES);
    bench_puts(" features=");
    bench_put_u32(GPE_MODEL_FEATURES);
    bench_puts(" classes=");
    bench_put_u32(GPE_MODEL_CLASSES);
    bench_puts(" background=");
#if GPE_HAS_BG
    bench_put_u32(gpe_background.n);
#else
    bench_put_u32(0u);
#endif
    bench_puts("\n");
    for (int m = 0; m < M_COUNT; m++) {
        if (bench_available((bench_method_t)m)) {
            bench_method(run, (bench_method_t)m);
        }
    }
    bench_puts("# end run=");
    bench_put_u32(run);
    bench_puts("\n");
}
