/*
 * harness.c - runs the C methods on a host over a file of instances.
 *
 * Built once per exported model:
 *   clang -std=c99 -O2 -Ic -Ihost -DGPE_MODEL_HEADER='"model.h"' \
 *         host/harness.c c/gpe_core.c c/gpe_shap.c c/gpe_axp.c -o harness
 *
 * Usage: harness <method> <instances.f32> [reps]
 *   method: predict | compiled | online | axp | shap   print one line per instance
 *           sizes                                      print bytes of each exported array
 *           time:<method>                              host timing, nanoseconds, a sanity
 *                                                      check on the host and not a device result
 * The instance file holds raw little-endian float32, n_features per instance.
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
#include <string.h>
#include <time.h>

#include "gpe_edge.h"
#include GPE_MODEL_HEADER

static volatile uint32_t sink;

static unsigned long long now_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); /* CLOCK_MONOTONIC ticks in whole microseconds here */
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long long)t.tv_sec * 1000000000ull + (unsigned long long)t.tv_nsec;
#endif
}

static void print_rule(gpe_rule_t *rule) {
    uint32_t hash = gpe_rule_hash(rule); /* also sorts the literals */
    printf("%u %u %08x", (unsigned)rule->pred, (unsigned)rule->n, (unsigned)hash);
    for (unsigned i = 0; i < rule->n; i++) {
        uint32_t bits;
        memcpy(&bits, &rule->lit[i].thr, sizeof bits);
        printf(" %u,%u,%u,%08x,%u", (unsigned)rule->lit[i].feature, (unsigned)rule->lit[i].gt,
               (unsigned)rule->lit[i].miss, (unsigned)bits, (unsigned)rule->lit[i].node);
    }
    printf("\n");
}

#define SIZE(name) printf("%s %zu\n", #name, sizeof(name))

static void print_sizes(void) {
    SIZE(gpe_node_feature);
    SIZE(gpe_node_threshold);
    SIZE(gpe_node_left);
    SIZE(gpe_node_right);
    SIZE(gpe_node_flags);
    SIZE(gpe_leaf_class);
#if GPE_HAS_TABLE
    SIZE(gpe_leaf_masks);
#endif
#if GPE_HAS_SHAP
    SIZE(gpe_node_cover);
    SIZE(gpe_leaf_value);
#endif
#if GPE_HAS_BG
    SIZE(gpe_bg_x);
    SIZE(gpe_bg_pred);
    SIZE(gpe_bg_need);
#endif
}

/* Runs one method on one instance; returns nonzero on a library error. */
static int run(const char *method, const float *x, int print) {
    gpe_rule_t rule;
    int err = GPE_OK;
    if (strcmp(method, "predict") == 0) {
        uint8_t pred = gpe_tree_predict(&gpe_model, x);
        sink += pred;
        if (print) {
            printf("%u\n", (unsigned)pred);
        }
    } else if (strcmp(method, "compiled") == 0) {
        err = gpe_compiled_explain(&gpe_model, x, &rule);
    } else if (strcmp(method, "online") == 0) {
#if GPE_HAS_BG
        err = gpe_online_explain(&gpe_model, &gpe_background, x, &rule);
#else
        err = GPE_ERR_NO_DATA;
#endif
    } else if (strcmp(method, "axp") == 0) {
        err = gpe_axp_explain(&gpe_model, x, &rule);
    } else if (strcmp(method, "shap") == 0) {
        static gpe_shap_elem_t ws[GPE_SHAP_WS_ELEMS(GPE_MODEL_DEPTH)];
        static float phi[GPE_MODEL_FEATURES * GPE_MODEL_CLASSES + GPE_MODEL_CLASSES];
        err = gpe_shap_explain(&gpe_model, x, ws, sizeof ws / sizeof ws[0], phi);
        if (err == GPE_OK) {
            sink += (uint32_t)phi[0];
            if (print) {
                for (unsigned i = 0; i < sizeof phi / sizeof phi[0]; i++) {
                    printf(i ? " %.9g" : "%.9g", (double)phi[i]);
                }
                printf("\n");
            }
        }
        return err;
    } else {
        return -100;
    }
    if (err == GPE_OK && strcmp(method, "predict") != 0) {
        sink += rule.n;
        if (print) {
            print_rule(&rule);
        }
    }
    return err;
}

static int cmp_u64(const void *a, const void *b) {
    unsigned long long x = *(const unsigned long long *)a, y = *(const unsigned long long *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <method|sizes|time:method> <instances.f32> [reps]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "sizes") == 0) {
        print_sizes();
        return 0;
    }
    if (argc < 3) {
        fprintf(stderr, "instance file missing\n");
        return 2;
    }
    int timing = strncmp(argv[1], "time:", 5) == 0;
    const char *method = timing ? argv[1] + 5 : argv[1];
    int reps = argc > 3 ? atoi(argv[3]) : 1;

    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror("open");
        return 2;
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t row = (size_t)GPE_MODEL_FEATURES * sizeof(float);
    size_t n = (size_t)bytes / row;
    float *data = (float *)malloc(n * row);
    if (!data || fread(data, row, n, f) != n) {
        fprintf(stderr, "read failed\n");
        return 2;
    }
    fclose(f);

    if (!timing) {
        for (size_t i = 0; i < n; i++) {
            int err = run(method, data + i * GPE_MODEL_FEATURES, 1);
            if (err != GPE_OK) {
                printf("ERR %d\n", err);
                return 1;
            }
        }
        return 0;
    }

    unsigned long long *ns = (unsigned long long *)malloc(n * (size_t)reps * sizeof *ns);
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        for (int r = 0; r < reps; r++) {
            unsigned long long a = now_ns();
            int err = run(method, data + i * GPE_MODEL_FEATURES, 0);
            unsigned long long b = now_ns();
            if (err != GPE_OK) {
                printf("ERR %d\n", err);
                return 1;
            }
            ns[count++] = b - a;
        }
    }
    qsort(ns, count, sizeof *ns, cmp_u64);
    printf("HOST_NS %s median=%llu p95=%llu p99=%llu calls=%zu\n", method, ns[count / 2],
           ns[count * 95 / 100], ns[count * 99 / 100], count);
    return 0;
}
