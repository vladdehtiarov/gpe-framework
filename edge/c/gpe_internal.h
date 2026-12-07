/* gpe_internal.h - helpers shared by the C sources of the library; not an API. */
#ifndef GPE_INTERNAL_H
#define GPE_INTERNAL_H

#include "gpe_edge.h"

/* Whether x goes left at a split. The test v <= thr uses a threshold already rounded
 * down to float32, which gives what scikit-learn computes with float32 v and a float64
 * threshold. NaN goes the way the split learned. v != v is the NaN test: no libm. */
static inline int gpe_tree_go_left(const gpe_model_t *m, uint16_t node, const float *x) {
    float v = x[m->feature[node]];
    if (v != v) {
        return (m->flags[node] & GPE_NODE_MISSING_LEFT) != 0;
    }
    return v <= m->threshold[node];
}

static inline int gpe_tree_is_leaf(const gpe_model_t *m, uint16_t node) {
    return (m->flags[node] & GPE_NODE_LEAF) != 0;
}

static inline uint32_t gpe_tree_low_bits(unsigned n) {
    return n >= 32u ? 0xFFFFFFFFu : ((1u << n) - 1u);
}

#endif /* GPE_INTERNAL_H */
