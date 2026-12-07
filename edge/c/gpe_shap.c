/*
 * gpe_shap.c - TreeSHAP for a single tree, path-dependent.
 *
 * Implements Algorithm 2 of S. M. Lundberg, G. G. Erion and S.-I. Lee,
 * "Consistent Individualized Feature Attribution for Tree Ensembles",
 * arXiv:1802.03888 (2018), also in Lundberg et al., Nature Machine Intelligence 2,
 * 56-67 (2020). The code is written from that algorithm: EXTEND and UNWIND keep,
 * for the features met on the way down, the weight of every subset size; a leaf then
 * gives each feature on its path the unwound weight times (one - zero) fraction times
 * the leaf value. The output is checked against shap.TreeExplainer by
 * tests/test_edge_ports.py rather than copied from it.
 *
 * Path elements are laid out in a caller-supplied workspace, one slice per level of
 * the recursion, so nothing is allocated and nothing is static.
 *
 * Author: Vladyslav Dehtiarov
 */
#include <string.h>

#include "gpe_internal.h"

typedef struct {
    const gpe_model_t *m;
    const float *x;
    float *phi;
} gpe_shap_ctx_t;

/* Add a feature to the path. ud is the index the new element takes. */
static void gpe_shap_extend(gpe_shap_elem_t *p, int ud, float zero, float one, int16_t feature) {
    p[ud].feature = feature;
    p[ud].zero = zero;
    p[ud].one = one;
    p[ud].w = (ud == 0) ? 1.0f : 0.0f;
    for (int i = ud - 1; i >= 0; i--) {
        p[i + 1].w += one * p[i].w * (float)(i + 1) / (float)(ud + 1);
        p[i].w = zero * p[i].w * (float)(ud - i) / (float)(ud + 1);
    }
}

/* Remove element idx from a path whose last index is ud. */
static void gpe_shap_unwind(gpe_shap_elem_t *p, int ud, int idx) {
    float one = p[idx].one;
    float zero = p[idx].zero;
    float next = p[ud].w;
    for (int i = ud - 1; i >= 0; i--) {
        if (one != 0.0f) {
            float old = p[i].w;
            p[i].w = next * (float)(ud + 1) / ((float)(i + 1) * one);
            next = old - p[i].w * zero * (float)(ud - i) / (float)(ud + 1);
        } else {
            p[i].w = p[i].w * (float)(ud + 1) / (zero * (float)(ud - i));
        }
    }
    for (int i = idx; i < ud; i++) {
        p[i].feature = p[i + 1].feature;
        p[i].zero = p[i + 1].zero;
        p[i].one = p[i + 1].one;
    }
}

/* Sum of the weights the path would have without element idx, without building it. */
static float gpe_shap_unwound_sum(const gpe_shap_elem_t *p, int ud, int idx) {
    float one = p[idx].one;
    float zero = p[idx].zero;
    float next = p[ud].w;
    float total = 0.0f;
    for (int i = ud - 1; i >= 0; i--) {
        if (one != 0.0f) {
            float part = next * (float)(ud + 1) / ((float)(i + 1) * one);
            total += part;
            next = p[i].w - part * zero * (float)(ud - i) / (float)(ud + 1);
        } else {
            total += (p[i].w / zero) / ((float)(ud - i) / (float)(ud + 1));
        }
    }
    return total;
}

/* parent holds plen valid elements; this level works on the slice right after them. */
static void gpe_shap_walk(const gpe_shap_ctx_t *c, uint16_t node, gpe_shap_elem_t *parent, int plen,
                          float zero, float one, int16_t feature) {
    const gpe_model_t *m = c->m;
    gpe_shap_elem_t *path = parent + plen;
    int nc = m->n_classes;
    if (plen > 0) {
        memcpy(path, parent, (size_t)plen * sizeof(gpe_shap_elem_t));
    }
    gpe_shap_extend(path, plen, zero, one, feature);
    int ud = plen; /* index of the last element */

    if (gpe_tree_is_leaf(m, node)) {
        const float *value = m->leaf_value + (size_t)m->left[node] * nc;
        for (int i = 1; i <= ud; i++) {
            float scale = gpe_shap_unwound_sum(path, ud, i) * (path[i].one - path[i].zero);
            float *out = c->phi + (size_t)path[i].feature * nc;
            for (int k = 0; k < nc; k++) {
                out[k] += scale * value[k];
            }
        }
        return;
    }

    uint16_t split = m->feature[node];
    uint16_t hot = gpe_tree_go_left(m, node, c->x) ? m->left[node] : m->right[node];
    uint16_t cold = (hot == m->left[node]) ? m->right[node] : m->left[node];
    float hot_zero = m->cover[hot] / m->cover[node];
    float cold_zero = m->cover[cold] / m->cover[node];

    /* A feature met before is taken out and put back with the product of fractions. */
    float in_zero = 1.0f;
    float in_one = 1.0f;
    int len = ud + 1;
    for (int k = 1; k <= ud; k++) {
        if (path[k].feature == (int16_t)split) {
            in_zero = path[k].zero;
            in_one = path[k].one;
            gpe_shap_unwind(path, ud, k);
            len = ud;
            break;
        }
    }
    gpe_shap_walk(c, hot, path, len, in_zero * hot_zero, in_one, (int16_t)split);
    gpe_shap_walk(c, cold, path, len, in_zero * cold_zero, 0.0f, (int16_t)split);
}

int gpe_shap_explain(const gpe_model_t *m, const float *x, gpe_shap_elem_t *ws, size_t ws_elems, float *phi) {
    if (m->cover == NULL || m->leaf_value == NULL) {
        return GPE_ERR_NO_DATA;
    }
    if (gpe_tree_check(m) != GPE_OK) {
        return GPE_ERR_DEPTH;
    }
    if (ws_elems < (size_t)GPE_SHAP_WS_ELEMS(m->max_depth)) {
        return GPE_ERR_WORKSPACE;
    }
    size_t nc = m->n_classes;
    size_t n_out = (size_t)m->n_features * nc + nc;
    for (size_t i = 0; i < n_out; i++) {
        phi[i] = 0.0f;
    }

    /* Expected value: leaf values weighted by the training weight that reached them. */
    float *bias = phi + (size_t)m->n_features * nc;
    for (uint16_t n = 0; n < m->n_nodes; n++) {
        if (gpe_tree_is_leaf(m, n)) {
            const float *value = m->leaf_value + (size_t)m->left[n] * nc;
            for (size_t k = 0; k < nc; k++) {
                bias[k] += value[k] * (m->cover[n] / m->cover[0]);
            }
        }
    }

    if (gpe_tree_is_leaf(m, 0)) {
        return GPE_OK; /* a stump has nothing to attribute */
    }
    gpe_shap_ctx_t ctx = {m, x, phi};
    gpe_shap_walk(&ctx, 0, ws, 0, 1.0f, 1.0f, -1);
    return GPE_OK;
}
