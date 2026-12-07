/*
 * gpe_axp.c - abductive explanation of a decision tree along the path.
 *
 * After A. Ignatiev, N. Narodytska, J. Marques-Silva, "Abduction-based
 * explanations for machine learning models", AAAI 2019, and Y. Izza, A. Ignatiev,
 * J. Marques-Silva, "On explaining decision trees", arXiv:2010.11034 (2020). A set of
 * features is sufficient when fixing them to the values of x forces the class, whatever
 * the other features are. Sufficiency is monotone, so one pass that drops a feature
 * whenever the rest stays sufficient gives a subset-minimal set. For a tree the check
 * is a walk: at a split on a fixed feature follow x, at any other split follow both
 * children, and every leaf reached must have the class of x.
 *
 * Features are tried in ascending index order. Another order can give another
 * minimal set; the result is one abductive explanation, not all of them.
 * The check assumes each root-to-leaf path can be satisfied, which holds for
 * trees fitted on data.
 *
 * Author: Vladyslav Dehtiarov
 */
#include "gpe_internal.h"

static int gpe_axp_fixed(const uint16_t *features, uint8_t n, uint32_t fixed, uint16_t feature) {
    for (uint8_t s = 0; s < n; s++) {
        if (features[s] == feature) {
            return (int)((fixed >> s) & 1u);
        }
    }
    return 0;
}

/* Whether fixing the features in `fixed` forces `pred`. */
static int gpe_axp_sufficient(const gpe_model_t *m, const float *x, uint8_t pred, const uint16_t *features,
                              uint8_t n, uint32_t fixed) {
    uint16_t stack[GPE_MAX_DEPTH + 2];
    uint8_t top = 0;
    stack[top++] = 0;
    while (top > 0) {
        uint16_t node = stack[--top];
        if (gpe_tree_is_leaf(m, node)) {
            if (m->leaf_class[m->left[node]] != pred) {
                return 0;
            }
            continue;
        }
        if (gpe_axp_fixed(features, n, fixed, m->feature[node])) {
            stack[top++] = gpe_tree_go_left(m, node, x) ? m->left[node] : m->right[node];
        } else {
            stack[top++] = m->left[node];
            stack[top++] = m->right[node];
        }
    }
    return 1;
}

int gpe_axp_explain(const gpe_model_t *m, const float *x, gpe_rule_t *out) {
    gpe_literal_t path[GPE_MAX_DEPTH];
    gpe_literal_t kept[GPE_MAX_DEPTH];
    uint16_t features[GPE_MAX_DEPTH];
    uint16_t leaf;
    if (gpe_tree_check(m) != GPE_OK) {
        return GPE_ERR_DEPTH;
    }
    uint8_t depth = gpe_tree_path(m, x, path, &leaf);
    uint8_t pred = m->leaf_class[m->left[leaf]];

    /* Distinct features of the path, ascending. */
    uint8_t n = 0;
    for (uint8_t i = 0; i < depth; i++) {
        int j = 0;
        while (j < n && features[j] < path[i].feature) {
            j++;
        }
        if (j < n && features[j] == path[i].feature) {
            continue;
        }
        for (int k = n; k > j; k--) {
            features[k] = features[k - 1];
        }
        features[j] = path[i].feature;
        n++;
    }

    uint32_t fixed = gpe_tree_low_bits(n);
    for (uint8_t s = 0; s < n; s++) {
        uint32_t trial = fixed & ~(1u << s);
        if (gpe_axp_sufficient(m, x, pred, features, n, trial)) {
            fixed = trial;
        }
    }

    uint8_t k = 0;
    for (uint8_t i = 0; i < depth; i++) {
        if (gpe_axp_fixed(features, n, fixed, path[i].feature)) {
            kept[k++] = path[i];
        }
    }
    out->pred = pred;
    out->n = m->simplify ? gpe_tree_simplify(kept, k, out->lit) : k;
    if (!m->simplify) {
        for (uint8_t i = 0; i < k; i++) {
            out->lit[i] = kept[i];
        }
    }
    return GPE_OK;
}
