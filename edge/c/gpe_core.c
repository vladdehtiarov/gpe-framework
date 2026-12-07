/*
 * gpe_core.c - tree inference, GPE-compiled, GPE-online and the rule hash.
 *
 * GPE-online follows GPEExplainer in gpe/core.py step by step: the literals of
 * the path are simplified, then the literal whose removal leaves the highest
 * precision (not below the threshold) is dropped, until none can go. A tie goes to
 * the earlier literal because a later one has to be strictly better.
 *
 * Author: Vladyslav Dehtiarov
 */
#include <string.h>

#include "gpe_internal.h"

int gpe_tree_check(const gpe_model_t *m) {
    return m->max_depth > GPE_MAX_DEPTH ? GPE_ERR_DEPTH : GPE_OK;
}

uint8_t gpe_tree_predict(const gpe_model_t *m, const float *x) {
    uint16_t node = 0;
    while (!gpe_tree_is_leaf(m, node)) {
        node = gpe_tree_go_left(m, node, x) ? m->left[node] : m->right[node];
    }
    return m->leaf_class[m->left[node]];
}

uint8_t gpe_tree_path(const gpe_model_t *m, const float *x, gpe_literal_t *lit, uint16_t *leaf) {
    uint16_t node = 0;
    uint8_t n = 0;
    while (!gpe_tree_is_leaf(m, node)) {
        int left = gpe_tree_go_left(m, node, x);
        lit[n].thr = m->threshold[node];
        lit[n].feature = m->feature[node];
        lit[n].node = node;
        lit[n].gt = left ? 0 : 1;
        /* The branch taken matches NaN when its direction is the learned one. */
        lit[n].miss = (((m->flags[node] & GPE_NODE_MISSING_LEFT) != 0) == (left != 0)) ? 1 : 0;
        n++;
        node = left ? m->left[node] : m->right[node];
    }
    *leaf = node;
    return n;
}

/* Index of the literal that is kept for (feature, side) among path[0..n), or -1.
 * Lower bounds keep the highest threshold, upper bounds the lowest; the first
 * literal wins a tie, as max() and min() do in Python. *miss is the AND of the
 * miss flags of all literals on that side, which a merged condition needs. */
static int gpe_tree_simplify_side(const gpe_literal_t *path, uint8_t n, uint16_t feature, uint8_t gt,
                                  uint8_t *miss) {
    int best = -1;
    uint8_t all_miss = 1;
    for (uint8_t i = 0; i < n; i++) {
        if (path[i].feature != feature || path[i].gt != gt) {
            continue;
        }
        all_miss &= path[i].miss;
        if (best < 0 || (gt ? path[i].thr > path[best].thr : path[i].thr < path[best].thr)) {
            best = i;
        }
    }
    *miss = all_miss;
    return best;
}

uint8_t gpe_tree_simplify(const gpe_literal_t *path, uint8_t n, gpe_literal_t *out) {
    uint8_t k = 0;
    for (uint8_t i = 0; i < n; i++) {
        uint8_t seen = 0;
        for (uint8_t j = 0; j < i; j++) {
            if (path[j].feature == path[i].feature) {
                seen = 1;
                break;
            }
        }
        if (seen) {
            continue;
        }
        for (int side = 1; side >= 0; side--) { /* lower bound (gt = 1) first, then upper */
            uint8_t miss;
            int best = gpe_tree_simplify_side(path, n, path[i].feature, (uint8_t)side, &miss);
            if (best >= 0) {
                out[k] = path[best];
                out[k].miss = miss;
                k++;
            }
        }
    }
    return k;
}

int gpe_compiled_explain(const gpe_model_t *m, const float *x, gpe_rule_t *out) {
    gpe_literal_t path[GPE_MAX_DEPTH];
    uint16_t leaf;
    if (gpe_tree_check(m) != GPE_OK) {
        return GPE_ERR_DEPTH;
    }
    if (m->leaf_masks == NULL) {
        return GPE_ERR_NO_DATA;
    }
    uint8_t depth = gpe_tree_path(m, x, path, &leaf);
    uint16_t row = m->left[leaf];

    uint32_t mask = 0;
    const uint8_t *bytes = m->leaf_masks + (size_t)row * m->mask_bytes;
    for (uint8_t b = 0; b < m->mask_bytes && b < 4; b++) {
        mask |= (uint32_t)bytes[b] << (8 * b);
    }

    out->pred = m->leaf_class[row];
    out->n = 0;
    for (uint8_t d = 0; d < depth; d++) {
        if (!((mask >> d) & 1u)) {
            continue;
        }
        gpe_literal_t kept = path[d];
        if (m->simplify) {
            /* A merged literal matches NaN only if every literal it replaced does. */
            kept.miss = 1;
            for (uint8_t j = 0; j < depth; j++) {
                if (path[j].feature == kept.feature && path[j].gt == kept.gt) {
                    kept.miss &= path[j].miss;
                }
            }
        }
        out->lit[out->n++] = kept;
    }
    return GPE_OK;
}

static int gpe_online_holds(const gpe_literal_t *l, const float *row) {
    float v = row[l->feature];
    if (v != v) {
        return l->miss;
    }
    return l->gt ? (v > l->thr) : (v <= l->thr);
}

int gpe_online_explain(const gpe_model_t *m, const gpe_background_t *bg, const float *x, gpe_rule_t *out) {
    gpe_literal_t path[GPE_MAX_DEPTH];
    gpe_literal_t cond[GPE_MAX_DEPTH];
    uint16_t leaf;
    if (gpe_tree_check(m) != GPE_OK) {
        return GPE_ERR_DEPTH;
    }
    uint8_t depth = gpe_tree_path(m, x, path, &leaf);
    uint8_t pred = m->leaf_class[m->left[leaf]];
    uint8_t k;
    if (m->simplify) {
        k = gpe_tree_simplify(path, depth, cond);
    } else {
        memcpy(cond, path, (size_t)depth * sizeof(gpe_literal_t));
        k = depth;
    }
    /* One pass over the background per removal. A row matches the rule without
     * literal i if it fails no literal but i. Rows that fail none count for every
     * candidate (n_all, c_all), rows that fail exactly one count for that one. */
    while (bg != NULL && bg->n > 0 && k > 1) {
        uint16_t n_one[GPE_MAX_DEPTH] = {0};
        uint16_t c_one[GPE_MAX_DEPTH] = {0};
        uint16_t n_all = 0;
        uint16_t c_all = 0;
        for (uint16_t r = 0; r < bg->n; r++) {
            const float *row = bg->x + (size_t)r * m->n_features;
            uint8_t failures = 0;
            uint8_t failed = 0;
            for (uint8_t j = 0; j < k; j++) {
                if (!gpe_online_holds(&cond[j], row)) {
                    failed = j;
                    if (++failures > 1) {
                        break;
                    }
                }
            }
            if (failures > 1) {
                continue;
            }
            uint8_t agree = bg->pred[r] == pred;
            if (failures == 0) {
                n_all++;
                c_all += agree;
            } else {
                n_one[failed]++;
                c_one[failed] += agree;
            }
        }

        int best = -1;
        uint16_t best_n = 0;
        uint16_t best_c = 0;
        for (uint8_t j = 0; j < k; j++) {
            uint16_t n = (uint16_t)(n_all + n_one[j]);
            uint16_t c = (uint16_t)(c_all + c_one[j]);
            /* n = 0 is a rule without evidence: precision NaN, never accepted. */
            if (n == 0 || c < bg->need[n]) {
                continue;
            }
            /* c / n > best_c / best_n, compared exactly; the products fit 32 bits. */
            if (best < 0 || (uint32_t)c * best_n > (uint32_t)best_c * n) {
                best = j;
                best_n = n;
                best_c = c;
            }
        }
        if (best < 0) {
            break;
        }
        /* Drop the literal, keeping the order of the others. */
        for (uint8_t j = (uint8_t)best; j + 1 < k; j++) {
            cond[j] = cond[j + 1];
        }
        k--;
    }

    out->pred = pred;
    out->n = 0;
    for (uint8_t j = 0; j < k; j++) {
        out->lit[out->n++] = cond[j];
    }
    return GPE_OK;
}

static uint32_t gpe_rule_fnv(uint32_t h, uint8_t byte) {
    return (h ^ byte) * 16777619u;
}

uint32_t gpe_rule_hash(gpe_rule_t *rule) {
    /* Insertion sort: stable, and rules are short. */
    for (uint8_t i = 1; i < rule->n; i++) {
        gpe_literal_t key = rule->lit[i];
        int j = (int)i - 1;
        while (j >= 0 && (rule->lit[j].feature > key.feature ||
                          (rule->lit[j].feature == key.feature && rule->lit[j].gt > key.gt))) {
            rule->lit[j + 1] = rule->lit[j];
            j--;
        }
        rule->lit[j + 1] = key;
    }
    uint32_t h = 2166136261u;
    h = gpe_rule_fnv(h, rule->pred);
    h = gpe_rule_fnv(h, rule->n);
    for (uint8_t i = 0; i < rule->n; i++) {
        uint32_t bits;
        memcpy(&bits, &rule->lit[i].thr, sizeof bits);
        h = gpe_rule_fnv(h, (uint8_t)(rule->lit[i].feature & 0xFF));
        h = gpe_rule_fnv(h, (uint8_t)(rule->lit[i].feature >> 8));
        h = gpe_rule_fnv(h, rule->lit[i].gt);
        h = gpe_rule_fnv(h, rule->lit[i].miss);
        for (int b = 0; b < 4; b++) {
            h = gpe_rule_fnv(h, (uint8_t)(bits >> (8 * b)));
        }
    }
    return h;
}
