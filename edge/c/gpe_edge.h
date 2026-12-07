/*
 * gpe_edge.h - explanation methods for one decision tree, in plain C99.
 *
 * No malloc, no libm, no recursion deeper than the tree, no static state.
 * The tree, the compiled GPE table and the background rows are const arrays
 * produced by edge/export_c.py; this header describes their layout.
 *
 * Methods (all take the same gpe_model_t):
 *   gpe_tree_predict      class of x                      (baseline)
 *   gpe_compiled_explain  GPE-compiled: leaf -> mask lookup
 *   gpe_online_explain    GPE-online: greedy prune on a background array
 *   gpe_shap_explain      TreeSHAP, path-dependent, one tree
 *   gpe_axp_explain       abductive explanation along the path
 *
 * Author: Vladyslav Dehtiarov
 */
#ifndef GPE_EDGE_H
#define GPE_EDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Deepest tree and longest rule the build supports; rules and stacks are sized by it. */
#ifndef GPE_MAX_DEPTH
#define GPE_MAX_DEPTH 32
#endif

#if GPE_MAX_DEPTH > 32
#error "GPE_MAX_DEPTH above 32 is not supported: literal sets are kept in 32-bit masks"
#endif

/* Workspace of gpe_shap_explain, in elements, for a tree of the given depth. */
#define GPE_SHAP_WS_ELEMS(depth) (((depth) + 2) * ((depth) + 3) / 2)

#define GPE_NODE_MISSING_LEFT 0x01u /* NaN goes to the left child */
#define GPE_NODE_LEAF 0x02u         /* node is a leaf; left[] holds its row in the leaf tables */

/* Return codes. */
#define GPE_OK 0
#define GPE_ERR_DEPTH (-1)    /* tree deeper than GPE_MAX_DEPTH */
#define GPE_ERR_NO_DATA (-2)  /* the model lacks the table or the arrays the method needs */
#define GPE_ERR_WORKSPACE (-3)

/*
 * The tree, with the optional tables of the methods.
 * Arrays are indexed by node id as in scikit-learn; leaf tables by leaf row,
 * which is the rank of the leaf among leaves by node id.
 */
typedef struct {
    uint16_t n_nodes;
    uint16_t n_features;
    uint16_t n_leaves;
    uint8_t n_classes;
    uint8_t max_depth;
    uint8_t mask_bytes; /* bytes per leaf in leaf_masks */
    uint8_t simplify;   /* the table and the online method merge literals on one feature */

    const uint16_t *feature;  /* split feature */
    const float *threshold;   /* largest float32 not above the float64 threshold */
    const uint16_t *left;     /* left child; for a leaf, its leaf row */
    const uint16_t *right;
    const uint8_t *flags;     /* GPE_NODE_* */
    const uint8_t *leaf_class; /* class index per leaf row */

    const uint8_t *leaf_masks; /* GPE-compiled: mask_bytes per leaf row, little endian; NULL if absent */

    const float *cover;       /* TreeSHAP: training weight per node; NULL if absent */
    const float *leaf_value;  /* TreeSHAP: n_classes probabilities per leaf row */
} gpe_model_t;

/* Background rows of GPE-online. need[m] is the least count of agreeing rows that
 * makes count / m >= min_precision in float64, so the device needs no division. */
typedef struct {
    uint16_t n;
    const float *x;       /* n rows of n_features floats */
    const uint8_t *pred;  /* class index the tree gives each row */
    const uint16_t *need; /* n + 1 entries; need[0] cannot be reached */
} gpe_background_t;

/* One condition of a rule: x[feature] <= thr (gt = 0) or x[feature] > thr (gt = 1). */
typedef struct {
    float thr;
    uint16_t feature;
    uint16_t node; /* split node the literal comes from */
    uint8_t gt;
    uint8_t miss;  /* a missing value (NaN) satisfies the condition */
} gpe_literal_t;

typedef struct {
    uint8_t n;
    uint8_t pred; /* class index */
    gpe_literal_t lit[GPE_MAX_DEPTH];
} gpe_rule_t;

/* One element of the TreeSHAP path. */
typedef struct {
    float zero;
    float one;
    float w;
    int16_t feature; /* -1 for the root element */
} gpe_shap_elem_t;

/* Checks the model against the build limits. GPE_OK or GPE_ERR_DEPTH. */
int gpe_tree_check(const gpe_model_t *m);

/* Class index for x; NaN follows the missing direction of each split. */
uint8_t gpe_tree_predict(const gpe_model_t *m, const float *x);

/* The literals of the whole path of x, in depth order, not simplified.
 * Returns the number of literals; *leaf gets the leaf node id. */
uint8_t gpe_tree_path(const gpe_model_t *m, const float *x, gpe_literal_t *lit, uint16_t *leaf);

/* Merge literals on one feature into the tightest bounds, in the order of
 * GPEExplainer: features by first appearance, lower bound before upper. */
uint8_t gpe_tree_simplify(const gpe_literal_t *path, uint8_t n, gpe_literal_t *out);

/* GPE-compiled: the kept literals of the leaf of x. GPE_ERR_NO_DATA without a table. */
int gpe_compiled_explain(const gpe_model_t *m, const float *x, gpe_rule_t *out);

/* GPE-online: prune the rule of x on the background rows; same choices as
 * GPEExplainer._prune_phase. */
int gpe_online_explain(const gpe_model_t *m, const gpe_background_t *bg, const float *x, gpe_rule_t *out);

/*
 * TreeSHAP for one tree, path-dependent (Lundberg et al., Algorithm 2).
 * phi has n_features * n_classes + n_classes floats: phi[f * n_classes + c] is the
 * attribution of feature f to class c, the last n_classes values are the expected
 * value. ws needs GPE_SHAP_WS_ELEMS(max_depth) elements.
 */
int gpe_shap_explain(const gpe_model_t *m, const float *x, gpe_shap_elem_t *ws, size_t ws_elems, float *phi);

/* Abductive explanation: the features of the path of x, with each one dropped
 * while every leaf reachable with the rest fixed keeps the class. Features are
 * tried in ascending index order. The rule holds the literals of the kept
 * features, simplified. */
int gpe_axp_explain(const gpe_model_t *m, const float *x, gpe_rule_t *out);

/* Sort the literals by (feature, gt) and return a 32-bit FNV-1a hash of the
 * class and the literals. Equal rules hash equally whatever their order. */
uint32_t gpe_rule_hash(gpe_rule_t *rule);

#ifdef __cplusplus
}
#endif

#endif /* GPE_EDGE_H */
