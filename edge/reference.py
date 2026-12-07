"""
Python references for the C ports.

Everything the device returns is compared against this module or against the
GPE package itself: the signature of a rule, the float32 rounding of thresholds
and the abductive explanation of a tree.

Author: Vladyslav Dehtiarov
"""

import struct
from typing import Iterable, List, Tuple

import numpy as np

from gpe.explanation import Condition
from gpe.tree_utils import get_decision_path, simplify_conditions

# (feature, gt, miss, threshold bits): a literal as the C library keeps it
Literal = Tuple[int, int, int, int]

_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619


def round_down_f32(value: float) -> np.float32:
    """Largest float32 that does not exceed value; what the C library stores as threshold."""
    rounded = np.float32(value)
    if float(rounded) > value:
        rounded = np.nextafter(rounded, np.float32(-np.inf))
    return rounded


def f32_bits(value: float) -> int:
    """Bit pattern of a float32."""
    return struct.unpack('<I', struct.pack('<f', float(value)))[0]


def condition_literal(cond: Condition) -> Literal:
    """The C literal of a GPE condition from a tree: feature, side, NaN flag, threshold bits."""
    if cond.operator not in ('<=', '>'):
        raise ValueError(f"The device keeps only <= and > literals, got {cond.operator!r}")
    return (
        int(cond.feature_index),
        1 if cond.operator == '>' else 0,
        1 if cond.matches_missing else 0,
        f32_bits(round_down_f32(float(cond.threshold))),
    )


def rule_signature(pred_index: int, literals: Iterable[Literal]) -> int:
    """
    32-bit FNV-1a hash of a rule, the same as gpe_rule_hash in C.

    Literals are sorted by (feature, side) first; the sort is stable, so literals of one
    feature and side keep their order.
    """
    ordered = sorted(literals, key=lambda lit: (lit[0], lit[1]))
    data = bytes([pred_index, len(ordered)])
    for feature, gt, miss, bits in ordered:
        data += struct.pack('<HBBI', feature, gt, miss, bits)
    h = _FNV_OFFSET
    for byte in data:
        h = ((h ^ byte) * _FNV_PRIME) & 0xFFFFFFFF
    return h


def conditions_signature(pred_index: int, conditions: Iterable[Condition]) -> int:
    """Signature of a rule given as GPE conditions."""
    return rule_signature(pred_index, [condition_literal(c) for c in conditions])


def _go_left(tree_, node: int, value: np.float32) -> bool:
    """The split test of scikit-learn: float32 value against the float64 threshold."""
    if value != value:
        return bool(tree_.missing_go_to_left[node])
    return float(value) <= float(tree_.threshold[node])


def axp_sufficient(model, x32: np.ndarray, pred: int, fixed: set) -> bool:
    """
    Whether fixing the features in `fixed` to their values in x forces class index `pred`.

    A walk over the whole tree: a split on a fixed feature follows x, any other split
    follows both children.
    """
    tree_ = model.tree_
    stack = [0]
    while stack:
        node = stack.pop()
        left, right = int(tree_.children_left[node]), int(tree_.children_right[node])
        if left == right:
            if int(np.argmax(tree_.value[node][0])) != pred:
                return False
            continue
        feature = int(tree_.feature[node])
        if feature in fixed:
            stack.append(left if _go_left(tree_, node, x32[feature]) else right)
        else:
            stack.extend((left, right))
    return True


def axp_reference(model, x: np.ndarray, simplify: bool = True) -> Tuple[int, List[Condition], set]:
    """
    Abductive explanation of the path of x, features tried in ascending index order.

    Returns:
        (class index, conditions of the kept features, kept features)
    """
    x = np.asarray(x, dtype=np.float64).flatten()
    x32 = x.astype(np.float32)
    rule = get_decision_path(model, x)
    leaf = int(model.apply(x.reshape(1, -1))[0])
    pred = int(np.argmax(model.tree_.value[leaf][0]))
    fixed = {c.feature_index for c in rule.conditions}
    for feature in sorted(fixed):
        trial = fixed - {feature}
        if axp_sufficient(model, x32, pred, trial):
            fixed = trial
    kept = [c for c in rule.conditions if c.feature_index in fixed]
    if simplify:
        kept = simplify_conditions(kept)
    return pred, kept, fixed
