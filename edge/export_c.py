"""
Export a fitted decision tree and its GPE tables as a C header.

The header holds, as const arrays with fixed-width types:
  the tree          node_feature, node_threshold (float32, rounded down), node_left,
                    node_right, node_flags (missing_go_to_left, leaf), leaf_class
  GPE-compiled      leaf_masks, from gpe.compile_explanations
  TreeSHAP          node_cover, leaf_value
  GPE-online        bg_x, bg_pred, bg_need (background rows, the class the tree gives
                    each, and the count of agreeing rows that reaches min_precision)
  test vectors      instances with the expected result of each method, so a device can
                    check itself; see firmware/common/bench.c

Thresholds are the largest float32 not above scikit-learn's float64 threshold. Then
"float32 value <= stored threshold" gives the same branch as scikit-learn, which
compares a float32 value with a float64 threshold.

Sizes in `Export.sizes` come from the arrays that are written, not from a formula.

Usage (from GPE-Framework):
    python -m edge.export_c --demo --out edge/firmware/generated/gpe_model.h
    python -m edge.export_c --dataset german_credit --depth 6 --tau 0.95 --out gpe_model.h

Author: Vladyslav Dehtiarov
"""

import argparse
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from edge.reference import (
    axp_reference,
    conditions_signature,
    round_down_f32,
)
from gpe import GPEExplainer, compile_explanations
from gpe.compiled import CompiledExplanations

MAX_DEPTH = 32  # literal sets are 32-bit masks in the C library
MAX_ROWS = 65534  # counts are uint16 in the C library
MAX_FEATURES = 32767


@dataclass
class Export:
    """A generated header and what it contains."""
    header: str
    sizes: Dict[str, int] = field(default_factory=dict)
    info: Dict[str, int] = field(default_factory=dict)

    def bytes_for(self, method: str) -> int:
        """Const data a method needs on the device: its own tables plus the tree."""
        groups = {
            'predict': TREE, 'axp': TREE,
            'compiled': TREE + TABLE,
            'shap': TREE + SHAP,
            'online': TREE + ONLINE,
        }
        return sum(self.sizes.get(name, 0) for name in groups[method])

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.header)
        return path


TREE = ('gpe_node_feature', 'gpe_node_threshold', 'gpe_node_left', 'gpe_node_right',
        'gpe_node_flags', 'gpe_leaf_class')
TABLE = ('gpe_leaf_masks',)
SHAP = ('gpe_node_cover', 'gpe_leaf_value')
ONLINE = ('gpe_bg_x', 'gpe_bg_pred', 'gpe_bg_need')
TEST = ('gpe_test_x', 'gpe_test_pred', 'gpe_test_hash_compiled', 'gpe_test_hash_online',
        'gpe_test_hash_axp', 'gpe_test_phi')

_CTYPE = {
    np.dtype(np.uint8): 'uint8_t', np.dtype(np.uint16): 'uint16_t',
    np.dtype(np.uint32): 'uint32_t', np.dtype(np.float32): 'float',
}


def _float_literal(value: float) -> str:
    """Exact C99 literal for a float32 value."""
    if math.isnan(value):
        return 'NAN'
    if math.isinf(value):
        return 'INFINITY' if value > 0 else '-INFINITY'
    return float(value).hex() + 'f'


def _array(name: str, values: np.ndarray) -> str:
    """A static const C array with the dtype of `values`."""
    flat = np.asarray(values).reshape(-1)
    ctype = _CTYPE[flat.dtype]
    if flat.dtype == np.float32:
        items = [_float_literal(float(v)) for v in flat]
    elif flat.dtype == np.uint32:
        items = [f'{int(v)}u' for v in flat]
    else:
        items = [str(int(v)) for v in flat]
    lines, line = [], '   '
    for item in items:
        if len(line) + len(item) + 2 > 100:
            lines.append(line)
            line = '   '
        line += ' ' + item + ','
    lines.append(line)
    return f'static const {ctype} {name}[{len(flat)}] = {{\n' + '\n'.join(lines) + '\n};\n'


def need_table(n: int, min_precision: float) -> np.ndarray:
    """
    need[m]: the least count c with c / m >= min_precision, evaluated in float64.

    GPEExplainer takes the mean of a boolean array and compares it with min_precision,
    so c / m is one float64 division. This table lets the device apply the same
    test with integers. need[0] is m + 1 = 1, which no count of zero rows reaches.
    """
    tau = float(min_precision)
    need = np.empty(n + 1, dtype=np.uint16)
    need[0] = 1
    for m in range(1, n + 1):
        ok = np.arange(m + 1, dtype=np.float64) / np.float64(m) >= tau
        need[m] = int(np.argmax(ok)) if ok.any() else m + 1
    return need


def _git_sha() -> str:
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def _tree_arrays(model) -> Dict[str, np.ndarray]:
    tree_ = model.tree_
    if not hasattr(tree_, 'missing_go_to_left'):
        raise ValueError("scikit-learn 1.3 or newer is needed: the tree must expose missing_go_to_left")
    n_nodes = tree_.node_count
    if n_nodes > 65535:
        raise ValueError(f"{n_nodes} nodes do not fit the 16-bit node ids of the device layout")
    if tree_.n_features > MAX_FEATURES:
        raise ValueError(f"{tree_.n_features} features do not fit the layout (limit {MAX_FEATURES})")
    if tree_.max_depth > MAX_DEPTH:
        raise ValueError(f"Tree depth {tree_.max_depth} exceeds {MAX_DEPTH}")
    if tree_.n_classes[0] > 255 or model.n_outputs_ != 1:
        raise ValueError("Only single-output trees with at most 255 classes are supported")

    is_leaf = tree_.children_left == tree_.children_right
    leaves = np.flatnonzero(is_leaf)
    row_of = np.zeros(n_nodes, dtype=np.int64)
    row_of[leaves] = np.arange(len(leaves))

    feature = np.where(is_leaf, 0, tree_.feature).astype(np.uint16)
    threshold = np.array(
        [0.0 if leaf else float(round_down_f32(float(t))) for leaf, t in zip(is_leaf, tree_.threshold)],
        dtype=np.float32)
    left = np.where(is_leaf, row_of, tree_.children_left).astype(np.uint16)
    right = np.where(is_leaf, 0, tree_.children_right).astype(np.uint16)
    flags = (np.where(is_leaf, 0, tree_.missing_go_to_left.astype(np.uint8))
             | np.where(is_leaf, 2, 0)).astype(np.uint8)

    values = tree_.value[leaves, 0, :].astype(np.float64)
    leaf_class = np.argmax(values, axis=1).astype(np.uint8)
    leaf_value = (values / values.sum(axis=1, keepdims=True)).astype(np.float32)
    return {
        'leaves': leaves, 'is_leaf': is_leaf, 'row_of': row_of,
        'gpe_node_feature': feature, 'gpe_node_threshold': threshold,
        'gpe_node_left': left, 'gpe_node_right': right, 'gpe_node_flags': flags,
        'gpe_leaf_class': leaf_class, 'gpe_leaf_value': leaf_value,
        'gpe_node_cover': tree_.weighted_n_node_samples.astype(np.float32),
    }


def _mask_bytes(table: CompiledExplanations, leaves: np.ndarray) -> np.ndarray:
    """Little-endian masks, one row per leaf in the order of leaf id."""
    arrays = table.to_arrays()
    if not np.array_equal(arrays['leaf_ids'], leaves):
        raise ValueError("The table does not cover exactly the leaves of the tree")
    depth = max((e.depth for e in table.entries.values()), default=0)
    width = max(1, math.ceil(depth / 8))
    masks = arrays['masks']
    out = np.zeros((len(leaves), width), dtype=np.uint8)
    for b in range(width):
        out[:, b] = ((masks >> np.uint64(8 * b)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def _shap_values(model, X32: np.ndarray, cls: int) -> Optional[np.ndarray]:
    try:
        import shap
    except ImportError:
        return None
    values = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent').shap_values(
        X32.astype(np.float64))
    values = np.asarray(values) if not isinstance(values, list) else np.stack(values, axis=-1)
    if values.ndim == 2:  # single output
        return values.astype(np.float32)
    return values[:, :, cls].astype(np.float32)


def export_header(
    model,
    X_background: Optional[np.ndarray] = None,
    compiled: Optional[CompiledExplanations] = None,
    min_precision: float = 0.95,
    simplify: bool = True,
    X_test: Optional[np.ndarray] = None,
    include_shap: bool = True,
    name: str = 'GPE_MODEL',
) -> Export:
    """
    Build the header for a fitted DecisionTreeClassifier.

    Args:
        model: Fitted DecisionTreeClassifier
        X_background: Rows for GPE-online (and for the table, when `compiled` is not given).
                      None leaves out GPE-online.
        compiled: Table from compile_explanations. When None and X_background is given,
                  it is compiled with GPEExplainer(model, X_train=X_background,
                  min_precision, simplify).
        min_precision: Threshold tau of GPE-online
        simplify: Merge literals on one feature, as GPEExplainer(simplify=True) does. A
                  given `compiled` table must have been built with the same setting.
        X_test: Instances to embed, with the expected result of every method
        include_shap: Write the arrays TreeSHAP needs
        name: Include-guard stem

    Returns:
        Export with the header text and the byte count of every array
    """
    arrays = _tree_arrays(model)
    leaves = arrays['leaves']
    n_nodes = int(model.tree_.node_count)
    n_features = int(model.tree_.n_features)
    n_classes = int(model.tree_.n_classes[0])
    depth = int(model.tree_.max_depth)

    if X_background is not None:
        X_background = np.asarray(X_background, dtype=np.float64)
        if len(X_background) > MAX_ROWS:
            raise ValueError(f"{len(X_background)} background rows exceed the {MAX_ROWS} the layout counts")
        if compiled is None:
            explainer = GPEExplainer(model, X_train=X_background, min_precision=min_precision, simplify=simplify)
            compiled = compile_explanations(explainer)

    out: Dict[str, np.ndarray] = {k: arrays[k] for k in TREE if k != 'gpe_leaf_class'}
    out['gpe_leaf_class'] = arrays['gpe_leaf_class']
    mask_width = 0
    if compiled is not None:
        out['gpe_leaf_masks'] = _mask_bytes(compiled, leaves)
        mask_width = out['gpe_leaf_masks'].shape[1]
        expected = math.ceil(depth / 8) * len(leaves)
        if depth > 0 and compiled.storage_bytes() != expected:  # same arithmetic as the table's own count
            raise AssertionError("storage_bytes() disagrees with the mask width")
    if include_shap:
        out['gpe_node_cover'] = arrays['gpe_node_cover']
        out['gpe_leaf_value'] = arrays['gpe_leaf_value']
    if X_background is not None:
        x32 = X_background.astype(np.float32)
        leaf_of = model.apply(x32)
        out['gpe_bg_x'] = x32
        out['gpe_bg_pred'] = arrays['gpe_leaf_class'][arrays['row_of'][leaf_of]]
        out['gpe_bg_need'] = need_table(len(x32), min_precision)

    tests = _test_arrays(model, X_test, X_background, compiled, min_precision, simplify, include_shap, arrays)
    out.update(tests)

    sizes = {k: int(v.nbytes) for k, v in out.items()}
    info = {
        'nodes': n_nodes, 'leaves': len(leaves), 'features': n_features, 'classes': n_classes,
        'depth': depth, 'mask_bytes': mask_width,
        'background_rows': 0 if X_background is None else len(X_background),
        'test_rows': 0 if X_test is None else len(X_test),
    }
    header = _render(name, out, sizes, info, compiled is not None, include_shap, X_background is not None,
                     tests, simplify, min_precision, mask_width)
    return Export(header=header, sizes=sizes, info=info)


def _test_arrays(model, X_test, X_background, compiled, min_precision, simplify, include_shap, arrays):
    """Instances and the expected result of each method, computed with the GPE package."""
    if X_test is None:
        return {}
    X = np.asarray(X_test, dtype=np.float64)
    X32 = X.astype(np.float32)
    X = X32.astype(np.float64)  # what the device sees
    tree_ = model.tree_
    leaf_class = arrays['gpe_leaf_class']
    row_of = arrays['row_of']
    leaf_of = model.apply(X32)
    pred = leaf_class[row_of[leaf_of]]

    out = {'gpe_test_x': X32, 'gpe_test_pred': pred.astype(np.uint8)}
    if compiled is not None:
        out['gpe_test_hash_compiled'] = np.array(
            [conditions_signature(int(p), compiled.explain(x).rule.conditions) for p, x in zip(pred, X)],
            dtype=np.uint32)
    if X_background is not None:
        online = GPEExplainer(model, X_train=X_background, min_precision=min_precision, simplify=simplify)
        out['gpe_test_hash_online'] = np.array(
            [conditions_signature(int(p), online.explain(x).rule.conditions) for p, x in zip(pred, X)],
            dtype=np.uint32)
    hashes = []
    for p, x in zip(pred, X):
        _, kept, _ = axp_reference(model, x, simplify=simplify)
        hashes.append(conditions_signature(int(p), kept))
    out['gpe_test_hash_axp'] = np.array(hashes, dtype=np.uint32)
    if include_shap:
        phi = _shap_values(model, X32, min(1, int(tree_.n_classes[0]) - 1))
        if phi is not None:
            out['gpe_test_phi'] = phi
    return out


def _render(name, arrays, sizes, info, has_table, has_shap, has_bg, tests, simplify, tau, mask_width) -> str:
    guard = f'{name}_H'
    n_leaves = info['leaves']
    lines: List[str] = [
        '/* Generated by edge/export_c.py; do not edit.',
        f' * git {_git_sha()}, tree: {info["nodes"]} nodes, {n_leaves} leaves, depth {info["depth"]},',
        f' * {info["features"]} features, {info["classes"]} classes, min_precision {tau}.',
        ' *',
        ' * Const data written, in bytes (sizeof of each array):',
    ]
    for key, value in sizes.items():
        lines.append(f' *   {key:<24}{value:>9}')
    lines += [' */', f'#ifndef {guard}', f'#define {guard}', '', '#include <math.h> /* NAN and INFINITY only */',
              '#include "gpe_edge.h"', '',
              f'#define GPE_MODEL_NODES {info["nodes"]}',
              f'#define GPE_MODEL_LEAVES {n_leaves}',
              f'#define GPE_MODEL_FEATURES {info["features"]}',
              f'#define GPE_MODEL_CLASSES {info["classes"]}',
              f'#define GPE_MODEL_DEPTH {info["depth"]}',
              f'#define GPE_HAS_TABLE {int(has_table)}',
              f'#define GPE_HAS_SHAP {int(has_shap)}',
              f'#define GPE_HAS_BG {int(has_bg)}',
              '#if GPE_MODEL_DEPTH > GPE_MAX_DEPTH',
              '#error "tree deeper than GPE_MAX_DEPTH: build the library with a larger -DGPE_MAX_DEPTH"',
              '#endif', '']
    for key, values in arrays.items():
        if key in TEST:
            continue
        lines.append(_array(key, values))
    lines.append(
        'static const gpe_model_t gpe_model = {\n'
        f'    GPE_MODEL_NODES, GPE_MODEL_FEATURES, GPE_MODEL_LEAVES, GPE_MODEL_CLASSES, GPE_MODEL_DEPTH,\n'
        f'    {mask_width}, {int(simplify)},\n'
        '    gpe_node_feature, gpe_node_threshold, gpe_node_left, gpe_node_right, gpe_node_flags,\n'
        '    gpe_leaf_class,\n'
        f'    {"gpe_leaf_masks" if has_table else "NULL"},\n'
        f'    {"gpe_node_cover" if has_shap else "NULL"}, {"gpe_leaf_value" if has_shap else "NULL"}\n'
        '};\n')
    if has_bg:
        lines.append(
            'static const gpe_background_t gpe_background = {\n'
            f'    {info["background_rows"]}, gpe_bg_x, gpe_bg_pred, gpe_bg_need\n'
            '};\n')
    if tests:
        lines.append(f'#define GPE_TEST_N {info["test_rows"]}')
        lines.append(f'#define GPE_TEST_HAS_COMPILED {int("gpe_test_hash_compiled" in tests)}')
        lines.append(f'#define GPE_TEST_HAS_ONLINE {int("gpe_test_hash_online" in tests)}')
        lines.append(f'#define GPE_TEST_HAS_PHI {int("gpe_test_phi" in tests)}')
        lines.append(f'#define GPE_TEST_PHI_CLASS {min(1, info["classes"] - 1)}')
        lines.append('')
        for key, values in tests.items():
            lines.append(_array(key, values))
    lines += ['', f'#endif /* {guard} */', '']
    return '\n'.join(lines)


def _demo_data(depth_seed: int = 0):
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=6000, n_features=12, n_informative=6, flip_y=0.02,
                               random_state=depth_seed)
    return train_test_split(X, y, test_size=0.3, random_state=depth_seed)


def _bench_run(dataset: str, model_name: str, seed: str, n_background: int, n_test: int):
    """The model, a background sample and the instances of one bench2026 run, as run.py builds them."""
    from experiments.bench2026.data import MODELS, Preprocessor, load_table, pick_instances, split
    seed = int(seed)
    X, y = load_table(dataset)
    train, bg, evaluation = split(X, y, seed)
    pre = Preprocessor().fit(X.iloc[train])
    X_train, X_bg, X_eval = (pre.transform(X.iloc[idx]) for idx in (train, bg, evaluation))
    model = MODELS[model_name](seed).fit(X_train, y[train])
    rows = np.random.default_rng([seed, 2027]).choice(len(X_bg), min(n_background, len(X_bg)), replace=False)
    picked = pick_instances(model.predict(X_eval), seed)
    return model, np.asarray(X_bg)[np.sort(rows)], np.asarray(X_eval)[picked][:n_test]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='synthetic data, for checking the toolchain only')
    source.add_argument('--dataset', help='name known to experiments.datasets.loaders.get_dataset')
    source.add_argument('--npz', help='file with X_train, y_train, X_test')
    source.add_argument('--bench', nargs=3, metavar=('DATASET', 'MODEL', 'SEED'),
                        help='the tree of one bench2026 run (e.g. credit-risk DT-6 0): same data, split, '
                             'preprocessing, model and instances; --depth is ignored, the background is drawn '
                             'from its B split and the test rows are its picked instances')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--tau', type=float, default=0.95)
    parser.add_argument('--n-background', type=int, default=500)
    parser.add_argument('--n-test', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-simplify', action='store_true')
    parser.add_argument('--no-shap', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)

    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.RandomState(args.seed)
    if args.bench:
        model, background, test = _bench_run(*args.bench, n_background=args.n_background, n_test=args.n_test)
        export = export_header(model, X_background=background, min_precision=args.tau,
                               simplify=not args.no_simplify, X_test=test, include_shap=not args.no_shap)
        print(f'wrote {export.write(args.out)}')
        for method in ('predict', 'compiled', 'online', 'shap', 'axp'):
            print(f'  {method:<9}{export.bytes_for(method):>9} bytes of const data')
        return 0
    if args.demo:
        X_train, X_test, y_train, _ = _demo_data(args.seed)
    elif args.npz:
        data = np.load(args.npz)
        X_train, y_train, X_test = data['X_train'], data['y_train'], data['X_test']
    else:
        from experiments.datasets.loaders import get_dataset
        X_train, X_test, y_train, _, _, _ = get_dataset(args.dataset)
    model = DecisionTreeClassifier(max_depth=args.depth, random_state=args.seed).fit(X_train, y_train)
    background = X_train[rng.choice(len(X_train), min(args.n_background, len(X_train)), replace=False)]
    test = X_test[:args.n_test]
    export = export_header(model, X_background=background, min_precision=args.tau,
                           simplify=not args.no_simplify, X_test=test, include_shap=not args.no_shap)
    path = export.write(args.out)
    print(f'wrote {path}')
    for method in ('predict', 'compiled', 'online', 'shap', 'axp'):
        print(f'  {method:<9}{export.bytes_for(method):>9} bytes of const data')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
