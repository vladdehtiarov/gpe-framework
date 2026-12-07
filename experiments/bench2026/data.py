"""
Datasets, preprocessing fitted on the training part only, splits and models.

Every table is pinned by OpenML ID and version, and the prepared copy by SHA-256.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "experiments" / ".cache" / "bench2026"
LOCK_PATH = Path(__file__).resolve().parent / "datasets.lock.json"

# name -> OpenML data_id. Case studies stay out of the statistical tests.
DATASETS = {
    "adult": 1590,
    "credit-g": 31,
    "compas": 42193,
    "taiwan-default": 42477,
    "give-me-credit": 45577,
    "heloc": 46932,
    "bank-marketing": 1461,
    "kr-vs-kp": 3,
    "spambase": 44,
    "tic-tac-toe": 50,
    "phoneme": 1489,
    "magic": 1120,
    "qsar-biodeg": 1494,
    "diabetes": 37,
    "wdbc": 1510,
}
CASE_STUDIES = {
    "credit-card-fraud": 1597,
    "credit-risk": "local:credit_risk_dataset.csv",
    "lending-club": "local:lending_club_2007_to_2018Q4.csv",
}

# Known when the loan is issued. Payment history and later FICO would leak the outcome.
LENDING_CLUB_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "initial_list_status", "application_type", "mort_acc", "pub_rec_bankruptcies",
]


def load_lending_club(path):
    """Finished loans only: 'Current' and the late statuses have no outcome yet."""
    table = pd.read_csv(path, usecols=LENDING_CLUB_FEATURES + ["loan_status"], low_memory=False)
    table = table[table["loan_status"].isin(["Fully Paid", "Charged Off", "Default"])]
    target = (table["loan_status"] != "Fully Paid").astype(int)
    X = table.drop(columns="loan_status")
    X["earliest_cr_line"] = pd.to_datetime(X["earliest_cr_line"], format="%b-%Y", errors="coerce").dt.year.astype(float)
    return X.reset_index(drop=True), target.reset_index(drop=True)

MAX_ONE_HOT_LEVELS = 12
MIN_BALANCED_ACCURACY = 0.60


def load_table(name):
    """Features as a DataFrame and the target as 0/1, with 1 for the minority class."""
    cached = CACHE_DIR / f"{name}.pkl"
    if cached.exists():
        table = pd.read_pickle(cached)
        return table.drop(columns="__target__"), table["__target__"].to_numpy()

    data_id = {**DATASETS, **CASE_STUDIES}[name]
    if isinstance(data_id, str):
        docs = Path(os.environ.get("GPE_DOCS_DIR", ROOT / "docs"))
        source = docs / data_id.split(":", 1)[1]
        if name == "lending-club":
            X, target = load_lending_club(source)
        else:
            X = pd.read_csv(source)
            target = X.pop("loan_status")
    else:
        import openml

        dataset = openml.datasets.get_dataset(data_id, download_data=True)
        X, target, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    counts = pd.Series(target).value_counts()
    y = (pd.Series(target).to_numpy() == counts.index[-1]).astype(int)

    # pandas categories are kept as text, so the encoder below decides what to do with them
    X = X.copy()
    for column in X.columns:
        if not pd.api.types.is_numeric_dtype(X[column]) or isinstance(X[column].dtype, pd.CategoricalDtype):
            X[column] = X[column].astype(object).where(X[column].notna(), None)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    X.assign(__target__=y).to_pickle(cached)
    return X, y


def lock_datasets(names):
    """Record what each prepared table holds; fail if a pinned one has changed."""
    lock = json.loads(LOCK_PATH.read_text()) if LOCK_PATH.exists() else {}
    for name in names:
        X, y = load_table(name)
        canonical = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy().tobytes() + y.tobytes()
        entry = {
            "openml_id": {**DATASETS, **CASE_STUDIES}[name],
            "rows": int(len(X)),
            "columns": int(X.shape[1]),
            "minority_share": round(float(y.mean()), 6),
            "sha256": hashlib.sha256(canonical).hexdigest(),
        }
        if name in lock and lock[name]["sha256"] != entry["sha256"]:
            raise RuntimeError(f"Dataset {name} differs from its lock entry")
        lock[name] = entry
    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True))
    return lock


class Preprocessor:
    """
    Median or mode for missing values; one-hot up to 12 levels, frequency coding above.

    Fitted only on the training part. Trees do not need scaling.
    """

    def fit(self, X):
        self.numeric = {}
        self.one_hot = {}
        self.frequency = {}
        for column in X.columns:
            values = X[column]
            if pd.api.types.is_numeric_dtype(values):
                median = values.median()
                self.numeric[column] = 0.0 if pd.isna(median) else float(median)
                continue
            counts = values.dropna().astype(str).value_counts()
            if len(counts) <= MAX_ONE_HOT_LEVELS:
                self.one_hot[column] = (counts.index[0] if len(counts) else "", counts.index.tolist())
            else:
                self.frequency[column] = (counts / counts.sum()).to_dict()
        self.names = (
            list(self.numeric)
            + [f"{column}={level}" for column, (_, levels) in self.one_hot.items() for level in levels]
            + list(self.frequency)
        )
        return self

    def transform(self, X):
        parts = []
        for column, median in self.numeric.items():
            parts.append(X[column].astype(float).fillna(median).to_numpy()[:, None])
        for column, (mode, levels) in self.one_hot.items():
            values = X[column].astype(object).where(X[column].notna(), mode).astype(str).to_numpy()
            parts.append(np.column_stack([values == level for level in levels]).astype(float))
        for column, shares in self.frequency.items():
            parts.append(X[column].astype(object).map(lambda v: shares.get(str(v), 0.0)).astype(float).to_numpy()[:, None])
        return np.hstack(parts)


def split(X, y, seed):
    """T/B/E, stratified: 60/20/20 from 5000 rows, 50/25/25 below. E is seen by no method."""
    train_share = 0.6 if len(X) >= 5000 else 0.5
    idx = np.arange(len(X))
    train, rest = train_test_split(idx, train_size=train_share, stratify=y, random_state=seed)
    background, evaluation = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    return train, background, evaluation


MODELS = {
    "DT-6": lambda seed: DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=seed
    ),
    "DT-12": lambda seed: DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=1, class_weight="balanced", random_state=seed
    ),
    "RF-25": lambda seed: RandomForestClassifier(
        n_estimators=25, max_depth=8, class_weight="balanced_subsample", n_jobs=1, random_state=seed
    ),
    "RF-100": lambda seed: RandomForestClassifier(
        n_estimators=100, max_depth=8, class_weight="balanced_subsample", n_jobs=1, random_state=seed
    ),
}


def model_quality(model, X_eval, y_eval):
    """Scores of the model and the gate that keeps degenerate models out of the tests."""
    pred = model.predict(X_eval)
    proba = model.predict_proba(X_eval)[:, 1]
    minority_share = float(y_eval.mean())
    predicted_minority = float((pred == 1).mean())
    balanced = float(balanced_accuracy_score(y_eval, pred))
    return {
        "accuracy": float((pred == y_eval).mean()),
        "balanced_accuracy": balanced,
        "roc_auc": float(roc_auc_score(y_eval, proba)),
        "auprc": float(average_precision_score(y_eval, proba)),
        "minority_share": minority_share,
        "predicted_minority_share": predicted_minority,
        "gate_passed": bool(balanced >= MIN_BALANCED_ACCURACY and predicted_minority >= 0.5 * minority_share),
    }


def pick_instances(pred, seed, per_class=100):
    """Up to per_class rows of E for each predicted class; the same rows for all methods."""
    rng = np.random.default_rng([seed, 2026])
    picked = []
    for c in np.unique(pred):
        rows = np.flatnonzero(pred == c)
        picked.append(rng.choice(rows, min(per_class, len(rows)), replace=False))
    return np.sort(np.concatenate(picked))
