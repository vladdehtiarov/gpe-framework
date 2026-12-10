"""
Capabilities of the installed scikit-learn that a few tests depend on.

Trees accept NaN in fit and predict from scikit-learn 1.3 and random forests from 1.4. The
package itself runs on older versions (it reads `missing_go_to_left` only when it exists), but
a test that has to build a tree on data with missing values cannot run there. Probing the
estimator is more reliable than parsing a version string.
"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def _fits_nan(estimator) -> bool:
    X = np.array([[np.nan], [1.0], [2.0], [np.nan], [3.0], [0.5]])
    try:
        estimator.fit(X, [0, 1, 1, 0, 1, 1]).predict(X)
    except ValueError:
        return False
    return True


NAN_TREES = _fits_nan(DecisionTreeClassifier(random_state=0))
NAN_FORESTS = _fits_nan(RandomForestClassifier(n_estimators=2, random_state=0))

needs_nan_trees = pytest.mark.skipif(
    not NAN_TREES, reason="this scikit-learn does not fit decision trees on data with NaN (needs 1.3)")
needs_nan_forests = pytest.mark.skipif(
    not NAN_FORESTS, reason="this scikit-learn does not fit random forests on data with NaN (needs 1.4)")
