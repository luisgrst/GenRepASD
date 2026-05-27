from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class LinearProbeDiagnostic:
    def fit(self, memory) -> None:
        return None

    def score(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        oof = np.zeros(X.shape[0], dtype=float)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, va in cv.split(X, y):
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        return oof

