from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else np.nan
    pauc = roc_auc_score(y_true, scores, max_fpr=0.1) if len(np.unique(y_true)) > 1 else np.nan
    fpr, tpr, _ = roc_curve(y_true, scores)
    recalls = {}
    for f in (0.01, 0.05, 0.10):
        recalls[f] = float(np.interp(f, fpr, tpr))
    fpr90 = float(np.interp(0.90, tpr, fpr))
    fpr95 = float(np.interp(0.95, tpr, fpr))
    normal = scores[y_true == 0]
    anomaly = scores[y_true == 1]
    gap = float(np.mean(anomaly) - np.mean(normal))
    pooled = float(np.std(np.concatenate([normal, anomaly])) + 1e-12)
    return {
        "AUC": float(auc),
        "pAUC": float(pauc),
        "Recall@1%FPR": recalls[0.01],
        "Recall@5%FPR": recalls[0.05],
        "Recall@10%FPR": recalls[0.10],
        "FPR@90%Recall": fpr90,
        "FPR@95%Recall": fpr95,
        "score_gap": gap,
        "standardized_gap": gap / pooled,
    }

