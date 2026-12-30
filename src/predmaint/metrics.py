"""Metrics suited to rare failures.

Accuracy is deliberately missing: always predicting "no failure" scores 96.6%.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def total_cost(y_true, alerts, missed_failure: float, false_alarm: float) -> float:
    _, fp, fn, _ = confusion_matrix(y_true, alerts, labels=[0, 1]).ravel()
    return float(fn * missed_failure + fp * false_alarm)


def best_threshold(y_true, probability, missed_failure: float, false_alarm: float) -> float:
    """Return the alert threshold with the lowest total cost."""
    y_true, probability = np.asarray(y_true), np.asarray(probability)
    order = np.argsort(-probability, kind="stable")
    p, y = probability[order], y_true[order]
    caught, alarms = np.cumsum(y), np.cumsum(1 - y)
    cost = (y.sum() - caught) * missed_failure + alarms * false_alarm
    # Rows with equal probability are alerted together, so only the last of each
    # group of ties is a threshold that can really happen.
    valid = np.append(p[1:] != p[:-1], True)
    index = np.flatnonzero(valid)[np.argmin(cost[valid])]
    # Halfway to the next value, so the cut doesn't sit exactly on a data point.
    return float((p[index] + p[index + 1]) / 2) if index + 1 < len(p) else float(p[index])


def evaluate(
    y_true, probability, threshold: float, missed_failure: float, false_alarm: float
) -> dict:
    y_true, probability = np.asarray(y_true), np.asarray(probability)
    alerts = (probability >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, alerts, labels=[0, 1]).ravel())
    return {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "cost": total_cost(y_true, alerts, missed_failure, false_alarm),
        "cost_without_model": float(y_true.sum() * missed_failure),
    }


def bootstrap_pr_auc(y_true, probability, random_state: int, rounds: int = 1000) -> list[float]:
    """95% interval for PR-AUC. The test set has few failures, so one number misleads."""
    y_true, probability = np.asarray(y_true), np.asarray(probability)
    rng = np.random.default_rng(random_state)
    positives, negatives = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    scores = []
    for _ in range(rounds):
        sample = np.concatenate(
            [rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        )
        scores.append(average_precision_score(y_true[sample], probability[sample]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]
