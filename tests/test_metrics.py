import numpy as np
import pytest

from predmaint.metrics import best_threshold, bootstrap_pr_auc, evaluate, total_cost


def test_evaluate_counts_and_cost():
    result = evaluate([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], 0.5, missed_failure=10, false_alarm=1)
    assert (result["true_positives"], result["false_positives"]) == (1, 1)
    assert (result["false_negatives"], result["true_negatives"]) == (1, 1)
    assert result["precision"] == result["recall"] == 0.5
    assert result["cost"] == 11
    assert result["cost_without_model"] == 20


def test_expensive_misses_lower_the_threshold():
    y, p = [0, 1, 0, 0, 1], [0.1, 0.3, 0.4, 0.5, 0.9]
    assert best_threshold(y, p, 10, 1) < 0.3
    assert best_threshold(y, p, 1, 10) > 0.5


def test_best_threshold_matches_brute_force_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(50):
        y = np.append(rng.integers(0, 2, 40), [0, 1])
        p = rng.integers(0, 10, 42) / 10  # many equal probabilities
        found = total_cost(y, p >= best_threshold(y, p, 5, 1), 5, 1)
        # Every threshold that raises at least one alert.
        assert found == min(total_cost(y, p >= t, 5, 1) for t in np.unique(p))


def test_bootstrap_interval_contains_a_sensible_range():
    y = np.array([0] * 90 + [1] * 10)
    p = np.linspace(0, 1, 100)
    low, high = bootstrap_pr_auc(y, p, random_state=0, rounds=50)
    assert low <= high == pytest.approx(1.0)
