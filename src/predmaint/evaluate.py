"""Step 3: measure the saved model once on the untouched test set.

Run: python -m predmaint.evaluate
In Phase 4 the "passed" value decides whether the model may be registered.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no screen needed

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from predmaint.config import DEFAULT_CONFIG, load_config
from predmaint.data import TARGET, validate
from predmaint.metrics import bootstrap_pr_auc, evaluate
from predmaint.predict import Predictor

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def _axes(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.04))
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    return fig, ax


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_precision_recall(y, probability, metrics: dict, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y, probability)
    fig, ax = _axes("Precision and recall on the test set", "Recall", "Precision")
    ax.step(recall, precision, where="post", color=BLUE, linewidth=2)
    ax.plot(metrics["recall"], metrics["precision"], "o", color=BLUE, ms=10, mec="white", mew=2)
    ax.annotate(
        f"Alert threshold\nprecision {metrics['precision']:.2f}, recall {metrics['recall']:.2f}",
        (metrics["recall"], metrics["precision"]),
        xytext=(-14, -14),
        textcoords="offset points",
        ha="right",
        va="top",
        color=INK,
    )
    _save(fig, path)


def plot_calibration(y, probability, path: Path) -> None:
    # Equal-sized groups would put nearly all rows near zero, so use equal widths.
    observed, predicted = calibration_curve(y, probability, n_bins=5)
    fig, ax = _axes("Do predicted risks match reality?", "Predicted risk", "Observed failure rate")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("Perfect match", (0.72, 0.68), color=MUTED)
    ax.plot(predicted, observed, "o-", color=BLUE, linewidth=2, ms=8, mec="white", mew=2)
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    args = parser.parse_args()
    config = load_config(args.config)

    df = pd.read_csv(args.test_path)
    validate(df)
    predictor = Predictor(args.model_dir)
    y, probability = df[TARGET], predictor.probability(df)

    report = evaluate(y, probability, predictor.threshold, **config["costs"])
    report["pr_auc_95_interval"] = bootstrap_pr_auc(y, probability, config["random_state"])
    gate = config["quality_gate"]
    report["passed"] = (
        report["pr_auc"] >= gate["min_pr_auc"] and report["recall"] >= gate["min_recall"]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_precision_recall(y, probability, report, args.output_dir / "precision_recall.png")
    plot_calibration(y, probability, args.output_dir / "calibration.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
