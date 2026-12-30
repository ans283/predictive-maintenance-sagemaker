"""Step 2: compare models, tune them, and save the best one.

Run: python -m predmaint.train
Only the training data is used here. In Phase 3 this becomes the SageMaker Training job.
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predmaint.config import DEFAULT_CONFIG, load_config
from predmaint.data import TARGET, validate
from predmaint.features import FeatureBuilder
from predmaint.metrics import best_threshold, evaluate


def candidates(seed: int, engineered: bool) -> dict:
    """Return {name: (pipeline, search space)}. Baselines show whether complexity pays off."""

    def pipe(*steps):
        return make_pipeline(FeatureBuilder(engineered=engineered), *steps)

    return {
        "dummy": (pipe(DummyClassifier(strategy="prior")), {}),
        "logistic_regression": (
            pipe(StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__alpha": loguniform(1e-2, 1e2)},
        ),
        "random_forest": (
            # More trees only make a forest steadier, so the count isn't worth searching.
            pipe(RandomForestClassifier(n_estimators=200, random_state=seed)),
            {
                "randomforestclassifier__max_depth": [None, 6, 10, 16],
                "randomforestclassifier__min_samples_leaf": randint(1, 8),
                "randomforestclassifier__max_features": ["sqrt", 0.5, 0.8],
            },
        ),
        "xgboost": (
            pipe(XGBClassifier(random_state=seed, n_jobs=1, eval_metric="aucpr")),
            {
                "xgbclassifier__n_estimators": randint(100, 600),
                "xgbclassifier__max_depth": randint(2, 8),
                "xgbclassifier__learning_rate": loguniform(0.01, 0.3),
                "xgbclassifier__subsample": uniform(0.6, 0.4),
                "xgbclassifier__colsample_bytree": uniform(0.6, 0.4),
                "xgbclassifier__min_child_weight": randint(1, 10),
            },
        ),
    }


def train(df: pd.DataFrame, config: dict, engineered: bool = True, label: str = "main"):
    """Return (fitted pipeline, metadata). The model is chosen by cross-validated PR-AUC."""
    seed = config["random_state"]
    X, y = df.drop(columns=TARGET), df[TARGET]
    folds = StratifiedKFold(config["training"]["cv_folds"], shuffle=True, random_state=seed)

    results, searches = {}, {}
    for name, (pipeline, space) in candidates(seed, engineered).items():
        search = RandomizedSearchCV(
            pipeline,
            space,
            n_iter=config["training"]["search_iterations"] if space else 1,
            scoring="average_precision",
            cv=folds,
            random_state=seed,
            n_jobs=config["training"]["n_jobs"],
        )
        with mlflow.start_run(run_name=f"{label}/{name}", tags={"experiment": label}):
            search.fit(X, y)
            std = float(search.cv_results_["std_test_score"][search.best_index_])
            mlflow.log_params({"model": name, "engineered": engineered, **search.best_params_})
            mlflow.log_metrics({"cv_pr_auc": float(search.best_score_), "cv_pr_auc_std": std})
        results[name] = {"cv_pr_auc": float(search.best_score_), "cv_pr_auc_std": std}
        searches[name] = search
        print(f"{name:20} CV PR-AUC {search.best_score_:.3f} (+/- {std:.3f})")

    best = max(results, key=lambda n: results[n]["cv_pr_auc"])
    model = searches[best].best_estimator_

    # Pick the alert threshold from out-of-fold predictions: each row is scored by
    # a model that never saw it. The test set stays untouched.
    oof = cross_val_predict(
        model, X, y, cv=folds, method="predict_proba", n_jobs=config["training"]["n_jobs"]
    )[:, 1]
    threshold = best_threshold(y, oof, **config["costs"])

    metadata = {
        "model_name": best,
        "engineered_features": engineered,
        "threshold": threshold,
        "best_params": searches[best].best_params_,
        "candidates": results,
        "out_of_fold": evaluate(y, oof, threshold, **config["costs"]),
        "training_rows": len(df),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    return model, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--label", default="main", help="experiment name shown in MLflow")
    parser.add_argument("--raw-features-only", action="store_true", help="skip engineered features")
    args = parser.parse_args()

    df = pd.read_csv(args.train_path)
    validate(df)
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("predictive-maintenance")

    model, metadata = train(
        df, load_config(args.config), engineered=not args.raw_features_only, label=args.label
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_dir / "model.joblib")
    (args.model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=float), encoding="utf-8"
    )
    print(f"\nSelected {metadata['model_name']}, alert threshold {metadata['threshold']:.3f}")


if __name__ == "__main__":
    main()
