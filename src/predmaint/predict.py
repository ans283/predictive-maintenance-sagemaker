"""Load a saved model and score new readings.

Run: python -m predmaint.predict readings.csv scored.csv
The API in Phase 5 will use the same Predictor class.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from predmaint.data import load_raw, validate


class Predictor:
    def __init__(self, model_dir: str | Path):
        # joblib files can run code when loaded, so only load models you built yourself.
        self.model = joblib.load(Path(model_dir) / "model.joblib")
        self.metadata = json.loads((Path(model_dir) / "metadata.json").read_text("utf-8"))
        self.threshold = self.metadata["threshold"]

    def probability(self, df: pd.DataFrame):
        validate(df, require_target=False)
        return self.model.predict_proba(df)[:, 1]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        probability = self.probability(df)
        return pd.DataFrame(
            {"failure_probability": probability, "alert": probability >= self.threshold},
            index=df.index,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    args = parser.parse_args()

    df = load_raw(args.input)
    scored = df.join(Predictor(args.model_dir).predict(df))
    scored.to_csv(args.output, index=False)
    print(f"{len(scored)} rows scored, {int(scored['alert'].sum())} alerts")


if __name__ == "__main__":
    main()
