"""Step 1: download, validate and split the data.

Run: python -m predmaint.prepare
In Phase 4 this becomes the SageMaker Processing step.
"""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from predmaint.config import DEFAULT_CONFIG, load_config
from predmaint.data import LEAKAGE_COLUMNS, TARGET, load_raw, validate


def download(url: str, sha256: str, dest: Path) -> None:
    """Download the UCI zip, unless a verified copy already exists."""
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    content = archive.read(dest.name)
    actual = hashlib.sha256(content).hexdigest()
    if actual != sha256:
        raise RuntimeError(f"checksum mismatch for {dest.name}: got {actual}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)


def split(
    df: pd.DataFrame, test_size: float, random_state: int, method: str = "stratified"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test.

    stratified:    random, with the same failure rate in both parts.
    chronological: the last rows become the test set. A stricter check, because
                   neighbouring rows have similar temperatures.
    """
    if method == "chronological":
        df = df.sort_values("udi")
        cut = int(len(df) * (1 - test_size))
        return df.iloc[:cut], df.iloc[cut:]
    if method != "stratified":
        raise ValueError(f"unknown split method: {method}")
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=random_state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--raw-path", type=Path, default=Path("data/raw/ai4i2020.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", choices=["stratified", "chronological"], default="stratified")
    args = parser.parse_args()
    config = load_config(args.config)

    download(config["data"]["url"], config["data"]["sha256"], args.raw_path)
    df = load_raw(args.raw_path)
    validate(df)
    df = df.drop(columns=LEAKAGE_COLUMNS)

    train, test = split(df, config["data"]["test_size"], config["random_state"], args.split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "test": test}.items():
        part.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(
            f"{name}: {len(part)} rows, {part[TARGET].sum()} failures ({part[TARGET].mean():.2%})"
        )


if __name__ == "__main__":
    main()
