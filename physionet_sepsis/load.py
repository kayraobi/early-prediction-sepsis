import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

BUCKET      = "physionet-open"
PREFIX      = "challenge-2019/"
SET_NAMES   = {"A": "training_setA", "B": "training_setB"}
DATA_DIR    = "data"
OUT_DIR     = "processed"
RESULTS_DIR = "results"


def _list_files() -> list[tuple[str, str]]:
    """Return list of (filepath, hospital) tuples for every .psv file."""
    files: list[tuple[str, str]] = []
    for hospital, set_name in SET_NAMES.items():
        pattern = os.path.join(DATA_DIR, "**", set_name, "*.psv")
        for fp in sorted(glob.glob(pattern, recursive=True)):
            files.append((fp, hospital))
    return files


def _download(data_dir: str = DATA_DIR) -> None:
    """Download the PhysioNet/CinC 2019 .psv files into data_dir (skips existing)."""
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))

    keys = [
        o["Key"]
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX)
        for o in page.get("Contents", [])
        if o["Key"].endswith(".psv")
    ]
    print(f"{len(keys)} .psv files on S3")

    def get(key: str) -> None:
        dest = Path(data_dir) / key
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(BUCKET, key, str(dest))
        print(f"downloaded {key}")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, keys))


def _load_one(args: tuple[str, str]) -> pd.DataFrame:
    """Read a single .psv patient file and annotate it.

    Adds patient_id (filename stem, e.g. p000001), hospital ("A"/"B"), and
    hour (0-based row order within the patient). Returns a float32 DataFrame.
    """
    fp, hospital = args
    patient_id = os.path.splitext(os.path.basename(fp))[0]
    df = pd.read_csv(fp, sep="|")
    df = df.astype(np.float32)
    df.insert(0, "patient_id", patient_id)
    df.insert(1, "hospital", hospital)
    df.insert(2, "hour", np.arange(len(df), dtype=np.int32))
    return df


def load_data() -> pd.DataFrame:
    """Download the dataset if needed, read all patient files, return one DataFrame."""
    files = _list_files()
    if not files:
        _download()
        files = _list_files()
    if not files:
        raise SystemExit(f"No .psv files found under {DATA_DIR}/")

    print(f"Found {len(files)} .psv files across {len(SET_NAMES)} hospitals.")

    frames: list[pd.DataFrame] = []
    with ProcessPoolExecutor() as ex:
        for df in tqdm(
            ex.map(_load_one, files, chunksize=16),
            total=len(files),
            desc="Reading .psv files",
        ):
            frames.append(df)

    print("Concatenating...")
    return pd.concat(frames, ignore_index=True)


def save(
    data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: str = OUT_DIR,
) -> None:
    """Write all/train/test to parquet files in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    data.to_parquet(os.path.join(out_dir, "all.parquet"), index=False)
    train.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    test.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    print(f"\nSaved all.parquet, train.parquet, test.parquet to {out_dir}/")


def save_features(
    features_train: pd.DataFrame,
    features_test: pd.DataFrame,
    groups: dict[str, list[str]],
    out_dir: str = OUT_DIR,
) -> None:
    """Write the train/test feature tables and the feature-group lists to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    features_train.to_parquet(os.path.join(out_dir, "features_train.parquet"), index=False)
    features_test.to_parquet(os.path.join(out_dir, "features_test.parquet"), index=False)
    with open(os.path.join(out_dir, "feature_groups.json"), "w") as f:
        json.dump(groups, f, indent=2)
    print(f"Saved features_train.parquet, features_test.parquet, feature_groups.json to {out_dir}/")


def load_features(split_name: str, out_dir: str = OUT_DIR) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Read the feature table of one split ("train" or "test") and the feature-group lists."""
    features = pd.read_parquet(os.path.join(out_dir, f"features_{split_name}.parquet"))
    with open(os.path.join(out_dir, "feature_groups.json")) as f:
        groups = json.load(f)
    return features, groups


def save_result(table: pd.DataFrame, name: str, results_dir: str = RESULTS_DIR) -> None:
    """Write one result table to results_dir as CSV and print it."""
    os.makedirs(results_dir, exist_ok=True)
    table.to_csv(os.path.join(results_dir, f"{name}.csv"), index=False, float_format="%.5f")
    print(f"\n[{name}]\n{table.round(3).to_string(index=False)}", flush=True)


def load_result(name: str, results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    """Read back one result table written by save_result."""
    return pd.read_csv(os.path.join(results_dir, f"{name}.csv"))


def save_scores(scores: pd.DataFrame, name: str, out_dir: str = OUT_DIR) -> None:
    """Write hourly risk scores to out_dir, so metrics can be recomputed without retraining."""
    scores.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)


def load_scores(name: str, out_dir: str = OUT_DIR) -> pd.DataFrame:
    """Read back the hourly risk scores written by save_scores."""
    return pd.read_parquet(os.path.join(out_dir, f"{name}.parquet"))
