"""Compute operating-point and ranking metrics for aligned MOSAIC predictions."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def split(name):
    rows = pd.read_csv(ROOT / "splits" / name / "sequences.csv")
    return rows[rows.role == "test"].reset_index(drop=True)


def metrics(y, s):
    if len(y) != len(s) or not np.isfinite(s).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Missing scores or invalid labels")
    a = s > 0
    fp, fn, tp = (int(np.sum(v)) for v in (a & (y == 0), ~a & (y == 1), a & (y == 1)))
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    auc = roc_auc_score(y, s) if len(np.unique(y)) == 2 else None
    ap = average_precision_score(y, s) if np.any(y) else None
    return dict(n=len(y), FP=fp, FN=fn, F1=f1, ROC_AUC=auc, AP=ap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument(
        "--allocation", choices=["driving_cal", "indoors_cal", "car"], default="driving_cal"
    )
    a = p.parse_args()
    df = pd.read_csv(a.predictions, float_precision="round_trip")
    rows = split(a.allocation)
    # Require the entire ordered test set. Partial runs are diagnostic only.
    np.testing.assert_array_equal(df.sequence_id, rows.sequence_id)
    np.testing.assert_array_equal(df.label, rows.label)
    methods = [k for k in df if k + "_guard" in df]
    if not methods:
        p.error("No predictions from infer.py found")
    for k in methods:
        print(k, metrics(rows.label.to_numpy(), df[k].to_numpy()))


if __name__ == "__main__":
    main()
