"""Check the release integrity, partition boundaries, acquired labels and model configuration."""

import hashlib
import numpy as np
import pandas as pd
from evaluate import ROOT, load


def integrity():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        f = (ROOT / filename).resolve()
        if not f.is_relative_to(ROOT) or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("Integrity failure: " + filename)


def check_splits():
    pools = {}
    for folder in sorted((ROOT / "splits").iterdir()):
        if not folder.is_dir():
            continue
        q = pd.read_csv(folder / "sequences.csv")
        assert q.sequence_id.is_unique and q.stop.sub(q.start).eq(40).all()
        assert q.label.isin([0, 1]).all() and q[q.role == "train"].label.eq(0).all()
        pools[folder.name] = set(q[q.role == "calibration"].sequence_id)
        if folder.name == "car":
            blocks = [("Normal", "train", 0, 506)]
            for b in load("config/car.json")["blocks"]:
                assert b["test_start"] - b["calibration_end_exclusive"] == 39
                for role in ["calibration", "test"]:
                    blocks.append(
                        (b["capture"], role, b[role + "_start"], b[role + "_end_exclusive"])
                    )
            labels = pd.read_csv(folder / "labels.csv")
            assert len(labels) == 200
            for key, d in labels.groupby("key"):
                assert len(d) == 20 and d["index"].is_unique
                rows = q[q.role == "calibration"].iloc[d["index"]]
                for col in ["capture", "start", "label"]:
                    np.testing.assert_array_equal(rows[col], d[col])
        else:
            blocks = list(
                pd.read_csv(folder / "blocks.csv")[["capture", "role", "start", "stop"]].itertuples(
                    index=False, name=None
                )
            )
            w = pd.read_csv(folder / "windows.csv")
            assert not w.duplicated(["capture", "window"]).any()
            assert w.loc[w.content_excluded, "used_role"].eq("unused").all()
            retained = w[w.used_role != "unused"]
            lookup = {(v.capture, v.window): v.used_role for v in retained.itertuples()}
        positions = {}
        expected = set()
        for cap, role, start, stop in blocks:
            for i in range(start, stop):
                assert (cap, i) not in positions
                positions[cap, i] = role
            expected.update((cap, role, i) for i in range(start, stop - 39))
        if folder.name != "car":
            assert lookup == positions, folder.name
        assert expected == set(zip(q.capture, q.role, q.start)), folder.name
        if folder.name in ["driving_cal", "indoors_cal"]:
            assert len(q.query("role=='train' and source=='AVTP'")) == 631
            assert len(q.query("role=='train'")) == 673
        if "_to_" in folder.name:
            src, target = folder.name.split("__")[0].split("_to_")
            av = q[q.source == "AVTP"]
            assert av[av.role == "test"].environment.eq(target).all()
            assert av[av.role != "test"].environment.eq(src).all()
    labels = load("splits/aeid_labels.json")
    assert len(labels) == 50
    for z in labels:
        assert len(set(z["ids"])) == 10 and set(z["ids"]) <= pools[z["allocation"]]
    for k, v in load("splits/transfer_labels.json").items():
        assert len(set(v)) <= 10 and set(v) <= pools[k]
    print("Split and label checks passed for", len(pools), "protocols")


def check_models():
    cfg = load("config/aeid.json")
    fitted = load("config/aeid_fitted.json")
    for name in [f"aeid_{seed}" for seed in cfg["neural_seeds"]] + ["car"]:
        with np.load(ROOT / "models" / (name + ".npz"), allow_pickle=False) as z:
            params = 0
            for k in z.files:
                arr = z[k]
                assert arr.dtype.kind in "fiu" and np.isfinite(arr).all()
                if k.startswith(("guard__", "scope__")):
                    params += arr.size
            expected = load("config/car.json")["parameters"] if name == "car" else cfg["params"]
            assert params + 49 == expected
    for seed in cfg["neural_seeds"]:
        for arm in cfg["arms"]:
            gates = fitted[str(seed)][arm]["gates"]
            for draw in cfg["gate_draws"]:
                gate = gates[str(draw)]
                tree = gate["tree"]
                for n in tree["allowed"]:
                    assert (
                        tree["left"][n] == -1
                        and tree["support"][n] >= 20
                        and tree["disagree"][n] == 0
                    )
    print("Numeric model states and cascade eligibility checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    integrity()
    check_splits()
    check_models()
