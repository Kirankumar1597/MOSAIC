"""Reconstruct AEID thresholds, gate and bypass from development data only."""

from pathlib import Path
import argparse
import numpy as np
from infer import ethernet_models
import torch
from experts import prep_graphs, sscore
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from evaluate import load, ROOT
from experts import router_fit, constants, margin


@torch.no_grad()
def fit(cache, arm, seed, draw):
    train = torch.load(cache / "train.pt", map_location="cpu", weights_only=False)
    cal = torch.load(cache / "calibration.pt", map_location="cpu", weights_only=False)
    cfg = load("config/aeid_fitted.json")[str(seed)]
    gm, sm, state = ethernet_models(seed)
    manifest = pd.read_csv(ROOT / "splits" / arm / "sequences.csv")
    if np.any(train["y"]):
        raise ValueError("Non-benign training data")
    mean, std = [torch.from_numpy(state[k]) for k in ["node_mean", "node_scale"]]

    def raw_scores(d, role):
        rows = manifest[manifest.role == role]
        np.testing.assert_array_equal(rows.sequence_id, d["ids"])
        np.testing.assert_array_equal(rows.label, d["y"])
        guard = []
        for i, sq in enumerate(d["graphs"]):
            batch, t = prep_graphs([sq], mean, std)[0]
            guard.append(float(gm.seq_score(batch, t, sample=False)))
            if (i + 1) % 200 == 0:
                print(role, i + 1, "/", len(rows), flush=True)
        scope = sscore(sm, d["x"], state["feat_mean"], state["feat_scale"])
        return {"guard": np.array(guard), "scope": scope}

    benign = raw_scores(train, "train")
    calibration = raw_scores(cal, "calibration")
    scores = {}
    for expert in ["guard", "scope"]:
        raw = benign[expert]
        if expert == "scope":
            raw = raw[train["source"] == "AVTP"]
        tau, rms = constants(raw)
        np.testing.assert_allclose(
            [tau, rms], [cfg[expert]["threshold"], cfg[expert]["rms"]], rtol=0, atol=1e-6
        )
        scores[expert] = margin(calibration[expert], cfg[expert])
    x = cal["x"]
    psi = np.concatenate([fn(x, axis=1) for fn in (np.mean, np.std, np.min, np.max)], axis=1)
    mean, scale = psi.mean(0), psi.std(0) + 1e-8
    np.testing.assert_allclose(mean, cfg[arm]["psi_mean"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(scale, cfg[arm]["psi_scale"], rtol=0, atol=1e-6)
    xx = (psi - mean) / scale
    gv, sv = scores["guard"], scores["scope"]
    g = router_fit(xx, cal["y"], gv, sv, dict(n=10, C=1.0, weight=None), draw)
    expected = cfg[arm]["gates"][str(draw)]
    labels = next(
        v["ids"]
        for v in load("splits/aeid_labels.json")
        if (v["allocation"], v["label_source_seed"], v["draw"]) == (arm, seed, draw)
    )
    np.testing.assert_array_equal(cal["ids"][g["indices"]], labels)
    if "constant" in g:
        logits = np.full(len(xx), 1.0 if g["constant"] else -1.0)
    else:
        logits = xx @ g["coef"].ravel() + g["intercept"][0]
    keep = logits >= 0
    features = np.column_stack([xx, logits, sv])[keep]
    agree = ((gv > 0) == (sv > 0))[keep]
    allowed = []
    if len(features) >= 20:
        tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=20, random_state=draw).fit(
            features, agree
        )
        leaf = tree.apply(features)
        allowed = [
            int(n) for n in np.unique(leaf) if sum(leaf == n) >= 20 and agree[leaf == n].all()
        ]
        np.testing.assert_array_equal(tree.tree_.feature, expected["tree"]["feature"])
        np.testing.assert_allclose(
            tree.tree_.threshold, expected["tree"]["threshold"], rtol=0, atol=1e-6
        )
    np.testing.assert_array_equal(allowed, expected["tree"]["allowed"])
    print(arm, seed, draw, "acquired", len(labels), "eligible leaves", allowed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="Trusted local preprocess.py output only")
    p.add_argument("--allocation", choices=["driving_cal", "indoors_cal"], default="driving_cal")
    p.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    p.add_argument("--draw", type=int, choices=range(42, 47), default=42)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=1):
        fit(a.cache, a.allocation, a.seed, a.draw)
