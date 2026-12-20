"""Run the fitted MOSAIC experts on locally rebuilt test inputs. Offline scoring only."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from evaluate import metrics, load, ROOT, split


def restore(model, params, key, device):
    model.load_state_dict({n: torch.from_numpy(params[key + "__" + n]) for n in model.state_dict()})
    return model.eval().to(device)


def gate(x, params):
    if params.get("constant") is not None:
        return np.full(len(x), bool(params["constant"]))
    return (
        x @ np.asarray(params["coef"]).reshape(-1) + float(np.ravel(params["intercept"])[0])
    ) >= 0


def ethernet_models(seed):
    import experts as e

    cfg = load("config/aeid.json")
    state = np.load(ROOT / f"models/aeid_{seed}.npz")
    gm = restore(
        e.ExpertF(hidden=cfg["guard"]["hidden"], latent=cfg["guard"]["latent"]),
        state,
        "guard",
        e.DEV,
    )
    h = cfg["scope"]
    sm = restore(
        e.SSMContinuity(
            D=4, embed=h["embed"], state=h["state"], hidden=h["head"], ranges=[(0.9, 0.999)]
        ),
        state,
        "scope",
        e.DEV,
    )
    return gm, sm, state


def ethernet(a, rows):
    import experts as e

    gm, sm, state = ethernet_models(a.seed)
    fitted = load("config/aeid_fitted.json")[str(a.seed)]
    arm = fitted[a.allocation]
    g = arm["gates"][str(a.draw)]
    d = torch.load(a.cache / "test.pt", map_location="cpu", weights_only=False)
    np.testing.assert_array_equal(d["ids"], rows.sequence_id)
    x = d["x"][: len(rows) if a.limit is None else a.limit]
    psi = np.concatenate([fn(x, axis=1) for fn in (np.mean, np.std, np.min, np.max)], axis=1)
    xx = (psi - np.asarray(arm["psi_mean"], np.float32)) / np.asarray(arm["psi_scale"], np.float32)
    hard = gate(xx, g)
    tree = g["tree"]
    # Hard selection evaluates just the chosen expert. With an eligible tree
    # the cascade needs SCOPE's margin before deciding whether to run GUARD.
    bypass_enabled = a.policy != "hard" and bool(tree["allowed"])
    needs_scope = np.ones(len(x), dtype=bool) if bypass_enabled else ~hard
    l = np.zeros(len(x), dtype=float)
    if needs_scope.any():
        l[needs_scope] = e.margin(
            e.sscore(sm, x[needs_scope], state["feat_mean"], state["feat_scale"]), fitted["scope"]
        )
    cascade = hard.copy()
    if bypass_enabled:
        logits = (
            xx @ np.ravel(g["coef"]) + float(np.ravel(g["intercept"])[0])
            if g.get("constant") is None
            else np.full(len(x), 1 if g["constant"] else -1)
        )
        features = np.column_stack((xx, logits, l)).astype(np.float32)
        leaf = np.zeros(len(x), int)
        if tree["left"][0] >= 0:
            leaf = np.where(
                features[:, tree["feature"][0]].astype(float) <= tree["threshold"][0],
                tree["left"][0],
                tree["right"][0],
            )
        cascade &= ~np.isin(leaf, tree["allowed"])
    scores = l.copy()
    mean, std = [torch.from_numpy(state[k]) for k in ["node_mean", "node_scale"]]
    needs_guard = cascade if a.policy == "cascade" else hard
    for i in np.flatnonzero(needs_guard):
        batch, t = e.prep_graphs([d["graphs"][i]], mean, std)[0]
        scores[i] = e.margin(float(gm.seq_score(batch, t, sample=False)), fitted["guard"])
    if a.policy != "cascade":
        yield "hard", scores, hard
    if a.policy != "hard":
        yield "cascade", np.where(cascade, scores, l), cascade


def car(a, rows):
    import can_guard as cg
    from can_model import (
        RedesignedSCOPE,
        TailPreservingCalibration,
        summary_stats,
        scope_residual_descriptor,
    )

    key = f"{a.sampling}_20_{a.draw}"
    g = load("config/car_fitted.json")[key]["gate"]
    state = np.load(ROOT / "models/car.npz")
    ar = {k: state[k] for k in state.files if "__" not in k}
    gm = restore(cg.ExpertF(hidden=32, latent=16), state, "guard", cg.DEV)
    sm = restore(RedesignedSCOPE(), state, "scope", cg.DEV)
    maps = {k: TailPreservingCalibration(**v) for k, v in load("config/car_mappings.json").items()}
    scores, routes = [], []
    for name, segment in rows.iloc[: a.limit].groupby("capture", sort=False):
        p = torch.load(a.cache / f"test_{name}.pt", map_location="cpu", weights_only=False)
        common = np.asarray(p["common"])
        for r in segment.itertuples():
            i = r.start - p["start_window"]
            xx = common[None, i : i + 40]
            features = (summary_stats(xx) - ar["router_mean"]) / ar["router_scale"]
            guard = bool(gate(features, g)[0])
            if guard:
                graphs = []
                for j in range(i, i + 40):
                    nodes = p["nodes"][j]
                    if len(nodes):
                        x = torch.tensor(
                            (nodes - ar["node_mean"]) / ar["node_scale"], dtype=torch.float32
                        )
                        ew = p["ea"][j][:, 0]
                        graphs.append(
                            Data(
                                x=x,
                                edge_index=torch.tensor(p["ei"][j], dtype=torch.long),
                                edge_weight=(
                                    torch.tensor(ew, dtype=torch.float32) if len(ew) else None
                                ),
                                num_nodes=len(nodes),
                            )
                        )
                batch = Batch.from_data_list(graphs).to(cg.DEV) if graphs else None
                raw = np.array([float(gm.seq_score(batch, 40, sample=False))])
                branch = "guard"
            else:
                val = ((xx - ar["common_mean"]) / ar["common_scale"]).astype(np.float32)
                pred, target = sm.sequence_predictions(torch.tensor(val, device=cg.DEV))
                rd = scope_residual_descriptor(pred.cpu().numpy(), target.cpu().numpy())
                branch = "gap" if np.any(xx[:, :, 0] == 0) else "core"
                z = (rd - ar[branch + "_mean"]) / ar[branch + "_scale"]
                raw = np.sum(z * z, axis=1)
            scores.append(float(maps[branch].transform(raw)[0]) - 0.5)
            routes.append(guard)
    yield key, np.array(scores), np.array(routes)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="Trusted local preprocess.py output only")
    p.add_argument(
        "--allocation", choices=["driving_cal", "indoors_cal", "car"], default="driving_cal"
    )
    p.add_argument("--draw", type=int, choices=range(42, 47), default=42)
    p.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    p.add_argument("--policy", choices=["hard", "cascade", "both"], default=None)
    p.add_argument("--sampling", choices=["stratified", "uniform"], default="stratified")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("limit must be positive")
    if a.policy is None:
        a.policy = "hard" if a.allocation == "car" else "both"
    if a.allocation == "car" and a.policy != "hard":
        p.error("CAN supports hard selection only")
    if a.allocation != "car" and a.sampling != "stratified":
        p.error("uniform sampling is a CAN option")
    if a.allocation == "car" and a.seed != 42:
        p.error("CAN uses one fitted expert pair")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = split(a.allocation)
    runner = car if a.allocation == "car" else ethernet
    out = rows.iloc[: a.limit][["sequence_id", "label"]].copy()
    for name, scores, routes in runner(a, rows):
        out[name] = scores
        out[name + "_guard"] = routes
        print(name, metrics(out.label.to_numpy(), scores))
    if a.output:
        out.to_csv(a.output, index=False, mode="x")


if __name__ == "__main__":
    main()
