"""Feature construction for the separate CAN adaptation."""

from pathlib import Path
from collections import defaultdict
import can_common as common
import math, re, numpy as np

N_NODE_F, N_EDGE_F, N_SCOPE_F, N_ROUTER_F = 9, 2, 8, 12
NORMAL_RE = re.compile(r"Timestamp:\s*([0-9.]+)\s+ID:\s*([0-9A-Fa-f]+).*?DLC:\s*(\d+)\s*(.*)$")


def _stats(xs):
    if not xs:
        return 0.0, 0.0, 0.0, 0.0
    a = np.asarray(xs, np.float64)
    return float(a.mean()), float(a.std()), float(a.min()), float(a.max())


def _entropy(byts):
    if not byts:
        return 0.0
    h = np.bincount(np.frombuffer(bytes(byts), np.uint8), minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum() / 8.0)


def window_features(frames, wlen, train_ids):
    """frames: list of (ts, cid, dlc, payload_bytes) inside one window, in bus order."""
    per = defaultdict(lambda: dict(ts=[], dlc=[], pl=[]))
    for ts, cid, dlc, pl in frames:
        d = per[cid]
        d["ts"].append(ts)
        d["dlc"].append(dlc)
        d["pl"].append(pl)
    ids = list(per)  # positional index = first appearance order
    idx = {c: i for i, c in enumerate(ids)}

    # ---------------- GUARD nodes: structure, frequency, timing only ----------------
    nodes = np.zeros((len(ids), N_NODE_F), np.float32)
    for c, i in idx.items():
        d = per[c]
        ts = d["ts"]
        iat = np.diff(ts) if len(ts) > 1 else []
        m, s, lo, hi = _stats(list(iat))
        dm, ds, _, _ = _stats(d["dlc"])
        nodes[i] = (
            len(ts),
            len(ts) / wlen,
            m,
            s,
            lo,
            hi,
            dm,
            ds,
            (ts[-1] - ts[0]) / wlen if len(ts) > 1 else 0.0,
        )

    # ---------------- GUARD edges: successive-transmission transitions ---------------
    tr_n, tr_dt = defaultdict(int), defaultdict(float)
    for k in range(1, len(frames)):
        a, b = frames[k - 1][1], frames[k][1]
        tr_n[(a, b)] += 1
        tr_dt[(a, b)] += frames[k][0] - frames[k - 1][0]
    if tr_n:
        ei = np.array([[idx[a] for a, _ in tr_n], [idx[b] for _, b in tr_n]], np.int64)
        ea = np.array([[tr_n[k], tr_dt[k] / tr_n[k]] for k in tr_n], np.float32)
    else:
        ei = np.zeros((2, 0), np.int64)
        ea = np.zeros((0, N_EDGE_F), np.float32)

    # ---------------- SCOPE: payload context and per-ID regularity ------------------
    chg, ham, ent, cv, rep = [], [], [], [], []
    counts = np.zeros(len(train_ids), np.float32)
    tid = {c: i for i, c in enumerate(train_ids)}
    for c, d in per.items():
        if c in tid:
            counts[tid[c]] = len(d["ts"])
        if c not in tid:
            continue  # unseen identifiers are GUARD's responsibility
        pls, ts = d["pl"], d["ts"]
        if len(pls) > 1:
            diff = same = hsum = 0
            for k in range(1, len(pls)):
                a, b = pls[k - 1], pls[k]
                n = min(len(a), len(b))
                if n == 0:
                    continue
                nd = sum(1 for j in range(n) if a[j] != b[j]) + abs(len(a) - len(b))
                hsum += nd / max(len(a), len(b))
                if a == b:
                    same += 1
                else:
                    diff += 1
            tot = diff + same
            if tot:
                chg.append(diff / tot)
                ham.append(hsum / tot)
                rep.append(same / tot)
        ent.append(_entropy(b"".join(pls)))
        if len(ts) > 2:
            iat = np.diff(ts)
            mu = iat.mean()
            if mu > 0:
                cv.append(float(iat.std() / mu))
    scope = np.array(
        [
            float(np.mean(chg)) if chg else 0.0,
            float(np.mean(ham)) if ham else 0.0,
            float(np.max(ham)) if ham else 0.0,
            float(np.mean(ent)) if ent else 0.0,
            float(np.mean(cv)) if cv else 0.0,
            float(np.max(cv)) if cv else 0.0,
            0.0,  # feature 7, completed by finalise()
            float(np.mean(rep)) if rep else 0.0,
        ],
        np.float32,
    )

    # ---------------- router view ----------------
    all_ts = [f[0] for f in frames]
    iat_all = np.diff(all_ts) if len(all_ts) > 1 else np.array([0.0])
    deg = (ei.shape[1] / len(ids)) if len(ids) else 0.0
    router = np.array(
        [
            len(frames),
            len(ids),
            float(iat_all.mean()),
            float(iat_all.std()),
            float(np.median(iat_all)),
            len(ids),
            ei.shape[1],
            deg,
            scope[4],
            scope[0],
            scope[1],
            0.0,  # feature 12, completed by finalise()
        ],
        np.float32,
    )
    return nodes, ei, ea, scope, counts, router


def finalise(pack, mu_train):
    """Complete SCOPE feature 7 and router feature 12 with the frozen training means."""
    c = pack["counts"]
    present = c > 0
    mu = np.where(mu_train > 0, mu_train, 1.0)[None, :]
    dev = np.abs(c - mu_train[None, :]) / mu
    n = present.sum(1)
    val = np.where(n > 0, (dev * present).sum(1) / np.maximum(n, 1), 0.0)
    pack["scope"][:, 6] = val.astype(np.float32)
    pack["router"][:, 11] = val.astype(np.float32)
    return pack


def parse_attack_line(raw: bytes | str):
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", errors="strict")
    fields = raw.rstrip("\r\n").split(",")
    if len(fields) < 4:
        raise ValueError("too few fields")
    stamp = float(fields[0])
    can_id = fields[1].lower().zfill(4)
    label = fields[-1].strip()
    if label not in {"R", "T"}:
        raise ValueError(f"unexpected label {label!r}")
    return stamp, can_id, label


def parse_normal(raw: str):
    m = NORMAL_RE.search(raw.strip())
    if not m:
        return None
    stamp = float(m.group(1))
    cid = m.group(2).lower().zfill(4)
    dlc = int(m.group(3))
    tokens = re.findall(r"\b[0-9A-Fa-f]{2}\b", m.group(4))[:dlc]
    payload = bytes(int(x, 16) for x in tokens)
    return stamp, cid, dlc, payload, "R"


def parse_attack_full(raw: bytes | str):
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", errors="strict")
    fields = raw.rstrip("\r\n").split(",")
    stamp, cid, label = parse_attack_line(raw)
    dlc = int(fields[2])
    payload = bytes(int(x, 16) for x in fields[3 : 3 + dlc])
    return stamp, cid, dlc, payload, label


def normal_frames(NORMAL_FILE):
    with NORMAL_FILE.open("r", encoding="ascii", errors="strict") as handle:
        for raw in handle:
            row = parse_normal(raw)
            if row is not None:
                yield row


def empty_window(train_ids):
    return (
        np.zeros((0, N_NODE_F), np.float32),
        np.zeros((2, 0), np.int64),
        np.zeros((0, N_EDGE_F), np.float32),
        np.zeros(N_SCOPE_F, np.float32),
        np.zeros(len(train_ids), np.float32),
        np.zeros(N_ROUTER_F, np.float32),
    )


def make_pack(frames, t0: float, n_windows: int, train_ids, capture: str):
    out = dict(common=[], nodes=[], ei=[], ea=[], scope=[], counts=[], router=[], y_window=[])
    cur = []
    attack = False
    current = 0

    def emit():
        nonlocal cur, attack
        out["common"].append(
            common.common_window_features(
                [common.Event(t, (cid,), len(pl), pl) for t, cid, dlc, pl in cur]
            )[0]
        )
        values = window_features(cur, 1.0, train_ids) if cur else empty_window(train_ids)
        for key, value in zip(("nodes", "ei", "ea", "scope", "counts", "router"), values):
            out[key].append(value)
        out["y_window"].append(int(attack))
        cur = []
        attack = False

    for stamp, cid, dlc, payload, label in frames:
        index = int(math.floor(stamp - t0))
        if index < 0:
            continue
        if index >= n_windows:
            break
        while current < index:
            emit()
            current += 1
        cur.append((stamp, cid, dlc, payload))
        attack |= label == "T"
    while current < n_windows:
        emit()
        current += 1

    assert all(len(out[k]) == n_windows for k in out)
    out["scope"] = np.stack(out["scope"])
    out["counts"] = np.stack(out["counts"])
    out["router"] = np.stack(out["router"])
    out["y_window"] = np.asarray(out["y_window"], np.int8)
    out["t0"] = float(t0)
    out["capture"] = capture
    return out


def ranged_frames(path: Path, start: float, stop: float):
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            row = parse_attack_full(raw)
            if row[0] < start:
                continue
            if row[0] >= stop:
                break
            yield row
