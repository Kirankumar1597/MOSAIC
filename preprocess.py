"""Rebuild window features from user-supplied recordings using locked splits."""

from pathlib import Path
import argparse, hashlib, json, math, itertools, csv, socket
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def checked(folder, item):
    path = folder / item["file"]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != item["sha256"]:
        raise ValueError(f"Wrong input file or recording version: {path}")
    return path


class Log:
    def stage(self, message):
        print(message, flush=True)

    def write(self, message):
        pass


def extract_tow(path, dest):
    """Export only the fields consumed for the audited Ethernet captures."""
    import ethernet_features as ef

    with path.open("rb") as f, dest.open("x", newline="", encoding="ascii") as out:
        writer = csv.writer(out)
        writer.writerow(
            "frame.number frame.time_epoch frame.len eth.src eth.dst ip.src ip.dst vlan.id".split()
        )
        for i, (ts, b) in enumerate(ef.open_reader(path)(f), 1):
            tagged = b[12:14] == bytes.fromhex("8100")
            start = 18 if tagged else 14
            src = dst = ""
            if b[start - 2 : start] == bytes.fromhex("0800"):
                src = socket.inet_ntoa(b[start + 12 : start + 16])
                dst = socket.inet_ntoa(b[start + 16 : start + 20])
            vlan = int.from_bytes(b[14:16], "big") & 4095 if tagged else ""
            writer.writerow(
                [i, f"{ts:.9f}", len(b), b[6:12].hex(":"), b[:6].hex(":"), src, dst, vlan]
            )


def tow_blocks(folder, path, capture, rows, output):
    import ethernet_features as ef

    split = capture.split("-")[-1]
    csv_path = output / f"packets_{split}.csv"
    extract_tow(path, csv_path)
    p = ef.load_packets(csv_path, folder / f"y_{split}.csv", Log(), split)
    index = p["frame.number"].to_numpy(int) - 1
    with path.open("rb") as stream:
        stamps = np.fromiter((float(t) for t, _ in ef.open_reader(path)(stream)), float)
    np.testing.assert_array_equal(np.sort(index), np.arange(len(stamps)))
    np.testing.assert_allclose(p.t, stamps[index], atol=1e-6, rtol=0)
    p["t"] = stamps[index]
    p["w"] = np.floor(p.t - stamps[0]).astype(int)
    for r in rows.itertuples():
        block = p[(p.w >= r.start) & (p.w < r.stop)].copy()
        block["dt"] = block.t.diff().fillna(0.0).clip(lower=0.0)
        groups = block.groupby("w", sort=True)
        windows = range(r.start, r.stop)
        graphs, _ = ef.build_flow_graphs(
            block, pd.DataFrame({"w": windows}), "eth.src", "eth.dst", Log(), capture
        )
        for w, g in zip(windows, graphs):
            x = np.zeros(12, np.float32)
            if w in groups.groups:
                q = groups.get_group(w)
                length = q["frame.len"]
                x[:] = [
                    len(q),
                    length.sum(),
                    length.mean(),
                    length.std(ddof=0),
                    q.dt.mean(),
                    q.dt.std(ddof=0),
                    q["eth.src"].nunique(),
                    q["eth.dst"].nunique(),
                    q["ip.src"].nunique(),
                    q["ip.dst"].nunique(),
                    q.is_multicast.mean(),
                    q.has_vlan.mean(),
                ]
            yield w, (x, ef.extract_active_subgraph(g))


def avtp_blocks(path, rows):
    import ethernet_features as ef

    wanted = {i for r in rows.itertuples() for i in range(r.start, r.stop)}
    packets = ef.iter_avtp_stream(path)
    first = next(packets)
    for w, group in itertools.groupby(
        itertools.chain([first], packets), lambda p: math.floor(p["ts"] - first["ts"])
    ):
        if w in wanted:
            data = list(group)
            yield w, (ef.aggregate_features(data), ef.flow_graph(data))
            wanted.remove(w)
    for w in wanted:
        yield w, (ef.aggregate_features([]), ef.flow_graph([]))


def ethernet(a):
    import torch

    files = json.loads((ROOT / "config/ethernet_files.json").read_text())
    split = ROOT / "splits" / a.allocation
    blocks = pd.read_csv(split / "blocks.csv")
    sequences = pd.read_csv(split / "sequences.csv")
    features = {}
    for name, rows in blocks.groupby("capture", sort=False):
        print("Processing", name, flush=True)
        tow = name.startswith("TOW")
        path = checked(a.tow if tow else a.avtp, files[name])
        pairs = tow_blocks(a.tow, path, name, rows, a.out) if tow else avtp_blocks(path, rows)
        features[name] = dict(pairs)
    for role, q in sequences.groupby("role", sort=False):
        x, graphs = [], []
        for r in q.itertuples():
            seq = [features[r.capture][i] for i in range(r.start, r.stop)]
            x.append([v for v, g in seq])
            graphs.append([g for v, g in seq])
        d = dict(
            x=np.asarray(x, np.float32),
            graphs=graphs,
            y=q.label.to_numpy(int),
            ids=q.sequence_id.to_numpy(str),
            source=q.source.to_numpy(str),
        )
        torch.save(d, a.out / f"{role}.pt")
        print(role, len(q), flush=True)


def car(a):
    import can_features as cf
    import torch

    cfg = json.loads((ROOT / "config/car.json").read_text())
    files = cfg["files"]
    src = {k: checked(a.car, v) for k, v in files.items()}
    normal = src["Normal"]
    ids = sorted({x[1] for x in cf.normal_frames(normal)})
    train = cf.make_pack(
        cf.normal_frames(normal), files["Normal"]["start"], cfg["normal_windows"], ids, "Normal"
    )
    mu = train["counts"].mean(axis=0)
    torch.save(cf.finalise(train, mu), a.out / "train.pt")
    seq = pd.read_csv(ROOT / "splits/car/sequences.csv")
    for b in cfg["blocks"]:
        name = b["capture"]
        suffix = name == "Common_benign_suffix"
        base = cfg["suffix_start"] if suffix else files[name]["start"]
        path = src["DoS" if suffix else name]
        for role in ["calibration", "test"]:
            i = b[role + "_start"]
            stop = b[role + "_end_exclusive"]
            frames = cf.ranged_frames(path, base + i, base + stop)
            pack = cf.finalise(cf.make_pack(frames, base + i, stop - i, ids, name), mu)
            q = seq[(seq.capture == name) & (seq.role == role)]
            labels = np.lib.stride_tricks.sliding_window_view(pack["y_window"], 40).max(axis=1)
            np.testing.assert_array_equal(q.start, np.arange(len(labels)) + i)
            np.testing.assert_array_equal(q.label, labels)
            pack["start_window"] = i
            torch.save(pack, a.out / f"{role}_{name}.pt")
            print(name, role, len(labels), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tow", type=Path)
    p.add_argument("--avtp", type=Path)
    p.add_argument("--car", type=Path)
    p.add_argument(
        "--allocation",
        default="driving_cal",
        choices=[d.name for d in (ROOT / "splits").iterdir() if (d / "blocks.csv").exists()],
    )
    a = p.parse_args()
    if not a.car and not (a.tow and a.avtp):
        p.error("Supply --car or both --tow and --avtp")
    a.out.mkdir(parents=True, exist_ok=False)
    (car if a.car else ethernet)(a)
