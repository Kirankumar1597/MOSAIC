"""Window features and graph construction for the two Ethernet sources."""

import struct, os, time
import dpkt, numpy as np, pandas as pd, torch
from torch_geometric.data import Data

VLAN_ETYPE, AVTP_ETYPE, AVTP_SUBTYPE_STREAM, PAYLOAD_BYTES = 0x8100, 0x22F0, 0, 58
D_AGG, D_NODE, WINDOW_SEC = 12, 4, 1.0


def open_reader(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    cls = dpkt.pcapng.Reader if magic.hex().startswith("0a0d0d0a") else dpkt.pcap.Reader
    return cls


def iter_avtp_stream(path):
    """Yield dicts {ts, src_mac, dst_mac, len_total, seq_num, payload58}."""
    reader_cls = open_reader(path)
    with open(path, "rb") as f:
        for ts, buf in reader_cls(f):
            if len(buf) < 18:
                continue
            if struct.unpack(">H", buf[12:14])[0] != VLAN_ETYPE:
                continue
            if struct.unpack(">H", buf[16:18])[0] != AVTP_ETYPE:
                continue
            payload = buf[18 : 18 + PAYLOAD_BYTES]
            if len(payload) < PAYLOAD_BYTES or payload[0] != AVTP_SUBTYPE_STREAM:
                continue
            yield {
                "ts": float(ts),
                "src_mac": buf[6:12].hex(),
                "dst_mac": buf[0:6].hex(),
                "len_total": len(buf),
                "seq_num": int(payload[2]),
                "payload58": np.frombuffer(payload, dtype=np.uint8).copy(),
            }


def aggregate_features(pkts):
    """12-D aggregate features per window (Expert T input)."""
    n = len(pkts)
    if n == 0:
        return np.zeros(D_AGG, dtype=np.float32)
    ts = np.array([p["ts"] for p in pkts])
    seq = np.array([p["seq_num"] for p in pkts])
    lens = np.array([p["len_total"] for p in pkts])
    pkt_count, bytes_total = float(n), float(lens.sum())
    if n >= 2:
        iats = np.diff(ts)  # seconds
        iat_mean, iat_std = float(iats.mean()), float(iats.std())
        iat_min, iat_max = float(iats.min()), float(iats.max())
        iat_med = float(np.median(iats))
        gaps = (np.diff(seq) % 256).astype(np.float32)  # expected = 1
        seq_gap_mean = float(gaps.mean())
        seq_gap_std = float(gaps.std())
        seq_gap_max = float(gaps.max())
        seq_nonmono = float((gaps != 1).mean())  # replay signature
    else:
        iat_mean = iat_std = iat_min = iat_max = iat_med = 0.0
        seq_gap_mean = seq_gap_std = seq_gap_max = seq_nonmono = 0.0
    distinct_seq = float(np.unique(seq).size)
    return np.array(
        [
            pkt_count,
            bytes_total,
            iat_mean * 1e3,
            iat_std * 1e3,
            iat_min * 1e3,
            iat_max * 1e3,
            iat_med * 1e3,
            seq_gap_mean,
            seq_gap_std,
            seq_gap_max,
            seq_nonmono,
            distinct_seq,
        ],
        dtype=np.float32,
    )


def flow_graph(pkts):
    """Degenerate 2-node talker/listener graph, 4-D node features per node.

    Node 0 = talker:   [out_pkts,  out_bytes, role_talker=1, role_listener=0]
    Node 1 = listener: [in_pkts,   in_bytes,  role_talker=0, role_listener=1]
    One directed edge 0 -> 1, weight = out_pkts.
    Empty window -> zero node features but valid topology.
    """
    if pkts:
        n = float(len(pkts))
        b = float(sum(p["len_total"] for p in pkts))
        x = np.array([[n, b, 1.0, 0.0], [n, b, 0.0, 1.0]], dtype=np.float32)
        w = np.array([n], dtype=np.float32)
    else:
        x = np.zeros((2, D_NODE), dtype=np.float32)
        w = np.array([0.0], dtype=np.float32)
    edge_index = np.array([[0], [1]], dtype=np.int64)
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        edge_weight=torch.from_numpy(w),
    )


def load_packets(pkt_csv_path, y_csv_path, log, split_name):
    log.stage(f"load packets  ({split_name})")
    log.write(f"  CSV: {pkt_csv_path}")
    log.write(f"    size = {os.path.getsize(pkt_csv_path):,} bytes")
    log.write(f"    mtime = {time.ctime(os.path.getmtime(pkt_csv_path))}")
    pkts = pd.read_csv(pkt_csv_path)
    log.write(f"    packets: {len(pkts):,}")
    y = pd.read_csv(
        y_csv_path, header=None, names=["sample_number", "normal_or_abnormal", "attack_type"]
    )
    pkts["frame.number"] = pd.to_numeric(pkts["frame.number"], errors="coerce").astype("Int64")
    y["sample_number"] = pd.to_numeric(y["sample_number"], errors="coerce").astype("Int64")
    pkts = pkts.merge(y, left_on="frame.number", right_on="sample_number", how="left").drop(
        columns=["sample_number"]
    )
    pkts["y"] = (pkts["normal_or_abnormal"].astype(str).str.lower() == "abnormal").astype(int)
    # attack_type column normalization (the merge can yield suffixed columns)
    at_col = None
    for c in ["attack_type", "attack_type_y", "attack_type_x"]:
        if c in pkts.columns and pkts[c].notna().any():
            at_col = c
            break
    if at_col and at_col != "attack_type":
        pkts["attack_type"] = pkts[at_col]
    pkts["attack_type"] = pkts["attack_type"].astype(str).str.strip().str.lower()
    # Timestamp + window index — must match existing pipeline
    pkts["t"] = pd.to_numeric(pkts["frame.time_epoch"], errors="coerce")
    pkts = pkts.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    t0 = pkts["t"].iloc[0]
    pkts["w"] = np.floor((pkts["t"] - t0) / WINDOW_SEC).astype(int)
    pkts["frame.len"] = pd.to_numeric(pkts["frame.len"], errors="coerce").fillna(0.0)
    pkts["dt"] = pkts["t"].diff().fillna(0.0).clip(lower=0.0)
    pkts["is_multicast"] = (
        pkts["eth.dst"].astype(str).str.lower().str.startswith(("01:", "33:")).astype(int)
    )
    pkts["has_vlan"] = pkts["vlan.id"].notna().astype(int)
    log.write(
        f"    time range: {pd.to_datetime(pkts['t'].min(), unit='s', utc=True)} "
        f"-> {pd.to_datetime(pkts['t'].max(), unit='s', utc=True)}"
    )
    log.write(f"    windows (raw): {pkts['w'].nunique():,}")
    log.write(f"    label dist: {pkts['y'].value_counts().to_dict()}")
    return pkts


def build_flow_graphs(pkts, df_agg, src_col, dst_col, log, label):
    """Build one PyG Data object per window. Uses global node-id mapping over the split.

    Each window's Data has:
      edge_index  : (2, n_edges) int64 — global node IDs
      edge_weight : (n_edges,)  float32
      x           : (n_global, 4) float32 — features for ALL nodes in the split; inactive
                    nodes get zeros. Indexing is consistent across windows.
      num_nodes   : int = n_global (per spec note re. global node-id mapping)
      active_node_count : int — added attribute, # nodes with >=1 packet in this window
    """
    log.write(f"  flow graphs ({label}, using {src_col}, {dst_col})")
    pkts_local = pkts.dropna(subset=[src_col, dst_col]).copy()
    pkts_local[src_col] = pkts_local[src_col].astype(str)
    pkts_local[dst_col] = pkts_local[dst_col].astype(str)
    # Global node ID mapping over the entire split.
    all_nodes = sorted(set(pkts_local[src_col].unique()) | set(pkts_local[dst_col].unique()))
    node_to_idx = {n: i for i, n in enumerate(all_nodes)}
    n_global = len(all_nodes)
    log.write(f"    global node count = {n_global}")
    if n_global == 0:
        # Degenerate split — produce empty Data per window.
        graphs = [
            Data(
                edge_index=torch.empty((2, 0), dtype=torch.int64),
                edge_weight=torch.empty((0,), dtype=torch.float32),
                x=torch.zeros((0, 4), dtype=torch.float32),
                num_nodes=0,
                active_node_count=0,
            )
            for _ in range(len(df_agg))
        ]
        return graphs, n_global

    by_w = pkts_local.groupby("w", sort=True)
    graphs = []
    active_counts = []
    for w in df_agg["w"].to_list():
        if w not in by_w.groups:
            # Window with zero MAC/IP-resolved packets (rare; mostly for IP graphs on non-IP traffic)
            g = Data(
                edge_index=torch.empty((2, 0), dtype=torch.int64),
                edge_weight=torch.empty((0,), dtype=torch.float32),
                x=torch.zeros((n_global, 4), dtype=torch.float32),
                num_nodes=n_global,
                active_node_count=0,
            )
            graphs.append(g)
            active_counts.append(0)
            continue
        gw = by_w.get_group(w)
        # Edges: aggregate (src, dst) pairs with counts and a sum of packet lengths
        ep = (
            gw.groupby([src_col, dst_col], sort=False)
            .agg(
                cnt=("frame.len", "size"),
                len_sum=("frame.len", "sum"),
            )
            .reset_index()
        )
        src_ids = ep[src_col].map(node_to_idx).to_numpy()
        dst_ids = ep[dst_col].map(node_to_idx).to_numpy()
        edge_index = torch.stack(
            [
                torch.tensor(src_ids, dtype=torch.int64),
                torch.tensor(dst_ids, dtype=torch.int64),
            ],
            dim=0,
        )
        edge_weight = torch.tensor(ep["cnt"].to_numpy(), dtype=torch.float32)
        # Node features: pkts_sent, pkts_recv, mean_len_sent, mean_len_recv
        x = np.zeros((n_global, 4), dtype=np.float32)
        sent_g = gw.groupby(src_col, sort=False)["frame.len"]
        recv_g = gw.groupby(dst_col, sort=False)["frame.len"]
        for node, vals in sent_g:
            i = node_to_idx[node]
            x[i, 0] = float(vals.size)
            x[i, 2] = float(vals.mean()) if vals.size else 0.0
        for node, vals in recv_g:
            i = node_to_idx[node]
            x[i, 1] = float(vals.size)
            x[i, 3] = float(vals.mean()) if vals.size else 0.0
        active = int(((x[:, 0] > 0) | (x[:, 1] > 0)).sum())
        graphs.append(
            Data(
                edge_index=edge_index,
                edge_weight=edge_weight,
                x=torch.tensor(x, dtype=torch.float32),
                num_nodes=n_global,
                active_node_count=active,
            )
        )
        active_counts.append(active)
    # quick stats
    ac = np.array(active_counts)
    ec = np.array([g.edge_index.shape[1] for g in graphs])
    log.write(
        f"    active_nodes per window: min={ac.min()}, p25={np.percentile(ac,25):.0f}, "
        f"p50={np.percentile(ac,50):.0f}, p75={np.percentile(ac,75):.0f}, max={ac.max()}"
    )
    log.write(
        f"    edges per window:        min={ec.min()}, p25={np.percentile(ec,25):.0f}, "
        f"p50={np.percentile(ec,50):.0f}, p75={np.percentile(ec,75):.0f}, max={ec.max()}"
    )
    frac_small = float((ac <= 3).mean())
    log.write(f"    fraction of windows with active_node_count <= 3 : {frac_small:.4f}")
    return graphs, n_global


def extract_active_subgraph(g):
    """Compact a full-global-node MAC flow graph to its active-node subgraph."""
    nz = g.x.abs().sum(dim=1) > 0
    idx = torch.where(nz)[0]
    n = int(idx.numel())
    if n == 0:
        return Data(
            x=torch.zeros(0, g.x.shape[1]),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_weight=torch.zeros(0),
            num_nodes=0,
        )
    g2l = torch.full((g.num_nodes,), -1, dtype=torch.long)
    g2l[idx] = torch.arange(n)
    ei = g2l[g.edge_index]
    valid = (ei >= 0).all(dim=0)
    ei = ei[:, valid]
    ew = (
        g.edge_weight
        if getattr(g, "edge_weight", None) is not None
        else torch.ones(g.edge_index.shape[1])
    )[valid].float()
    return Data(x=g.x[idx].clone(), edge_index=ei, edge_weight=ew, num_nodes=n)
