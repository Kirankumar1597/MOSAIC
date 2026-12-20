"""Ethernet GUARD and SCOPE. Explicit dimensions come from config/aeid.json."""

import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from ethernet_features import extract_active_subgraph

NODE_FEAT_DIM, LOGVAR_CLAMP = 4, 5.0
MULTI_RANGES = [(0.90, 0.999)]
DEV = DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VGAE_Encoder(nn.Module):
    def __init__(self, in_dim=NODE_FEAT_DIM, hidden=32, latent=32):
        super().__init__()
        self.shared = GCNConv(in_dim, hidden, add_self_loops=True)
        self.head_mu = GCNConv(hidden, latent, add_self_loops=True)
        self.head_lvar = GCNConv(hidden, latent, add_self_loops=True)
        nn.init.zeros_(self.head_lvar.bias)
        nn.init.normal_(self.head_lvar.lin.weight, std=0.01)

    def forward(self, x, ei, ew=None):
        h = F.relu(self.shared(x, ei, ew))
        mu = self.head_mu(h, ei, ew)
        lv = torch.clamp(self.head_lvar(h, ei, ew), -LOGVAR_CLAMP, LOGVAR_CLAMP)
        return mu, lv


class ExpertF(nn.Module):
    def __init__(self, hidden=32, latent=32, gru_hidden=64):
        super().__init__()
        self.encoder = VGAE_Encoder(NODE_FEAT_DIM, hidden, latent)
        self.aux_gru = nn.GRU(latent, gru_hidden, num_layers=1, batch_first=True)  # idle

    @staticmethod
    def _reparam(mu, lv):
        return mu + (0.5 * lv).exp() * torch.randn_like(mu)

    @staticmethod
    def _win(mu, lv, ei, n, sample):
        z = ExpertF._reparam(mu, lv) if sample else mu
        if n == 0:
            zero = torch.zeros((), device=mu.device)
            return zero, zero
        adj = z @ z.t()
        adj_true = torch.zeros(n, n, device=z.device)
        if ei.numel() > 0:
            adj_true[ei[0], ei[1]] = 1.0
        recon = F.binary_cross_entropy_with_logits(adj, adj_true, reduction="sum")
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum()
        return recon, kl

    def seq_score(self, B, T, sample=False):
        """Batched per-sequence neg-ELBO. B = PyG Batch of the sequence's non-empty
        windows (or None), T = total windows (40). One GCN forward, then per-window
        ELBO over the batch vector -- mathematically equivalent to the per-graph loop
        (validated by the fidelity gate), ~order-of-magnitude fewer kernel launches."""
        if B is None:
            return torch.zeros((), device=DEV)
        mu, lv = self.encoder(B.x, B.edge_index, B.edge_weight)
        z = self._reparam(mu, lv) if sample else mu
        rs = torch.zeros((), device=DEV)
        ks = torch.zeros((), device=DEV)
        ng = int(B.batch.max().item()) + 1
        for gi in range(ng):
            nm = B.batch == gi
            mu_g, lv_g, z_g = mu[nm], lv[nm], z[nm]
            n = mu_g.size(0)
            off = int(B.ptr[gi].item())
            em = (
                (B.edge_index[0] >= off)
                & (B.edge_index[0] < off + n)
                & (B.edge_index[1] >= off)
                & (B.edge_index[1] < off + n)
            )
            ei = B.edge_index[:, em] - off
            adj = z_g @ z_g.t()
            adj_true = torch.zeros(n, n, device=DEV)
            if ei.numel() > 0:
                adj_true[ei[0], ei[1]] = 1.0
            rs = rs + F.binary_cross_entropy_with_logits(adj, adj_true, reduction="sum")
            ks = ks + (-0.5 * (1 + lv_g - mu_g.pow(2) - lv_g.exp()).sum())
        return rs / T + ks / T


class LRUBranch(nn.Module):
    """Diagonal linear recurrent unit (Orvieto et al. 2023 style), one timescale.

    x_k = lambda (*) x_{k-1} + gamma (*) (B u_k),   y_L = Re(C x_L) + D (*) u_L
    lambda = exp(-exp(nu) + i exp(theta)) keeps |lambda| < 1 (stable);
    gamma = sqrt(1 - |lambda|^2) is the LRU input normalization.
    |lambda| is initialized uniformly on the ring [r_min, r_max] -> the branch's
    memory timescale. Returns last-position features only (the head consumes
    a summary of the stream state, not a per-step sequence).
    """

    def __init__(self, dim, state, r_min, r_max, phase_max=math.pi / 2):
        super().__init__()
        u1 = torch.rand(state)
        lam_abs = torch.sqrt(u1 * (r_max**2 - r_min**2) + r_min**2)
        self.nu_log = nn.Parameter(torch.log(-torch.log(lam_abs)))
        self.theta_log = nn.Parameter(torch.log(torch.rand(state) * phase_max + 1e-4))
        self.B_re = nn.Parameter(torch.randn(state, dim) / math.sqrt(2 * dim))
        self.B_im = nn.Parameter(torch.randn(state, dim) / math.sqrt(2 * dim))
        self.C_re = nn.Parameter(torch.randn(dim, state) / math.sqrt(state))
        self.C_im = nn.Parameter(torch.randn(dim, state) / math.sqrt(state))
        self.D = nn.Parameter(torch.randn(dim) / math.sqrt(dim))

    def _final_state(self, u):
        """Final recurrence state x_{L-1} = sum_k lambda^{L-1-k} (*) (gamma B u_k).
        Closed form (linear time-invariant recurrence, final step only) -> one
        vectorized weighted sum, no sequential scan. Equivalent to the loop
        x_k = lambda x_{k-1} + gamma B u_k (verified allclose in check_equiv)."""
        L = u.shape[1]
        lam_abs = torch.exp(-torch.exp(self.nu_log))
        lam = torch.polar(lam_abs, torch.exp(self.theta_log))  # (state,) complex
        gamma = torch.sqrt(torch.clamp(1.0 - lam_abs**2, min=1e-6))  # (state,) real
        Bu = torch.complex(u @ self.B_re.T, u @ self.B_im.T) * gamma  # (B, L, state)
        exps = torch.arange(L - 1, -1, -1, device=u.device, dtype=torch.float32)
        lam_pow = lam[None, :] ** exps[:, None]  # (L, state) complex
        return (Bu * lam_pow[None]).sum(dim=1)  # (B, state) complex

    def _final_state_loop(self, u):  # reference (for equiv check)
        lam_abs = torch.exp(-torch.exp(self.nu_log))
        lam = torch.polar(lam_abs, torch.exp(self.theta_log))
        gamma = torch.sqrt(torch.clamp(1.0 - lam_abs**2, min=1e-6))
        Bu = torch.complex(u @ self.B_re.T, u @ self.B_im.T) * gamma
        x = torch.zeros(u.shape[0], self.nu_log.shape[0], dtype=torch.complex64, device=u.device)
        for k in range(u.shape[1]):
            x = lam * x + Bu[:, k]
        return x

    def forward(self, u, use_loop=False):  # u: (B, L, dim) real
        x = self._final_state_loop(u) if use_loop else self._final_state(u)
        C = torch.complex(self.C_re, self.C_im)  # (dim, state)
        y = (x @ C.T).real  # (B, dim)
        return y + self.D * u[:, -1]


class SSMContinuity(nn.Module):
    """Multi-scale SSM next-window predictor. Same I/O contract as LATTE:
    (B, T-1, D) standardized windows in -> (B, D) next-window prediction."""

    def __init__(self, D, embed=48, state=48, ranges=MULTI_RANGES, hidden=96):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(D, embed), nn.Tanh())
        self.branches = nn.ModuleList(
            [LRUBranch(embed, state, r_min, r_max) for (r_min, r_max) in ranges]
        )
        self.head = nn.Sequential(
            nn.Linear(len(ranges) * embed, hidden), nn.GELU(), nn.Linear(hidden, D), nn.Tanh()
        )

    def forward(self, x):
        u = self.in_proj(x)
        feats = torch.cat([br(u) for br in self.branches], dim=-1)
        return self.head(feats)


def predict(model, X, batch=512):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i : i + batch], dtype=torch.float32, device=DEVICE)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def prep_graphs(seqs, mean, scale):

    from torch_geometric.data import Batch, Data

    ans = []
    for seq in seqs:
        ne = []
        for g in seq:
            g = extract_active_subgraph(g)
            if g.num_nodes:
                ne.append(
                    Data(
                        x=((g.x - mean) / scale).to(DEV),
                        edge_index=g.edge_index.to(DEV),
                        edge_weight=g.edge_weight.to(DEV) if g.edge_weight is not None else None,
                        num_nodes=g.num_nodes,
                    )
                )
        ans.append((Batch.from_data_list(ne).to(DEV) if ne else None, len(seq)))
    return ans


def sscore(model, x, mu, scale):
    a = ((np.asarray(x, np.float32)[:, :, [7, 8, 9, 10]] - mu) / scale).astype(np.float32)
    # Single-sequence model calls preserve the adopted numerical contract.
    pred = predict(model, a[:, :-1], batch=1)
    return np.sum((pred - a[:, -1]) ** 2, axis=1).astype(float)


def constants(s):
    assert np.isfinite(s).all()
    tau = float(np.percentile(s, 99.9))
    c = float(np.sqrt(np.mean((s - tau) ** 2))) or 1.0
    return tau, c


def margin(raw, blob):
    return (raw - blob["threshold"]) / blob["rms"]


from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


def router_fit(psi, y, gv, sv, setting, seed):
    dis = np.flatnonzero((gv > 0) != (sv > 0))
    k = min(setting["n"], len(dis))
    if not k:
        return dict(constant=0, indices=[], requested=setting["n"], actual=0, seed=seed)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(psi[dis])
    rng = np.random.RandomState(seed)
    ix = np.concatenate(
        [rng.choice(dis[km.labels_ == c], 1) for c in range(k) if np.any(km.labels_ == c)]
    )
    target = ((gv[ix] > 0) == y[ix]).astype(int)
    gate = dict(
        indices=ix.tolist(),
        requested=setting["n"],
        actual=len(ix),
        seed=seed,
        target=target.tolist(),
    )
    if len(np.unique(target)) == 1:
        gate["constant"] = int(target[0])
    else:
        lr = LogisticRegression(
            max_iter=2000, C=setting["C"], class_weight=setting["weight"], random_state=seed
        ).fit(psi[ix], target)
        gate.update(coef=lr.coef_, intercept=lr.intercept_)
    return gate
