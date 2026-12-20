import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

NODE_FEAT_DIM = 9
LOGVAR_CLAMP = 5.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VGAE_Encoder(nn.Module):
    def __init__(self, in_dim=NODE_FEAT_DIM, hidden=32, latent=16):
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
    def __init__(self, hidden=32, latent=16, gru_hidden=64):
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
