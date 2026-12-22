"""STGCN (PyG GCNConv layers per snapshot -> GRU -> linear) and a small U-Net."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pyg_compat import GCNConv as PygGCNConv


class GCNConv(nn.Module):
    """REFERENCE implementation used to train E1-E7 (kept for verification; tests/test_smoke.py shows it is
    numerically identical to torch_geometric.nn.GCNConv, which the STGCN now uses).
    Kipf & Welling GCN layer, same maths as torch_geometric.nn.GCNConv
    (self-loops weight 1, symmetric normalisation D^-1/2 (A+I) D^-1/2 with edge weights,
    degree computed at the target node). Implemented here because PyG 2.8.1 fails to
    import on PyTorch 2.16 (torch.jit.script removed)."""

    def __init__(self, in_dim, out_dim, add_self_loops=True, normalize=True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.self_loops, self.normalize = add_self_loops, normalize

    def forward(self, x, edge_index, edge_weight):
        n = x.shape[0]
        src, dst = edge_index
        w = edge_weight.to(x.dtype)
        if self.self_loops:
            loop = torch.arange(n, device=x.device)
            src, dst = torch.cat([src, loop]), torch.cat([dst, loop])
            w = torch.cat([w, torch.ones(n, device=x.device, dtype=w.dtype)])
        if self.normalize:
            deg = torch.zeros(n, device=x.device, dtype=torch.float32).index_add_(0, dst, w.float())
            dinv = deg.clamp_min(1e-12).pow(-0.5)
            w = (dinv[src] * w.float() * dinv[dst]).to(x.dtype)
        h = self.lin(x)
        out = torch.zeros(n, h.shape[1], device=x.device, dtype=h.dtype).index_add_(0, dst, h[src] * w.to(h.dtype)[:, None])
        return out + self.bias


class STGCN(nn.Module):
    """Input x: [T, N, F] node features per snapshot; one edge set with per-snapshot weights."""

    def __init__(self, in_dim, hidden=64, dropout=0.1, layers=2):
        super().__init__()
        self.conv1 = PygGCNConv(in_dim, hidden, add_self_loops=True, normalize=True)
        self.conv2 = PygGCNConv(hidden, hidden, add_self_loops=True, normalize=True)
        # E6 (deeper STGCN): extra residual GCN layers with LayerNorm widen the receptive field
        # from 2 hops (~750 m) to `layers` hops. layers=2 is exactly the original model.
        self.extra = nn.ModuleList(PygGCNConv(hidden, hidden) for _ in range(layers - 2))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers - 2))
        self.gru = nn.GRU(hidden, hidden, batch_first=False)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def embed(self, x, edge_index, edge_weight):
        # x [T,N,F], edge_weight [T,E]
        hs = []
        for t in range(x.shape[0]):
            h = F.relu(self.conv1(x[t], edge_index, edge_weight[t]))
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(self.conv2(h, edge_index, edge_weight[t]))
            for conv, norm in zip(self.extra, self.norms):
                h = h + F.dropout(F.relu(conv(norm(h), edge_index, edge_weight[t])), self.dropout, self.training)
            hs.append(h)
        out, _ = self.gru(torch.stack(hs))  # [T,N,H]
        return out[-1]

    def forward(self, x, edge_index, edge_weight):
        return self.head(self.embed(x, edge_index, edge_weight)).squeeze(-1)


def _block(i, o):
    # GroupNorm instead of BatchNorm: training uses one full raster per batch (batch size 1),
    # where BatchNorm running statistics are unreliable (see DECISION_LOG D-004).
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1, self.e2, self.e3, self.e4 = _block(in_ch, c[0]), _block(c[0], c[1]), _block(c[1], c[2]), _block(c[2], c[3])
        self.u3, self.d3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), _block(c[3], c[2])
        self.u2, self.d2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), _block(c[2], c[1])
        self.u1, self.d1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), _block(c[1], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):  # H, W divisible by 8
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1).squeeze(1)


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    at = alpha * target + (1 - alpha) * (1 - target)
    return (at * (1 - pt) ** gamma * ce).mean()


def bce_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)
