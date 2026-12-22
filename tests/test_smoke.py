"""Fast checks: model shapes/backward on a synthetic graph, wind-edge direction."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphs.build_graphs import edges_for, wind_weights  # noqa: E402
from models.nets import STGCN, UNet, focal_loss  # noqa: E402


def test_stgcn_forward_backward():
    rows, cols = np.nonzero(np.ones((5, 5), bool))
    src, dst, *_ = edges_for(rows, cols, (5, 5))
    ei = torch.from_numpy(np.stack([src, dst]))
    x = torch.randn(4, 25, 35)
    w = torch.rand(4, ei.shape[1])
    m = STGCN(35)
    out = m(x, ei, w)
    assert out.shape == (25,)
    focal_loss(out, torch.randint(0, 2, (25,)).float()).backward()
    assert all(p.grad is not None for p in m.parameters())


def test_unet_shape():
    assert UNet(8, base=8)(torch.randn(2, 8, 32, 40)).shape == (2, 32, 40)


def test_reference_gcn_equals_pyg():
    # the reference GCNConv (used for E1-E7 training) is numerically identical to PyG's GCNConv
    from models.nets import GCNConv
    from models.pyg_compat import GCNConv as PygGCNConv
    torch.manual_seed(0)
    ei = torch.randint(0, 60, (2, 400)); ei = ei[:, ei[0] != ei[1]]
    x, w = torch.randn(60, 12), torch.rand(ei.shape[1])
    ref = GCNConv(12, 16); pyg = PygGCNConv(12, 16); pyg.load_state_dict(ref.state_dict())
    assert torch.allclose(ref(x, ei, w), pyg(x, ei, w), atol=1e-5)


def test_corridor_edges_point_downwind():
    from train.run import corridor_edges
    rows, cols = np.nonzero(np.ones((9, 9), bool))
    x = torch.zeros(1, 81, 45); x[..., 2] = 4.0; x[..., 3] = 270.0  # 4 m/s wind from the west
    s = {"rows": torch.from_numpy(rows), "cols": torch.from_numpy(cols), "shape": (9, 9), "x": x}
    ei, w = corridor_edges(s, [2, 4])
    dc = cols[ei[1].numpy()] - cols[ei[0].numpy()]; dr = rows[ei[1].numpy()] - rows[ei[0].numpy()]
    east = (dc > 0) & (dr == 0); west = dc < 0
    assert np.allclose(w[0, east].numpy(), 4.0 / dc[east]) and np.allclose(w[0, west].numpy(), 0.0)


def test_wind_direction():
    # wind FROM the west (270 deg) blows east: east-pointing edge gets full weight, west-pointing zero
    rows, cols = np.array([1, 1, 1]), np.array([0, 1, 2])
    src, dst, dr, dc = edges_for(rows, cols, (3, 3))
    w = wind_weights(src, dr, dc, np.full(3, 270.0), np.full(3, 5.0))
    east = (dc == 1); west = (dc == -1)
    assert np.allclose(w[east], 5.0) and np.allclose(w[west], 0.0)
    # wind FROM the north (0 deg) blows south: edge to row+1 (south) gets weight
    rows, cols = np.array([0, 1]), np.array([0, 0])
    src, dst, dr, dc = edges_for(rows, cols, (2, 1))
    w = wind_weights(src, dr, dc, np.zeros(2), np.ones(2))
    assert np.allclose(w[dr == 1], 1.0) and np.allclose(w[dr == -1], 0.0)
