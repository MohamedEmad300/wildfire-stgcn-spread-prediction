"""Import PyTorch Geometric on PyTorch 2.16.

PyG 2.8.1 calls torch.jit.script at import time, which PyTorch 2.16 removed. TorchScript is not
used by this project, so torch.jit.script is replaced by an identity decorator before importing
PyG (see DECISION_LOG D-006). Import PyG through this module.
"""
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn=None, *a, **k: fn  # noqa: E731

import torch_geometric  # noqa: E402,F401
from torch_geometric.data import Data  # noqa: E402,F401
from torch_geometric.nn import GCNConv  # noqa: E402,F401
