"""Optional PyTorch backend (DirectML / CUDA / CPU) for MLP training and inference.

Mirrors ``policy.chessnet.MLP`` / ``Adam`` with the same initialization, parameter
names, manual backprop, and Adam update equations, so ``model.npz`` remains
backend-agnostic. DirectML (``torch-directml``) is what makes AMD GPUs such as
Polaris (RX 580/590, gfx803) usable on Windows, where ROCm is unavailable.

Torch is imported lazily/optionally: the pure-NumPy path never needs it.
"""
# pyright: reportOptionalMemberAccess=false
import numpy as np

from policy.encoding import N_OUT

try:
    import torch
except ImportError:  # NumPy-only installs stay supported
    torch = None


def _directml():
    try:
        import torch_directml
        return torch_directml
    except Exception:
        return None


def resolve_device(spec="auto"):
    """Map a device spec to a concrete backend name: 'numpy', 'cpu', 'dml', or 'cuda'."""
    spec = (spec or "auto").lower()
    if spec in ("numpy", "np"):
        return "numpy"
    if spec in ("dml", "directml", "amd"):
        dml = _directml()
        if dml is None or dml.device_count() < 1:
            raise RuntimeError(
                "--device dml requested, but torch_directml / a Direct3D 12 GPU is not available. "
                "Install it with: python -m pip install torch-directml")
        return "dml"
    if spec == "cuda":
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available in this torch build.")
        return "cuda"
    if spec == "cpu":
        if torch is None:
            raise RuntimeError("--device cpu requested, but PyTorch is not installed.")
        return "cpu"
    if spec == "auto":
        dml = _directml()
        if dml is not None and dml.device_count() > 0:
            return "dml"
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "numpy"
    raise ValueError(f"unknown device {spec!r}; expected auto|numpy|cpu|dml|cuda")


def torch_device(name):
    if name == "dml":
        return _directml().device()
    if name == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")


def device_label(name):
    """Human-readable backend description (e.g. 'dml (AMD Radeon RX590 GME)')."""
    if name == "numpy":
        return "numpy (CPU)"
    if name == "dml":
        dml = _directml()
        try:
            return f"dml ({dml.device_name(0).replace(chr(0), ' ').strip()})"
        except Exception:
            return "dml"
    return name


class TorchMLP:
    """Same math as policy.chessnet.MLP, executed with torch tensors on a device."""

    def __init__(self, n_in, n_hid, seed=0, device="cpu", dtype=None):
        if torch is None:
            raise ImportError("PyTorch is required for TorchMLP")
        self.device_name = device
        self.device = torch_device(device) if isinstance(device, str) else device
        self.dtype = dtype or torch.float32
        rng = np.random.default_rng(seed)
        params = {
            "W1": (rng.normal(0, 1, (n_in, n_hid)) * np.sqrt(2.0 / n_in)).astype(np.float32),
            "b1": np.zeros(n_hid, dtype=np.float32),
            "W2": (rng.normal(0, 1, (n_hid, N_OUT)) * np.sqrt(1.0 / n_hid)).astype(np.float32),
            "b2": np.zeros(N_OUT, dtype=np.float32),
        }
        self.params = {k: torch.tensor(v, dtype=self.dtype, device=self.device)
                       for k, v in params.items()}

    @classmethod
    def from_params(cls, params, device="cpu"):
        if torch is None:
            raise ImportError("PyTorch is required for TorchMLP")
        net = cls.__new__(cls)
        net.device_name = device
        net.device = torch_device(device) if isinstance(device, str) else device
        net.dtype = torch.float32
        net.params = {k: torch.as_tensor(np.ascontiguousarray(v), dtype=net.dtype,
                                         device=net.device)
                      for k, v in params.items()}
        return net

    # ---------- parameter transfer ----------
    def state_dict_numpy(self):
        return {k: v.detach().cpu().numpy().copy() for k, v in self.params.items()}

    def load_params(self, params):
        for k, v in params.items():
            src = v if isinstance(v, torch.Tensor) else torch.as_tensor(
                np.ascontiguousarray(v), dtype=self.dtype)
            self.params[k].copy_(src.to(device=self.device, dtype=self.dtype))

    # ---------- core ----------
    def _t(self, a, dtype):
        if isinstance(a, torch.Tensor):
            return a.to(device=self.device, dtype=dtype)
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def forward_t(self, X, mask, drop=0.0):
        P = self.params
        X = self._t(X, self.dtype)
        mask = self._t(mask, torch.bool)
        z1 = X @ P["W1"] + P["b1"]
        h = torch.relu(z1)
        keep = None
        if drop > 0:
            # fused dropout op (1 dispatch on DirectML instead of 5)
            h, m = torch.native_dropout(h, drop, True)
            keep = m.to(h.dtype) / (1.0 - drop)
        logits = h @ P["W2"] + P["b2"]
        logits.masked_fill_(~mask, float("-inf"))
        p = torch.softmax(logits, dim=1)
        return p, (X, z1, h, keep)

    def _scatter_targets(self, h, y, out_dim, p_dtype):
        """Return (S, counts): S (H, out_dim) is h.T @ onehot(y), counts is bincount(y).

        DirectML's index_add_ falls back to CPU, so for DML both CPU-only
        operations are done together in a single host roundtrip.
        """
        if self.device_name == "dml":
            hc = h.detach().T.cpu()
            yc = y.detach().cpu()
            out = torch.zeros(hc.shape[0], out_dim, dtype=hc.dtype)
            out.index_add_(1, yc, hc)
            counts = torch.bincount(yc, minlength=out_dim).to(dtype=p_dtype)
            return out.to(self.device), counts.to(self.device)
        out = torch.zeros(h.shape[1], out_dim, dtype=h.dtype, device=self.device)
        out.index_add_(1, y, h.T)
        counts = torch.bincount(y.detach().cpu(), minlength=out_dim).to(
            dtype=p_dtype, device=self.device)
        return out, counts

    def forward(self, X, mask, drop=0.0, rng=None):
        p, cache = self.forward_t(X, mask, drop)
        return p.detach().cpu().numpy(), cache

    def predict(self, X, mask):
        p, _ = self.forward_t(X, mask)
        return p.detach().cpu().numpy()

    def loss_and_grads(self, X, y, mask, drop=0.0, rng=None, wd=0.0):
        P = self.params
        p, (X, z1, h, keep) = self.forward_t(X, mask, drop)
        y = self._t(y, torch.long)
        B = X.shape[0]
        out_dim = P["W2"].shape[1]
        loss = -torch.log(p.gather(1, y.view(-1, 1)).squeeze(1) + 1e-12).mean()

        # d = (p - onehot(y)) / B is never materialized: expand its products.
        # This avoids slow/unsupported (B, 4096) scatter on DirectML and is
        # mathematically identical to the NumPy implementation.
        scatter, counts = self._scatter_targets(h, y, out_dim, p.dtype)
        gW2 = (h.T @ p - scatter) / B
        gb2 = (p.sum(dim=0) - counts) / B
        dh = p @ P["W2"].T
        dh = (dh - P["W2"].T.index_select(0, y)) / B
        if keep is not None:
            dh = dh * keep
        # NOTE: cast the bool mask explicitly. On DirectML, float * bool silently yields zeros.
        dz = dh * (z1 > 0).to(dh.dtype)
        gW1 = X.T @ dz
        gb1 = dz.sum(dim=0)
        g = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
        if wd > 0:
            g["W1"] = g["W1"] + wd * P["W1"]
            g["W2"] = g["W2"] + wd * P["W2"]
        return float(loss.detach().cpu()), g


class TorchAdam:
    """Same update as policy.chessnet.Adam, with moments kept on the device.

    Bias correction is folded into a per-step scalar so the update takes fewer
    dispatches (matters on DirectML, where each op has fixed launch overhead):
        lr * mh / (sqrt(vh) + eps) == step_size * m / (sqrt(v) + eps_eff)
    with step_size = lr * sqrt(1-b2^t) / (1-b1^t), eps_eff = eps * sqrt(1-b2^t).
    """

    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: torch.zeros_like(v) for k, v in params.items()}
        self.v = {k: torch.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        bc2_sqrt = (1 - self.b2 ** self.t) ** 0.5
        step_size = self.lr * bc2_sqrt / (1 - self.b1 ** self.t)
        eps_eff = self.eps * bc2_sqrt
        for k in params:
            m, v, g = self.m[k], self.v[k], grads[k]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            params[k].addcdiv_(m, v.sqrt().add_(eps_eff), value=-step_size)
