"""Cross-backend correctness gate for the PyTorch/DirectML backend.

Checks that TorchMLP/TorchAdam reproduce the NumPy MLP/Adam (init, forward,
manual backprop, optimizer steps, and a short training run), that the manual
backprop matches torch autograd, and that inference (get_policy) agrees between
backends. Run from the repo root after building dataset.npz:

    python -m training.check_torch
"""
import numpy as np
import torch

from policy.chessnet import MLP, Adam
from policy.encoding import N_FEATURES, make_mask
from policy.torchnet import TorchMLP, TorchAdam, resolve_device, device_label
from policy.inference import get_policy
import chess


def rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-12))


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    d = np.load("dataset.npz")
    n = 160
    X = d["X"][:n].astype(np.float32)
    y = d["Y"][:n].astype(np.int64)
    mask = make_mask(d["L"][:n].astype(np.int64))
    H = 32

    # 1) identical initialization from the same seed
    nm = MLP(N_FEATURES, H, seed=7)
    tm = TorchMLP(N_FEATURES, H, seed=7, device="cpu")
    init_diff = max(float(np.max(np.abs(nm.params[k] - tm.params[k].numpy()))) for k in nm.params)
    check("init parity (numpy vs torch cpu)", init_diff == 0.0, f"max|d|={init_diff:.1e}")

    # 2) manual backprop vs torch autograd (float64 on CPU)
    t64 = TorchMLP(N_FEATURES, H, seed=3, device="cpu", dtype=torch.float64)
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    mt = torch.tensor(mask)
    _, g = t64.loss_and_grads(Xt.numpy(), y, mask)
    Xd = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    W1 = t64.params["W1"].detach().clone().requires_grad_(True)
    b1 = t64.params["b1"].detach().clone().requires_grad_(True)
    W2 = t64.params["W2"].detach().clone().requires_grad_(True)
    b2 = t64.params["b2"].detach().clone().requires_grad_(True)
    logits = torch.relu(Xd @ W1 + b1) @ W2 + b2
    logits = torch.where(mt, logits, torch.full_like(logits, float("-inf")))
    p = torch.softmax(logits, dim=1)
    ref = -torch.log(p[torch.arange(n), yt] + 1e-12).mean()
    ref.backward()
    ag = {"W1": W1.grad, "b1": b1.grad, "W2": W2.grad, "b2": b2.grad}
    worst = max(rel(g[k].cpu().numpy(), ag[k].numpy()) for k in g)
    check("manual backprop vs autograd (f64)", worst < 1e-10, f"worst rel={worst:.1e}")

    # 2b) dropout path: same seed -> native_dropout mask must match autograd reference
    torch.manual_seed(123)
    t_drop = TorchMLP(N_FEATURES, H, seed=5, device="cpu")
    _, g_drop = t_drop.loss_and_grads(X, y, mask, drop=0.5, wd=0.0)
    torch.manual_seed(123)
    W1d = t_drop.params["W1"].detach().clone().requires_grad_(True)
    b1d = t_drop.params["b1"].detach().clone().requires_grad_(True)
    W2d = t_drop.params["W2"].detach().clone().requires_grad_(True)
    b2d = t_drop.params["b2"].detach().clone().requires_grad_(True)
    hd, md = torch.native_dropout(torch.relu(torch.tensor(X) @ W1d + b1d), 0.5, True)
    logits_d = hd @ W2d + b2d
    logits_d = logits_d.masked_fill(~mt, float("-inf"))
    pd_ = torch.softmax(logits_d, dim=1)
    ref_d = -torch.log(pd_[torch.arange(n), yt] + 1e-12).mean()
    ref_d.backward()
    agd = {"W1": W1d.grad, "b1": b1d.grad, "W2": W2d.grad, "b2": b2d.grad}
    worst_d = max(rel(g_drop[k].cpu().numpy(), agd[k].numpy()) for k in g_drop)
    check("dropout backprop vs autograd", worst_d < 1e-4, f"worst rel={worst_d:.1e}")

    # 3) numpy vs torch CPU (float32): forward + grads
    ln, gn = nm.loss_and_grads(X, y, mask, wd=1e-3)
    lt, gt = tm.loss_and_grads(X, y, mask, wd=1e-3)
    pn = nm.predict(X, mask)
    pt = tm.predict(X, mask)
    fwd = rel(pn, pt)
    gworst = max(rel(gn[k], gt[k].cpu().numpy()) for k in gn)
    check("forward parity (f32 cpu)", fwd < 1e-4, f"rel={fwd:.1e}")
    check("grad parity (f32 cpu)", gworst < 1e-4, f"worst rel={gworst:.1e} loss d={abs(ln-lt):.1e}")

    # 4) Adam steps parity
    an = Adam(nm.params, lr=1e-3)
    at = TorchAdam(tm.params, lr=1e-3)
    for _ in range(3):
        _, gn = nm.loss_and_grads(X, y, mask, wd=1e-3)
        _, gt = tm.loss_and_grads(X, y, mask, wd=1e-3)
        an.step(nm.params, gn)
        at.step(tm.params, gt)
    ad = max(rel(nm.params[k], tm.params[k].cpu().numpy()) for k in nm.params)
    check("Adam 3 steps parity", ad < 1e-4, f"worst rel={ad:.1e}")

    # 5) short training-loop parity (no dropout): 5 minibatches
    nm2 = MLP(N_FEATURES, H, seed=11)
    tm2 = TorchMLP(N_FEATURES, H, seed=11, device="cpu")
    an2, at2 = Adam(nm2.params, lr=1e-3), TorchAdam(tm2.params, lr=1e-3)
    for s in range(0, 5 * 32, 32):
        b = np.arange(s, s + 32)
        _, gn = nm2.loss_and_grads(X[b], y[b], make_mask(d["L"][b].astype(np.int64)), wd=1e-3)
        _, gt = tm2.loss_and_grads(X[b], y[b], make_mask(d["L"][b].astype(np.int64)), wd=1e-3)
        an2.step(nm2.params, gn)
        at2.step(tm2.params, gt)
    td = max(rel(nm2.params[k], tm2.params[k].cpu().numpy()) for k in nm2.params)
    check("5-step training parity (no dropout)", td < 1e-3, f"worst rel={td:.1e}")

    # 6) accelerator parity (DirectML / CUDA) when available
    ref_net = MLP(N_FEATURES, H, seed=7)          # fresh: nm.params were mutated above
    pn0 = ref_net.predict(X, mask)
    _, gn0 = ref_net.loss_and_grads(X, y, mask, wd=1e-3)
    for spec in ("dml", "cuda"):
        try:
            backend = resolve_device(spec)
        except Exception as e:
            print(f"SKIP  {spec}: {e}")
            continue
        dm = TorchMLP(N_FEATURES, H, seed=7, device=backend)
        _, gd = dm.loss_and_grads(X, y, mask, wd=1e-3)
        pd = dm.predict(X, mask)
        fwd = rel(pn0, pd)
        gworst = max(rel(gn0[k], gd[k].cpu().numpy()) for k in gd)
        check(f"forward parity ({device_label(backend)})", fwd < 1e-4, f"rel={fwd:.1e}")
        check(f"grad parity ({device_label(backend)})", gworst < 5e-4, f"worst rel={gworst:.1e}")

        # inference parity through get_policy on white-to-move and black-to-move boards
        dml_net = TorchMLP.from_params({k: v.copy() for k, v in ref_net.params.items()}, device=backend)
        worst_pol = 0.0
        for fen in ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3"):
            pa = get_policy(ref_net, chess.Board(fen))
            pb = get_policy(dml_net, chess.Board(fen))
            assert pa.keys() == pb.keys()
            worst_pol = max(worst_pol, max(abs(pa[k] - pb[k]) for k in pa))
        check(f"get_policy parity ({backend})", worst_pol < 1e-5, f"max|dp|={worst_pol:.1e}")

    print("\nPASS" if ok else "\nFAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
