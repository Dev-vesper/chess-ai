"""Benchmark NumPy vs PyTorch CPU vs DirectML on real dataset batches.

    python -m training.bench_device
    python -m training.bench_device --batch-sizes 64 128 256 512 1024 --steps 20
"""
import argparse
import time
import numpy as np

from policy.chessnet import MLP, Adam
from policy.encoding import N_FEATURES, make_mask
from policy.torchnet import resolve_device, device_label, TorchMLP, TorchAdam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--infer-iters", type=int, default=200)
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=1e-3)
    a = ap.parse_args()

    d = np.load("dataset.npz")
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.int64)
    L = d["L"].astype(np.int64)
    N = len(Y)
    rng = np.random.default_rng(0)

    backends = []
    for spec in ("numpy", "cpu", "dml"):
        try:
            backends.append(resolve_device(spec))
        except Exception as e:
            print(f"skip {spec}: {e}")

    print(f"dataset: {N} samples | hidden={a.hidden} | steps={a.steps} | drop={a.drop}\n")

    for backend in backends:
        if backend == "numpy":
            net = MLP(N_FEATURES, a.hidden, seed=0)
            opt = Adam(net.params, lr=1e-3)
        else:
            net = TorchMLP(N_FEATURES, a.hidden, seed=0, device=backend)
            opt = TorchAdam(net.params, lr=1e-3)

        def flush():
            for v in opt.m.values():
                if isinstance(v, np.ndarray):
                    v[np.abs(v) < 1e-30] = 0.0
                else:
                    v.masked_fill_(v.abs() < 1e-30, 0.0)

        print(f"== {device_label(backend)} ==")
        print(f"{'batch':>6} | {'step ms':>9} | {'samples/s':>10}")
        for bs in a.batch_sizes:
            batches = []
            for _ in range(8):
                b = rng.choice(N, bs, replace=False)
                batches.append((X[b], Y[b], L[b]))
            for i in range(3):                       # warm-up
                xb, yb, lb = batches[i % len(batches)]
                loss, g = net.loss_and_grads(xb, yb, make_mask(lb), drop=a.drop, rng=rng, wd=a.wd)
                opt.step(net.params, g)
                flush()
            t0 = time.perf_counter()
            for i in range(a.steps):
                xb, yb, lb = batches[i % len(batches)]
                loss, g = net.loss_and_grads(xb, yb, make_mask(lb), drop=a.drop, rng=rng, wd=a.wd)
                opt.step(net.params, g)
                flush()
            dt = time.perf_counter() - t0
            ms = dt / a.steps * 1000
            print(f"{bs:>6} | {ms:>9.2f} | {bs * a.steps / dt:>10.0f}")
            if backend != "numpy":
                del batches

        # batched eval-style forward
        eb = np.arange(min(a.eval_batch, N))
        t0 = time.perf_counter()
        for _ in range(10):
            net.predict(X[eb], make_mask(L[eb]))
        ms = (time.perf_counter() - t0) / 10 * 1000
        print(f"eval forward ({len(eb)} samples): {ms:.2f} ms")

        # single-position inference (what get_policy does at each search root)
        x1 = X[:1]
        m1 = make_mask(L[:1])
        for _ in range(10):
            net.predict(x1, m1)
        t0 = time.perf_counter()
        for _ in range(a.infer_iters):
            net.predict(x1, m1)
        ms = (time.perf_counter() - t0) / a.infer_iters * 1000
        print(f"single-position inference: {ms:.3f} ms\n")


if __name__ == "__main__":
    main()
