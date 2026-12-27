<div align="center">

# chess-ai

A framework-free chess move-prediction engine: a NumPy MLP trained on PGN games, with alpha-beta search using the network as a root prior.

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![python-chess](https://img.shields.io/badge/python--chess-1.x-4B8BBE)](https://python-chess.readthedocs.io/)

</div>

## Purpose

This framework is meant solely for training on your own personal games. It learns your playing style from your PGN history, and the alpha-beta engine then plays using that learned style as its prior.

## How it works

- **Features:** 805 board features (piece squares, castling, checks, hanging pieces, material, center control, en passant).
- **Model:** a NumPy MLP (`805 → 128 → 4096`) predicting a softmax over `from_square * 64 + to_square` moves.
- **Search:** alpha-beta with handcrafted evaluation. The model only orders and filters root moves (`top_k`) and adds a `λ·log(prior)` bonus; interior nodes are pure search.
- **Who picks the move:** the MLP (trained on your games) supplies a probability for every legal move in ~3 ms; the alpha-beta search with the handcrafted evaluator decides the move, using the model's top-`top_k` candidates and adding the prior bonus. Choose depth `0` in the web GUI to let the model play its own top prediction with no search.

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install numpy python-chess
```

## Build the dataset

`games/` contains 479 PGN files. `--name` is your username as written in the PGN headers:

```bash
python -m dataset.build_dataset games --name a_ve3per --out dataset.npz
```

This writes `dataset.npz` with features (`X`), move targets (`Y`), legal-move lists (`L`), and Zobrist position keys (`POS_KEY`).

## Train the model

```bash
python -m training.train --hidden 128 --epochs 40 --drop 0.5 --wd 1e-3 --lr 1e-3
```

Training saves `model.npz` from the best validation-loss epoch. Validation is split by game id (with exact-position de-duplication) with zero leakage. Use `--out` to write elsewhere, and run the gradient check with:

```bash
python -m training.gradcheck
```

## AMD GPU training and inference (DirectML)

On Windows, AMD GPUs are driven through Direct3D 12 via `torch-directml`. This works on Polaris cards such as the RX 580/590 (gfx803), which ROCm does not support. The PyTorch backend in `policy/torchnet.py` is the same `805 → hidden → 4096` MLP with the same initialization, manual backprop, and Adam update as the NumPy implementation; it is verified against NumPy and autograd by:

```bash
python -m training.check_torch
```

Install the optional dependency into the interpreter you already use:

```bash
python -m pip install torch-directml
```

`--device auto` (the default) uses DirectML when it is available, then CUDA, then NumPy. `--device numpy` forces the original pure-NumPy path; `--device cpu` uses PyTorch on the CPU.

```bash
# Train on the AMD GPU (batch 1024–4096 amortizes DirectML launch overhead;
# larger batches need more epochs / higher lr to match small-batch training)
python -m training.train --device dml --batch 1024 --lr 2e-3 --epochs 150 --patience 20

# Analyze a position using the GPU for the policy prior
python -m play.play --device dml --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 3

# Inspect the model prior on the starting position
python -m policy.diagnose_prior --device dml
```

The saved `model.npz` is a bare `W1, b1, W2, b2` parameter dict and is identical in format across backends. For this small MLP, DirectML is faster than NumPy only at larger batches; single-position inference is faster on the CPU, so use the GPU for training and batched evaluation. Benchmark your own machine with:

```bash
python -m training.bench_device --batch-sizes 64 256 1024 4096
```

## Play

```bash
# Analyze a position
python -m play.play --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 3

# Self-play
python -m play.play --self-play --depth 3 --games 1

# Play against the engine
python -m play.play --human white --depth 3
```

## Play in the browser (web GUI)

A dependency-free web GUI (standard-library HTTP server + a single-page board UI) is built into the `play` package:

```bash
python -m play.web_server --open            # http://127.0.0.1:8000/
python -m play.web_server --port 8000 --device auto
python -m play.web_server --host 0.0.0.0    # also reachable from phones/other PCs on your LAN
```

Features: click-to-move with legal-move highlights, promotion picker, play as White or Black, undo, flip board, engine strength `0` (model only — raw policy, no search) through `3` (strong search), a search time cap (default 4 s per move), adjustable prior settings (`top_k`, `τ`), move list, engine root analysis (score / prior / combined), and the model's prior for your own position. The layout is responsive and works on mobile. Piece icons are the cburnett SVG set loaded from jsDelivr; if the CDN is unreachable, the page falls back to Unicode glyphs. The server binds to `127.0.0.1` by default and has no authentication, so only expose it on networks you trust.

End-to-end API self-test (starts a server on an ephemeral port, no browser needed):

```bash
python -m play.web_selftest
```

## CLI options

### `play.play`

| Flag | Default | Description |
| --- | --- | --- |
| `--fen FEN` | — | Analyze one position instead of playing a game. |
| `--depth N` | `3` | Alpha-beta search depth. |
| `--top-k N` | `8` | Search only the top-N root moves by model prior. `0` disables truncation. |
| `--tau X` | `1.0` | Prior strength: `λ = clamp(tau × std(root scores), 1, 500)`. Larger = model has more influence; smaller = search dominates. |
| `--time-limit X` | `0` | Wall-clock cap per move in seconds (`0` = no limit). Root moves that finish before the cap keep their scores; the rest are skipped. |
| `--model PATH` | `model.npz` | Trained parameter file. |
| `--device DEV` | `auto` | Backend: `auto`, `numpy`, `cpu`, `dml`, `cuda`. |
| `--human {white,black}` | — | Play interactively as the chosen side. |
| `--self-play` | off | Let the engine play both sides. |
| `--games N` | `1` | Number of self-play games. |

### `dataset.build_dataset`

| Argument | Default | Description |
| --- | --- | --- |
| `pgn` | required | PGN file or directory of PGN files. |
| `--name NAME [NAME ...]` | required | Username(s) whose moves become training targets. |
| `--out PATH` | `dataset.npz` | Output dataset file. |

### `training.train`

| Flag | Default | Description |
| --- | --- | --- |
| `--hidden N` | `128` | Hidden-layer width. |
| `--epochs N` | `40` | Maximum training epochs. |
| `--batch N` | `64` | Batch size. |
| `--lr X` | `1e-3` | Adam learning rate. |
| `--drop X` | `0.5` | Dropout rate. |
| `--wd X` | `1e-3` | Weight decay. |
| `--patience N` | `5` | Early stop after N epochs without validation improvement. |
| `--val_ratio X` | `0.15` | Fraction of games held out for validation. |
| `--seed N` | `0` | Random seed. |
| `--flush N` | `1` | Flush tiny Adam moment values to zero (`1` on, `0` off). |
| `--out PATH` | `model.npz` | Output model file. |
| `--device DEV` | `auto` | Backend: `auto`, `numpy`, `cpu`, `dml`, `cuda`. |

`training.check_denormal` accepts `--model PATH` (default `model.npz`). `policy.diagnose_prior` accepts `--model PATH` and `--device DEV`. `training.gradcheck` takes no flags, and `dataset.inspect_pgn` takes only a PGN path. `training.check_torch` (backend parity) and `training.bench_device` (speed comparison) need `dataset.npz`; `bench_device` accepts `--batch-sizes`, `--steps`, and `--hidden`.

### `play.web_server`

| Flag | Default | Description |
| --- | --- | --- |
| `--host ADDR` | `127.0.0.1` | Bind address. Use `0.0.0.0` to allow other devices on your network. |
| `--port N` | `8000` | TCP port. |
| `--model PATH` | `model.npz` | Trained parameter file. |
| `--device DEV` | `auto` | Backend: `auto`, `numpy`, `cpu`, `dml`, `cuda`. |
| `--depth N` | `2` | Default search depth: `0` = model only (raw policy, no search), `1`–`3` recommended. |
| `--top-k N` | `8` | Default root prior truncation. |
| `--tau X` | `1.0` | Default prior weight. |
| `--time-limit X` | `4` | Default search time cap per move in seconds (`0` = no limit). |
| `--open` | off | Open the GUI in the default browser on start. |

All commands must be run from the repository root. The model is a move-prior for the search, not a standalone engine.
