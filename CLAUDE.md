# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A framework-free chess move-prediction engine: a NumPy MLP trained on PGN games to predict the next move, plus an alpha-beta search that uses the MLP only as a root prior. There is no PyTorch, no packaged install, and no test suite.

Environment: Python 3.13 in `.venv`, dependencies `numpy` and `python-chess` only. There is no `requirements.txt`; use `.venv/bin/python` (or activate `.venv`).

On this Windows machine the main interpreter is `D:\Softwars\PythonV11\python.exe` (Python 3.11, on PATH as `python`); there is no `.venv` and the user prefers not to create one (ask first if one seems necessary). It already has `numpy 2.4.1`, `python-chess 1.11.2`, `torch 2.4.1+cpu`, and `torch-directml 0.2.5` installed, and the GPU is an AMD Radeon RX 590 GME (Polaris, gfx803) driven through DirectML. ROCm/HIP are not available on Windows for this card.

All commands are module entry points run from the repo root. `dataset.npz` and `model.npz` are resolved relative to the CWD, so do not run from a subdirectory.

## Commands

```bash
# Build dataset from PGNs (games/ contains 479 files)
python -m dataset.build_dataset games --name a_ve3per --out dataset.npz

# Train (writes model.npz; only the best-val-loss epoch is saved)
python -m training.train --hidden 128 --epochs 40 --drop 0.5 --wd 1e-3 --lr 1e-3

# Numerical gradient check (the closest thing to a test suite)
python -m training.gradcheck

# PyTorch/DirectML backend parity gate (needs dataset.npz; checks NumPy, autograd, DML)
python -m training.check_torch

# Backend speed comparison (numpy vs torch cpu vs DirectML) across batch sizes
python -m training.bench_device --batch-sizes 64 256 1024 4096

# Train / infer on the AMD GPU via DirectML (--device auto is the default everywhere)
python -m training.train --device dml --batch 1024 --lr 2e-3 --epochs 150 --patience 20
python -m play.play --device dml --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 3
python -m policy.diagnose_prior --device dml

# Play / analyze
python -m play.play --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 3
python -m play.play --self-play --depth 3 --games 1
python -m play.play --human white --depth 3

# Web GUI (stdlib HTTP server + single-page board UI in play/web/)
python -m play.web_server --open                 # http://127.0.0.1:8000/
python -m play.web_server --host 0.0.0.0 --port 8000 --device auto
python -m play.web_selftest                      # end-to-end API test (no browser)

# Diagnostics
python -m dataset.inspect_pgn games       # PGN metadata/username counts
python -m policy.diagnose_prior           # model prior calibration from start position
python -m training.check_denormal         # denormal counts (--model defaults to model.npz)
```

## Package layout

Dependency direction (no cycles):

```
play ──► engine ──► policy.inference ──► policy.chessnet ──► policy.encoding
  └────────────────────────────────────────────────────────────►┘
dataset, training ──► policy.encoding / policy.chessnet
```

- `policy/` — learned move-policy domain. `encoding.py` is the single owner of the feature/move-space contract, model view/mirroring, and masking. `chessnet.py` is a pure-NumPy `MLP` + `Adam`. `torchnet.py` is the optional PyTorch backend (`TorchMLP` + `TorchAdam`, plus `resolve_device`/`device_label`): identical init, parameter names, manual backprop, and Adam math, running on DirectML/CUDA/CPU; `torch` is imported optionally so NumPy-only installs still work. `inference.py` loads `.npz` parameters and converts a board into a move→probability dict.
- `dataset/` — PGN parsing and `dataset.npz` construction; `pgn.py` owns file enumeration.
- `training/` — training loop, validation split, and numerics diagnostics (gradient check, denormal check, torch-backend parity gate, device benchmark).
- `engine/` — handcrafted evaluation and alpha-beta search; no game-loop or CLI concerns.
- `play/` — interactive play only: `play.py` (CLI/game loop), `web_server.py` (stdlib `ThreadingHTTPServer` + JSON API for the browser GUI), `web/` (single-page HTML/CSS/JS; piece SVGs from the cburnett set via jsDelivr CDN with Unicode fallback), and `web_selftest.py` (API self-test).

There are no root-level `.py` scripts and no `sys.path` manipulation; add new behavior to the owning package and run it with `python -m`.

## Data / model contracts (must stay in sync)

- **Feature vector, 805 dims** — owned by `policy/encoding.py::encode()`: 768 piece-square bits, 4 castling, 1 in-check, 5 friendly hanging types, 5 enemy hanging types, 11 material-balance buckets, 5 my center control, 5 opponent center control, 1 en-passant.
- **Action space, 4096 = `from_square * 64 + to_square`** — promotion piece is not part of the index, so promotions collapse onto one index. `move_index` / `move_from_index` / `legal_indices` in `encoding.py` are the only index helpers.
- **Side-to-move perspective** — `view_for_turn(board)` returns the board from the mover's view (Black positions are mirrored) plus a `mirrored` flag; `map_move(move, mirrored)` converts moves either way and preserves promotion. Use these instead of ad-hoc `board.mirror()` logic.
- **Dataset columns**: `X` (uint8 features), `Y` (int16 move index), `G` (game id), `P` (fullmove number), `L` (int16 legal indices padded with -1), `POS_KEY` (uint64 Polyglot Zobrist hash of the model view).
- **Validation split by game id** — `training/train.py` holds out `val_ratio` of games (seeded), removes every validation `POS_KEY` from training, and prints a leakage count that must stay 0.
- **Model file** is a bare parameter dict (`W1`, `b1`, `W2`, `b2`). `policy.inference.load_model(path, device="numpy")` wraps it with `MLP.from_params()` (no re-init, no dtype conversion) for the NumPy backend, or with `TorchMLP.from_params(..., device=backend)` for `cpu`/`dml`/`cuda`; it asserts `W1.shape[0] == N_FEATURES`. The `.npz` format is identical across backends.
- **Backends**: `--device auto` (default for `training.train`, `play.play`, `policy.diagnose_prior`) picks `dml` if `torch_directml` sees a GPU, then `cuda`, else `numpy`. `training.check_torch` is the correctness gate for the PyTorch backend; keep it passing when touching `torchnet.py`. DirectML quirks already handled there: `float * bool` silently yields zeros (cast masks with `.to(dtype)`), 2D `scatter_add_` is wrong, `torch.full(..., device=dml)` yields float64 (`full_like` is fine), `index_add_`/`bincount` fall back to CPU, and `d[ar, y] -= 1` is very slow — hence the algebraic gradient reformulation (no materialized `p - onehot`). Dropout uses `torch.native_dropout`; seeding uses `torch.manual_seed`.
- **Web GUI** (`play/web_server.py`): no web framework — stdlib `ThreadingHTTPServer` serving `play/web/` plus `/api/new`, `/api/move`, `/api/engine`, `/api/undo`, `/api/settings`, `/api/state?id=`, `/api/health`. Sessions are in-memory (cap 100, oldest evicted), binds `127.0.0.1` by default, no auth, and `allow_reuse_address` is off on Windows (SO_REUSEADDR there lets a second server silently share the port). Settings: `depth` (0 = model-only raw-policy argmax with no search, 1–4 = alpha-beta), `top_k`, `tau`, `time_limit` seconds (default 4, 0 = no limit). Engine search and prior inference are serialized by `App.engine_lock` (one DirectML device). State exposes legal moves, SAN history, game-over status (same claimable-draw rules as `play.play`), and `prior_top` for the human's turn. Piece images are loaded from `cdn.jsdelivr.net` at runtime; `play/web_selftest.py` is the gate for server changes.
- **Windows console encoding**: `training/train.py`, `play/play.py`, and `policy/diagnose_prior.py` reconfigure stdout/stderr to UTF-8 because they print Persian strings that otherwise crash on cp1252.

## Engine semantics

- `engine/evaluate.py` — material + mid/endgame PSTs, mobility (pseudo-legal counts), hanging penalties, pawn-shield king safety. `eval_negamax()` returns from the side-to-move perspective; `full=False` is the cheap quiescence variant.
- `engine/terminal.py` — `MATE` and draw predicates. The asymmetry is intentional: `is_search_draw` excludes automatic 75-move/fivefold, while `is_eval_draw` includes them; do not unify without a deliberate behavior change. `RepetitionTracker` keeps incremental position counts along the game/search line so the search evaluates threefold/fivefold in O(1); the `*_fast` helpers take a tracker. Do not call `board.can_claim_threefold_repetition()` inside the search — it replays the whole game and tries every legal move at each node (this made midgame searches ~5x slower).
- `engine/search.py` — alpha-beta with capture/promotion quiescence and incremental repetition tracking via `RepetitionTracker` keyed by `board._transposition_key()` (private API, no public equivalent). Each node generates legal moves once; `is_claimable_draw_fast`/`is_insufficient_material` replace the python-chess draw calls. The MLP affects only the root: legal moves are sorted by prior, truncated to `top_k`, then re-ranked by `score + λ·log(prior)` with `λ = clamp(tau·std(root scores), 1, 500)`. Mate scores bypass the prior. `search_root(..., time_limit=None)` accepts an optional wall-clock cap; on expiry the in-progress root move is discarded and the best completed root move is returned (or the top-prior move if none completed).
- Interior nodes are pure heuristic search; only root move ordering uses the network. Do not describe or "fix" this as if an interior policy/value model were intended.

## Known remaining constraints

- No dependency manifest or test runner; `training/gradcheck.py` (NumPy) and `training/check_torch.py` (PyTorch/DirectML parity) are the correctness gates.
- DirectML per-op launch overhead dominates for this tiny MLP: GPU training only wins at batch ≥ ~1024 (measured on RX 590 GME: bs=4096 ≈ 104k samples/s vs 42k CPU torch vs 17k NumPy; bs=64 is slower than NumPy), and single-position inference is ~25× slower on DML than NumPy. Use the GPU for training and batched evaluation.
- `dataset.npz` and `model.npz` are CWD-relative and gitignored; none are checked in.
- Artifact paths are CWD-relative by design.
- `.gitignore`'s first line (`# games/`) is a comment, so all 479 PGNs are tracked as the data source; `dataset.npz` and `model.npz` are ignored.
