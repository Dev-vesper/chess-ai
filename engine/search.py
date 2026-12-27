"""Alpha-Beta با prior تطبیقی (KL-regularized) + mate detection صریح."""
import math
import time

import numpy as np

from engine.evaluate import eval_static, eval_negamax
from engine.terminal import (MATE, RepetitionTracker, is_claimable_draw_fast)
from policy.inference import get_policy

TEMPERATURE_TAU = 1.0
REPETITION_PENALTY = 30
MATE_THRESHOLD = MATE - 1000   # هر score ≥ 99,000 یعنی مات در درخت
LAM_CAP = 500.0                # سقف λ برای جلوگیری از فوران در موقعیت‌های مرزی
NODE_CHECK_INTERVAL = 256      # هر چند نود، زمان بررسی شود


class SearchTimeout(Exception):
    """Internal signal raised when the optional search time limit is exceeded."""


class _Budget:
    """Optional wall-clock cap for a search (None = unlimited)."""

    __slots__ = ("deadline", "counter")

    def __init__(self, time_limit=None):
        self.deadline = time.perf_counter() + time_limit if time_limit else None
        self.counter = 0

    def expired(self):
        return self.deadline is not None and time.perf_counter() >= self.deadline

    def tick(self):
        if self.deadline is None:
            return
        self.counter += 1
        if self.counter >= NODE_CHECK_INTERVAL:
            self.counter = 0
            if time.perf_counter() >= self.deadline:
                raise SearchTimeout()


def _node_is_draw(board, rep):
    """Draw check for a node whose legal moves were already generated and are non-empty."""
    return board.is_insufficient_material() or is_claimable_draw_fast(board, rep)


def quiescence(board, alpha, beta, ply, net, rep, budget, moves=None, in_check=None):
    if in_check is None:
        in_check = board.is_check()
    if moves is None:
        moves = list(board.legal_moves)
    if not moves:
        return (-MATE + ply) if in_check else 0
    if _node_is_draw(board, rep):
        return 0
    budget.tick()

    key = rep.key
    penalty = REPETITION_PENALTY * max(rep.counts.get(key, 0) - 1, 0)

    if in_check:
        if ply > 6:
            return eval_static(board, full=False) - penalty
    else:
        # quiescence سریع: بدون mobility، بدون king safety
        stand = eval_static(board, full=False) - penalty
        if stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand

    for move in moves:
        if not in_check and not (board.is_capture(move) or move.promotion):
            continue
        board.push(move)
        k = board._transposition_key()
        rep.push(k)
        try:
            score = -quiescence(board, -beta, -alpha, ply + 1, net, rep, budget)
        finally:
            rep.pop()
            board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def alpha_beta(board, depth, alpha, beta, ply, net, rep, budget):
    in_check = board.is_check()
    moves = list(board.legal_moves)
    if not moves:
        return (-MATE + ply) if in_check else 0
    if _node_is_draw(board, rep):
        return 0
    if depth == 0:
        return quiescence(board, alpha, beta, ply, net, rep, budget,
                          moves=moves, in_check=in_check)
    budget.tick()

    moves.sort(key=lambda m: (board.is_capture(m), m.promotion is not None),
               reverse=True)

    for move in moves:
        board.push(move)
        k = board._transposition_key()
        rep.push(k)
        try:
            score = -alpha_beta(board, depth - 1, -beta, -alpha, ply + 1, net, rep, budget)
        finally:
            rep.pop()
            board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def search_root(board, net, depth=3, top_k=8, tau=TEMPERATURE_TAU, time_limit=None):
    """Alpha-Beta با mate detection + adaptive KL-regularized prior.

    Returns: (best_move, best_combined, info)
    info: list of (move, score, prior, combined, lam)

    time_limit: optional wall-clock cap in seconds (None = no limit). If it is
    hit, root moves that already completed keep their exact scores and the rest
    are skipped; if none completed, the top-prior move is returned.
    """
    if board.is_game_over():
        return None, eval_negamax(board), []

    policy = get_policy(net, board)
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: policy.get(m, 0.0), reverse=True)
    if top_k:
        moves = moves[:top_k]
    if not moves:
        return None, eval_negamax(board), []

    rep = RepetitionTracker(board)
    budget = _Budget(time_limit)
    raw_scores, priors = [], []

    for move in moves:
        if budget.expired():
            break
        board.push(move)
        k = board._transposition_key()
        rep.push(k)
        try:
            score = -alpha_beta(board, depth - 1, -MATE - 1, MATE + 1, 1,
                                net, rep, budget)
        except SearchTimeout:
            break
        finally:
            # Always unwind (including on timeout), so the caller's board and
            # repetition tracker are restored exactly as they were.
            rep.pop()
            board.pop()
        raw_scores.append(score)
        priors.append(max(policy.get(move, 1e-9), 1e-12))

    if not raw_scores:
        return moves[0], 0.0, []
    moves = moves[:len(raw_scores)]

    scores_arr = np.array(raw_scores, dtype=np.float64)

    # ─── تشخیص مات: دسته‌ی جدا، prior نقشی ندارد ───
    if np.any(np.abs(scores_arr) >= MATE_THRESHOLD):
        best_idx = int(np.argmax(scores_arr))   # بهترین مات (یا کندترین باخت)
        best_move = moves[best_idx]
        best_combined = float(scores_arr[best_idx])
        info = [(m, s, priors[i], s, 0.0)
                for i, (m, s) in enumerate(zip(moves, raw_scores))]
        return best_move, best_combined, info

    # ─── حالت عادی: λ تطبیقی از داده‌ی همین موقعیت ───
    sigma = float(np.std(scores_arr)) if len(scores_arr) > 1 else 0.0
    lam = min(max(tau * sigma, 1.0), LAM_CAP)   # کف ۱، سقف ۵۰۰

    info = []
    best_combined = -MATE - 1.0
    best_move = None
    for move, score, prior in zip(moves, raw_scores, priors):
        log_bonus = lam * math.log(prior)
        combined = score + log_bonus
        info.append((move, score, prior, combined, lam))
        if combined > best_combined:
            best_combined = combined
            best_move = move

    return best_move, best_combined, info
