"""Terminal and draw detection shared by evaluation, search, and play."""
MATE = 100_000


def is_claimable_draw(board):
    return (board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves())


def is_search_draw(board):
    return (board.is_stalemate() or board.is_insufficient_material()
            or is_claimable_draw(board))


def is_eval_draw(board):
    return (is_search_draw(board) or board.is_seventyfive_moves()
            or board.is_fivefold_repetition())


class RepetitionTracker:
    """Incremental position counts along the game line, for O(1) draw checks.

    ``chess.Board.can_claim_threefold_repetition()`` replays the entire game
    history and then tries every legal move; calling it at every search node
    dominated search time in the middlegame (and grew with game length).
    This tracker keeps ``counts`` (transposition key -> occurrences) in sync
    as the search pushes/pops moves and evaluates the same rule incrementally.

    Positions before the last irreversible move (pawn move or capture) can
    never recur, so counting the full game history is equivalent to
    python-chess's "since the last irreversible move" rule.
    """

    def __init__(self, board):
        b = board.copy(stack=True)
        keys = [b._transposition_key()]
        while b.move_stack:
            b.pop()
            keys.append(b._transposition_key())
        self.counts = {}
        for k in keys:
            self.counts[k] = self.counts.get(k, 0) + 1
        self.repeated = sum(1 for c in self.counts.values() if c >= 2)
        self._stack = [keys[0]]          # keys along the current search line
        self.key = keys[0]

    def push(self, key):
        self._stack.append(key)
        c = self.counts.get(key, 0)
        if c == 1:
            self.repeated += 1
        self.counts[key] = c + 1
        self.key = key

    def pop(self):
        key = self._stack.pop()
        c = self.counts[key]
        if c == 2:
            self.repeated -= 1
        if c == 1:
            del self.counts[key]
        else:
            self.counts[key] = c - 1
        self.key = self._stack[-1]

    def can_claim_threefold(self, board):
        """Equivalent of ``board.can_claim_threefold_repetition()`` for the tracked line."""
        if self.counts.get(self.key, 0) >= 3:
            return True
        # A repetition claimable by the next move requires some position to have
        # already occurred twice; skip the legal-move scan when none has.
        if self.repeated == 0:
            return False
        for move in board.legal_moves:
            board.push(move)
            try:
                k = board._transposition_key()
            finally:
                board.pop()
            if self.counts.get(k, 0) >= 2:
                return True
        return False


def is_claimable_draw_fast(board, rep):
    return rep.can_claim_threefold(board) or board.can_claim_fifty_moves()


def is_search_draw_fast(board, rep):
    return (board.is_stalemate() or board.is_insufficient_material()
            or is_claimable_draw_fast(board, rep))


def is_eval_draw_fast(board, rep):
    return (is_search_draw_fast(board, rep) or board.is_seventyfive_moves()
            or rep.counts.get(rep.key, 0) >= 5)
