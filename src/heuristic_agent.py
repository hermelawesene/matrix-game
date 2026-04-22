"""
Heuristic Agent
===============
A rule-based agent that uses mathematical properties of the matrix
to choose moves strategically.

Strategy (priority order):
  1. If a move makes det(A) exactly 0 → claim the singularity bonus (win condition).
  2. Avoid moves that cause a row to become all-zero (penalty avoidance).
  3. Prefer moves that maximise |det(A)| change toward a strategic target.
  4. Use condition number as secondary metric: prefer moves that keep
     cond(A) low (well-conditioned) OR intentionally push it high
     depending on the game state.
  5. Fall back to random among safe moves.
"""

import random
import copy
from typing import Optional
from game_engine import MatrixGame, AVAILABLE_NUMBERS, EMPTY, determinant_4x4, row_is_zero


class HeuristicAgent:
    """
    Model-based heuristic agent.

    Parameters
    ----------
    mode : 'destabilise' | 'stabilise'
        destabilise: agent tries to create singularity (win via det=0).
        stabilise:   agent tries to keep the matrix full-rank (avoid singularity).
    """

    SINGULARITY_THRESHOLD = 1e-8

    def __init__(self, mode: str = "destabilise", seed: Optional[int] = None):
        import random as _r
        if seed is not None:
            _r.seed(seed)
        assert mode in ("destabilise", "stabilise"), "mode must be destabilise or stabilise"
        self.mode = mode

    # ------------------------------------------------------------------
    def _simulate(self, game: MatrixGame, row: int, col: int, value: int) -> dict:
        """Return metrics after a hypothetical move (no side-effects)."""
        board = game.get_board_copy()
        board[row][col] = value
        m = [[board[r][c] if board[r][c] != EMPTY else 0.0 for c in range(4)]
             for r in range(4)]
        det = determinant_4x4(m)
        row_zero = row_is_zero(board, row)
        return {"det": det, "row_zero": row_zero}

    # ------------------------------------------------------------------
    def choose_action(self, game: MatrixGame) -> tuple:
        empty = game.empty_cells()
        if not empty:
            raise RuntimeError("No empty cells.")

        all_actions = [(r, c, v) for r, c in empty for v in AVAILABLE_NUMBERS]

        # --- Priority 1: Instant-win move (trigger singularity) ---
        for r, c, v in all_actions:
            sim = self._simulate(game, r, c, v)
            if abs(sim["det"]) < self.SINGULARITY_THRESHOLD:
                return (r, c, v)

        # --- Filter: remove row-zero moves (penalty avoidance) ---
        safe = [(r, c, v) for r, c, v in all_actions
                if not self._simulate(game, r, c, v)["row_zero"]]
        pool = safe if safe else all_actions   # if all moves cause row-zero, pick least bad

        # --- Score remaining moves ---
        scored = []
        for r, c, v in pool:
            sim = self._simulate(game, r, c, v)
            det = sim["det"]
            if self.mode == "destabilise":
                # Prefer moves that push det closer to 0
                score = -abs(det)
            else:
                # Prefer moves that maximise |det| (keep matrix non-singular)
                score = abs(det)
            scored.append((score, r, c, v))

        scored.sort(reverse=True)
        # pick best, with slight randomness among top-3 to avoid determinism
        top_k = scored[:3]
        _, r, c, v = random.choice(top_k)
        return (r, c, v)