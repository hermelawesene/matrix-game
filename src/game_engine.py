"""
Matrix Singularity Game - Core Engine
======================================
A 4x4 matrix-based two-player game where agents fill matrix entries
trying to maximize reward while avoiding/inducing singularity.
"""

import random
import math
import copy
from typing import Optional


# ---------------------------------------------------------------------------
# Linear algebra helpers (pure Python – no numpy required)
# ---------------------------------------------------------------------------

def determinant_4x4(m: list[list[float]]) -> float:
    """Compute det of a 4x4 matrix via cofactor expansion (row 0)."""
    def det3(a):
        return (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
              - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
              + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))

    n = len(m)
    if n == 1:
        return m[0][0]
    if n == 2:
        return m[0][0]*m[1][1] - m[0][1]*m[1][0]

    result = 0.0
    for c in range(4):
        minor = [[m[r][cc] for cc in range(4) if cc != c] for r in range(1, 4)]
        result += ((-1) ** c) * m[0][c] * det3(minor)
    return result


def condition_number(m: list[list[float]]) -> float:
    """
    Approximate condition number via ratio of largest to smallest
    singular values, estimated using the Frobenius norm and inverse
    Frobenius norm trick (cheap heuristic, no numpy needed).
    Falls back to abs(det) for singularity detection.
    """
    # Frobenius norm
    frob = math.sqrt(sum(m[r][c]**2 for r in range(4) for c in range(4)))
    det = determinant_4x4(m)
    if abs(det) < 1e-10:
        return float('inf')
    # Estimate via ||A|| * ||A^-1|| ≈ frob^2 / |det|  (crude but useful)
    return (frob ** 2) / abs(det)


def rank(m: list[list[float]]) -> int:
    """Gaussian elimination rank over reals."""
    mat = [row[:] for row in m]
    n, pivot_row = 4, 0
    for col in range(n):
        # find pivot
        max_row = max(range(pivot_row, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[max_row][col]) < 1e-9:
            continue
        mat[pivot_row], mat[max_row] = mat[max_row], mat[pivot_row]
        scale = mat[pivot_row][col]
        mat[pivot_row] = [v / scale for v in mat[pivot_row]]
        for r in range(n):
            if r != pivot_row:
                factor = mat[r][col]
                mat[r] = [mat[r][c] - factor * mat[pivot_row][c] for c in range(n)]
        pivot_row += 1
    return pivot_row


def row_is_zero(m: list[list[float]], row: int) -> bool:
    return all(abs(m[row][c]) < 1e-9 for c in range(4))


# ---------------------------------------------------------------------------
# Game Board
# ---------------------------------------------------------------------------

AVAILABLE_NUMBERS = [1, 2, 3, 4, 5, 6, 7, 8, 9]   # no zero allowed
EMPTY = 0                                             # sentinel for unfilled


class MatrixGame:
    """
    4x4 matrix game.

    Rules
    -----
    * 10 % of cells (≈1-2 cells) are pre-filled at init.
    * Players alternate filling EMPTY cells.
    * Game ends when the board is full OR det(A) == 0 exactly.
    * A move that causes a row to become all-zeros is penalised.
    * The player with the highest cumulative reward wins.
    """

    SINGULARITY_THRESHOLD = 1e-8     # |det| below this → singular
    RANK_DEFICIENCY_PENALTY = -15.0
    FILL_REWARD = 1.0
    SINGULAR_END_BONUS = 10.0        # bonus to whoever triggered singularity
                                     # (strategy: some agents aim for it)

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
        self.board: list[list[float]] = [[EMPTY]*4 for _ in range(4)]
        self.history: list[dict] = []           # for traceback
        self.current_player: int = 0            # 0 or 1
        self.rewards: list[float] = [0.0, 0.0]
        self.done: bool = False
        self.winner: Optional[int] = None
        self.termination_reason: str = ""
        self._initialise_board()

    # ------------------------------------------------------------------
    def _initialise_board(self):
        """Pre-fill ~10 % of cells (1-2 cells) with non-zero values."""
        total_cells = 16
        n_prefill = max(1, round(0.10 * total_cells))   # 1 or 2
        positions = random.sample(range(total_cells), n_prefill)
        for pos in positions:
            r, c = divmod(pos, 4)
            self.board[r][c] = random.choice(AVAILABLE_NUMBERS)

    # ------------------------------------------------------------------
    def empty_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(4) for c in range(4)
                if self.board[r][c] == EMPTY]

    def is_full(self) -> bool:
        return len(self.empty_cells()) == 0

    def get_board_copy(self) -> list[list[float]]:
        return [row[:] for row in self.board]

    # ------------------------------------------------------------------
    def metrics(self, board: Optional[list[list[float]]] = None) -> dict:
        b = board if board is not None else self.board
        # replace EMPTY with 0 for computation
        m = [[b[r][c] if b[r][c] != EMPTY else 0.0 for c in range(4)]
             for r in range(4)]
        det = determinant_4x4(m)
        cond = condition_number(m)
        rnk = rank(m)
        return {"det": det, "condition": cond, "rank": rnk}

    def is_singular(self, board: Optional[list[list[float]]] = None) -> bool:
        return abs(self.metrics(board)["det"]) < self.SINGULARITY_THRESHOLD

    # ------------------------------------------------------------------
    def step(self, row: int, col: int, value: int) -> dict:
        """
        Apply a move.  Returns info dict with reward, done, etc.
        """
        if self.done:
            raise RuntimeError("Game is already over.")
        if self.board[row][col] != EMPTY:
            raise ValueError(f"Cell ({row},{col}) is already filled.")
        if value not in AVAILABLE_NUMBERS:
            raise ValueError(f"{value} is not an allowed number.")

        # --- snapshot for history / traceback ---
        snapshot = {
            "player": self.current_player,
            "move": (row, col, value),
            "board_before": self.get_board_copy(),
            "rewards_before": self.rewards[:]
        }

        # --- apply move ---
        self.board[row][col] = value
        reward = self.FILL_REWARD

        # --- check row-zero penalty ---
        if row_is_zero(self.board, row):
            reward += self.RANK_DEFICIENCY_PENALTY

        # --- check singularity ---
        singular_now = self.is_singular()
        full_now = self.is_full()

        if singular_now:
            reward += self.SINGULAR_END_BONUS
            self.done = True
            self.termination_reason = "singular"
        elif full_now:
            self.done = True
            self.termination_reason = "full"

        self.rewards[self.current_player] += reward
        snapshot["reward"] = reward
        snapshot["done"] = self.done
        self.history.append(snapshot)

        if self.done:
            self.winner = (0 if self.rewards[0] >= self.rewards[1] else 1)

        # --- switch player ---
        self.current_player = 1 - self.current_player

        return {
            "reward": reward,
            "done": self.done,
            "winner": self.winner,
            "termination": self.termination_reason,
            "metrics": self.metrics()
        }

    # ------------------------------------------------------------------
    def traceback(self, steps: int = 1):
        """Undo the last `steps` moves."""
        steps = min(steps, len(self.history))
        for _ in range(steps):
            snap = self.history.pop()
            self.board = snap["board_before"]
            self.rewards = snap["rewards_before"]
            self.current_player = snap["player"]
            self.done = False
            self.winner = None
            self.termination_reason = ""

    # ------------------------------------------------------------------
    def state_vector(self) -> tuple:
        """Flat tuple of board values – used as Q-table key."""
        return tuple(self.board[r][c] for r in range(4) for c in range(4))

    # ------------------------------------------------------------------
    def render(self) -> str:
        lines = ["  " + "  ".join(str(c) for c in range(4))]
        for r in range(4):
            row_str = " ".join(
                f"{int(self.board[r][c]):2d}" if self.board[r][c] != EMPTY
                else " _"
                for c in range(4)
            )
            lines.append(f"{r} {row_str}")
        m = self.metrics()
        lines.append(f"det={m['det']:.4f}  cond={m['condition']:.2f}  rank={m['rank']}")
        lines.append(f"Rewards: P0={self.rewards[0]:.1f}  P1={self.rewards[1]:.1f}")
        return "\n".join(lines)