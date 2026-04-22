# Matrix Singularity Game 🎲

A two-player strategy game played on a 4×4 matrix. Agents compete by filling
matrix entries, trying to maximise reward while navigating the threat of
**matrix singularity**.

---

## Quick Start

```bash
# No external libraries required — pure Python 3.10+
git clone <https://github.com/hermelawesene/matrix-game.git>
cd matrix-game

# Train the RL agent (saves q_table.json)
python src/runner.py --mode train --episodes 5000

# Play: human vs heuristic agent
python src/runner.py --mode play --p0 human --p1 heuristic

# Play: RL agent vs heuristic agent
python src/runner.py --mode play --p0 rl --p1 heuristic

# Benchmark 200 games of RL vs heuristic
python src/runner.py --mode bench --episodes 200
```

---

## Game Rules

| Aspect | Detail |
|--------|--------|
| Board | 4 × 4 matrix, **16 cells** |
| Init | ~10 % (1–2 cells) pre-filled randomly |
| Numbers | `{1, 2, 3, 4, 5, 6, 7, 8, 9}` — **zero is forbidden** |
| Turn | Players alternate filling one empty cell |
| End | Board full **or** `det(A) = 0` exactly |
| Win | Player with highest cumulative reward |

### Reward Structure

| Event | Reward |
|-------|--------|
| Filling a cell | +1 |
| Causing a row to become all-zero | −15 (rank-deficiency penalty) |
| Triggering singularity (`det = 0`) | +10 bonus |

### Traceback / Undo

During human play, type `undo N` to reverse the last N moves.

---

## Agents

### RL Agent (`--p0 rl`)

Tabular **Q-Learning** agent.  Trained via self-play; Q-table saved to `q_table.json`.

### Heuristic Agent (`--p0 heuristic`)

Rule-based model-based agent using matrix metrics (det, condition number).

---

## Project Structure

```
matrix-game/
├── src/
│   ├── game_engine.py      # Board, rules, det/cond/rank (pure Python)
│   ├── rl_agent.py         # Q-Learning agent + training loop
│   ├── heuristic_agent.py  # Model-based heuristic agent
│   └── runner.py           # CLI entry point
├── docs/
│   └── summary.md          # RL / Q-Learning theory + algorithm notes
├── q_table.json            # Saved Q-table (generated after training)
└── README.md
```

---

## Dependencies

**Zero external libraries.**  Pure Python 3.10+.

---

## RL Summary

See [`docs/summary.md`](docs/summary.md) for a full write-up on:
- Reinforcement Learning overview
- Q-Learning algorithm and derivation  
- Elegant implementation choices (state encoding, self-play, traceback)