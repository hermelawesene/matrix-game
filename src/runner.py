"""
Matrix Singularity Game-Runner
==================================
CLI entry point.  Supports:
  • human vs human
  • human vs RL
  • human vs heuristic
  • RL vs heuristic (benchmark)
  • train mode

Usage
-----
  python runner.py --mode train --episodes 5000
  python runner.py --mode play  --p0 human   --p1 rl
  python runner.py --mode play  --p0 rl      --p1 heuristic
  python runner.py --mode bench --episodes 200
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from game_engine import MatrixGame, AVAILABLE_NUMBERS
from rl_agent import QLearningAgent, train as rl_train
from heuristic_agent import HeuristicAgent

QTABLE_PATH = os.path.join(os.path.dirname(__file__), "..", "q_table.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_human_move(game: MatrixGame) -> tuple:
    empty = game.empty_cells()
    print(f"\nAllowed numbers: {AVAILABLE_NUMBERS}")
    print(f"Empty cells: {empty}")
    while True:
        try:
            raw = input("Your move  row col value  (or 'undo N'): ").strip()
            if raw.lower().startswith("undo"):
                parts = raw.split()
                steps = int(parts[1]) if len(parts) > 1 else 1
                game.traceback(steps)
                print(f"⟵  Undid {steps} step(s).")
                print(game.render())
                continue
            r, c, v = map(int, raw.split())
            if (r, c) not in empty:
                print("  ✗ Cell not empty or out of range.")
                continue
            if v not in AVAILABLE_NUMBERS:
                print(f"  ✗ {v} not in allowed list.")
                continue
            return (r, c, v)
        except (ValueError, IndexError):
            print("  ✗ Enter  row col value  e.g. '1 2 7'")


def make_agent(kind: str, player_idx: int):
    if kind == "human":
        return None
    if kind == "rl":
        if os.path.exists(QTABLE_PATH):
            print(f"  Loading Q-table from {QTABLE_PATH} …")
            return QLearningAgent.load(QTABLE_PATH, epsilon=0.05)
        else:
            print("  No saved Q-table found – using untrained RL agent (random play).")
            return QLearningAgent(epsilon=1.0)
    if kind == "heuristic":
        mode = "destabilise" if player_idx == 0 else "stabilise"
        return HeuristicAgent(mode=mode)
    raise ValueError(f"Unknown agent type: {kind}")


# ---------------------------------------------------------------------------
# Play one game
# ---------------------------------------------------------------------------

def play_game(p0_kind: str, p1_kind: str, verbose: bool = True) -> dict:
    game = MatrixGame()
    agents = [make_agent(p0_kind, 0), make_agent(p1_kind, 1)]
    kinds = [p0_kind, p1_kind]

    if verbose:
        print("\n" + "="*50)
        print(f"  MATRIX SINGULARITY GAME  [{p0_kind} vs {p1_kind}]")
        print("="*50)
        print(game.render())

    while not game.done:
        player = game.current_player
        agent = agents[player]
        kind = kinds[player]

        if verbose:
            print(f"\n── Player {player} ({kind}) to move ──")

        if agent is None:  # human
            r, c, v = get_human_move(game)
        else:
            r, c, v = agent.choose_action(game)
            if verbose:
                print(f"  → ({r},{c}) = {v}")

        info = game.step(r, c, v)

        if verbose:
            print(game.render())
            if info["done"]:
                print(f"\n  ▶ Game over ({info['termination']}) – "
                      f"Winner: Player {info['winner']}")
                print(f"  Rewards: P0={game.rewards[0]:.1f}  P1={game.rewards[1]:.1f}")

    return {"winner": game.winner, "rewards": game.rewards[:],
            "termination": game.termination_reason}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def benchmark(n: int = 200):
    print(f"\nBenchmark: RL vs Heuristic  ({n} games) …")
    wins = {"rl": 0, "heuristic": 0, "draw": 0}
    for i in range(n):
        r = play_game("rl", "heuristic", verbose=False)
        w = r["winner"]
        if w == 0:
            wins["rl"] += 1
        elif w == 1:
            wins["heuristic"] += 1
        else:
            wins["draw"] += 1
    total = n
    print(f"  RL wins:        {wins['rl']:4d} / {total}  ({100*wins['rl']/total:.1f} %)")
    print(f"  Heuristic wins: {wins['heuristic']:4d} / {total}  ({100*wins['heuristic']/total:.1f} %)")
    print(f"  Draws:          {wins['draw']:4d} / {total}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Matrix Singularity Game")
    parser.add_argument("--mode", choices=["play", "train", "bench"], default="play")
    parser.add_argument("--p0", choices=["human", "rl", "heuristic"], default="human")
    parser.add_argument("--p1", choices=["human", "rl", "heuristic"], default="heuristic")
    parser.add_argument("--episodes", type=int, default=5000)
    args = parser.parse_args()

    if args.mode == "train":
        print(f"Training RL agent for {args.episodes} episodes …")
        agent = rl_train(n_episodes=args.episodes, save_path=QTABLE_PATH)
        print(f"Training complete. Q-table: {len(agent.q_table)} entries.")

    elif args.mode == "play":
        play_game(args.p0, args.p1, verbose=True)

    elif args.mode == "bench":
        benchmark(args.episodes)


if __name__ == "__main__":
    main()