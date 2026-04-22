"""
Q-Learning Agent
================
Tabular Q-learning with epsilon-greedy exploration.

State  : flat 16-tuple of board values (0 = EMPTY)
Action : (row, col, value)  – only valid (empty cell, allowed value) moves
"""

import random
import math
import json
import os
from typing import Optional
from game_engine import MatrixGame, AVAILABLE_NUMBERS, EMPTY


class QLearningAgent:
    """
    Tabular Q-Learning agent.

    Q-table key  : (state_vector, action)
    action       : (row, col, value)

    Update rule (standard Bellman):
        Q(s,a) ← Q(s,a) + α [r + γ·max_a' Q(s',a') − Q(s,a)]
    """

    def __init__(
        self,
        alpha: float = 0.1,       # learning rate
        gamma: float = 0.95,      # discount factor
        epsilon: float = 1.0,     # initial exploration rate
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        q_table: Optional[dict] = None,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table: dict = q_table or {}
        self.training_rewards: list[float] = []

    # ------------------------------------------------------------------
    def _q(self, state: tuple, action: tuple) -> float:
        return self.q_table.get((state, action), 0.0)

    def _set_q(self, state: tuple, action: tuple, value: float):
        self.q_table[(state, action)] = value

    # ------------------------------------------------------------------
    def valid_actions(self, game: MatrixGame) -> list[tuple]:
        actions = []
        for r, c in game.empty_cells():
            for v in AVAILABLE_NUMBERS:
                actions.append((r, c, v))
        return actions

    # ------------------------------------------------------------------
    def choose_action(self, game: MatrixGame, greedy: bool = False) -> tuple:
        """Epsilon-greedy action selection."""
        actions = self.valid_actions(game)
        if not actions:
            raise RuntimeError("No valid actions available.")
        if not greedy and random.random() < self.epsilon:
            return random.choice(actions)
        state = game.state_vector()
        best = max(actions, key=lambda a: self._q(state, a))
        return best

    # ------------------------------------------------------------------
    def update(
        self,
        state: tuple,
        action: tuple,
        reward: float,
        next_state: tuple,
        next_valid_actions: list[tuple],
        done: bool,
    ):
        current_q = self._q(state, action)
        if done or not next_valid_actions:
            target = reward
        else:
            best_next = max(self._q(next_state, a) for a in next_valid_actions)
            target = reward + self.gamma * best_next
        new_q = current_q + self.alpha * (target - current_q)
        self._set_q(state, action, new_q)

    # ------------------------------------------------------------------
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    def save(self, path: str):
        """Serialise Q-table to JSON (keys as strings)."""
        serialisable = {str(k): v for k, v in self.q_table.items()}
        with open(path, "w") as f:
            json.dump({"q_table": serialisable,
                       "epsilon": self.epsilon}, f, indent=2)

    @classmethod
    def load(cls, path: str, **kwargs) -> "QLearningAgent":
        with open(path) as f:
            data = json.load(f)
        q_table = {eval(k): v for k, v in data["q_table"].items()}
        agent = cls(q_table=q_table, **kwargs)
        agent.epsilon = data.get("epsilon", kwargs.get("epsilon", 1.0))
        return agent


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    n_episodes: int = 5000,
    seed: Optional[int] = 42,
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> QLearningAgent:
    """
    Self-play training: RL agent plays both sides.
    Agent 0 is the learner; agent 1 is a clone sharing the same Q-table
    (self-play) so both sides improve simultaneously.
    """
    agent = QLearningAgent(seed=seed) if seed is None else QLearningAgent()

    win_counts = [0, 0]
    episode_rewards = []

    for ep in range(n_episodes):
        random.seed(None)
        game = MatrixGame()
        ep_reward = 0.0

        while not game.done:
            player = game.current_player
            state = game.state_vector()
            action = agent.choose_action(game)
            r, c, v = action

            info = game.step(r, c, v)
            reward = info["reward"] * (1 if player == 0 else -1)   # zero-sum framing
            ep_reward += abs(info["reward"])

            next_state = game.state_vector()
            next_actions = agent.valid_actions(game) if not game.done else []

            agent.update(state, action, reward, next_state, next_actions, game.done)

        agent.decay_epsilon()
        episode_rewards.append(ep_reward)
        if game.winner is not None:
            win_counts[game.winner] += 1

        if verbose and (ep + 1) % 500 == 0:
            avg = sum(episode_rewards[-500:]) / 500
            print(f"Episode {ep+1:5d}/{n_episodes}  "
                  f"ε={agent.epsilon:.3f}  avg_reward={avg:.2f}  "
                  f"wins(P0/P1)={win_counts}")

    agent.training_rewards = episode_rewards
    if save_path:
        agent.save(save_path)
        if verbose:
            print(f"Q-table saved to {save_path}  ({len(agent.q_table)} entries)")

    return agent