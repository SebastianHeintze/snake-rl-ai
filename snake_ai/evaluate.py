from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from snake_ai.agent import DQNAgent
from snake_ai.config import load_settings
from snake_ai.env import SnakeEnv
from snake_ai.utils import resolve_device, set_global_seed


def evaluate_agent(agent: DQNAgent, settings, episodes: int, seed_offset: int = 10_000) -> dict:
    scores: list[int] = []
    steps_list: list[int] = []
    apples_list: list[int] = []

    for episode_idx in range(episodes):
        env = SnakeEnv(
            settings.environment,
            settings.reward,
            seed=settings.seed + seed_offset + episode_idx,
        )
        state = env.reset()
        done = False
        apples = 0

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, _, done, info = env.step(action)
            apples += info["apples_eaten"]
            state = next_state

        scores.append(info["score"])
        steps_list.append(info["steps"])
        apples_list.append(apples)

    return {
        "episodes": episodes,
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "mean_survival_steps": float(np.mean(steps_list)),
        "mean_apples": float(np.mean(apples_list)),
    }


def build_agent_from_checkpoint(checkpoint_path: str | Path, config_path: str | Path) -> tuple[DQNAgent, object]:
    settings = load_settings(config_path)
    set_global_seed(settings.seed)
    device = resolve_device(settings.device)
    env = SnakeEnv(settings.environment, settings.reward, seed=settings.seed)
    agent = DQNAgent(
        state_dim=env.observation_size,
        action_dim=env.action_space,
        config=settings.agent,
        device=device,
        seed=settings.seed,
    )
    agent.load_checkpoint(checkpoint_path)
    agent.policy_net.eval()
    return agent, settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Snake DQN agent.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    agent, settings = build_agent_from_checkpoint(args.checkpoint, args.config)
    episodes = args.episodes or settings.training.eval_episodes
    metrics = evaluate_agent(agent, settings, episodes=episodes)
    print(metrics)


if __name__ == "__main__":
    main()
