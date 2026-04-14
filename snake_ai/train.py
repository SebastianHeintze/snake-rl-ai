from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from snake_ai.agent import DQNAgent
from snake_ai.config import load_settings
from snake_ai.env import SnakeEnv
from snake_ai.evaluate import evaluate_agent
from snake_ai.metrics import plot_training_curves, save_episode_metrics, save_summary
from snake_ai.utils import ensure_dir, resolve_device, set_global_seed


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return end
    fraction = step / decay_steps
    return start + fraction * (end - start)


def train(settings) -> dict:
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

    checkpoint_dir = ensure_dir(settings.paths.checkpoint_dir)
    metrics_dir = ensure_dir(settings.paths.metrics_dir)
    plots_dir = ensure_dir(settings.paths.plots_dir)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    total_steps = 0
    best_eval_score = float("-inf")
    start_time = time.time()

    for episode in range(1, settings.training.episodes + 1):
        state = env.reset()
        done = False
        losses: list[float] = []
        apples_this_episode = 0

        while not done and total_steps < settings.training.max_total_steps:
            epsilon = linear_epsilon(
                total_steps,
                settings.agent.epsilon_start,
                settings.agent.epsilon_end,
                settings.agent.epsilon_decay_steps,
            )
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, done, info = env.step(action)
            apples_this_episode += info["apples_eaten"]
            agent.store_transition(state, action, reward, next_state, done)
            state = next_state
            total_steps += 1

            if (
                total_steps >= settings.agent.warmup_steps
                and total_steps % settings.training.train_frequency == 0
            ):
                update_metrics = agent.update()
                if update_metrics is not None:
                    losses.append(update_metrics["loss"])

        train_rows.append(
            {
                "episode": episode,
                "score": info["score"],
                "steps": info["steps"],
                "apples": apples_this_episode,
                "epsilon": epsilon,
                "mean_loss": float(np.mean(losses)) if losses else 0.0,
                "buffer_size": len(agent.replay_buffer),
                "total_steps": total_steps,
            }
        )

        if episode % settings.training.log_interval == 0 or episode == 1:
            latest = train_rows[-1]
            window = train_rows[-settings.training.log_interval :]
            rolling_mean_score = float(np.mean([row["score"] for row in window]))
            rolling_max_score = int(np.max([row["score"] for row in window]))
            rolling_mean_steps = float(np.mean([row["steps"] for row in window]))
            rolling_mean_apples = float(np.mean([row["apples"] for row in window]))
            latest["rolling_mean_score"] = rolling_mean_score
            latest["rolling_max_score"] = rolling_max_score
            latest["rolling_mean_steps"] = rolling_mean_steps
            latest["rolling_mean_apples"] = rolling_mean_apples
            print(
                f"[train] episode={episode} score={latest['score']} "
                f"steps={latest['steps']} apples={latest['apples']} "
                f"epsilon={latest['epsilon']:.3f} loss={latest['mean_loss']:.4f} "
                f"mean_score={rolling_mean_score:.3f} max_score={rolling_max_score} "
                f"mean_survival={rolling_mean_steps:.2f} mean_apples={rolling_mean_apples:.3f}"
            )

        if episode % settings.training.eval_interval == 0:
            eval_metrics = evaluate_agent(
                agent,
                settings,
                episodes=settings.training.eval_episodes,
            )
            eval_metrics["episode"] = episode
            eval_metrics["total_steps"] = total_steps
            eval_rows.append(eval_metrics)
            print(
                f"[eval] episode={episode} mean_score={eval_metrics['mean_score']:.3f} "
                f"max_score={eval_metrics['max_score']} "
                f"mean_survival={eval_metrics['mean_survival_steps']:.2f} "
                f"mean_apples={eval_metrics['mean_apples']:.3f}"
            )

            if eval_metrics["mean_score"] > best_eval_score:
                best_eval_score = eval_metrics["mean_score"]
                agent.save_checkpoint(
                    checkpoint_dir / "best_model.pt",
                    episode=episode,
                    total_steps=total_steps,
                    best_eval_score=best_eval_score,
                )

        if episode % settings.training.checkpoint_interval == 0:
            agent.save_checkpoint(
                checkpoint_dir / f"checkpoint_ep_{episode}.pt",
                episode=episode,
                total_steps=total_steps,
                best_eval_score=best_eval_score,
            )

        if total_steps >= settings.training.max_total_steps:
            print(f"[train] reached max_total_steps={settings.training.max_total_steps}")
            break

    final_checkpoint = checkpoint_dir / "last_model.pt"
    agent.save_checkpoint(
        final_checkpoint,
        episode=len(train_rows),
        total_steps=total_steps,
        best_eval_score=best_eval_score,
    )

    save_episode_metrics(train_rows, metrics_dir / "train_metrics.csv")
    save_episode_metrics(eval_rows, metrics_dir / "eval_metrics.csv")
    plot_training_curves(train_rows, eval_rows, plots_dir / "training_curves.png")

    summary = {
        "episodes_completed": len(train_rows),
        "total_steps": total_steps,
        "best_eval_score": best_eval_score,
        "elapsed_seconds": time.time() - start_time,
        "final_checkpoint": str(final_checkpoint),
    }
    save_summary(summary, metrics_dir / "summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DQN Snake agent.")
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()

    settings = load_settings(args.config)
    summary = train(settings)
    print(summary)


if __name__ == "__main__":
    main()
