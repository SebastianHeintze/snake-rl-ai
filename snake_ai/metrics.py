from __future__ import annotations

import csv
import json
from pathlib import Path


def save_episode_metrics(rows: list[dict], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_summary(summary: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def plot_training_curves(
    train_rows: list[dict],
    eval_rows: list[dict],
    path: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    if train_rows:
        axes[0].plot([row["episode"] for row in train_rows], [row["score"] for row in train_rows])
        axes[0].set_title("Train Score per Episode")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Score")

        axes[1].plot(
            [row["episode"] for row in train_rows],
            [row["steps"] for row in train_rows],
        )
        axes[1].set_title("Train Survival Steps")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Steps")

    if eval_rows:
        episodes = [row["episode"] for row in eval_rows]
        axes[2].plot(episodes, [row["mean_score"] for row in eval_rows], label="Mean Score")
        axes[2].plot(episodes, [row["max_score"] for row in eval_rows], label="Max Score")
        axes[2].set_title("Evaluation Score")
        axes[2].set_xlabel("Episode")
        axes[2].legend()

        axes[3].plot(
            episodes,
            [row["mean_survival_steps"] for row in eval_rows],
            label="Mean Survival",
        )
        axes[3].plot(
            episodes,
            [row["mean_apples"] for row in eval_rows],
            label="Mean Apples",
        )
        axes[3].set_title("Evaluation Robustness")
        axes[3].set_xlabel("Episode")
        axes[3].legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
