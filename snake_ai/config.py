from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(slots=True)
class EnvironmentConfig:
    width: int
    height: int
    initial_length: int
    max_steps_without_food_multiplier: int
    state_mode: str = "basic"


@dataclass(slots=True)
class AgentConfig:
    gamma: float
    learning_rate: float
    batch_size: int
    buffer_capacity: int
    target_update_interval: int
    warmup_steps: int
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_steps: int
    hidden_sizes: list[int]
    double_dqn: bool
    dueling: bool
    prioritized_replay: bool = False
    priority_alpha: float = 0.6
    priority_beta_start: float = 0.4
    priority_beta_end: float = 1.0
    priority_beta_steps: int = 100000


@dataclass(slots=True)
class TrainingConfig:
    episodes: int
    max_total_steps: int
    train_frequency: int
    eval_interval: int
    eval_episodes: int
    checkpoint_interval: int
    log_interval: int


@dataclass(slots=True)
class RewardConfig:
    apple: float
    death: float
    step: float
    closer_to_food: float
    further_from_food: float


@dataclass(slots=True)
class PathConfig:
    checkpoint_dir: str
    metrics_dir: str
    plots_dir: str


@dataclass(slots=True)
class RenderConfig:
    cell_size: int
    fps: int
    margin: int


@dataclass(slots=True)
class Settings:
    seed: int
    device: str
    environment: EnvironmentConfig
    agent: AgentConfig
    training: TrainingConfig
    reward: RewardConfig
    paths: PathConfig
    render: RenderConfig


def load_settings(path: str | Path) -> Settings:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    return Settings(
        seed=raw["seed"],
        device=raw["device"],
        environment=EnvironmentConfig(**raw["environment"]),
        agent=AgentConfig(**raw["agent"]),
        training=TrainingConfig(**raw["training"]),
        reward=RewardConfig(**raw["reward"]),
        paths=PathConfig(**raw["paths"]),
        render=RenderConfig(**raw["render"]),
    )
