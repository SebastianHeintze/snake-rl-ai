from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from snake_ai.config import AgentConfig
from snake_ai.model import QNetwork
from snake_ai.replay import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: AgentConfig,
        device: torch.device,
        seed: int,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = device
        self.seed = seed

        self.policy_net = QNetwork(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_sizes=config.hidden_sizes,
            dueling=config.dueling,
        ).to(device)
        self.target_net = QNetwork(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_sizes=config.hidden_sizes,
            dueling=config.dueling,
        ).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=config.learning_rate,
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(
            config.buffer_capacity,
            seed=seed,
            prioritized=config.prioritized_replay,
            alpha=config.priority_alpha,
        )
        self.training_steps = 0

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if np.random.rand() < epsilon:
            return int(np.random.randint(0, self.action_dim))

        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.add(state, action, reward, next_state, done)

    def update(self) -> dict[str, float] | None:
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        beta = self._priority_beta()
        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            indices,
            weights,
        ) = self.replay_buffer.sample(
            self.config.batch_size,
            beta=beta,
        )

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
        weights_t = torch.as_tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.policy_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states_t).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states_t).max(dim=1, keepdim=True).values
            target_q = rewards_t + self.config.gamma * next_q * (1.0 - dones_t)

        td_errors = target_q - current_q
        per_sample_loss = F.smooth_l1_loss(current_q, target_q, reduction="none")
        loss = (per_sample_loss * weights_t).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.replay_buffer.update_priorities(
            indices,
            np.abs(td_errors.detach().cpu().numpy()).reshape(-1),
        )

        self.training_steps += 1
        if self.training_steps % self.config.target_update_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return {
            "loss": float(loss.item()),
            "buffer_size": float(len(self.replay_buffer)),
            "priority_beta": float(beta),
        }

    def _priority_beta(self) -> float:
        if not self.config.prioritized_replay:
            return 1.0
        if self.training_steps >= self.config.priority_beta_steps:
            return self.config.priority_beta_end
        fraction = self.training_steps / self.config.priority_beta_steps
        return self.config.priority_beta_start + fraction * (
            self.config.priority_beta_end - self.config.priority_beta_start
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        episode: int,
        total_steps: int,
        best_eval_score: float,
    ) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "episode": episode,
            "total_steps": total_steps,
            "best_eval_score": best_eval_score,
            "agent_config": asdict(self.config),
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_steps": self.training_steps,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "seed": self.seed,
        }
        torch.save(payload, checkpoint_path)

    def load_checkpoint(self, path: str | Path) -> dict:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.training_steps = checkpoint["training_steps"]
        return checkpoint
