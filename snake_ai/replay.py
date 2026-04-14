from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np


@dataclass(slots=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        seed: int,
        *,
        prioritized: bool = False,
        alpha: float = 0.6,
    ) -> None:
        self.capacity = capacity
        self.prioritized = prioritized
        self.alpha = alpha
        self.buffer: list[Transition] = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.random = random.Random(seed)
        self.np_random = np.random.default_rng(seed)
        self.max_priority = 1.0

    def __len__(self) -> int:
        return len(self.buffer)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        transition = Transition(
            state=np.asarray(state, dtype=np.float32),
            action=int(action),
            reward=float(reward),
            next_state=np.asarray(next_state, dtype=np.float32),
            done=bool(done),
        )
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition

        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 1.0) -> tuple[np.ndarray, ...]:
        if self.prioritized:
            current_priorities = self.priorities[: len(self.buffer)]
            scaled = np.power(current_priorities, self.alpha)
            probabilities = scaled / scaled.sum()
            indices = self.np_random.choice(
                len(self.buffer),
                size=batch_size,
                replace=False,
                p=probabilities,
            )
            weights = np.power(len(self.buffer) * probabilities[indices], -beta)
            weights /= weights.max()
        else:
            indices = np.array(self.random.sample(range(len(self.buffer)), batch_size))
            weights = np.ones(batch_size, dtype=np.float32)

        batch = [self.buffer[index] for index in indices]
        states = np.stack([item.state for item in batch])
        actions = np.array([item.action for item in batch], dtype=np.int64)
        rewards = np.array([item.reward for item in batch], dtype=np.float32)
        next_states = np.stack([item.next_state for item in batch])
        dones = np.array([item.done for item in batch], dtype=np.float32)
        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
            indices.astype(np.int64),
            weights.astype(np.float32),
        )

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        if not self.prioritized:
            return
        updated = np.asarray(priorities, dtype=np.float32) + 1e-5
        self.priorities[indices] = updated
        self.max_priority = max(self.max_priority, float(updated.max()))
