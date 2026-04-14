from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: list[int],
        dueling: bool = False,
    ) -> None:
        super().__init__()
        self.dueling = dueling

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_size in hidden_sizes:
            layers.extend([nn.Linear(prev_dim, hidden_size), nn.ReLU()])
            prev_dim = hidden_size
        self.feature_extractor = nn.Sequential(*layers)

        if dueling:
            self.value_head = nn.Sequential(
                nn.Linear(prev_dim, prev_dim),
                nn.ReLU(),
                nn.Linear(prev_dim, 1),
            )
            self.advantage_head = nn.Sequential(
                nn.Linear(prev_dim, prev_dim),
                nn.ReLU(),
                nn.Linear(prev_dim, output_dim),
            )
        else:
            self.q_head = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        if self.dueling:
            value = self.value_head(features)
            advantage = self.advantage_head(features)
            return value + advantage - advantage.mean(dim=1, keepdim=True)
        return self.q_head(features)
