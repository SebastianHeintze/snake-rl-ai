import tempfile
import unittest

import numpy as np

try:
    import torch

    from snake_ai.agent import DQNAgent
    from snake_ai.config import AgentConfig
except ModuleNotFoundError:  # pragma: no cover - depends on local environment
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the active Python environment")
class DQNAgentShapeTests(unittest.TestCase):
    def setUp(self) -> None:
        config = AgentConfig(
            gamma=0.99,
            learning_rate=0.001,
            batch_size=4,
            buffer_capacity=100,
            target_update_interval=10,
            warmup_steps=1,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay_steps=100,
            hidden_sizes=[32, 32],
            double_dqn=False,
            dueling=False,
            prioritized_replay=True,
        )
        self.agent = DQNAgent(
            state_dim=11,
            action_dim=3,
            config=config,
            device=torch.device("cpu"),
            seed=1,
        )

    def test_network_outputs_expected_shape(self) -> None:
        batch = torch.zeros((5, 11), dtype=torch.float32)
        q_values = self.agent.policy_net(batch)
        self.assertEqual(tuple(q_values.shape), (5, 3))

    def test_update_runs_and_returns_metrics(self) -> None:
        for _ in range(4):
            state = np.zeros(11, dtype=np.float32)
            next_state = np.ones(11, dtype=np.float32)
            self.agent.store_transition(state, 1, 1.0, next_state, False)

        metrics = self.agent.update()

        self.assertIsNotNone(metrics)
        self.assertIn("loss", metrics)
        self.assertIn("priority_beta", metrics)

    def test_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = f"{tmp_dir}/checkpoint.pt"
            self.agent.save_checkpoint(
                checkpoint_path,
                episode=3,
                total_steps=42,
                best_eval_score=2.5,
            )
            checkpoint = self.agent.load_checkpoint(checkpoint_path)

        self.assertEqual(checkpoint["episode"], 3)
        self.assertEqual(checkpoint["total_steps"], 42)


if __name__ == "__main__":
    unittest.main()
