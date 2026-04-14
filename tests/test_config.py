import unittest

from snake_ai.config import load_settings


class ConfigTests(unittest.TestCase):
    def test_default_config_loads(self) -> None:
        settings = load_settings("configs/default.json")
        self.assertEqual(settings.environment.width, 10)
        self.assertEqual(settings.agent.hidden_sizes, [128, 128])
        self.assertEqual(settings.training.eval_episodes, 30)


if __name__ == "__main__":
    unittest.main()
