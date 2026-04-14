import unittest

import numpy as np

from snake_ai.config import EnvironmentConfig, RewardConfig
from snake_ai.env import Action, Direction, Point, SnakeEnv


class SnakeEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        env_config = EnvironmentConfig(
            width=6,
            height=6,
            initial_length=3,
            max_steps_without_food_multiplier=3,
        )
        reward_config = RewardConfig(
            apple=1.0,
            death=-1.0,
            step=-0.01,
            closer_to_food=0.02,
            further_from_food=-0.02,
        )
        self.env = SnakeEnv(env_config, reward_config, seed=7)

    def test_reset_returns_expected_shape(self) -> None:
        state = self.env.reset()
        self.assertEqual(state.shape, (11,))
        self.assertEqual(state.dtype, np.float32)

    def test_snake_eats_food_and_grows(self) -> None:
        self.env.snake = [Point(2, 2), Point(1, 2), Point(0, 2)]
        self.env.direction = Direction.RIGHT
        self.env.food = Point(3, 2)

        _, reward, done, info = self.env.step(Action.STRAIGHT)

        self.assertFalse(done)
        self.assertEqual(info["score"], 1)
        self.assertEqual(info["apples_eaten"], 1)
        self.assertGreater(reward, 0.5)
        self.assertEqual(len(self.env.snake), 4)

    def test_wall_collision_ends_episode(self) -> None:
        self.env.snake = [Point(5, 2), Point(4, 2), Point(3, 2)]
        self.env.direction = Direction.RIGHT

        _, reward, done, _ = self.env.step(Action.STRAIGHT)

        self.assertTrue(done)
        self.assertLess(reward, -0.5)

    def test_turning_changes_direction(self) -> None:
        self.env.snake = [Point(2, 2), Point(1, 2), Point(0, 2)]
        self.env.direction = Direction.RIGHT

        self.env.step(Action.TURN_LEFT)

        self.assertEqual(self.env.direction, Direction.UP)

    def test_regular_move_keeps_length_without_duplicate_head(self) -> None:
        self.env.snake = [Point(2, 2), Point(1, 2), Point(0, 2)]
        self.env.direction = Direction.RIGHT
        self.env.food = Point(5, 5)

        _, _, done, _ = self.env.step(Action.STRAIGHT)

        self.assertFalse(done)
        self.assertEqual(self.env.snake, [Point(3, 2), Point(2, 2), Point(1, 2)])

    def test_extended_state_returns_expected_shape(self) -> None:
        env_config = EnvironmentConfig(
            width=6,
            height=6,
            initial_length=3,
            max_steps_without_food_multiplier=3,
            state_mode="extended",
        )
        reward_config = RewardConfig(
            apple=1.0,
            death=-1.0,
            step=-0.01,
            closer_to_food=0.02,
            further_from_food=-0.02,
        )
        env = SnakeEnv(env_config, reward_config, seed=7)
        state = env.reset()

        self.assertEqual(state.shape, (20,))
        self.assertEqual(state.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
