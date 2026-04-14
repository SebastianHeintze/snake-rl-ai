from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import random

import numpy as np

from snake_ai.config import EnvironmentConfig, RewardConfig


@dataclass(frozen=True, slots=True)
class Point:
    x: int
    y: int


class Action(IntEnum):
    STRAIGHT = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2


class Direction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class SnakeEnv:
    """Grid-baserad Snake-miljö med kompakt feature-state för DQN."""

    action_space = 3
    observation_size = 11

    def __init__(
        self,
        config: EnvironmentConfig,
        reward_config: RewardConfig,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.reward_config = reward_config
        self.random = random.Random(seed)
        self.width = config.width
        self.height = config.height
        self.state_mode = config.state_mode
        self.max_steps_without_food = (
            config.width * config.height * config.max_steps_without_food_multiplier
        )
        self.observation_size = 20 if self.state_mode == "extended" else 11
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self.snake: list[Point] = []
        self.direction = Direction.RIGHT
        self.food = Point(0, 0)
        self.reset()

    def reset(self) -> np.ndarray:
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        center_x = self.width // 2
        center_y = self.height // 2
        self.direction = Direction.RIGHT
        self.snake = [
            Point(center_x - offset, center_y)
            for offset in range(self.config.initial_length)
        ]
        self._spawn_food()
        return self.get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            raise RuntimeError("Environment is done. Call reset() before stepping again.")

        action_enum = Action(action)
        previous_distance = self._distance_to_food(self.snake[0], self.food)
        head = self._next_head(action_enum)
        self.steps += 1
        self.steps_since_food += 1

        reward = self.reward_config.step
        apples_eaten = 0

        if self._is_collision(head):
            self.done = True
            reward += self.reward_config.death
            info = self._build_info(apples_eaten)
            return self.get_state(), reward, self.done, info

        self.snake.insert(0, head)

        if head == self.food:
            self.score += 1
            apples_eaten = 1
            self.steps_since_food = 0
            reward += self.reward_config.apple
            self._spawn_food()
        else:
            self.snake.pop()
            new_distance = self._distance_to_food(head, self.food)
            if new_distance < previous_distance:
                reward += self.reward_config.closer_to_food
            elif new_distance > previous_distance:
                reward += self.reward_config.further_from_food

        if self.steps_since_food >= self.max_steps_without_food:
            self.done = True

        info = self._build_info(apples_eaten)
        return self.get_state(), reward, self.done, info

    def get_state(self) -> np.ndarray:
        if self.state_mode == "extended":
            return self._get_extended_state()
        return self._get_basic_state()

    def _get_basic_state(self) -> np.ndarray:
        head = self.snake[0]
        point_left = Point(head.x - 1, head.y)
        point_right = Point(head.x + 1, head.y)
        point_up = Point(head.x, head.y - 1)
        point_down = Point(head.x, head.y + 1)

        dir_left = self.direction == Direction.LEFT
        dir_right = self.direction == Direction.RIGHT
        dir_up = self.direction == Direction.UP
        dir_down = self.direction == Direction.DOWN

        state = np.array(
            [
                (dir_right and self._is_collision(point_right))
                or (dir_left and self._is_collision(point_left))
                or (dir_up and self._is_collision(point_up))
                or (dir_down and self._is_collision(point_down)),
                (dir_up and self._is_collision(point_left))
                or (dir_down and self._is_collision(point_right))
                or (dir_left and self._is_collision(point_down))
                or (dir_right and self._is_collision(point_up)),
                (dir_down and self._is_collision(point_left))
                or (dir_up and self._is_collision(point_right))
                or (dir_right and self._is_collision(point_down))
                or (dir_left and self._is_collision(point_up)),
                dir_left,
                dir_right,
                dir_up,
                dir_down,
                self.food.x < head.x,
                self.food.x > head.x,
                self.food.y < head.y,
                self.food.y > head.y,
            ],
            dtype=np.float32,
        )
        return state

    def _get_extended_state(self) -> np.ndarray:
        base_state = self._get_basic_state()
        forward, left, right = self._relative_vectors()
        state = np.concatenate(
            [
                base_state,
                np.array(
                    [
                        self._normalized_collision_distance(forward),
                        self._normalized_collision_distance(left),
                        self._normalized_collision_distance(right),
                        self._food_in_direction(forward),
                        self._food_in_direction(left),
                        self._food_in_direction(right),
                        self._body_in_direction(forward),
                        self._body_in_direction(left),
                        self._body_in_direction(right),
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        return state.astype(np.float32)

    def _build_info(self, apples_eaten: int) -> dict:
        return {
            "score": self.score,
            "steps": self.steps,
            "apples_eaten": apples_eaten,
            "head": self.snake[0],
            "food": self.food,
        }

    def _next_head(self, action: Action) -> Point:
        turn_map = {
            Action.STRAIGHT: 0,
            Action.TURN_LEFT: -1,
            Action.TURN_RIGHT: 1,
        }
        next_direction = Direction((self.direction + turn_map[action]) % 4)
        self.direction = next_direction

        head = self.snake[0]
        if self.direction == Direction.RIGHT:
            new_head = Point(head.x + 1, head.y)
        elif self.direction == Direction.LEFT:
            new_head = Point(head.x - 1, head.y)
        elif self.direction == Direction.UP:
            new_head = Point(head.x, head.y - 1)
        else:
            new_head = Point(head.x, head.y + 1)

        return new_head

    def _spawn_food(self) -> None:
        occupied = set(self.snake)
        available = [
            Point(x, y)
            for x in range(self.width)
            for y in range(self.height)
            if Point(x, y) not in occupied
        ]
        if not available:
            self.done = True
            self.food = self.snake[0]
            return
        self.food = self.random.choice(available)

    def _is_collision(self, point: Point) -> bool:
        if point.x < 0 or point.x >= self.width or point.y < 0 or point.y >= self.height:
            return True
        body = self.snake[1:]
        return point in body

    @staticmethod
    def _distance_to_food(head: Point, food: Point) -> int:
        return abs(head.x - food.x) + abs(head.y - food.y)

    def _relative_vectors(self) -> tuple[Point, Point, Point]:
        if self.direction == Direction.RIGHT:
            return Point(1, 0), Point(0, -1), Point(0, 1)
        if self.direction == Direction.LEFT:
            return Point(-1, 0), Point(0, 1), Point(0, -1)
        if self.direction == Direction.UP:
            return Point(0, -1), Point(-1, 0), Point(1, 0)
        return Point(0, 1), Point(1, 0), Point(-1, 0)

    def _normalized_collision_distance(self, vector: Point) -> float:
        head = self.snake[0]
        steps = 0
        current = head
        while True:
            current = Point(current.x + vector.x, current.y + vector.y)
            if self._is_collision(current):
                break
            steps += 1
        return steps / max(self.width, self.height)

    def _food_in_direction(self, vector: Point) -> float:
        head = self.snake[0]
        delta = Point(self.food.x - head.x, self.food.y - head.y)
        return float(delta.x * vector.x + delta.y * vector.y > 0)

    def _body_in_direction(self, vector: Point) -> float:
        head = self.snake[0]
        current = head
        body = set(self.snake[1:])
        while True:
            current = Point(current.x + vector.x, current.y + vector.y)
            if current.x < 0 or current.x >= self.width or current.y < 0 or current.y >= self.height:
                return 0.0
            if current in body:
                return 1.0
