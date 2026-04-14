from __future__ import annotations

import argparse
import time

import pygame

from snake_ai.env import SnakeEnv
from snake_ai.evaluate import build_agent_from_checkpoint


BACKGROUND = (24, 24, 32)
GRID = (42, 42, 56)
SNAKE = (46, 204, 113)
HEAD = (26, 188, 156)
FOOD = (231, 76, 60)
TEXT = (245, 245, 245)


def draw_scene(screen, env: SnakeEnv, cell_size: int, margin: int, font) -> None:
    screen.fill(BACKGROUND)
    width_px = env.width * cell_size
    height_px = env.height * cell_size

    for x in range(env.width):
        for y in range(env.height):
            rect = pygame.Rect(
                margin + x * cell_size,
                margin + y * cell_size,
                cell_size,
                cell_size,
            )
            pygame.draw.rect(screen, GRID, rect, width=1)

    for index, segment in enumerate(env.snake):
        rect = pygame.Rect(
            margin + segment.x * cell_size,
            margin + segment.y * cell_size,
            cell_size,
            cell_size,
        )
        pygame.draw.rect(screen, HEAD if index == 0 else SNAKE, rect)

    food_rect = pygame.Rect(
        margin + env.food.x * cell_size,
        margin + env.food.y * cell_size,
        cell_size,
        cell_size,
    )
    pygame.draw.rect(screen, FOOD, food_rect)

    score_text = font.render(f"Score: {env.score}  Steps: {env.steps}", True, TEXT)
    screen.blit(score_text, (margin, margin + height_px + 10))
    pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play back a trained Snake model.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    agent, settings = build_agent_from_checkpoint(args.checkpoint, args.config)
    pygame.init()
    pygame.display.set_caption("Snake RL Playback")
    font = pygame.font.SysFont("consolas", 20)

    cell_size = settings.render.cell_size
    margin = settings.render.margin
    width_px = settings.environment.width * cell_size + margin * 2
    height_px = settings.environment.height * cell_size + margin * 2 + 40
    screen = pygame.display.set_mode((width_px, height_px))
    clock = pygame.time.Clock()

    for episode_idx in range(args.episodes):
        env = SnakeEnv(
            settings.environment,
            settings.reward,
            seed=settings.seed + 20_000 + episode_idx,
        )
        state = env.reset()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            action = agent.select_action(state, epsilon=0.0)
            next_state, _, done, _ = env.step(action)
            state = next_state
            draw_scene(screen, env, cell_size, margin, font)
            clock.tick(settings.render.fps)

        time.sleep(0.75)

    pygame.quit()


if __name__ == "__main__":
    main()
