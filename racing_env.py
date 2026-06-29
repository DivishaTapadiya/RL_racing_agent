import pygame
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class RacingEnv(gym.Env):

    metadata = {"render_modes": ["human", None], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()

        pygame.init()

        self.render_mode = render_mode

        # Window
        self.WIDTH = 800
        self.HEIGHT = 600

        # Track
        self.TRACK_LEFT = 200
        self.TRACK_RIGHT = 600
        self.TRACK_TOP = 50
        self.TRACK_BOTTOM = 540

        # Car
        self.CAR_W = 30
        self.CAR_H = 40
        self.CAR_SPEED = 5

        # Colours
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (220, 50, 50)
        self.GREEN = (50, 200, 50)
        self.GREY = (180, 180, 180)

        # Gym Spaces
        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=-1000,
            high=1000,
            shape=(5,),
            dtype=np.float32
        )

        # Display
        self.screen = None
        self.clock = None

        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Racing Environment")
            self.clock = pygame.time.Clock()

        # Walls
        self.left_wall = pygame.Rect(
            0,
            0,
            self.TRACK_LEFT,
            self.HEIGHT
        )

        self.right_wall = pygame.Rect(
            self.TRACK_RIGHT,
            0,
            self.WIDTH - self.TRACK_RIGHT,
            self.HEIGHT
        )

        # Finish Line
        self.finish_line = pygame.Rect(
            self.TRACK_LEFT,
            self.TRACK_BOTTOM - 10,
            self.TRACK_RIGHT - self.TRACK_LEFT,
            10
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.car_x = (self.TRACK_LEFT + self.TRACK_RIGHT) / 2 - self.CAR_W / 2
        self.car_y = self.TRACK_TOP + 10

        self.prev_y = self.car_y

        return self.get_state(), {}

    def get_state(self):

        left = self.car_x - self.TRACK_LEFT
        right = self.TRACK_RIGHT - (self.car_x + self.CAR_W)
        top = self.car_y - self.TRACK_TOP
        bottom = self.TRACK_BOTTOM - (self.car_y + self.CAR_H)

        track_center = (self.TRACK_LEFT + self.TRACK_RIGHT) / 2
        car_center = self.car_x + self.CAR_W / 2
        center_offset = car_center - track_center

        return np.array([
            left,
            right,
            top,
            bottom,
            center_offset
        ], dtype=np.float32)

    def get_reward(self):

        delta = self.car_y - self.prev_y

        self.prev_y = self.car_y

        if delta > 0:
            return 1.0

        elif delta < 0:
            return -1.0

        return -0.1

    def step(self, action):

        old_x = self.car_x
        old_y = self.car_y

        if action == 0:
            self.car_x -= self.CAR_SPEED

        elif action == 1:
            self.car_x += self.CAR_SPEED

        elif action == 2:
            self.car_y -= self.CAR_SPEED

        elif action == 3:
            self.car_y += self.CAR_SPEED

        # Keep inside track
        self.car_x = max(
            self.TRACK_LEFT,
            min(self.car_x, self.TRACK_RIGHT - self.CAR_W)
        )

        self.car_y = max(
            self.TRACK_TOP,
            min(self.car_y, self.TRACK_BOTTOM - self.CAR_H)
        )

        car = pygame.Rect(
            self.car_x,
            self.car_y,
            self.CAR_W,
            self.CAR_H
        )

        # Collision with walls
        if car.colliderect(self.left_wall) or car.colliderect(self.right_wall):
            self.car_x = old_x
            self.car_y = old_y

            car = pygame.Rect(
                self.car_x,
                self.car_y,
                self.CAR_W,
                self.CAR_H
            )

        reward = self.get_reward()

        terminated = car.colliderect(self.finish_line)

        truncated = False

        return self.get_state(), reward, terminated, truncated, {}

    def render(self):

        if self.render_mode != "human":
            return

        self.clock.tick(60)

        self.screen.fill(self.GREY)

        pygame.draw.rect(
            self.screen,
            self.BLACK,
            self.left_wall
        )

        pygame.draw.rect(
            self.screen,
            self.BLACK,
            self.right_wall
        )

        pygame.draw.rect(
            self.screen,
            self.WHITE,
            (
                self.TRACK_LEFT,
                self.TRACK_TOP,
                self.TRACK_RIGHT - self.TRACK_LEFT,
                self.TRACK_BOTTOM - self.TRACK_TOP
            )
        )

        pygame.draw.rect(
            self.screen,
            self.GREEN,
            self.finish_line
        )

        pygame.draw.rect(
            self.screen,
            self.RED,
            (
                int(self.car_x),
                int(self.car_y),
                self.CAR_W,
                self.CAR_H
            )
        )

        pygame.display.flip()

    def close(self):
        pygame.quit()