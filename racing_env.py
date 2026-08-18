import math
import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces

from track import Track
from car import Car
from checkpoints import Checkpoints, TRACK_CHECKPOINTS


class RacingEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, num_rays=12, render_mode=None):
        super().__init__()

        self.track = Track()
        self.checkpoints = Checkpoints(TRACK_CHECKPOINTS)
        self.num_rays = num_rays
        self.render_mode = render_mode

        self.screen = None
        self.clock = None

        # 9 combined throttle+steer actions
        self.action_space = spaces.Discrete(9)

        self._throttle_map = {0: 0, 1: 1, 2: -1, 3: 1, 4: 1, 5: -1, 6: -1, 7: 0, 8: 0}
        self._steer_map = {0: 0, 1: 0, 2: 0, 3: 1, 4: -1, 5: 1, 6: -1, 7: 1, 8: -1}

        obs_dim = num_rays + 1
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.max_dist = 200
        self.checkpoint_index = 0
        self.steps_since_checkpoint = 0
        self.max_steps_without_progress = 200
        self.max_episode_steps = 5000
        self.current_step = 0

        self.car = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.car = Car(
            self.track.start_pos[0],
            self.track.start_pos[1],
            self.track.start_angle
        )
        self.checkpoint_index = 0
        self.steps_since_checkpoint = 0
        self.current_step = 0

        return self._get_obs(), {}

    def step(self, action):

        action = int(action)
        self.current_step += 1

        throttle = self._throttle_map[action]
        steer = self._steer_map[action]

        # Speed
        if throttle == 1:
            self.car.speed += self.car.acceleration
        elif throttle == -1:
            self.car.speed -= self.car.acceleration
        else:
            if self.car.speed > 0:
                self.car.speed = max(0, self.car.speed - self.car.friction)
            elif self.car.speed < 0:
                self.car.speed = min(0, self.car.speed + self.car.friction)

        self.car.speed = max(-1.5, min(self.car.speed, self.car.max_speed))

        # Steering — fixed increment, no longer scaled by speed
        if abs(self.car.speed) > 0.1 and steer != 0:
            self.car.angle += steer * self.car.turn_speed

        # Move
        radians = math.radians(self.car.angle)
        self.car.x += math.cos(radians) * self.car.speed
        self.car.y += math.sin(radians) * self.car.speed

        # -------------------------
        # Reward logic — flattened magnitudes, no stall penalty
        # -------------------------
        reward = 0.0
        terminated = False
        truncated = False

        on_track = self.track.is_on_track(self.car.x, self.car.y)

        if not on_track:
            reward = -1.0
            terminated = True
        else:
            reward = 0.0  # no per-step survival bonus, matches LIFE_REWARD = 0

            if self.checkpoints.check_reached(
                self.car.x, self.car.y, self.checkpoint_index
            ):
                reward += 1.0
                self.checkpoint_index += 1
                self.steps_since_checkpoint = 0
            else:
                self.steps_since_checkpoint += 1

            if self.steps_since_checkpoint > self.max_steps_without_progress:
                terminated = True  # no extra penalty, just end the episode

        if self.current_step >= self.max_episode_steps:
            truncated = True

        obs = self._get_obs()
        info = {"checkpoint_index": self.checkpoint_index}

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        distances = self.car.get_ray_distances(
            self.track, num_rays=self.num_rays, max_dist=self.max_dist
        )
        norm_distances = [(d / self.max_dist) * 2 - 1 for d in distances]
        norm_speed = self.car.speed / self.car.max_speed

        return np.array(norm_distances + [norm_speed], dtype=np.float32)

    def render(self):
        if self.screen is None and self.render_mode == "human":
            pygame.init()
            self.screen = pygame.display.set_mode(
                (self.track.width, self.track.height)
            )
            self.clock = pygame.time.Clock()

        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()

            self.track.draw(self.screen)
            self.car.draw(self.screen)
            pygame.display.flip()
            self.clock.tick(60)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None