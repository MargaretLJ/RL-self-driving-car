import pygame
import math


class Car:

    def __init__(self, x, y, angle=0):

        self.x = x
        self.y = y

        self.angle = angle

        self.speed = 0

        self.max_speed = 5
        self.acceleration = 0.08
        self.friction = 0.10
        self.turn_speed = 3

        self.width = 40
        self.height = 20

    def update(self):

        keys = pygame.key.get_pressed()

        if keys[pygame.K_UP]:
            self.speed += self.acceleration
        elif keys[pygame.K_DOWN]:
            self.speed -= self.acceleration
        else:
            if self.speed > 0:
                self.speed -= self.friction
                if self.speed < 0:
                    self.speed = 0
            elif self.speed < 0:
                self.speed += self.friction
                if self.speed > 0:
                    self.speed = 0

        self.speed = max(-1.5, min(self.speed, self.max_speed))

        # Steering — fixed increment, not scaled by speed
        # (matches CodeAndAction's approach; avoids the low-speed turning deadlock)
        if abs(self.speed) > 0.1:
            if keys[pygame.K_RIGHT]:
                self.angle -= self.turn_speed
            if keys[pygame.K_LEFT]:
                self.angle += self.turn_speed

        radians = math.radians(self.angle)
        self.x += math.cos(radians) * self.speed
        self.y += math.sin(radians) * self.speed

    def draw(self, screen):

        surface = pygame.Surface(
            (self.width, self.height),
            pygame.SRCALPHA
        )

        pygame.draw.rect(
            surface,
            (255, 0, 0),
            (0, 0, self.width, self.height),
            border_radius=4
        )

        rotated = pygame.transform.rotate(
            surface,
            -self.angle
        )

        rect = rotated.get_rect(
            center=(self.x, self.y)
        )

        screen.blit(rotated, rect)

    def get_ray_distances(self, track, num_rays=5, max_dist=200, spread=180):

        distances = []
        half_spread = spread / 2

        for i in range(num_rays):
            if num_rays == 1:
                offset = 0
            else:
                offset = -half_spread + (spread * i / (num_rays - 1))

            ray_angle = math.radians(self.angle + offset)
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)

            dist = 0
            while dist < max_dist:
                test_x = self.x + dx * dist
                test_y = self.y + dy * dist

                if not track.is_on_track(test_x, test_y):
                    break

                dist += 2

            distances.append(dist)

        return distances