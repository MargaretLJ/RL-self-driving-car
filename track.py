import pygame


class Track:

    def __init__(self):

        # Visible track
        self.image = pygame.image.load(
            "assets/track.png"
        )

        # Collision mask image
        self.mask_image = pygame.image.load(
            "assets/track_mask.png"
        )

        # Window size
        self.width = self.image.get_width()
        self.height = self.image.get_height()

        # Starting position
        self.start_pos = (510, 85)
        self.start_angle = 0

    def draw(self, screen):

        screen.blit(self.image, (0, 0))

    def is_on_track(self, x, y):

        x = int(x)
        y = int(y)

        # Outside window
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return False

        color = self.mask_image.get_at((x, y))

        # White = road
        return color.r > 200