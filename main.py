import pygame
from track import Track
from car import Car

pygame.init()

track = Track()

screen = pygame.display.set_mode(
    (track.width, track.height)
)

clock = pygame.time.Clock()

car = Car(
    track.start_pos[0],
    track.start_pos[1],
    track.start_angle
)

frame_count = 0

running = True

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    car.update()

    

    track.draw(screen)
    car.draw(screen)

    pygame.display.flip()

    clock.tick(60)

pygame.quit()