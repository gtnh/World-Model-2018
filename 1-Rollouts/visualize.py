"""Play a merged rollout dataset in a Pygame window."""

import argparse

import numpy as np
import pygame
from torch.utils.data import DataLoader

from dataset import CarRacingDataset


def display_dataset(data_loader, scale=4, fps=60):
    pygame.init()
    window_size = (96 * scale, 96 * scale)
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption("CarRacing rollout dataset")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)

    try:
        for frame, (images, _actions, _rewards, _dones) in enumerate(data_loader):
            image = (images[0, 0].numpy() * 255).astype(np.uint8)
            surface = pygame.image.frombytes(image.tobytes(), image.shape[::-1], "P")
            surface.set_palette([(value, value, value) for value in range(256)])
            screen.blit(pygame.transform.scale(surface, window_size), (0, 0))
            episode, step = divmod(frame, data_loader.dataset.max_steps)
            screen.blit(
                font.render(f"Rollout: {episode}  Step: {step}", True, (255, 255, 255)),
                (10, 10),
            )
            pygame.display.update()
            clock.tick(fps)
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                return
    finally:
        data_loader.dataset.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="car_racing_data_128.h5")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    dataset = CarRacingDataset(args.dataset)
    display_dataset(DataLoader(dataset, batch_size=1, shuffle=False), args.scale, args.fps)


if __name__ == "__main__":
    main()
