"""Preview CarRacing's raw and preprocessed observations."""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from rollout_data import resize_obs


def main():
    env = gym.make("CarRacing-v3", render_mode="rgb_array")
    try:
        observation, _ = env.reset()
        for _ in range(70):
            observation, _reward, terminated, truncated, _info = env.step(
                np.array([0, 1, 0])
            )
            if terminated or truncated:
                observation, _ = env.reset()
        processed = resize_obs(observation)
    finally:
        env.close()

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(observation)
    axes[0].set_title("Environment observation (96×96)")
    axes[1].imshow(processed, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Cropped grayscale (96×96)")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
