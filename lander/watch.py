"""Watch the trained agent fly the rocket in a window."""

import gymnasium as gym
from stable_baselines3 import PPO

from lander import config

TOTAL_FRAMES = 2000


def main():
    # render_mode="human" opens a window so we can watch
    env = gym.make(config.ENV_ID, render_mode="human")
    model = PPO.load(config.MODEL_PATH)
    observation, info = env.reset()

    for frame in range(TOTAL_FRAMES):
        # Ask the trained agent what to do. deterministic=True means it
        # always picks its best action instead of sometimes exploring
        action, _ = model.predict(observation, deterministic=True)

        observation, reward, terminated, truncated, info = env.step(action)

        # Start a new attempt when this one ends
        episode_over = terminated or truncated
        if episode_over:
            observation, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()