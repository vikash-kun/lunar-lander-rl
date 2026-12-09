"""Watch a trained agent fly the rocket in a window."""

import argparse

from stable_baselines3 import PPO

from lander import config
from lander.envs import REWARD_MODES, make_env

TOTAL_FRAMES = 2000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reward",
        default="default",
        choices=REWARD_MODES,
        help="which trained model to watch",
    )
    args = parser.parse_args()

    env = make_env("default", render_mode="human")
    model = PPO.load(config.model_path(args.reward))
    observation, info = env.reset()

    for frame in range(TOTAL_FRAMES):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)

        episode_over = terminated or truncated
        if episode_over:
            observation, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()