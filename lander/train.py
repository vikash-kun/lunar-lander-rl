"""Train a PPO agent with a chosen reward mode, then save it."""

import argparse
import os

from stable_baselines3 import PPO

from lander import config
from lander.envs import REWARD_MODES, make_env


def main():
    # Lets us choose the reward mode when we run the script
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reward",
        default="default",
        choices=REWARD_MODES,
        help="which reward rules to train with",
    )
    args = parser.parse_args()

    os.makedirs(config.MODEL_FOLDER, exist_ok=True)

    env = make_env(args.reward)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS)

    path = config.model_path(args.reward)
    model.save(path)
    print("Saved model to", path)


if __name__ == "__main__":
    main()