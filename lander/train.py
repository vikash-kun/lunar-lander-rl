"""Train a PPO agent with a chosen reward mode, then save it."""

import os

from stable_baselines3 import PPO

from lander import config
from lander.cli import parse_args
from lander.envs import make_env


def main():
    args = parse_args("Train a PPO agent with a chosen reward mode.")

    os.makedirs(config.MODEL_FOLDER, exist_ok=True)

    env = make_env(args.reward)
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1)
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS)

    path = config.model_path(args.reward, args.seed)
    model.save(path)
    print("Saved model to", path)


if __name__ == "__main__":
    main()