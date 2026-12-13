"""Train a PPO agent with a chosen reward mode, then save it."""

import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from lander import config
from lander.cli import parse_args
from lander.envs import make_env

CHECK_EVERY_STEPS = 20_000
CHECK_ATTEMPTS = 5


def main():
    args = parse_args("Train a PPO agent with a chosen reward mode.")

    os.makedirs(config.MODEL_FOLDER, exist_ok=True)

    env = make_env(args.reward)
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1)

    # Save the training numbers to a CSV file so we can plot them later
    log_path = config.log_folder(args.reward, args.seed)
    model.set_logger(configure(log_path, ["stdout", "csv"]))

    # Every so often, fly the agent on the plain game with no custom rules.
    # That is the score that really matters, and it goes into the same CSV
    plain_env = Monitor(make_env("default"))
    plain_score_check = EvalCallback(
        plain_env,
        eval_freq=CHECK_EVERY_STEPS,
        n_eval_episodes=CHECK_ATTEMPTS,
        deterministic=True,
    )

    model.learn(total_timesteps=config.TOTAL_TIMESTEPS, callback=plain_score_check)

    path = config.model_path(args.reward, args.seed)
    model.save(path)
    print("Saved model to", path)


if __name__ == "__main__":
    main()