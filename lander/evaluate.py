"""Measure how well a trained agent lands, using the normal game rules."""

import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from lander import config
from lander.envs import REWARD_MODES, make_env

NUMBER_OF_ATTEMPTS = 10
SOLVED_SCORE = 200


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reward",
        default="default",
        choices=REWARD_MODES,
        help="which trained model to test",
    )
    args = parser.parse_args()

    # Always test on the plain game, so our own bonuses cannot flatter the score
    env = make_env("default")
    model = PPO.load(config.model_path(args.reward))

    average_score, spread = evaluate_policy(
        model, env, n_eval_episodes=NUMBER_OF_ATTEMPTS
    )

    print(f"Model: {args.reward}")
    print(f"Average score: {average_score:.1f} (+/- {spread:.1f})")
    if average_score >= SOLVED_SCORE:
        print("Solved.")
    else:
        print("Not solved.")


if __name__ == "__main__":
    main()