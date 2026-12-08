"""Measure how well the trained agent lands."""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from lander import config

NUMBER_OF_ATTEMPTS = 10
SOLVED_SCORE = 200


def main():
    env = gym.make(config.ENV_ID)
    model = PPO.load(config.MODEL_PATH)

    # Fly the rocket several times and average the scores
    average_score, spread = evaluate_policy(
        model, env, n_eval_episodes=NUMBER_OF_ATTEMPTS
    )

    print(f"Average score: {average_score:.1f} (+/- {spread:.1f})")
    if average_score >= SOLVED_SCORE:
        print("Solved.")
    else:
        print("Not solved yet. Try training for longer.")


if __name__ == "__main__":
    main()