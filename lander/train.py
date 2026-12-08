"""Train a PPO agent to land the rocket, then save it."""

import os

import gymnasium as gym
from stable_baselines3 import PPO

from lander import config


def main():
    # Make sure the folder for the saved model exists
    os.makedirs("models", exist_ok=True)

    # Load the game
    env = gym.make(config.ENV_ID)

    # Create the agent. "MlpPolicy" is the standard small neural network
    model = PPO("MlpPolicy", env, verbose=1)

    # Train: the agent plays, gets scored, and adjusts its weights
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS)

    # Save the trained agent to a file
    model.save(config.MODEL_PATH)
    print("Saved model to", config.MODEL_PATH)


if __name__ == "__main__":
    main()