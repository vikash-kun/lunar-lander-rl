"""Wrappers that change the reward the agent gets."""

import gymnasium as gym

from lander import config


class StepPenaltyWrapper(gym.Wrapper):
    """Take a few points away on every frame.

    The built-in reward has no cost for taking too long,
    so this gives the rocket a reason to hurry.
    """

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - config.STEP_PENALTY
        return observation, reward, terminated, truncated, info