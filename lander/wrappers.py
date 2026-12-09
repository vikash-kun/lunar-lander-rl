"""Wrappers that change the reward the agent gets."""

import gymnasium as gym

from lander import config


class StepPenaltyWrapper(gym.Wrapper):
    """Take a few points away on every frame.

    The built-in reward has no cost for taking too long,
    so this gives the rocket a reason to hurry.
    """
def is_upright_and_slow(observation):
    """True when the rocket is nearly level and moving slowly."""
    x, y, x_speed, y_speed, angle, spin, left_leg, right_leg = observation

    upright = abs(angle) < config.MAX_TILT
    slow = abs(x_speed) < config.MAX_SPEED and abs(y_speed) < config.MAX_SPEED
    return upright and slow


class HoverBonusWrapper(gym.Wrapper):
    """Give +1 on every frame the rocket is upright and slow.

    This rule is a trap on purpose: landing ends the attempt and stops
    the points, so hovering in the air can beat landing.
    """

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        if is_upright_and_slow(observation):
            reward = reward + config.HOVER_BONUS

        return observation, reward, terminated, truncated, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - config.STEP_PENALTY
        return observation, reward, terminated, truncated, info
