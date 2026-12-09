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
class ImprovementBonusWrapper(gym.Wrapper):
    """Pay for getting better, not for staying somewhere nice.

    The rocket gets +1 when it becomes upright and slow, and -1 when it
    loses that. Staying in the same state earns nothing, so hovering does
    not pay. A small fee on every frame also makes waiting cost something.
    """

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.was_nice = is_upright_and_slow(observation)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        is_nice = is_upright_and_slow(observation)
        change = float(is_nice) - float(self.was_nice)   # +1, 0 or -1
        self.was_nice = is_nice

        reward = reward + config.IMPROVEMENT_BONUS * change
        reward = reward - config.STEP_PENALTY            # the fee for every frame

        return observation, reward, terminated, truncated, info    