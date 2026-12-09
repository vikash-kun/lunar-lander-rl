"""Build the Lunar Lander game, with or without our own reward rules."""

import gymnasium as gym

from lander import config, wrappers

# Each reward mode points to the wrapper class that adds its rules.
# None means "use the built-in reward as it is".
REWARD_WRAPPERS = {
    "default": None,
    "step_penalty": wrappers.StepPenaltyWrapper,
    "hover_bonus": wrappers.HoverBonusWrapper,
    "fixed": wrappers.ImprovementBonusWrapper,
}

REWARD_MODES = list(REWARD_WRAPPERS)


def make_env(reward_mode="default", render_mode=None):
    """Create the game and wrap it if the reward mode needs a wrapper."""
    env = gym.make(config.ENV_ID, render_mode=render_mode)

    wrapper_class = REWARD_WRAPPERS[reward_mode]
    if wrapper_class is not None:
        env = wrapper_class(env)

    return env