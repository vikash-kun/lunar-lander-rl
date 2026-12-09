"""Check the step penalty wrapper by flying the same random episode twice."""

import gymnasium as gym

from lander import config, wrappers

SEED = 42


def play_one_episode(env):
    """Fly with random actions. Return the total reward and the frame count."""
    env.action_space.seed(SEED)                 # same random actions each time
    observation, info = env.reset(seed=SEED)    # same starting position each time

    total_reward = 0.0
    frames = 0
    episode_over = False

    while not episode_over:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        frames += 1
        episode_over = terminated or truncated

    return total_reward, frames


def main():
    plain_env = gym.make(config.ENV_ID)
    wrapped_env = wrappers.StepPenaltyWrapper(gym.make(config.ENV_ID))

    plain_reward, frames = play_one_episode(plain_env)
    wrapped_reward, _ = play_one_episode(wrapped_env)

    print(f"Frames flown:                 {frames}")
    print(f"Reward, plain game:           {plain_reward:.2f}")
    print(f"Reward, with wrapper:         {wrapped_reward:.2f}")
    print(f"Difference:                   {plain_reward - wrapped_reward:.2f}")
    print(f"Expected (frames x penalty):  {frames * config.STEP_PENALTY:.2f}")


if __name__ == "__main__":
    main()