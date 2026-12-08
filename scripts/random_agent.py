"""Fly the rocket with random actions to see what the game looks like."""

import gymnasium as gym

# The names of the eight numbers the game gives us every frame
OBSERVATION_NAMES = [
    "x",
    "y",
    "x_speed",
    "y_speed",
    "angle",
    "spin",
    "left_leg",
    "right_leg",
]

TOTAL_FRAMES = 1000
PRINT_EVERY = 50

# render_mode="human" opens a window so we can watch
env = gym.make("LunarLander-v3", render_mode="human")
observation, info = env.reset()

for frame in range(TOTAL_FRAMES):
    # Pick a random action:
    # 0 = do nothing, 1 = left engine, 2 = main engine, 3 = right engine
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    # Every so often, print the eight numbers next to their names
    if frame % PRINT_EVERY == 0:
        readable = {}
        for name, value in zip(OBSERVATION_NAMES, observation):
            readable[name] = round(float(value), 2)
        print(readable)

    # If the rocket crashed or time ran out, start a new attempt
    episode_over = terminated or truncated
    if episode_over:
        observation, info = env.reset()

env.close()