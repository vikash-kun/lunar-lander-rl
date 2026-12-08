"""Record video clips of the trained agent landing."""

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

from lander import config

NUMBER_OF_CLIPS = 3


def record_every_episode(episode_number):
    """Tell RecordVideo to save a clip for every attempt."""
    return True


def main():
    # "rgb_array" draws frames in memory so they can be saved as video
    env = gym.make(config.ENV_ID, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=config.VIDEO_FOLDER,
        name_prefix="landing",
        episode_trigger=record_every_episode,
    )
    model = PPO.load(config.MODEL_PATH)

    for _ in range(NUMBER_OF_CLIPS):
        observation, info = env.reset()
        episode_over = False

        while not episode_over:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_over = terminated or truncated

    env.close()


if __name__ == "__main__":
    main()