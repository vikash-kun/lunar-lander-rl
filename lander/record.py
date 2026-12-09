"""Record video clips of a trained agent flying."""

import argparse

from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

from lander import config
from lander.envs import REWARD_MODES, make_env

NUMBER_OF_CLIPS = 3


def record_every_episode(episode_number):
    """Tell RecordVideo to save a clip for every attempt."""
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reward",
        default="default",
        choices=REWARD_MODES,
        help="which trained model to record",
    )
    args = parser.parse_args()

    env = make_env("default", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=config.VIDEO_FOLDER,
        name_prefix=args.reward,          # clips are named after the reward mode
        episode_trigger=record_every_episode,
    )
    model = PPO.load(config.model_path(args.reward))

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