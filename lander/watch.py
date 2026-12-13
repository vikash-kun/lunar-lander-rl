"""Watch a trained agent fly the rocket in a window."""

from stable_baselines3 import PPO

from lander import config
from lander.cli import parse_args
from lander.envs import make_env

TOTAL_FRAMES = 2000


def main():
    args = parse_args("Watch a trained model fly.")

    env = make_env("default", render_mode="human")
    model = PPO.load(config.model_path(args.reward, args.seed))
    observation, info = env.reset()

    for frame in range(TOTAL_FRAMES):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)

        episode_over = terminated or truncated
        if episode_over:
            observation, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()