"""Compare every trained model on the plain game, with no custom reward."""

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from lander import config
from lander.envs import make_env

NUMBER_OF_ATTEMPTS = 10
SOLVED_SCORE = 200


def main():
    model_files = sorted(Path(config.MODEL_FOLDER).glob("ppo_*.zip"))
    if not model_files:
        print("No models found in", config.MODEL_FOLDER)
        return

    # Always the plain game, so no custom bonus can flatter a score
    env = Monitor(make_env("default"))

    print(f"{'model':<24}{'average score':>15}{'solved':>10}")
    for model_file in model_files:
        name = model_file.stem.replace("ppo_", "", 1)
        model = PPO.load(model_file)

        average_score, spread = evaluate_policy(
            model, env, n_eval_episodes=NUMBER_OF_ATTEMPTS
        )

        solved = "yes" if average_score >= SOLVED_SCORE else "no"
        print(f"{name:<24}{average_score:>15.1f}{solved:>10}")


if __name__ == "__main__":
    main()