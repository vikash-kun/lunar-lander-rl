"""Plot training curves: the reward the agent trained on vs its plain-game score."""

import argparse
import csv
import os

import matplotlib.pyplot as plt

from lander import config

RESULTS_FOLDER = "results"
SOLVED_SCORE = 200


def read_column(csv_path, column):
    """Return the training steps and the values of one CSV column."""
    steps = []
    values = []
    with open(csv_path, newline="") as file:
        for row in csv.DictReader(file):
            # Many cells are empty, because each number is logged at different times
            if row.get(column) and row.get("time/total_timesteps"):
                steps.append(float(row["time/total_timesteps"]))
                values.append(float(row[column]))
    return steps, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run names, like hover_bonus_seed1")
    args = parser.parse_args()

    figure, axes = plt.subplots(
        1, len(args.runs), figsize=(5 * len(args.runs), 4), squeeze=False
    )

    for axis, run in zip(axes[0], args.runs):
        csv_path = f"{config.LOG_FOLDER}/{run}/progress.csv"
        train_steps, train_scores = read_column(csv_path, "rollout/ep_rew_mean")
        plain_steps, plain_scores = read_column(csv_path, "eval/mean_reward")

        axis.plot(train_steps, train_scores, label="training reward (custom rules)")
        axis.plot(plain_steps, plain_scores, label="plain game score")
        axis.axhline(SOLVED_SCORE, color="gray", linestyle="--", label="solved (200)")
        axis.set_title(run)
        axis.set_xlabel("training steps")
        axis.set_ylabel("score")
        axis.legend()

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    figure.tight_layout()
    output_path = f"{RESULTS_FOLDER}/training_curves.png"
    figure.savefig(output_path)
    print("Saved", output_path)


if __name__ == "__main__":
    main()