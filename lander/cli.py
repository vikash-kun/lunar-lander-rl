"""Command line options shared by the train, evaluate, watch and record scripts."""

import argparse

from lander.envs import REWARD_MODES


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--reward",
        default="default",
        choices=REWARD_MODES,
        help="which reward rules the model uses",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed of the run (leave it out for the original unseeded run)",
    )
    return parser.parse_args()