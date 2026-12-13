"""Settings shared by every script. Change things here, not in other files."""

ENV_ID = "LunarLander-v3"          # which game to load
MODEL_FOLDER = "models"            # every trained model is saved here
LOG_FOLDER = "logs"                # training numbers are saved here
VIDEO_FOLDER = "videos"            # where recorded clips go
TOTAL_TIMESTEPS = 1_000_000        # how many frames to train for


def run_name(reward_mode, seed=None):
    """A short name for one training run, like 'hover_bonus_seed1'."""
    if seed is None:
        return reward_mode
    return f"{reward_mode}_seed{seed}"


def model_path(reward_mode, seed=None):
    """Where the model for this run is saved."""
    return f"{MODEL_FOLDER}/ppo_{run_name(reward_mode, seed)}"


def log_folder(reward_mode, seed=None):
    """Where the training numbers for this run are saved."""
    return f"{LOG_FOLDER}/{run_name(reward_mode, seed)}"


# Reward experiments
STEP_PENALTY = 0.05                # points taken away every frame
HOVER_BONUS = 1.0                  # points per frame when upright and slow
MAX_TILT = 0.2                     # "upright" means tilt below this (radians)
MAX_SPEED = 0.3                    # "slow" means both speeds below this
IMPROVEMENT_BONUS = 1.0            # points for becoming upright and slow