"""Settings shared by every script. Change things here, not in other files."""

ENV_ID = "LunarLander-v3"          # which game to load
MODEL_PATH = "models/ppo_lander"   # where the trained model is saved
VIDEO_FOLDER = "videos"            # where recorded clips go
TOTAL_TIMESTEPS = 1_000_000           # how many frames to train for

# Reward experiments
STEP_PENALTY = 0.05                # points taken away every frame

HOVER_BONUS = 1.0                  # points per frame when upright and slow
MAX_TILT = 0.2                     # "upright" means tilt below this (radians)
MAX_SPEED = 0.3                    # "slow" means both speeds below this