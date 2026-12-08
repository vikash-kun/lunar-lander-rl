"""Check that all the libraries we need are installed."""

import gymnasium
import moviepy
import stable_baselines3

print("gymnasium version:", gymnasium.__version__)
print("stable-baselines3 version:", stable_baselines3.__version__)
print("setup ok")