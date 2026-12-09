# Lunar Lander RL

Training a PPO agent to land a rocket in Gymnasium's LunarLander-v3,
then experimenting with reward shaping.
## Results

Average score over 10 attempts, tested on the plain game with no custom reward.

| Reward mode  | Average score | Notes                          |
|--------------|---------------|--------------------------------|
| default      | (your number) | built-in reward                |
| step_penalty | (your number) | small cost for every frame     |
| hover_bonus  | (your number) | +1 per frame when upright and slow, rocket hovers |
| fixed        | (your number) | pays for improvement, plus a fee per frame |