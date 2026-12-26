# Why does bootstrapped reward shaping speed things up?

[Adamczyk et al.](https://arxiv.org/abs/2501.00989) (AAAI 2025) shape rewards using the agent's own current value estimate, scaled by a number called eta. They prove it converges up to about eta = 0.111, but in their gridworld much larger values work better. I wanted to see where the speedup comes from and why it survives past the proven limit.

I used two 7 x 7 grids, one open and one a maze, with gamma = 0.8. The paper doesn't give its reward details, so I picked my own. My baseline takes 62 sweeps and theirs takes about 83, so don't expect the numbers to match.

## What I found

Most of the speedup has a simple cause. Without shaping, the slowest error shrinks by gamma each sweep. With shaping it shrinks by gamma(1 + eta) - eta. That one formula predicts the sweep count almost exactly up to about eta = 0.25.

| eta | 0 | 0.1 | 0.2 | 0.24 | 0.28 |
|---|---|---|---|---|---|
| predicted sweeps | 62.3 | 55.9 | 50.6 | 48.7 | 47.0 |
| open grid | 62.3 | 56 | 51 | 49 | 47.4 |
| maze | 62.3 | 56 | 51 | 49.9 | 54.8 |

A fixed potential barely helps, even the correct one. It saved 1 or 2 sweeps at most. The gain comes from the potential changing as the agent learns.

The proven limit is tight for a two-state loop. The grids can go past it, I think because errors only grow until they reach the goal, and the goal is at most 18 steps away. The open grid started failing at eta = 0.29 and the maze at 0.60.

With Q-learning on the open grid, eta = 0.3 saved 1.5 to 4.7 episodes on average out of about 23. I couldn't tell whether it changes how much runs vary from seed to seed.

![results](results/shaping.png)

## Limits

These are small grids with no randomness and rewards I chose. The paper's main results are in deep RL, which I didn't test.

## Run it

```
python3 sim.py   # about 5 minutes; writes results/summary.json and results/shaping.png
python3 plot.py  # redraws the figure
```
