# Convergence speed of bootstrapped reward shaping

[Adamczyk et al.](https://arxiv.org/abs/2501.00989) (AAAI 2025) shape the reward with the current value estimate of the agent, multiplied by a number, eta. They prove convergence up to approximately eta = 0.111. In their gridworld, much larger values also work.

I used two 7 x 7 grids, one open and one a maze, with gamma = 0.8. The paper does not give all its reward details, so I selected my own. My baseline takes 62 sweeps and theirs takes approximately 83. Do not compare the two sets of numbers directly.

## One formula predicts the sweep count

Without shaping, the slowest error decreases by a factor of gamma in each sweep. With shaping, the factor is gamma(1 + eta) - eta. This formula agrees with the measured sweep count up to approximately eta = 0.25.

| eta | 0 | 0.1 | 0.2 | 0.24 | 0.28 |
|---|---|---|---|---|---|
| predicted sweeps | 62.3 | 55.9 | 50.6 | 48.7 | 47.0 |
| open grid | 62.3 | 56 | 51 | 49 | 47.4 |
| maze | 62.3 | 56 | 51 | 49.9 | 54.8 |

A fixed potential saved 2 sweeps at most, even when the potential was correct. The speed comes from a potential that changes while the agent learns.

## Values above the proven limit

The proven limit is tight for a two-state loop. The open grid failed first at eta = 0.29 and the maze at eta = 0.60. I think the grids permit larger values because an error stops when it reaches the goal. The goal is 18 steps away at most.

With Q-learning on the open grid, eta = 0.3 saved 1.5 to 4.7 episodes of approximately 23. The data did not show if eta changes the variation between seeds.

![results](results/shaping.png)

The grids are small, have no randomness, and use my rewards. The main results of the paper are in deep RL, which I did not test.

## Run the code

```
python3 sim.py   # about 5 minutes; writes results/summary.json and results/shaping.png
python3 plot.py  # redraws the figure
```
