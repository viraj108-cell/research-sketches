# bootstrapped-shaping

**Question.** Bootstrapped reward shaping uses the agent's own current value estimate as the shaping potential. Where does its speedup come from, why can the shaping scale go well past the proven range in a gridworld, and does shaping change how much results vary from seed to seed?

**Paper it builds on.** Adamczyk, Makarenko, Tiomkin, Kulkarni, "Bootstrapped Reward Shaping," AAAI 2025 (arXiv 2501.00989). With potential Phi(s) = eta * max_a Q(s, a), exact iteration becomes T Q(s,a) = r(s,a) - eta V(s) + gamma(1 + eta) V(s'). The paper proves this converges for -1 < eta < (1 - gamma)/(1 + gamma), about 0.111 at gamma = 0.8, and in a 7 x 7 gridworld finds the fastest convergence well beyond that.

## Setup

Two 7 x 7 layouts at gamma = 0.8: **maze**, with blocked cells as I read them from the paper's Figure 3 (row 2, columns 0 to 4; row 4, columns 2 to 6; start (1, 1); goal (5, 5)), and **open**, the same grid with no walls. The paper does not give reward or goal details, so these are mine: reward 1 for any action taken in the goal cell, moves into walls keep you in place. Exact iteration treats the goal as continuing (it keeps paying); Q-learning treats it as terminal. My unshaped baseline takes 62 sweeps against about 83 in the paper, likely because of these choices, so this is a qualitative reproduction, not an exact one. 20 random initializations plus a zero initialization per setting; converged means no Q value changes by more than 1e-6, and every converged run was checked against the analytical fixed point Q* - eta/(1 + eta) V*.

## Results

**1. A one-line prediction matches the speedup up to about eta = 0.25.** Holding the greedy policy fixed, errors evolve by M = gamma(1 + eta) P - eta I. A uniform error across all states shrinks by gamma(1 + eta) - eta per sweep, instead of gamma without shaping, and that is the slowest mode near the answer. The prediction from that factor alone:

| eta | -0.3 | 0 | 0.1 | 0.2 | 0.24 | 0.28 |
|---|---|---|---|---|---|---|
| predicted sweeps | 92.1 | 62.3 | 55.9 | 50.6 | 48.7 | 47.0 |
| open grid, measured | 92 | 62.3 | 56 | 51 | 49 | 47.4 |
| maze, measured | 92 | 62.3 | 56 | 51 | 49.9 | 54.8 |

So most of the speedup is faster decay of that mode. The fastest setting with no failures across 20 initializations was eta = 0.28 in the open grid (24% fewer sweeps) and 0.24 in the maze (20% fewer). Beyond that the maze slows down steadily (87 sweeps at 0.4, 641 at 0.55) before failing.

**2. A fixed potential, even the right one, barely helps.** At the same eta, a fixed potential of eta/(1 + eta) V* (which gives the same fixed point as bootstrapping) saved at most 1 to 2 sweeps, with or without noise. A fixed potential only moves the target; the update still shrinks errors by gamma per sweep. Bootstrapping changes the rate itself.

**3. The bound is exact for a two-state cycle, and gridworlds tolerate more because paths to the goal are short.** In a two-state MDP where each state leads to the other, an alternating error (+e, -e) is multiplied by gamma(1 + eta) + eta per sweep. That reaches 1 exactly at the paper's bound, so the bound cannot be improved as a guarantee over all MDPs (right panel).

In the gridworlds, iteration first failed at eta = 0.29 (open, 3 of 20 runs; 85% failing by 0.31) and 0.60 (maze). Even with the optimal policy held fixed and every eigenvalue below 1, the linearized update can amplify an error for a while before it decays: the worst-case amplification is exactly 1 at eta = 0.1, but 6 / 16 at 0.2, 46 / 427 at 0.3 and 450 / 15,851 at 0.4 (open / maze). Each sweep passes error one step further along the path to the goal, so this growth stops once it reaches the goal, after at most 12 steps in the open grid and 18 in the maze. Amplification alone does not predict where iteration fails, though: the maze amplifies more but fails later. In failed open-grid runs, about half the cells had greedy actions pointing at each other in pairs, consistent with the two-state mechanism; in the maze only about 10% did. Whether such cycles start the divergence or follow from it is untested.

**4. Q-learning: a small gain in the typical run; no clear change in spread.** Open grid, start top-left, learning rate 0.5, epsilon 0.1, 1,000 seeds shared across settings (paired), counting the first episode whose greedy policy follows a shortest path:

| eta | mean | median | 99th pct | median env. steps | change in mean vs 0 (95% CI) | change in sd vs 0 (95% CI) |
|---|---|---|---|---|---|---|
| -0.3 | 23.5 | 21 | 115 | 1,400 | -1.4 to +2.3 | -15.0 to +3.0 |
| 0 | 23.1 | 19 | 120 | 1,198 | | |
| 0.1 | 21.7 | 19 | 119 | 1,134 | -3.2 to +0.4 | -13.6 to +2.3 |
| 0.2 | 21.5 | 18 | 115 | 1,099 | -3.5 to +0.5 | -13.6 to +7.8 |
| 0.3 | 20.1 | 18 | 94 | 1,049 | -4.7 to -1.5 | -17.4 to +3.3 |

eta = 0.3 cut the mean by 1.5 to 4.7 episodes and the median number of environment steps by 12%. Every interval for the change in spread includes zero, so these runs do not show whether shaping changes seed-to-seed variability. In the maze, about 36% of runs never found the shortest path within 400 episodes at every eta, so those results are dominated by exploration and I do not draw conclusions from them.

![results](results/shaping.png)

## Limits

- Small deterministic gridworlds with my own reward convention; other rewards, stochastic moves or bigger state spaces could behave differently.
- The amplification measure holds the optimal policy fixed; real iteration changes the greedy policy along the way.
- Tabular Q-learning with fixed hyperparameters; the paper's main results are in deep RL.

## Run

```
python3 sim.py   # about 5 minutes; writes results/summary.json and results/shaping.png
python3 plot.py  # redraws the figure
```
