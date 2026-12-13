# parallel-budget-search

**Question.** A parallel framework guarantees that some processor reaches a good iteration budget within a bounded multiple of the work. How does that guarantee look in running time, with integer budgets and a real stochastic gradient workload, and what should the schedule be when processors run at different speeds?

**Paper it builds on.** Bin Fu, "Adaptivity via a Parallel Architecture for Stochastic Gradient Methods" (arXiv 2607.28902). A static method GD(x0, T) needs its iteration budget T fixed in advance. With p processors, processor j runs stages i = 0, 1, 2, ... with budgets T_{j,i} = b^(ip + j) T0, where b = (p + 1)^(1/p), restarting from x0 at each stage. For every T >= T0, some processor reaches a stage with budget at least T while its cumulative work stays below alpha_p T, where alpha_p = (1 + 1/p)(1 + p)^(1/p) (4 for p = 1, 1.48 for p = 8, 1.27 for p = 16). This sketch tests the scheduling framework with an illustrative workload; it does not reproduce the paper's arithmetically simple SGD (step sizes with power-of-two denominators) or its stationarity analysis.

## What I built

`budget.py`, in three parts.

1. **The guarantee with integer budgets.** Each budget is rounded up exactly with integer arithmetic (the smallest n with n^p >= T0^p (p + 1)^(ip + j)). The worst case is computed over every integer target up to 10^6 through its breakpoints: between two consecutive stage budgets the time to cover T is constant while T grows, so the worst target in each gap is one more than a stage budget.
2. **A real run.** A static SGD on logistic regression (one synthetic dataset, 4,000 points, 50 features, batch 8, step size 1/sqrt(T), averaged iterate) with a target loss taken from a pilot sweep (the 25th percentile of single-run losses). The framework runs for real on 2 worker processes that stop at the first success, and is simulated for 1 to 16 processors with measured per-iteration times and real SGD outcomes for every (processor, stage), each with its own random seed.
3. **Unequal speeds.** For 8 processors where one or two run at half speed, or speeds vary (lognormal, sd 0.3), I compute the worst case of: time until some processor finishes a stage with budget at least T, divided by the time the fastest processor would need to run exactly T. All strategies are evaluated on the same range (T up to 10^5).

## A speed-aware schedule

Keep k processors with speeds s_j (fastest = 1). Each processor's budgets grow by q = k + 1 per stage, so finishing a stage of budget B takes about c B / s_j, with c = q / (q - 1). For a target ratio R, that stage covers the targets T between c B / (R s_j) and B, an interval of width log(R s_j / c) on a log scale. The k processors cover every target once these intervals tile one period of width log q, which gives

R = alpha_k / (s_1 s_2 ... s_k)^(1/k),

the paper's alpha_k divided by the geometric mean speed; with equal speeds it gives alpha_k back. Each interval width must be nonnegative, so processors that are too slow are left out, and the offsets come from placing the intervals end to end. I keep the k fastest processors for the best k. This derivation is for the unrounded geometric model, and I have not shown it is optimal over all possible schedules.

## Results

**1. Rounding up barely changes the guarantee, except at the smallest targets.** With T0 = 10, integer budgets exceeded alpha_p by at most 0.001% for every p tested (1 to 16). With T0 = 1, the excess was at most 0.025% for p up to 8, but reached 0.74% for p = 16 at T = 18, where rounding up the first few tiny budgets matters most.

**2. Running time.** A single run's success curve is sharp: 2.5% of runs met the target at T = 22,000, 75% at 26,000, and 100% from 30,000. T50 = 26,000 is the smallest tested budget that succeeded at least half the time.

| Processors | Time to first success / one run of T50 | Total work / budget that succeeded |
|---|---|---|
| 1 | 1.97 | 2.0 |
| 2 | 2.10 | 3.0 |
| 4 | 1.50 | 5.0 |
| 8 | 1.20 | 9.0 |
| 16 | 1.20 | 17.0 |

Two processors were slower than one here, because the success curve is so sharp that which budgets happen to land just above 26,000 matters more than how many processors there are. From 4 processors on, time to success fell, but restart overhead never disappears at finite p. Total work was close to (p + 1) times the successful budget, since every processor keeps working until one succeeds. Because the success curve is so sharp, the same stage succeeded in all 12 simulated seeds for most p, so these numbers have almost no spread; a smoother curve would give a different picture. The real 2-process run reached its first success after 0.54 s (an earlier run on a busier machine took 1.13 s), and both workers had stopped by 0.99 s.

**3. Unequal speeds.** The paper's guarantee is about iteration counts; measuring it in wall-clock time with unequal processors is my extension, not a test of the theorem.

| Speeds (8 processors) | Paper's schedule, all 8 | Offsets by random search | Paper's schedule on the k fastest | Speed-aware schedule |
|---|---|---|---|---|
| All equal | 1.48 | 1.48 | 1.48 | 1.48 |
| One at half speed | 1.95 | 1.62 | 1.54 (7 kept) | 1.54 (7 kept) |
| Two at half speed | 2.56 | 1.72 | 1.61 (6 kept) | 1.61 (6 kept) |
| Varied (lognormal, sd 0.3) | 2.95 | 2.33 | 2.60 (5 kept) | **2.23** (7 kept) |

For the speed-aware schedule, the formula's prediction matched the measured worst case to three decimals in every case (for example 2.231 for the varied speeds). With one or two half-speed processors, the formula says to drop them, which is what simply leaving them out does. With varied speeds, there is no clean set of processors to drop: the best subset under the paper's schedule reached only 2.60, random search 2.33, while the speed-aware schedule reached 2.23 using 7 of the 8 processors, 24% below the original schedule. The formula also explains when to drop a processor: when it is too slow for its interval to have positive width.

![results](results/budget.png)

## Limits

- One problem (logistic regression on synthetic data) with a sharp success curve; the target loss was chosen from a pilot sweep.
- Processor speeds are fixed per run; real machines vary over time.
- The real measurement uses 2 cores; larger p is simulated from measured per-iteration times.
- The speed-aware schedule is derived for unrounded budgets and evaluated numerically on a finite range; I have not proved it optimal.

## Run

```
pip install numpy matplotlib
python3 budget.py   # about 25 minutes on 2 cores
python3 plot.py
```
