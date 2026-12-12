# How many probe samples does a closed-loop GRPO curriculum need?

Builds on Pant, Fu, and Tonmoy, *When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis on Countdown* (arXiv 2610.39056). Their controller samples training problems from four difficulty buckets (2 to 5 operands). A Gaussian-shaped weighting moves from easy to hard at a pace set by β, with a spread σ. Every 100 optimizer steps it measures greedy accuracy on 100 held-out problems per bucket (a probe) and adjusts β and σ from those accuracies.

Each probe accuracy is an estimate from a sample, so it is noisy. My question: how does that noise affect the controller's decisions, and how few probe samples could it use?

## Setup

- **Controller: the paper's.** The same sampler, per-bucket thresholds, gains, bounds, smoothing, and the spread rule based on how far each easy bucket has fallen from its best probe so far.
- **Learner: a toy, not a language model.** Training a 3B model is out of reach here, so each bucket has a skill level, and accuracy is a logistic function of skill.
  - Skill grows only from GRPO groups that contain both a correct and an incorrect answer. With 4 generations per prompt, that happens with probability 1 − A⁴ − (1 − A)⁴.
  - Harder buckets learn more slowly, training on a bucket helps its neighbors a little, and buckets that are not practiced slowly decay.
  - A small grid search fitted the toy so that the fixed schedule (Fixed E2H-G) ends near the paper's per-bucket accuracies. Fixed E2H-G ends at 71/44/17/6% here, against the paper's 73/41/16/10%.
- **Probes, two ways:**
  - *Fresh samples:* each probe draws m new problems per bucket, from m = 5 to 400, plus an "exact" controller that sees the true accuracies.
  - *Fixed set, as in the paper:* the same 100 problems per bucket at every probe. Each problem has its own difficulty, and at each probe the model solves it if its skill plus some checkpoint-to-checkpoint "churn" beats that difficulty. Churn models answers flipping between checkpoints; I do not know its real size, so I varied it (0 to 2, in logit units).
- **Runs:** 400 runs of 1,600 steps per setting.

**Caveat:** the toy does not reproduce the paper's main comparison. Here plain GRPO with uniform sampling ends highest (43% mean), while the paper found GRPO unstable across seeds (26% ± 22). So the final accuracies below say little about which method wins. The part that carries over is the controller analysis, because it uses the paper's own rules.

## Results

![Probe noise](results/probe_noise.png)

With fresh samples at each probe:

| Probe samples per bucket | Forgetting signal the controller sees | True forgetting | Average spread σ | Final mean accuracy (toy) |
|---|---|---|---|---|
| exact | 0.014 | 0.014 | 0.51 | 33.2% |
| 400 | 0.036 | 0.014 | 0.53 | 33.4% |
| 100 (paper) | 0.066 | 0.013 | 0.55 | 33.8% |
| 25 | 0.132 | 0.011 | 0.60 | 34.5% |
| 5 | 0.303 | 0.009 | 0.67 | 35.4% |
| 100, with a 2-SE margin (mine) | 0.006 | 0.014 | 0.50 | 33.1% |
| 25, with a 2-SE margin (mine) | 0.009 | 0.015 | 0.51 | 33.0% |

With the paper's fixed probe set of 100 problems per bucket:

| Churn between checkpoints | Forgetting signal the controller sees | True forgetting | Average spread σ |
|---|---|---|---|
| none | 0.017 | 0.014 | 0.51 |
| 0.5 | 0.036 | 0.014 | 0.53 |
| 1.0 | 0.047 | 0.014 | 0.53 |
| 2.0 | 0.061 | 0.014 | 0.55 |

What I took from it:

1. **The forgetting signal is biased upward by probe noise.** The spread rule compares each easy bucket's current probe to its best probe so far. The best of several noisy estimates sits above the true accuracy, so the controller sees a drop even when there is none. With fresh samples of 100, the signal was about 5 times the true one (0.066 against 0.013). With the paper's fixed set, the bias depends on how often answers flip between checkpoints: almost none if they never flip, and about 2.5 to 4.5 times the true signal with moderate to heavy flipping. The paper's probe logs would show the real flip rate directly.
2. **The pace decision is much less sensitive.** It compares each probe to fixed thresholds instead of to a running maximum, so its error grows only gradually as samples shrink (an average error of 0.029 in the pace signal at m = 100, and 0.061 at m = 25).
3. **A simple margin removes the bias.** I counted a drop as forgetting only if it exceeded two standard errors of the difference. With fresh samples, that kept the spread within 0.01 of the exact controller even at 25 samples per bucket, a quarter of the paper's probe cost.
4. **In the toy, the noise did not hurt.** The extra spread meant more rehearsal of easy buckets, which happened to help this learner slightly. Whether wider rehearsal helps or hurts a real model is exactly what the toy cannot tell.

On cost: at the paper's settings a probe is 400 greedy generations every 100 steps, against about 6,400 training generations (16 prompts × 4 generations × 100 steps), so probes are around 6% of the generations. The paper measured about 12.6% wall-clock overhead for the closed-loop run.

The questions this leaves, and the ones I would most like to work on with a real model: how often do greedy answers on the probe set flip between checkpoints, does the spread decision change the outcome on Countdown once the noise bias is removed, and can probe cost drop to a quarter without changing the curriculum?

## Limits

- The learner is a toy fitted to four numbers; it is not a model of Llama or of Countdown.
- The churn model for the fixed probe set is a guess at how answers flip between checkpoints; its size is unknown.
- One controller configuration (the paper's); no other curricula.

## How to run

```
pip install numpy matplotlib
python sim.py
```

About 30 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
