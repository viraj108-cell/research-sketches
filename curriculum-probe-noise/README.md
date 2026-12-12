# How many probe samples does a closed-loop GRPO curriculum need?

Builds on Pant, Tonmoy, and Fu, *When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis on Countdown* (arXiv 2610.39056). Their controller samples training problems from four difficulty buckets (2 to 5 operands). A Gaussian-shaped weighting moves from easy to hard at a pace set by β, with a spread σ. Every 100 optimizer steps it measures greedy accuracy on 100 held-out problems per bucket (a probe) and adjusts β and σ from those accuracies.

Each probe accuracy is an estimate from a sample, so it is noisy. My question: how does that noise affect the controller's decisions, and how few probe samples could it use?

## Setup

- **Controller: the paper's.** The same sampler, per-bucket thresholds, gains, bounds, smoothing, and the spread rule based on how far each easy bucket has fallen from its best probe so far.
- **Learner: a toy, not a language model.** It also treats the accuracy that drives training (sampled generations) and the probe accuracy (greedy decoding) as the same number, which they are not. Training a 3B model is out of reach here, so each bucket has a skill level, and accuracy is a logistic function of skill.
  - Skill grows only from GRPO groups that contain both a correct and an incorrect answer. With 4 generations per prompt, that happens with probability 1 − A⁴ − (1 − A)⁴.
  - Harder buckets learn more slowly, training on a bucket helps its neighbors a little, and buckets that are not practiced slowly decay.
  - A small grid search fitted the toy so that the fixed schedule (Fixed E2H-G) ends near the paper's per-bucket accuracies. Fixed E2H-G ends at 71/44/17/6% here, against the paper's 73/41/16/10%.
- **Probes, two ways:**
  - *Fresh samples:* each probe draws m new problems per bucket, from m = 5 to 400, plus an "exact" controller that sees the true accuracies.
  - *Fixed set, as in the paper:* the same 100 problems per bucket at every probe. Each problem's chance of being solved averages to the bucket's true accuracy, and a persistence setting controls how often answers on the same problem flip from one probe to the next even when skill has not changed. I do not know the real flip rate, so I varied it.
- **Runs:** 400 runs of 1,600 steps per setting.

**Caveat:** the toy does not reproduce the paper's main comparison. Here plain GRPO with uniform sampling ends highest (43% mean), while the paper found GRPO unstable across seeds (26% ± 22). So the final accuracies below say little about which method wins. The controller's equations carry over; how sensitive it is in numbers may not.

## Results

![Probe noise](results/probe_noise.png)

With fresh samples at each probe (hypothetical; the paper uses a fixed set):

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

| Answers that flip between probes | Forgetting signal the controller sees | True forgetting | Average spread σ |
|---|---|---|---|
| 1% | 0.017 | 0.014 | 0.51 |
| 9% | 0.038 | 0.014 | 0.53 |
| 17% | 0.051 | 0.014 | 0.54 |
| 25% | 0.061 | 0.013 | 0.55 |

What I took from it:

1. **The forgetting signal is biased upward by probe noise.** The spread rule compares each easy bucket's current probe to its best probe so far. The best of several noisy estimates sits above the true accuracy, so the controller sees a drop even when there is none. With fresh samples of 100, the signal was about 5 times the true one (0.066 against 0.013). With the paper's fixed set, the bias depends on how often answers on the same problems flip between probes: little if they rarely flip, and 2.7 to 4.6 times the true signal if 9 to 25% of answers flip. Per-example probe outcomes would let one estimate the real flip rate.
2. **The pace decision is much less sensitive.** It compares each probe to fixed thresholds instead of to a running maximum, so its error grows only gradually as samples shrink (an average error of 0.029 in the pace signal at m = 100, and 0.061 at m = 25).
3. **A heuristic margin reduces the inflation.** I counted a drop as forgetting only if it exceeded two standard errors of the difference (a rule of thumb, not a calibrated test, since the best-so-far value is itself a selected maximum). With fresh samples, the average spread then stayed within 0.01 of the exact controller even at 25 samples per bucket, a quarter of the paper's probe cost. Matching average spread does not by itself show that the whole curriculum matches.
4. **In the toy, the noise did not hurt.** The extra spread meant more rehearsal of easy buckets, which happened to help this learner slightly. Whether wider rehearsal helps or hurts a real model is exactly what the toy cannot tell.

On cost: at the paper's settings a probe is 400 greedy generations every 100 steps, against about 6,400 training generations (16 prompts × 4 generations × 100 steps), so probes are around 6% of the generations. In one representative run, the paper reports the closed-loop method taking about 12.6% longer than Fixed E2H-G.

The questions this leaves, and the ones I would most like to work on with a real model: how often greedy answers on the probe set flip between checkpoints, does the spread decision change the outcome on Countdown once the noise bias is removed, and can probe cost drop to a quarter without changing the curriculum?

## Limits

- The learner is a toy fitted to four numbers; it is not a model of Llama or of Countdown.
- The flip model for the fixed probe set is a simple stand-in; the real flip rate is unknown.
- Distances from the exact controller include ordinary run-to-run training variation, not only probe noise.
- One controller configuration (the paper's); no other curricula.

## How to run

```
pip install numpy matplotlib
python sim.py
```

About 30 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
