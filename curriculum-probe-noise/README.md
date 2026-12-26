# How many test problems does a GRPO curriculum need?

[Pant, Tonmoy and Fu](https://arxiv.org/abs/2610.39056) train a model on easy problems first and move to harder ones. Every 100 steps they test it on 100 held-out problems per difficulty level and adjust the mix from the scores. Those scores are noisy. I wanted to know how much the noise throws off the controller, and whether fewer test problems would do.

I used the paper's controller, but the learner is a toy, not a language model. I tuned it so the fixed schedule ends near the paper's accuracies.

## What I found

The controller thinks the model is forgetting when it isn't. It compares each score to the best score so far, and the best of several noisy scores is usually a lucky one.

| Test problems per level | Forgetting it sees | Real forgetting |
|---|---|---|
| 400 | 0.036 | 0.014 |
| 100 | 0.066 | 0.013 |
| 25 | 0.132 | 0.011 |
| 5 | 0.303 | 0.009 |

This table uses new problems each time. The paper reuses the same 100, which helps if the model's answers to them stay stable. If 9 to 25% of answers flip between tests, the controller still sees 2.7 to 4.6 times the real forgetting.

There's an easy fix that worked here: ignore any drop smaller than two standard errors. With that rule, even 25 problems per level gave almost the same easy/hard mix as perfect scores, at a quarter of the testing cost.

The decision about when to move to harder problems was much less affected.

![Probe noise](results/probe_noise.png)

## Limits

The toy doesn't reproduce the paper's main result. In my version plain GRPO wins, and in the paper it was unstable. So this says something about the controller, not about which training method is better. I also don't know how often a real model's answers flip.

## Run it

```
pip install numpy matplotlib
python sim.py
```

About 30 seconds on a laptop. Output goes to `results/`.
