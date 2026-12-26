# Probe noise in a GRPO curriculum

[Pant, Tonmoy and Fu](https://arxiv.org/abs/2610.39056) train a model on easy problems first and then on harder problems. Every 100 steps, a controller tests the model on 100 problems for each difficulty level. The controller uses the scores to set the mix. This simulation measures the effect of noise in those scores.

The controller is the one in the paper. The learner is a toy, not a language model. I adjusted the toy until the fixed schedule ended near the accuracies in the paper.

## The controller sees too much forgetting

The controller compares each score with the best score so far. The best of many noisy scores is usually too high, so the controller reports a loss that did not occur.

| Test problems per level | Forgetting it sees | Real forgetting |
|---|---|---|
| 400 | 0.036 | 0.014 |
| 100 | 0.066 | 0.013 |
| 25 | 0.132 | 0.011 |
| 5 | 0.303 | 0.009 |

The table uses new problems for each test. The paper uses the same 100 problems again, which helps if the answers of the model are stable. If 9 to 25% of the answers change between tests, the controller sees 2.7 to 4.6 times the real forgetting.

## A threshold removes most of the error

I told the controller to ignore a decrease smaller than two standard errors. With that rule, 25 problems for each level gave almost the same mix as perfect scores. The cost of the tests was one quarter of the original cost.

Noise had much less effect on the decision to move to harder problems.

![Probe noise](results/probe_noise.png)

The toy does not reproduce the main result of the paper. Plain GRPO is best in my version and was unstable in theirs. Use these results for the controller only, not to compare training methods. I do not know how frequently a real model changes its answers.

## Run the code

```
pip install numpy matplotlib
python sim.py
```

The run takes approximately 30 seconds on a laptop. The output goes to `results/`.
