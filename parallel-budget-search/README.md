# Guessing an iteration budget with parallel processors

Some training methods need the number of steps fixed in advance. [Bin Fu](https://arxiv.org/abs/2607.28902) gets around that by having several processors try growing budgets, so one of them hits a good budget without much waste. I checked how this looks in real running time, and what to do when the processors aren't equally fast.

## What I found

Rounding budgets to whole numbers barely matters. The worst case went up by 0.74%, and only with 16 processors and tiny budgets.

I tried it on logistic regression with SGD. Time is relative to one run that already knew the right budget:

| Processors | Time to first success | Total work |
|---|---|---|
| 1 | 1.97 | 2.0 |
| 2 | 2.10 | 3.0 |
| 4 | 1.50 | 5.0 |
| 8 | 1.20 | 9.0 |
| 16 | 1.20 | 17.0 |

Two processors were slower than one here. This problem goes from almost never working to always working over a small range of budgets, so it matters a lot which budgets happen to get tried.

For uneven speeds I worked out a schedule that takes speed into account. Its worst case is the paper's constant divided by the geometric mean of the speeds. These are worst-case ratios for 8 processors, lower is better:

| Speeds | Paper's schedule | Paper's schedule, slow ones dropped | Mine |
|---|---|---|---|
| All equal | 1.48 | 1.48 | 1.48 |
| One at half speed | 1.95 | 1.54 | 1.54 |
| Two at half speed | 2.56 | 1.61 | 1.61 |
| All different | 2.95 | 2.60 | 2.23 |

If one or two are slow, just drop them. The new schedule only helps when all the speeds differ. The paper's guarantee counts steps, not seconds, so this is an extension and not a test of the theorem.

![results](results/budget.png)

## Limits

It's one synthetic problem. Runs with more than 2 processors are simulated from measured step times. I haven't proved my schedule is the best possible.

## Run it

```
pip install numpy matplotlib
python3 budget.py   # about 25 minutes on 2 cores
python3 plot.py
```
