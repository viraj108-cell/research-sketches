# Parallel search for an iteration budget

Some training methods need the number of steps before training starts. In the method of [Bin Fu](https://arxiv.org/abs/2607.28902), many processors try budgets that increase, and one of them finds a sufficient budget with little waste. I measured the method in real time and tested processors with different speeds.

Whole-number budgets increased the worst case by 0.74% at most. That occurred only with 16 processors and very small budgets.

## Time on logistic regression with SGD

The times are relative to one run that already has the correct budget.

| Processors | Time to first success | Total work |
|---|---|---|
| 1 | 1.97 | 2.0 |
| 2 | 2.10 | 3.0 |
| 4 | 1.50 | 5.0 |
| 8 | 1.20 | 9.0 |
| 16 | 1.20 | 17.0 |

Two processors were slower than one. On this problem, a small change in the budget changes the result from almost no success to constant success. The exact budgets in the schedule thus have a large effect.

## Processors with different speeds

I calculated a schedule that uses the speed of each processor. Its worst case is the constant in the paper divided by the geometric mean of the speeds. The table shows worst-case ratios for 8 processors. A lower ratio is better.

| Speeds | Paper's schedule | Paper's schedule, slow ones dropped | Mine |
|---|---|---|---|
| All equal | 1.48 | 1.48 | 1.48 |
| One at half speed | 1.95 | 1.54 | 1.54 |
| Two at half speed | 2.56 | 1.61 | 1.61 |
| All different | 2.95 | 2.60 | 2.23 |

If one or two processors are slow, do not use them. The new schedule is better only when all the speeds are different. The guarantee in the paper counts steps, not seconds, so this work extends the theorem and does not test it.

![results](results/budget.png)

I tested one synthetic problem. For more than 2 processors, I simulated the runs from measured step times. I have no proof that my schedule is the best one.

## Run the code

```
pip install numpy matplotlib
python3 budget.py   # about 25 minutes on 2 cores
python3 plot.py
```
