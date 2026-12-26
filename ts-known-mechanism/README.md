# Does the most accurate forecaster understand the cause?

[Li Zhang](https://arxiv.org/abs/2503.14869) argues that a low forecasting error doesn't mean a model learned the right thing. I tested that on fake server data, where I know the true cause because I wrote it.

Server load depends on incoming requests. I added a fan speed signal that causes nothing. In one version its log is shifted, so it leaks the next load value. In the other it only follows the current load. Then I doubled the requests for an hour and asked each model what would happen.

## What I found

With the leaky fan, the most accurate models gave the worst answers:

| Leaky fan | Normal error | Error after the fan changes | Predicted extra load (true: 106) |
|---|---|---|---|
| Ridge, real causes only | 3.99 | 3.99 | 106 |
| Trees, real causes only | 4.37 | 4.37 | 88 |
| Ridge, with fan | 3.41 | 14.8 | 70 |
| Trees, with fan | 3.77 | 23.1 | 38 |

Without the leak, the problem mostly went away:

| Fan without the leak | Normal error | Error after the fan changes | Predicted extra load (true: 106) |
|---|---|---|---|
| Ridge, with fan | 3.99 | 4.09 | 105 |
| Trees, with fan | 4.38 | 4.54 | 82 |

So a misleading signal only hurt when it told the model something the real causes didn't. This shows what a leak can do. It doesn't show that accurate models are usually wrong.

The tree models guessed low either way, probably because trees go flat on values larger than they saw in training.

![results](results/known.png)

## Limits

The data is synthetic and the true rule is linear, which gives ridge regression an advantage. I tried two kinds of misleading signal, and others could behave differently.

## Run it

```
pip install numpy scikit-learn matplotlib
python3 known.py   # a few minutes
```
