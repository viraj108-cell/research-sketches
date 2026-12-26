# Forecast accuracy and causal answers on synthetic server data

[Li Zhang](https://arxiv.org/abs/2503.14869) writes that a low forecast error does not show that a model learned the correct mechanism. I tested this on synthetic server data with a known cause.

The number of requests sets the server load. I added a fan speed signal that causes nothing. In one version, the fan log is shifted, so it contains the next load value. In the other version, the fan follows only the current load. I then doubled the requests for one hour and asked each model for the extra load.

## Fan signal with the leak

The models with the lowest normal error gave the worst answers.

| Leaky fan | Normal error | Error after the fan changes | Predicted extra load (true: 106) |
|---|---|---|---|
| Ridge, real causes only | 3.99 | 3.99 | 106 |
| Trees, real causes only | 4.37 | 4.37 | 88 |
| Ridge, with fan | 3.41 | 14.8 | 70 |
| Trees, with fan | 3.77 | 23.1 | 38 |

## Fan signal without the leak

Most of the error is gone.

| Fan without the leak | Normal error | Error after the fan changes | Predicted extra load (true: 106) |
|---|---|---|---|
| Ridge, with fan | 3.99 | 4.09 | 105 |
| Trees, with fan | 4.38 | 4.54 | 82 |

The false signal caused damage only when it contained data that the real causes did not have. This result shows what a leak can do. It does not show that accurate models are usually wrong.

The tree models gave low answers in both versions. A probable cause is that trees give constant predictions above the largest values in their training data.

![results](results/known.png)

The data is synthetic and the true rule is linear, which helps ridge regression. I tried two types of false signal, and other types can give different results.

## Run the code

```
pip install numpy scikit-learn matplotlib
python3 known.py   # a few minutes
```
