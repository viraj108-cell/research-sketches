# ts-known-mechanism

**Question.** If we simulate server telemetry whose mechanism we control and add one misleading signal, does the forecasting model with the lowest error also respond correctly when the cause changes? And how much of the answer depends on whether the misleading signal leaks the target?

**Paper it builds on.** Li Zhang, "Evaluating Time Series Models with Knowledge Discovery" (SDM 2025 Blue Sky track, arXiv 2503.14869). Zhang argues that benchmark accuracy alone may overlook whether a model relies on evidence consistent with domain knowledge. This experiment explores that argument in a controlled forecasting setting where the underlying mechanism is known and model responses can be checked against it. It is a simplified illustration, not an implementation of the paper's framework.

## Setup

`known.py` simulates 30 days of 5-minute data:

- **Arrivals:** a daily cycle plus random bursts.
- **Load:** load_t = 20 + 0.8 arrivals_{t-1} + 0.5 arrivals_{t-2} + 0.3 load_{t-1} + noise. This is the true mechanism.
- **Fan speed,** in two sensor regimes:
  - *lead:* the fan log tracks the next load, noise included (a timestamp skew). This leaks the target, so it is a deliberate leakage case.
  - *concurrent:* the fan tracks the current load. No leakage; it only repeats what lagged load already says.

Four models forecast load one step ahead from the last three values of each signal: ridge regression and gradient-boosted trees, each given either only the mechanism's inputs (arrivals and load) or all signals. Each is judged by:

1. error on held-out data from the same process;
2. error after a firmware change puts the fan on a timer, on the same arrivals and load (so only the fan changes);
3. the response to doubling arrivals for one hour, in two forms: a teacher-forced one-step test (realized post-intervention load given, fan frozen at its baseline log) and a prospective forecast (rolled forward on the model's own predictions from the state before the intervention, with the planned arrivals and the fan held at its baseline path, since a forecaster does not have future fan readings);
4. joint permutation importance, permuting all lags of one signal together.

10 seeds; numbers are means.

## Results

**Leakage regime (lead sensor):**

| Model | RMSE, same conditions | RMSE after the fan change | Prospective response (true: 106) |
|---|---|---|---|
| Ridge, mechanism inputs | 3.99 | 3.99 | 106 |
| Trees, mechanism inputs | 4.37 | 4.37 | 88 |
| Ridge, all signals | **3.41** | 14.8 | 70 |
| Trees, all signals | 3.77 | 23.1 | 38 |

**No leakage (concurrent sensor):**

| Model | RMSE, same conditions | RMSE after the fan change | Prospective response (true: 106) |
|---|---|---|---|
| Ridge, mechanism inputs | 3.99 | 3.99 | 106 |
| Trees, mechanism inputs | 4.37 | 4.37 | 88 |
| Ridge, all signals | 3.99 | 4.09 | 105 |
| Trees, all signals | 4.38 | 4.54 | 82 |

1. **With leakage, the models with the lowest error were the worst at the what-if question.** Both models that used the leaky fan beat their mechanism-only versions on normal-conditions error, then did 3.7 and 5.3 times worse than them after the fan change, and predicted 34% and 64% less extra load than the true response. The trees relied on the fan about as much as on arrivals (joint importance 21 vs 20). This is a demonstration of what timestamp leakage does, not evidence that accurate models generally learn wrong mechanisms.

2. **Without leakage, the effect mostly disappeared (a negative result).** The concurrent fan added no accuracy, the models gave it almost no weight (importance 0.1 to 0.2), and the firmware change barely hurt them. In this simulation, a misleading signal mattered only when it carried information the mechanism's inputs did not.

3. **The tree models underestimated the response in both regimes,** by about 17% with mechanism inputs only. In the intervention window, 63% of input rows had at least one value above anything in the training data, which is where trees predict flat. The ridge model on the mechanism's inputs recovered the true coefficients (0.80, 0.50 and 0.30) and the response almost exactly, but the true mechanism here is linear, which favors it.

Teacher-forced and prospective responses agreed to within a few units for every model, so feeding the realized load was not what drove the gap.

![results](results/known.png)

**What I would do next.** Test leakage-free misleading signals that carry real information the mechanism's inputs lack (a confounder such as a shared upstream event), and move to a controlled workload experiment where interventions are made deliberately, so the true response is known. An observational trace alone would not give that ground truth.

## Limits

- The two fan regimes are two specific kinds of spurious signal; a confounder or shared seasonality may behave differently.
- The true mechanism is linear, which favors ridge regression on every test.
- Synthetic data only.

## Run

```
pip install numpy scikit-learn matplotlib
python3 known.py   # a few minutes
```
