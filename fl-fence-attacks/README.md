# Getting past an outlier filter in federated learning

FedECPA (Olapojoye, Salman, Baza and Alshehri, Sensors 2025) protects federated learning by throwing out client weights that look like outliers. I wanted to know what an attacker can do by staying just inside the limits, and how much honest data the filter throws away.

I trained a small network on scikit-learn's digits with 20 clients, 2 of them attackers. The paper doesn't say exactly how per-weight checks turn into dropping a client. Dropping a client for any single outlier threw out everyone, so I filtered weight by weight instead.

## What I found

Final accuracy when each client only has two digit classes, the hardest split:

| | Plain averaging | With the filter |
|---|---|---|
| No attack | 91.9% | 83.7% |
| Scaling attack (weights x 1000) | 31.6% | 80.9% |
| Careful attacker, own data only | 36.8% | 65.3% |
| Careful attacker who sees the honest weights | 84.5% | 40.0% |

The filter does stop the scaling attack, like the paper says. It also costs 8 points when nobody is attacking, because honest clients with unusual data look like outliers. When every client had similar data, that cost was tiny.

An attacker who knows the honest weights can sit right at the edge and do real damage. That's a worst-case assumption, and with only their own data the attack is much weaker. Multi-Krum, which judges whole updates, held 91% against the own-data attack.

Widening the limits helps with no attack and hurts under attack.

![results](results/fences.png)

## Limits

The model, dataset and client count are much smaller than the paper's. The weight-by-weight filter is my reading of an unclear step, and the authors' code may do it differently. I left out the blockchain part.

## Run it

```
pip install numpy scikit-learn matplotlib
python3 fl.py      # about 8 minutes on 2 cores
python3 plot.py
```
