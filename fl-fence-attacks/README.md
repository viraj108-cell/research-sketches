# Attacks inside the outlier limits of FedECPA

FedECPA (Olapojoye, Salman, Baza and Alshehri, Sensors 2025) protects federated learning. It removes client weights that are outliers. I tested an attacker that stays inside the limits, and I measured how much honest data the filter removes.

I trained a small network on the scikit-learn digits with 20 clients. Two of the clients are attackers. The paper does not say exactly how a check on one weight removes a client. When I removed a client for one outlier, the filter removed all the clients. I thus filtered each weight separately.

## Accuracy with two digit classes for each client

This is the most difficult data split.

| | Plain averaging | With the filter |
|---|---|---|
| No attack | 91.9% | 83.7% |
| Scaling attack (weights x 1000) | 31.6% | 80.9% |
| Careful attacker, own data only | 36.8% | 65.3% |
| Careful attacker who sees the honest weights | 84.5% | 40.0% |

The filter stops the scaling attack, as the paper says. It also decreases accuracy by 8 points when there is no attack, because honest clients with unusual data look like outliers. When all clients had similar data, the decrease was very small.

An attacker that knows the honest weights can stay at the edge of the limits. That is a worst-case assumption. An attacker with only its own data does much less damage. Multi-Krum examines full updates, and it kept 91% accuracy against the own-data attack.

Wider limits increase accuracy without an attack and decrease it during an attack.

![results](results/fences.png)

The model, the dataset and the number of clients are much smaller than in the paper. The separate filter for each weight is my interpretation of an unclear step, and the code of the authors can be different. I did not include the blockchain part.

## Run the code

```
pip install numpy scikit-learn matplotlib
python3 fl.py      # about 8 minutes on 2 cores
python3 plot.py
```
