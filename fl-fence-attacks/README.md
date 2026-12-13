# fl-fence-attacks

**Question.** FedECPA defends federated learning against scaling attacks by filtering client weights that fall outside Tukey fences. How much harm can an attacker still do by staying near the fences, and how much honest information do the fences throw away when data is uneven?

**Paper it builds on.** Olapojoye, Salman, Baza, Alshehri, "FedECPA: An Efficient Countermeasure Against Scaling-Based Model Poisoning Attacks in Blockchain-Based Federated Learning," Sensors 25(20):6343, 2025. For every model coordinate, FedECPA takes the 25th and 75th percentiles of the clients' weights and treats values outside P25 - 1.5 IQR and P75 + 1.5 IQR as outliers before FedAvg.

This is a reduced-scale investigation, not a replication.

## Setup

Scikit-learn's 8 x 8 digits (1,437 train, 360 test), 20 clients, a 64-32-10 network trained in NumPy, 5 local epochs of SGD per round, 40 rounds, 5 seeds. The paper uses MNIST and CIFAR-10, 100 clients, Adam, 50 local epochs and 100 rounds. Data splits: IID; Dirichlet with alpha 1, 0.3 and 0.1 (every client has at least 10 samples); and two classes per client (each client gets two single-class shards of different classes, the paper's non-IID split). Percentiles use the paper's index p(n + 1)/100.

2 of the 20 clients (10%, the paper's main setting) attack every round from round 5:

- **Scaling attack:** send 1000 times the locally trained weights. 1000 is the value the paper reports for its setting; I use it as a chosen multiplier.
- **Fence-targeting attacker, oracle:** knows the honest clients' weights for the round, computes the fences from them, and for every coordinate sends the fence value on the side that pushes against the honest clients' average direction. This is one strong strategy, not a proven worst case.
- **Fence-targeting attacker, own data only:** the same strategy, but fences and direction come only from the attackers' own honestly trained weights and the current global model.

## How I read the filter

Section 5.3 of the paper describes excluding clients whose weights exceed the IQR bounds, but it does not say how per-coordinate comparisons become a decision about a whole client. In my setup, rejecting a client whenever any coordinate is outside its fences stalled training: even with IID data, an honest client had a median of 5.9% of its 2,410 coordinates outside (9.6% with two classes per client), so every client was dropped in every round. I therefore study a coordinate-wise variant inspired by FedECPA: for each coordinate, average only the values inside the fences, weighted by client data size. I call it coordinate-wise IQR below.

## Results

Final test accuracy (%), mean ± sd over 5 seeds:

| Split | FedAvg, no attack | Coord. IQR, no attack | FedAvg, scaling | Coord. IQR, scaling | FedAvg, oracle fence attack | Coord. IQR, oracle fence attack | FedAvg, own-data fence attack | Coord. IQR, own-data fence attack | Multi-Krum, own-data fence attack |
|---|---|---|---|---|---|---|---|---|---|
| IID | 96.2 ± 0.2 | 95.9 ± 0.4 | 90.1 ± 1.2 | 95.8 ± 0.5 | 95.3 ± 0.7 | 94.9 ± 1.0 | 90.6 ± 1.5 | 95.6 ± 0.7 | 96.0 ± 0.4 |
| Dirichlet 0.1 | 93.3 ± 0.9 | 90.8 ± 2.3 | 63.6 ± 9.4 | 91.1 ± 2.2 | 89.0 ± 3.3 | 86.7 ± 4.3 | 67.9 ± 22.5 | 88.9 ± 3.6 | 91.7 ± 1.6 |
| Two classes per client | 91.9 ± 0.6 | 83.7 ± 3.6 | 31.6 ± 5.7 | 80.9 ± 2.7 | 84.5 ± 1.8 | 40.0 ± 2.6 | 36.8 ± 3.4 | 65.3 ± 3.3 | 91.0 ± 0.9 |

Coordinate-level diagnostics, two classes per client:

| | Honest coordinates rejected | Attacker coordinates kept | Attackers' share of aggregation weight (their data share: 10%) |
|---|---|---|---|
| No attack | 9.0% | | |
| Scaling attack | 6.5% | 0.1% | 0.0% |
| Oracle fence attack | 8.1% | 79% | 8.4% |
| Own-data fence attack | 7.2% | 50% | 5.4% |

1. **The filter stops the scaling attack, as the paper reports.** Only 0.1% of the boosted coordinates survived, and accuracy with two classes per client stayed at 81% while FedAvg fell to 32%.

2. **With very uneven data the filter costs accuracy even when nobody attacks.** It rejected 9% of honest coordinates with two classes per client, and accuracy ended 8 points below FedAvg (83.7% vs 91.9%). With IID data the cost was negligible.

3. **Against a fence-targeting attacker, the result depends on what the attacker knows.** Using only its own data, the attacker had half its coordinates rejected, and coordinate-wise IQR did much better than FedAvg with two classes per client (65% vs 37%), though still 18 points below its no-attack accuracy. With oracle knowledge of the honest clients, 79% of the attacker's coordinates got through and accuracy fell to 40%, below FedAvg under the same attack (85%). The attackers' share of the aggregation weight did not go up (8.4% against a 10% data share), so the damage is not from the attacker gaining weight. My guess is that it comes from which honest values the fences remove, but I have not tested that. With 4 attackers out of 20, the oracle attack brought coordinate-wise IQR to 19%. Multi-Krum, which judges whole updates, stayed at 90 to 91% in every attacked setting here.

4. **Changing the fence width trades one problem for the other.** At Dirichlet 0.1, a multiplier of 3 instead of 1.5 raised clean accuracy from 90.8% to 91.9% but lowered accuracy under the oracle attack from 86.7% to 85.0%. Wider still (6) gave 92.9% clean but 70.5% under attack. With two classes per client, no multiplier helped against the oracle attack.

![results](results/fences.png)

## Limits

- Much smaller model, dataset and client count than the paper; absolute numbers will differ.
- Coordinate-wise IQR is my reading of an ambiguous step; the authors' implementation may reduce the per-coordinate test to a client decision in a way I have not tried.
- No blockchain layer: this tests only the aggregation rule.

## Run

```
pip install numpy scikit-learn matplotlib
python3 fl.py      # about 8 minutes on 2 cores
python3 plot.py
```
