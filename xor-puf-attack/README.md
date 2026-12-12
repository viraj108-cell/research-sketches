# XOR arbiter PUFs in simulation: how much data does a modeling attack need when components see different challenges?

Builds on Yu Zhuang's group's work on Component-Differentially-Challenged XOR arbiter PUFs (CDC-XPUFs), in which each component PUF receives a different challenge instead of all receiving the same one. Their studies, on simulated data and on FPGAs, report that CDC-XPUFs resist machine-learning modeling attacks much better than ordinary XOR PUFs, and they have mapped which circuit sizes stay secure against newer attacks.

I wanted to see the effect for myself in the simplest possible model and ask one question from my statement: for a fixed attack, how many challenge-response pairs (CRPs) does an attacker need, and how does that grow with the number of XORed components?

**My per-component transform is a stand-in, not the CDC-XPUF design.** I do not know exactly how the published designs generate each component's challenge, so I used a fixed random permutation of the challenge bits per component.

## Model

- The standard additive delay model of a 64-stage arbiter PUF: the response is the sign of a weighted sum of the challenge's parity features, with weights drawn per chip. A k-XOR PUF XORs k of them.
- Measurement noise: each evaluation adds Gaussian noise to every weight.
- Ways to feed the components:
  - **same challenge:** the ordinary XOR PUF.
  - **per-component ±1 mask:** each component sees the challenge with some bits flipped by a fixed mask. This turned out to be no defense at all, for a simple reason: flipping challenge bits only flips the signs of some parity features, so the masked PUF is exactly an ordinary XOR PUF with different weights. The attack results below agree.
  - **per-component bit permutation:** each component sees the challenge bits in its own fixed order (the first component unpermuted).
- The attacker knows the design (the permutations are public), so it gives each component its own parity features.

## Experiment A: XOR costs reliability

![Reliability](results/reliability.png)

| k | Flipped responses, noise 0.02 | noise 0.05 | noise 0.1 |
|---|---|---|---|
| 1 | 0.9% | 2.2% | 4.4% |
| 2 | 1.8% | 4.2% | 8.1% |
| 4 | 3.6% | 8.1% | 15.2% |
| 6 | 5.3% | 12.1% | 22.1% |

Each added component adds its own chance of flipping. The per-component transforms did not change this: at k = 4 and noise 0.05 the flip rate was 8.4% with the same challenge, 8.4% with masks, and 8.3% with permutations. That matches the published CDC-XPUF baseline being about as unreliable as an ordinary XOR PUF of the same size; the reliability gains reported there come from choosing reliable challenges, which this model does not include.

## Experiments B and C: how many CRPs an attack needs

Training size grows (2,000 up to 400,000 CRPs) until the attack predicts 95% of fresh challenges correctly. 3 PUF instances per setting; the chart shows the median.

- **B, neural network:** scikit-learn MLP with three hidden layers of 2^k tanh units.
- **C, logistic regression on a product of linear delay models** (the classic structure-aware attack of Rührmair et al., 2010), fitted with L-BFGS and up to 8 random restarts.

![CRPs needed](results/crps_needed.png)

CRPs needed to reach 95% (median of 3):

| k | Same challenge, NN | Permuted, NN | Same challenge, LR | Permuted, LR |
|---|---|---|---|---|
| 2 | 10,000 | 20,000 | 2,000 | 2,000 |
| 3 | 10,000 | 100,000 | 5,000 | 5,000 |
| 4 | 100,000 | not reached by 400,000 | 10,000 | 50,000 |
| 5 | not run | not run | 100,000 | not reached by 400,000 |

What I took from it:

1. **Giving components different challenges raised the data an attacker needed, and the gap grew with k.** With the neural network it showed up from k = 2. With logistic regression there was no gap at k = 2 or 3, about 5 times at k = 4, and more than 4 times (still not broken at 400,000) at k = 5.
2. **The kind of transform matters.** A per-component bit mask is mathematically no different from an ordinary XOR PUF, so not every way of "differently challenging" the components helps.
3. **The attack matters as much as the design.** On ordinary XOR PUFs the neural network needed 2 to 10 times more data than logistic regression, so a security boundary depends on which attack it was measured against.

The questions this leaves, and the ones I would most like to work on: how the CRP cost of the strongest current attacks grows with k for the published differently challenged designs, and how much of the reliability that challenge pre-selection buys in the lab survives across temperature and voltage on many boards.

## Limits

- Additive delay model in simulation only; no FPGA data, no temperature or voltage effects.
- My bit-permutation transform stands in for the published designs' challenge generation.
- Small attack budgets (at most 400,000 CRPs, 3 instances per setting) and simple training; stronger attacks and tuning would need less data.
- No reliability-based or chosen-challenge attacks.

## How to run

```
pip install numpy scipy scikit-learn matplotlib
python puf.py            # experiments A and B, about 20 minutes on 2 cores
python lr_attack.py      # experiment C, about 30 minutes
python plot_results.py   # summary chart
```

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
