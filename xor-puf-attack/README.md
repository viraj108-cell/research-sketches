# XOR arbiter PUFs in simulation: how much data does a modeling attack need when components see different challenges?

Builds on Yu Zhuang's group's work on Component-Differentially-Challenged XOR arbiter PUFs (CDC-XPUFs), in which each component PUF receives its own challenge instead of all receiving the same one: Li, Mursi, Aseeri, Alkatheiri, Zhuang, "A New Security Boundary of Component Differentially Challenged XOR PUFs Against Machine Learning Modeling Attacks" (IJCNC 2022, arXiv 2206.01314), and Li and Zhuang, "Designing Short-Stage CDC-XPUFs: Balancing Reliability, Cost, and Security in IoT Devices" (arXiv 2409.17902), which adds challenge pre-selection for reliability. The bit-permutation variant below is related to the group's permutation challenge input interface for arbiter PUF variants.

I wanted to see the effect for myself in the simplest possible model and ask one question from my statement: for a fixed attack, how many challenge-response pairs (CRPs) does an attacker need, and how does that grow with the number of XORed components?

## Model

- The standard additive delay model of a 64-stage arbiter PUF: the response is the sign of a weighted sum of the challenge's parity features, with weights drawn per chip. A k-XOR PUF XORs k of them.
- Measurement noise: each evaluation adds Gaussian noise to every weight.
- Ways to feed the components:
  - **same challenge:** the ordinary XOR PUF.
  - **per-component ±1 mask:** each component sees the challenge with some bits flipped by a fixed mask. This turned out to be no defense at all, for a simple reason: flipping challenge bits only flips the signs of some parity features, so the masked PUF is exactly an ordinary XOR PUF with different weights. The attack results below agree.
  - **per-component bit permutation:** each component sees the same challenge bits in its own fixed order (the first component unpermuted). Cheap in hardware, but the components still share one 64-bit input.
  - **independent challenge per component:** each component gets its own separate 64-bit challenge, so the attacker sees a k x 64-bit challenge. This is the closest of the three to the published CDC-XPUFs, which feed each component a separate challenge input.
- Measurement noise is drawn fresh for every evaluation of every challenge.
- In the logistic regression attack the attacker knows the design (the permutations are public, and the separate challenges are visible), so it gives each component its own parity features.

## Experiment A: XOR costs reliability

![Reliability](results/reliability.png)

Share of challenges whose response differs between two noisy evaluations (20,000 challenges):

| k | noise 0.02 | noise 0.05 | noise 0.1 |
|---|---|---|---|
| 1 | 0.9% | 2.2% | 4.2% |
| 2 | 1.9% | 4.5% | 8.1% |
| 4 | 3.5% | 8.4% | 15.6% |
| 6 | 5.4% | 11.7% | 21.6% |

Each added component adds its own chance of flipping. The per-component transforms did not change this: at k = 4 and noise 0.05 the flip rate was 8.2% with the same challenge, 8.7% with masks, 8.3% with permutations, and 8.5% with independent challenges. That matches the published CDC-XPUF baseline being about as unreliable as an ordinary XOR PUF of the same size; the reliability gains reported there come from choosing reliable challenges, which this model does not include.

## Experiments B and C: how many CRPs an attack needs

Training size steps through 2,000, 5,000, 10,000, 20,000, 50,000, 100,000, 200,000 and 400,000 CRPs, and I report the first tested size at which the attack reaches 95% accuracy. So each number is the first observed threshold crossing on that grid, not an exact minimum. 3 PUF instances per setting; the chart shows the median. In C the training sets are nested (each larger set contains the smaller one), the 95% crossing is judged on a separate validation set, and the accuracy reported is on a third, held-out test set.

- **B, neural network:** scikit-learn MLP with three hidden layers of 2^k tanh units.
- **C, logistic regression on a product of linear delay models** (the classic structure-aware attack of Rührmair et al., 2010), fitted with L-BFGS and up to 8 random restarts.

![CRPs needed](results/crps_needed.png)

First tested size reaching 95% (median of 3):

| k | Same challenge, NN | Permuted, NN | Same challenge, LR | Permuted, LR | Independent, LR |
|---|---|---|---|---|---|
| 2 | 10,000 | 20,000 | 2,000 | 2,000 | 2,000 |
| 3 | 10,000 | 100,000 | 5,000 | 5,000 | 5,000 |
| 4 | 100,000 | did not reach 95% within 400,000 | 20,000 | 50,000 | 50,000 |
| 5 | not run | not run | 100,000 | did not reach 95% within 400,000 | did not reach 95% within 400,000 |

In every run that did not reach 95%, the attack stayed at chance (about 50%) at every size, so these are failures to learn rather than near misses. As a control, giving the neural network the permuted design's per-component features on ordinary XOR PUFs did not make them harder: the "aware" network needed 5,000, 10,000 and 50,000 CRPs at k = 2, 3, 4, against 10,000, 10,000 and 100,000 without it.

What I took from it:

1. **Giving components different challenges raised the data an attacker needed, and the gap grew with k.** With the neural network it showed up from k = 2. With logistic regression there was no gap at k = 2 or 3, about 2.5 times at k = 4, and more than 4 times (not broken within 400,000) at k = 5.
2. **Permuting one shared challenge did as well as fully independent challenges here.** Against logistic regression the two were indistinguishable at every k I tested, even though the permuted version needs only a 64-bit input. Whether that holds against stronger attacks is the obvious next question.
3. **The kind of transform matters.** A per-component bit mask is mathematically no different from an ordinary XOR PUF, so not every way of "differently challenging" the components helps.
4. **The attack matters as much as the design.** On ordinary XOR PUFs the neural network needed 2 to 10 times more data than logistic regression, so a security boundary depends on which attack it was measured against.

The questions this leaves, and the ones I would most like to work on: how the CRP cost of the strongest current attacks grows with k for the published differently challenged designs, and how much of the reliability that challenge pre-selection buys in the lab survives across temperature and voltage on many boards.

## Limits

- Additive delay model in simulation only; no FPGA data, no temperature or voltage effects.
- The training sizes are a coarse grid, so a "first crossing" can be up to 2.5 times the true minimum.
- Small attack budgets (at most 400,000 CRPs, 3 instances per setting) and simple training; stronger attacks and tuning would need less data. The published security boundaries use far larger budgets and stronger attacks.
- In experiment B the 95% crossing is judged on the same 20,000-pair test set it is reported on; with that many test pairs the bias is small, and experiment C avoids it.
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
