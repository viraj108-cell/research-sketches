# How much data does it take to break an XOR PUF?

A PUF is a chip that answers challenges in its own unique way, a bit like a fingerprint. An attacker who collects enough answers can train a model to copy it. Yu Zhuang's group makes this harder by giving each part of the chip a different challenge ([Li et al., 2022](https://arxiv.org/abs/2206.01314) and [Li and Zhuang, 2024](https://arxiv.org/abs/2409.17902)). I wanted to see how much that helps in a simple simulation.

I tried four setups: the same challenge for every part, some bits flipped per part, the bits shuffled per part, and a separate challenge for each part.

## What I found

These are the challenge-answer pairs needed to reach 95% accuracy with k parts. I only tried set sizes from 2,000 to 400,000, so they're rough.

| k | Same, neural net | Shuffled, neural net | Same, regression | Shuffled, regression | Separate, regression |
|---|---|---|---|---|---|
| 2 | 10,000 | 20,000 | 2,000 | 2,000 | 2,000 |
| 3 | 10,000 | 100,000 | 5,000 | 5,000 | 5,000 |
| 4 | 100,000 | not broken | 20,000 | 50,000 | 50,000 |
| 5 | not run | not run | 100,000 | not broken | not broken |

Different challenges do help, and they help more with more parts. Shuffling one challenge did as well as separate challenges here, and it needs a much smaller input.

Flipping bits does nothing. The math works out to an ordinary XOR PUF with different weights.

The attack matters too. On the ordinary design the neural net needed 2 to 10 times more data than regression, so "secure" depends on what you attacked it with.

Adding parts also makes the chip less reliable. At medium noise, 2.2% of answers change between two tries with one part, and 11.7% with six.

![CRPs needed](results/crps_needed.png)

![Reliability](results/reliability.png)

## Limits

It's all simulated, with no real chips and no temperature or voltage changes. Three chips per setting, at most 400,000 pairs and simple attacks. "Not broken" means not broken by these attacks. Stronger ones would need less data.

## Run it

```
pip install numpy scipy scikit-learn matplotlib
python puf.py            # experiments A and B, about 20 minutes on 2 cores
python lr_attack.py      # experiment C, about 30 minutes
python plot_results.py   # summary chart
```
