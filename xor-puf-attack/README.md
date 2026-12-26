# Training data necessary to break an XOR PUF

A PUF is a chip that gives its own unique answer to each challenge. An attacker who collects sufficient answers can train a model that copies the chip. The group of Yu Zhuang gives each part of the chip a different challenge to prevent this ([Li et al., 2022](https://arxiv.org/abs/2206.01314) and [Li and Zhuang, 2024](https://arxiv.org/abs/2409.17902)). This simulation measures how much that helps.

I tested four designs:

- the same challenge for each part
- some bits inverted for each part
- the bits shuffled for each part
- a separate challenge for each part

## Challenge-answer pairs for 95% accuracy

The chip has k parts. I tried set sizes from 2,000 to 400,000 only, so these numbers are approximate.

| k | Same, neural net | Shuffled, neural net | Same, regression | Shuffled, regression | Separate, regression |
|---|---|---|---|---|---|
| 2 | 10,000 | 20,000 | 2,000 | 2,000 | 2,000 |
| 3 | 10,000 | 100,000 | 5,000 | 5,000 | 5,000 |
| 4 | 100,000 | not broken | 20,000 | 50,000 | 50,000 |
| 5 | not run | not run | 100,000 | not broken | not broken |

Different challenges make the attack more difficult, and the effect increases with k. A shuffled challenge was as good as separate challenges here, and it needs a much smaller input.

Inverted bits have no effect. That design is mathematically equal to an ordinary XOR PUF with different weights.

The type of attack also changes the result. On the ordinary design, the neural net needed 2 to 10 times more data than regression.

![CRPs needed](results/crps_needed.png)

## Reliability

More parts make the chip less reliable. At medium noise, 2.2% of the answers change between two tries with one part, and 11.7% change with six parts.

![Reliability](results/reliability.png)

All the chips are simulated, and temperature and voltage do not change. I used three chips for each setting. "Not broken" applies only to these simple attacks with 400,000 pairs at most. Stronger attacks need less data.

## Run the code

```
pip install numpy scipy scikit-learn matplotlib
python puf.py            # experiments A and B, about 20 minutes on 2 cores
python lr_attack.py      # experiment C, about 30 minutes
python plot_results.py   # summary chart
```
