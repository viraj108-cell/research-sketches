# ts-hash-binarize

**Question.** A vMF-trained time series hash turns a continuous embedding into bits with sign(). How much retrieval quality does that last step lose, what does the paper's kappa downscaling (alpha) actually change, and how many bits does a little input noise flip?

**Paper it builds on.** Perez, Garcia, Berry, Song, Gao, "Adaptive von Mises-Fisher Likelihood Loss for Supervised Deep Time Series Hashing" (arXiv 2509.19625). Each series is mapped to an L2-normalized embedding z in M dimensions. Each class c is a von Mises-Fisher distribution with mean direction mu_c (the normalized sum of the class's embeddings) and concentration kappa_c estimated from the mean resultant length r by kappa = (M r - r^3) / (1 - r^2). The loss is cross-entropy over the classes' vMF log-likelihoods, and during training each kappa is divided by alpha (typically 2 or more), which the paper describes as an implicit margin. Codes are sign(z), compared by Hamming distance, and scored by mAP.

## What I built

`hashing.py` is a small CPU version: fixed MiniRocket features (from aeon) and a learned linear projection to M dimensions, in place of the paper's ResNet, trained with full-batch Adam through autograd. I implement the likelihood objective as written in the paper; kappa is held constant in the gradient, consistent with the authors' released code, but I do not reproduce the extra logit scaling and softmax in that code. Two datasets that ship with aeon: JapaneseVowels (9 classes, 270 training and 370 test series, padded to the longest training series) and PickupGestureWiimoteZ (10 classes, 50 and 50). Test series are queries and the training set is the database; mAP is over the whole ranking with Hamming ties broken at random, so the numbers are not comparable to the paper's top-10 protocol. I vary alpha from 1 to 8 and M from 16 to 64, and add a control with one fixed kappa of 16 for every class. At 32 bits I also test one shared estimated kappa for all classes, and the paper's optional kappa formula for mean resultant length above 0.9. For noise, each test series gets Gaussian noise with 10% of its own standard deviation. The 5 seeds vary the projection's starting point; the features and the noise draw are fixed.

## Results

**1. Larger alpha helped both the continuous embeddings and the codes.** On JapaneseVowels with 32 bits, binary mAP went from 0.66 at alpha = 1 to 0.84 at alpha = 8, and continuous mAP from 0.75 to 0.89. On PickupGestureWiimoteZ the same change took binary mAP from 0.41 to 0.55. Among the four alpha values, alpha = 8 had the highest mean continuous and binary mAP on both datasets at all three code lengths, so the useful range may extend further.

**2. Larger alpha did not push coordinates away from zero.** A coordinate near zero is the one whose sign flips easily. The median coordinate size (times the square root of M) stayed between 0.67 and 0.80 in every setting, close to the 0.67 of a random direction on the sphere, and alpha did not increase it (right panel). So better separation of the sign boundary alone does not explain the gains. The absolute mAP gap from binarizing shrank with larger alpha on JapaneseVowels (from 0.13 to 0.09 at 16 bits), but not consistently on the smaller dataset.

**3. What seems to matter is how kappa changes during training, not that each class has its own.** At 32 bits:

| Setting | JapaneseVowels binary mAP | PickupGestureWiimoteZ binary mAP |
|---|---|---|
| Per-class kappa, alpha = 1 | 0.66 | 0.41 |
| Per-class kappa, alpha = 8 | 0.84 | 0.55 |
| One shared estimated kappa, alpha = 8 | 0.83 | 0.52 |
| Paper's high-r kappa formula, alpha = 1 | 0.75 | 0.52 |
| Paper's high-r kappa formula, alpha = 8 | 0.82 | 0.54 |
| Fixed kappa = 16 | 0.76 | 0.56 |

Replacing the per-class estimates with their mean changed little, so class-specific concentrations were not the main source of the gain. The paper's optional formula for highly concentrated classes, which gives much smaller kappa values, helped a lot at alpha = 1. A fixed kappa did well on the smaller dataset but not on JapaneseVowels, even though the alpha = 8 run ended training with a similar average kappa (15 against 16). My reading, which I have not tested directly, is that the estimated kappa starts small while classes are spread out and grows as they tighten, so alpha mainly controls that schedule.

**4. Noise flips bits.** Noise of 10% of each series' spread flipped about 7% of the bits on JapaneseVowels and 25 to 39% on PickupGestureWiimoteZ. I measured bit disagreement, not the effect on retrieval, which is the next thing to measure.

![results](results/hashing.png)

**What I would look at next.** Measuring retrieval under noise directly, tracking kappa through training to test the schedule explanation in point 3, and checking whether a term that pushes coordinates away from zero reduces both the binarization gap and the bit flips, with the paper's ResNet on its datasets.

## Limits

- A linear projection on fixed MiniRocket features, not the paper's ResNet, and two small bundled datasets instead of the paper's three (PickupGestureWiimoteZ has only 5 training series per class).
- Training reached near-zero loss on the training set in most settings (logged in the results); I did not tune learning rate, steps or weight decay per setting.
- The paper's optional kappa formula for r above 0.9 is used only in the 32-bit ablation; the released code uses it by default, which changes kappa by more than an order of magnitude for tight classes.

## Run

```
pip install numpy scipy autograd aeon matplotlib
python3 hashing.py   # about 25 minutes on 2 cores
python3 plot.py
```
