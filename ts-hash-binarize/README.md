# What do you lose turning a time series into bits?

[Perez, Garcia, Berry, Song and Gao](https://arxiv.org/abs/2509.19625) train a model that turns a time series into a short binary code, so similar ones can be found fast. The last step keeps only the sign of each number. I looked at how much that costs, and at what their alpha setting really does.

I used a small CPU version, with fixed MiniRocket features and a linear layer in place of their ResNet, on two small datasets. My scores can't be compared to the paper's.

## What I found

Bigger alpha was better at every code length I tried. With 32 bits, going from 1 to 8 raised search quality (mAP) from 0.66 to 0.84 on JapaneseVowels and from 0.41 to 0.55 on PickupGestureWiimoteZ.

I expected alpha to push values away from zero, so fewer signs would be close calls. It doesn't. The values stayed about as close to zero as random ones.

Giving each class its own concentration (kappa) didn't matter much either:

| 32 bits | JapaneseVowels | PickupGesture |
|---|---|---|
| Own kappa per class, alpha 1 | 0.66 | 0.41 |
| Own kappa per class, alpha 8 | 0.84 | 0.55 |
| One shared kappa, alpha 8 | 0.83 | 0.52 |
| Fixed kappa of 16 | 0.76 | 0.56 |

My guess is that alpha controls how fast kappa grows during training. I haven't tested that directly.

A little noise (10%) flipped about 7% of the bits on the first dataset and 25 to 39% on the second.

![results](results/hashing.png)

## Limits

It's a much simpler model than the paper's, and the second dataset has 5 training examples per class. I followed the loss as written in the paper, and the released code does a few things differently. I counted flipped bits but didn't check how much they hurt search.

## Run it

```
pip install numpy scipy autograd aeon matplotlib
python3 hashing.py   # about 25 minutes on 2 cores
python3 plot.py
```
