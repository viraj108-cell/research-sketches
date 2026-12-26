# Information loss in binary codes for time series

[Perez, Garcia, Berry, Song and Gao](https://arxiv.org/abs/2509.19625) train a model that changes a time series into a short binary code for fast search. The last step keeps only the sign of each number. I measured the cost of that step and the effect of the alpha setting.

I used a small CPU version on two small datasets. It has fixed MiniRocket features and a linear layer in place of the ResNet. Do not compare my scores with the scores in the paper.

## A larger alpha gave better search

This was true at each code length. With 32 bits, a change in alpha from 1 to 8 increased the search quality (mAP) on both datasets. It went from 0.66 to 0.84 on JapaneseVowels and from 0.41 to 0.55 on PickupGestureWiimoteZ.

I expected a larger alpha to move the values away from zero, but it did not. The values stayed approximately as near to zero as random values.

A separate concentration (kappa) for each class had only a small effect:

| 32 bits | JapaneseVowels | PickupGesture |
|---|---|---|
| Own kappa per class, alpha 1 | 0.66 | 0.41 |
| Own kappa per class, alpha 8 | 0.84 | 0.55 |
| One shared kappa, alpha 8 | 0.83 | 0.52 |
| Fixed kappa of 16 | 0.76 | 0.56 |

Alpha possibly controls how fast kappa increases during training. I did not test this.

## Noise

Noise of 10% changed approximately 7% of the bits on the first dataset and 25 to 39% on the second.

![results](results/hashing.png)

The model is much simpler than the model in the paper, and the second dataset has 5 training examples for each class. I used the loss from the paper, and the released code is different in some details. I counted the changed bits but did not measure their effect on search.

## Run the code

```
pip install numpy scipy autograd aeon matplotlib
python3 hashing.py   # about 25 minutes on 2 cores
python3 plot.py
```
