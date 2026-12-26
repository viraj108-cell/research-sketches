# How slow are topology features for a vision transformer?

[TRiST](https://arxiv.org/abs/2611.07431) (Gu et al.) gives a vision transformer extra features that describe the shapes in each image patch. That means over 4,000 small topology calculations per image, and the paper lists the cost as a weakness. I measured where the time goes and tried to cut it.

I couldn't download a medical dataset, so the images are synthetic. Some settings aren't in the paper and are my own picks.

## What I found

One image takes about 2.5 seconds on one core.

| | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---|---|---|---|
| Patches | 3,136 | 784 | 196 | 49 |
| Patch size | 32 px | 64 px | 128 px | 192 px |
| Seconds | 0.96 | 0.64 | 0.58 | 0.34 |

No stage stands out, so there's no single thing to fix. Using 2 processes gives the same output 1.4 times faster.

Shrinking the large patches by half makes stages 3 and 4 about 3 times faster. It changes 88% of the full feature, which sounds terrible, but nearly all of that is pixel noise. The part those stages use for attention changes 19 to 27%. Moving over by one patch changes it 67%. So it may be fine, but the only way to know is to test accuracy.

Overall the image only gets 1.3 times faster, because stages 1 and 2 stay the same.

![results](results/cost.png)

## Limits

I measured how much the features change, not what that does to accuracy. The model's classifier also uses the full feature, so the noise part could still matter. Real images may have a different amount of noise.

## Run it

```
pip install numpy scipy cripser matplotlib
python3 bench.py   # about a minute on 2 cores
```
