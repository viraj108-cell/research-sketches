# Compute time of topology features for a vision transformer

[TRiST](https://arxiv.org/abs/2611.07431) (Gu et al.) gives a vision transformer more features, which describe the shapes in each image patch. This needs more than 4,000 small topology calculations for each image, and the paper gives the cost as a weakness. I measured the time of each stage and tried to decrease it.

I could not download a medical dataset, so the images are synthetic. The paper does not give all the settings, and I selected the missing ones.

## Time for each stage

One image takes approximately 2.5 seconds on one core.

| | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---|---|---|---|
| Patches | 3,136 | 784 | 196 | 49 |
| Patch size | 32 px | 64 px | 128 px | 192 px |
| Seconds | 0.96 | 0.64 | 0.58 | 0.34 |

All four stages use a large part of the time, so one repair is not sufficient. Two processes give the same output 1.4 times faster.

## Smaller patches

If the large patches are half the size, stages 3 and 4 are approximately 3 times faster. The full image is only 1.3 times faster, because stages 1 and 2 do not change.

The smaller patches change 88% of the full feature, but almost all of that change is pixel noise. The part that these stages use for attention changes by 19 to 27%. For comparison, a move of one patch changes it by 67%. An accuracy test is necessary to know if the change is acceptable.

![results](results/cost.png)

I measured the change in the features, not the change in accuracy. The classifier of the model also uses the full feature, so the noise can have an effect. Real images can have a different quantity of noise.

## Run the code

```
pip install numpy scipy cripser matplotlib
python3 bench.py   # about a minute on 2 cores
```
