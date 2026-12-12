# topo-descriptor-cost

**Question.** A topology-aware vision transformer needs a persistent homology descriptor for every token at every stage. For one new image, what does that cost, where does the time go, and how can it be cut without changing the descriptors much?

**Paper it builds on.** Gu, Li, Meng, Zheng, Tang, Fu, Chen, "TRiST: Topology-Reinforced Swin Transformer for Medical Image Analysis" (arXiv 2611.07431). For each token at each of Swin's four stages, TRiST takes a crop centered on the token (32, 64, 128 and 192 px on a 224 x 224 image), computes 0- and 1-dimensional persistent homology on a cubical complex, and turns each diagram into a 7 x 7 persistence image. The paper names preprocessing cost as a limitation and suggests parallelization as one remedy; this sketch puts numbers on that and tests one other idea.

This is a preliminary look at TRiST-style preprocessing cost, not an exact reproduction of the authors' code.

## What I built

`bench.py` follows the pipeline as I read it from the paper: reflect padding, crops divided by their maximum (zeros if the maximum is not positive), sublevel-set persistent homology with Cubical Ripser (`cripser`, its default cubical construction) with the essential H0 class removed, and 7 x 7 persistence images. The persistence image settings are my own, since the paper does not give them: Gaussian width 0.1, linear persistence weight, density sampled at cell centers. It measures:

1. time per stage on one core, and how much of it is the persistent homology call itself,
2. single-image latency when one image's crops are split across 2 worker processes, checking the output is bit-for-bit identical,
3. computing stages 3 and 4 on downsampled crops (block mean, factor 2 or 4), with and without re-dividing by the maximum after downsampling, and how much that changes the descriptors.

I could not download a medical dataset in this environment, so the images are synthetic 224 x 224 "tissue-like" images (blurred blobs and rings plus pixel noise), 6 per run.

## Results

| | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Total |
|---|---|---|---|---|---|
| Crops per image | 3,136 of 32 px | 784 of 64 px | 196 of 128 px | 49 of 192 px | 4,165 |
| Seconds per image, one core | 0.96 | 0.64 | 0.58 | 0.34 | 2.5 |
| Share of stage time in the PH call | 61% | 68% | 74% | 80% | |

1. **No stage dominates.** Stage 1 costs the most because it has the most crops, even though each is small. The persistent homology call takes 61 to 80% of each stage; the rest is cropping and building persistence images. (The paper's reported preprocessing time, about 5.5 to 7 s per image, is as I read it for its persistence-statistics variant, so I do not compare against it.)

2. **Parallelism is the safe cut, but less than ideal for one image.** Splitting one image's 4,165 crops across 2 worker processes took the median latency from 2.54 s to 1.77 s (1.4 times faster), with identical descriptors. The first image costs 2.06 s if the worker pool has to start, so a deployed service should keep workers running. The gap from the ideal 2 times likely comes from sending crops and descriptors between processes; I did not break it down.

3. **Downsampling mostly erases noise, and the part stages 3 and 4 attend to changes less than moving one token over.**

| | Stage speedup | Whole persistence image | Long band (rows 5-6), renormalized |
|---|---|---|---|
| Stage 3, factor 2 | 2.8x | 88% | 27% |
| Stage 4, factor 2 | 3.6x | 88% | 19% |
| Stage 3, factor 4 | 6.5x | 98% | 52% |
| Stage 4, factor 4 | 8.9x | 98% | 40% |

All changes are relative (norm of the difference over norm of the original, across a whole stage). For scale, shifting the token grid by one token changes the whole persistence images by 18% and the long band by 67% under the same measure.

The whole persistence image changes almost completely because 93% of all persistence sits in short bars (persistence below 0.1), and those come from pixel noise: without the added noise, short bars hold only 4%. Averaging pixels removes them. The long band, which stages 3 and 4 use for attention, changed by 19 to 27% at factor 2 once the crop is re-divided by its maximum (31 to 41% without that step, because averaging lowers the maximum and rescales the filtration). That is less than the difference between neighboring tokens, which makes factor-2 downsampling worth testing for accuracy.

Two cautions. TRiST normalizes all 98 descriptor channels together before selecting bands, and its classification path uses the full descriptors from stages 2 to 4, so changes to the short bars are not invisible to the model. And because stages 1 and 2 are untouched, downsampling stages 3 and 4 speeds up the whole pipeline by only 1.3 times (factor 2) or 1.45 times (factor 4).

![results](results/cost.png)

## What I would do next

Feed descriptors from downsampled crops to an already-trained TRiST model and measure the accuracy change with no retraining, then with fine-tuning.

## Limits

- Synthetic images only, so the share of noise bars, and therefore the downsampling numbers, depend on my image model.
- My persistence image settings are my own choices and may differ from the released code.
- Timings are on a 2-core cloud machine; parallel scaling beyond 2 workers is untested.
- I measured how much the descriptors change, not the effect on accuracy.

## Run

```
pip install numpy scipy cripser matplotlib
python3 bench.py   # about a minute on 2 cores
```
