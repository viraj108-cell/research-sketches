# Quantization-aware interpolation for pre-quantized data: where the time goes

Builds on Jiao, Di, Tian, Xia, Wu, Zhang, Liang, and Cappello, *Mitigating Artifacts in Pre-quantization Based Scientific Data Compressors with Quantization-aware Interpolation* (IEEE IPDPS 2026). Pre-quantization rounds every value to a multiple of 2·eb before prediction, which removes sequential dependencies and makes compressors such as cuSZ and cuSZp fast, but at medium and large error bounds it leaves flat plateaus with steps between them. The paper observes that the error flips sign at those steps and varies smoothly between them, and corrects it during decompression with two distance transforms and an inverse-distance weighting, keeping the error within 1.9·eb.

The paper already reports quality gains on five real datasets and parallel scaling with OpenMP and MPI, and names a GPU version as future work. My question was narrower: in a simple serial implementation, which stage of the correction costs the most, and so which one would a GPU version need first?

## What I built

A 2D Python re-implementation of the paper's algorithm (its Algorithm 4), from my reading of the paper:

- **A.** Quantization boundaries (points whose index differs from a neighbor) and their error signs, set to 0 where the index changes by one or more per pixel.
- **B.** First Euclidean distance transform, to the nearest boundary, keeping that boundary's location.
- **C.** Every point takes its nearest boundary's sign; where that sign map flips is a second boundary set.
- **D.** Second distance transform, to the nearest sign flip.
- **E.** Compensation by inverse-distance weighting, scaled by η·eb with η = 0.9.

Data: synthetic 1024 × 1024 fields, because I could not download the paper's datasets here: a smooth and a rough Gaussian random field (3 random seeds each) and a deterministic field with sharp fronts. Error bounds from 10⁻⁴ to 10⁻² of the value range. As a comparison, a Gaussian blur (σ = 1 pixel) of the pre-quantized data. Timings are serial NumPy and SciPy, median of 3 after a warm-up, CPU affinity not enforced.

## Results

![Quality and cost](results/prequant.png)

![Example](results/example.png)

**Quality** (PSNR, mean over seeds):

| Field, error bound | Pre-quantized | Corrected | Gaussian blur | Largest error, corrected | Largest error, blur |
|---|---|---|---|---|---|
| smooth, 10⁻³ | 64.8 dB | 64.6 dB | 61.6 dB | 1.90·eb | 4.7·eb |
| smooth, 10⁻² | 44.8 dB | 47.5 dB | 49.5 dB | 1.41·eb | 1.0·eb |
| rough, 10⁻² | 44.8 dB | 43.6 dB | 34.5 dB | 1.90·eb | 9.1·eb |
| fronts, 10⁻³ | 64.8 dB | 66.4 dB | 72.3 dB | 1.83·eb | 8.5·eb |
| fronts, 10⁻² | 44.7 dB | 47.1 dB | 46.5 dB | 1.43·eb | 0.96·eb |

SSIM at 10⁻² rose from 0.970 to 0.985 on the smooth field and from 0.982 to 0.992 on the fronts.

**Cost** of each stage:

| Grid | Quantize + dequantize | Correction (A to E) | Share in the two distance transforms |
|---|---|---|---|
| 256² | 0.5 ms | 9 ms | 72% |
| 1024² | 10 ms | 520 ms | 85% |
| 4096² | 158 ms | 5.9 s | 84% |

What I took from it:

1. **The correction behaved as the paper describes.** It raised quality at the larger error bounds on the smooth and front fields, changed almost nothing at small error bounds, and never exceeded 1.9·eb. On the rough field, where plateaus are about a pixel wide, it lowered PSNR slightly at 10⁻².
2. **A plain blur sometimes scores higher on PSNR, but it breaks the error bound,** by up to hundreds of times eb on rough data. That is the reason for a bounded correction, and it matches the paper's point that standard filters carry no guarantee.
3. **The two distance transforms dominate the cost.** They took 72 to 85% of the correction time, and in this serial version the correction ran 19 to 54 times slower than quantizing and dequantizing. In this implementation, they are the stage a GPU version would need first. Since plateaus are only a few pixels wide at most error bounds, a distance transform limited to a small window may be worth testing too, which would make the stage local.
4. **Keeping the original bound costs bits.** Quantizing at eb/1.9 and then correcting stays within eb (largest error 1.0·eb here), at about 0.1 to 0.9 extra bits per value by an entropy estimate.

The question this leaves, and the one I would most like to work on: on a GPU, can the two distance transforms (or a windowed approximation of them) run fast enough that corrected decompression keeps most of cuSZ's or cuSZp's throughput?

## Limits

- My own 2D re-implementation of the algorithm, from the paper's description; details may differ.
- Synthetic fields, not the paper's datasets.
- Serial Python timings. The paper's implementation is parallelized with OpenMP and MPI, so its absolute costs and stage shares may differ.
- Bits per value are an entropy estimate over interior points, not a real encoder.

## How to run

```
pip install numpy scipy scikit-image matplotlib
python sim.py
```

About 90 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
