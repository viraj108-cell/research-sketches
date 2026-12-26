# Fixing blocky artifacts in compressed scientific data

Fast compressors like cuSZ round values before compressing, which leaves flat steps in the data. Jiao et al. (IEEE IPDPS 2026) smooth those steps out afterwards while keeping a limit on the error. They name a GPU version as future work, so I wanted to know which part is slowest and would need the GPU first.

I rewrote their algorithm in 2D Python and ran it on synthetic fields, because I couldn't download their datasets.

## What I found

The two distance transforms take most of the time.

| Grid | Rounding step | Fix | Share spent in distance transforms |
|---|---|---|---|
| 256 x 256 | 0.5 ms | 9 ms | 72% |
| 1024 x 1024 | 10 ms | 520 ms | 85% |
| 4096 x 4096 | 158 ms | 5.9 s | 84% |

The steps are only a few pixels wide at most error bounds, so a distance transform that only looks at a small window might be enough. I haven't tried it.

On quality, the fix behaved like the paper says. At the largest error bound it raised PSNR from 44.8 to 47.5 dB on the smooth field, and it never went past 1.9 times the bound. On rough data it lowered PSNR a little. A plain blur sometimes scores higher, but it breaks the error limit, on rough data by hundreds of times.

![Quality and cost](results/prequant.png)

![Example](results/example.png)

## Limits

This is my own version from reading the paper, on made-up fields. It's serial Python and theirs is parallel, so the time split could be different in their code.

## Run it

```
pip install numpy scipy scikit-image matplotlib
python sim.py
```

About 90 seconds on a laptop. Output goes to `results/`.
