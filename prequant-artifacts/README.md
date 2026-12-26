# Time cost of artifact repair in compressed scientific data

Fast compressors such as cuSZ round the values before compression. This makes flat steps in the data. Jiao et al. (IEEE IPDPS 2026) smooth the steps after decompression and keep a limit on the error. They give a GPU version as future work, so I measured which part of the algorithm uses the most time.

I wrote their algorithm again in 2D Python. I could not download their datasets, so I used synthetic fields.

## Two distance transforms use most of the time

| Grid | Rounding step | Fix | Share spent in distance transforms |
|---|---|---|---|
| 256 x 256 | 0.5 ms | 9 ms | 72% |
| 1024 x 1024 | 10 ms | 520 ms | 85% |
| 4096 x 4096 | 158 ms | 5.9 s | 84% |

At most error bounds, the steps are only a few pixels wide. A distance transform with a small window is possibly sufficient. I did not try it.

## Quality

The repair agrees with the paper. At the largest error bound, it increased PSNR from 44.8 to 47.5 dB on the smooth field. The error was never more than 1.9 times the bound. On rough data, the repair decreased PSNR a small amount.

A plain blur sometimes gives a higher PSNR, but it breaks the error limit. On rough data, the blur error was hundreds of times the limit.

![Quality and cost](results/prequant.png)

![Example](results/example.png)

I wrote this version from the paper and used synthetic fields. My code is serial Python and theirs is parallel, so the time in each part can be different in their code.

## Run the code

```
pip install numpy scipy scikit-image matplotlib
python sim.py
```

The run takes approximately 90 seconds on a laptop. The output goes to `results/`.
