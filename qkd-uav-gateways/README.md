# How many ground stations can one quantum-key drone serve?

In [Le, Tran and Mengel's paper](https://arxiv.org/abs/2611.14461), a drone makes a fresh quantum key with each ground station before every task, and it has to finish two stations in 35 seconds. I wanted to see what breaks as you add stations.

I couldn't find the authors' scripts, so I rebuilt a simpler version. I fitted two timing values to the paper. Then I checked something I hadn't fitted, which is how the success rate falls as the optical signal gets weaker:

| Extra loss | Paper | Mine |
|---|---|---|
| 0 dB | 0.981 | 0.980 |
| 0.15 dB | 0.978 | 0.979 |
| 0.20 dB | 0.552 | 0.553 |
| 0.25 dB | 0.0003 | 0.0001 |

## What I found

Each new station adds about 14 seconds if you serve them one at a time. If the drone starts the next key while the current task is still running, it's about 9. The time below is what 95% of finished rounds stay under:

| Stations | One at a time | Overlapped | Rounds finished, no retries |
|---|---|---|---|
| 2 | 28.6 s | 22.4 s | 97.9% |
| 4 | 57.2 s | 40.6 s | 96.1% |
| 6 | 85.8 s | 58.9 s | 94.1% |
| 8 | 114.4 s | 77.2 s | 92.3% |

The paper's limit of five stations comes from never retrying. Each connection works 99% of the time, and that adds up. Retrying fixes it for a little extra time.

Retries use up authentication key, though. At 0.2 dB of extra loss, the stored key runs out within a few dozen rounds whether you retry or not, and faster if you do. At 0.25 dB retries don't help, because almost nothing gets through.

![Experiment 2](results/exp2_gateways.png)

![Experiment 3](results/exp3_loss_margin.png)

## Limits

The security check is simplified and leaves out the decoy-state tests. Every station has the same loss, the drone doesn't move, and battery isn't modeled.

## Run it

```
pip install numpy scipy matplotlib
python sim.py
```

About 10 seconds on a laptop. Output goes to `results/`.
