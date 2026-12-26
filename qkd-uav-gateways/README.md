# Ground stations for one quantum-key drone

In the system of [Le, Tran and Mengel](https://arxiv.org/abs/2611.14461), a drone makes a new quantum key with each ground station before each task. It must complete two stations in 35 seconds. This simulation adds more stations.

I did not find the scripts of the authors, so I built a simpler version. I fitted two time values to the paper. I then compared a result that I did not fit: the success rate when the optical signal becomes weaker.

| Extra loss | Paper | Mine |
|---|---|---|
| 0 dB | 0.981 | 0.980 |
| 0.15 dB | 0.978 | 0.979 |
| 0.20 dB | 0.552 | 0.553 |
| 0.25 dB | 0.0003 | 0.0001 |

## Time for each round

If the drone does one station at a time, each new station adds approximately 14 seconds. If the drone starts the next key during the current task, each station adds approximately 9 seconds. The times below include 95% of the completed rounds.

| Stations | One at a time | Overlapped | Rounds finished, no retries |
|---|---|---|---|
| 2 | 28.6 s | 22.4 s | 97.9% |
| 4 | 57.2 s | 40.6 s | 96.1% |
| 6 | 85.8 s | 58.9 s | 94.1% |
| 8 | 114.4 s | 77.2 s | 92.3% |

The paper sets a limit of five stations because it does not try a connection again. Each connection works 99% of the time, so failures increase with each station. A second try removes the limit and adds a small amount of time.

## Authentication key

Each new try uses authentication key. At 0.2 dB of extra loss, the stored key is empty after a few dozen rounds, with or without new tries. New tries empty it faster. At 0.25 dB, new tries do not help, because almost no signal gets through.

![Experiment 2](results/exp2_gateways.png)

![Experiment 3](results/exp3_loss_margin.png)

The security check is simplified and does not include the decoy-state tests. All stations have the same loss, the drone does not move, and there is no battery model.

## Run the code

```
pip install numpy scipy matplotlib
python sim.py
```

The run takes approximately 10 seconds on a laptop. The output goes to `results/`.
