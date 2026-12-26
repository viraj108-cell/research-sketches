# What if your DNA tile concentrations are a bit off?

[Bajaj, Fu and Schweller](https://arxiv.org/abs/2612.01022) show how to grow a line of tiles with a chosen average length N from very few tile types. It relies on exact concentrations. Section 7 asks what happens when they're off, so I tested that on their one-pad construction.

My code gives the paper's 13 entries for N = 100, and the average length comes out exactly N up to a billion.

## What I found

If every concentration could be wrong in the worst direction, the average length moves a lot:

| Every entry within | N = 100 | N = 10,000 | N = 1,000,000 |
|---|---|---|---|
| 1% | -3.6% to +3.7% | -9.4% to +10.5% | -14% to +17% |
| 2% | -7.0% to +7.7% | -18% to +22% | -27% to +37% |
| 5% | -16% to +21% | -39% to +66% | -53% to +121% |

Random errors mostly cancel out. With 1% random error, nearly every system stayed within 10% of the target. With 5%, it was 82% of them at N = 100 and 48% at a million.

An error they all share doesn't cancel. If the tiles that move the line forward are all 2% short, lines come out 10.6% too long at N = 10,000.

The bigger issue is that single lines vary a lot even with perfect concentrations. At N = 1,000 only 7.5% land within 10% of the target. The paper has a fix, which is joining many shorter blocks. With 64 blocks at N = 10,000, 59% land within 10%, and random errors still mostly cancel.

![results](results/concentrations.png)

## Limits

I only tested the one-pad design. The worst cases are checked numerically, not proved. Concentrations stay fixed here, and in a lab they'd drift as the line grows.

## Run it

```
pip install numpy scipy matplotlib
python3 tiles.py   # about 10 minutes
python3 plot.py
```
