# When a drone's energy plan meets a changing signal

Yao, Cal and Sun (IEEE IoT Journal 2025) plan how drones should train a shared model while using as little battery as possible. The plan uses the signal measured at the start of the round. Drones move, so the signal changes while they upload. I wanted to see how often the plan then misses its deadline, and what the cheapest fix is.

I simulated 10 drones with a 3 second deadline. If one drone is late, the whole round fails. The model is simpler than the paper's and I picked some of the settings myself.

## What I found

With no spare time in the plan, every round failed.

Each cell shows the extra energy, then the share of rounds that failed:

| Fix | Strong signal path | Medium | Weak |
|---|---|---|---|
| None | 0%, 100% failed | 0%, 100% | 0%, 100% |
| Plan to finish 10% early | +8%, 0.9% | +8%, 35% | +7%, 84% |
| Plan to finish 20% early | +19%, 0% | +19%, 3.7% | +17%, 46% |
| Adjust power, perfect signal reading | +4%, 1.4% | +14%, 55% | +29%, 100% |
| Adjust power, slightly wrong reading | +6%, 99.5% | +15%, 99.5% | +30%, 100% |
| Adjust power and finish 10% early | +14%, 0.2% | +23%, 0.5% | +35%, 15% |

Adjusting power as you go is the cheapest fix, but only if the signal reading is perfect. With a small error it fails almost every time. Leaving 10% spare time is simple and works when the signal is strong. When it's weaker you need both.

Most of the energy saving in the plan (about 74%) comes from picking the right CPU speed. Splitting the bandwidth cleverly adds about 1.4%.

![Experiment 2 trade-off](results/exp2_tradeoff.png)

## Limits

The signal changes at random and isn't tied to a real flight path. This isn't the paper's exact method.

## Run it

```
pip install numpy scipy matplotlib
python sim.py
```

About 30 seconds on a laptop. Output goes to `results/`.
