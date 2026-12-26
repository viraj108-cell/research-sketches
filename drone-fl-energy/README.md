# Drone energy plans when the signal changes

Yao, Cal and Sun (IEEE IoT Journal 2025) calculate how drones can train a shared model with the least battery energy. The plan uses the signal at the start of the round. The drones then move, and the signal changes during the upload. This simulation measures how frequently the plan misses its deadline and what each repair costs.

The simulation has 10 drones and a 3-second deadline. If one drone is late, the full round fails. The model is simpler than the model in the paper, and I selected some of the settings.

## Cost of each repair

A plan with no spare time failed in every round. Each cell shows the extra energy, then the percentage of rounds that failed.

| Fix | Strong signal path | Medium | Weak |
|---|---|---|---|
| None | 0%, 100% failed | 0%, 100% | 0%, 100% |
| Plan to finish 10% early | +8%, 0.9% | +8%, 35% | +7%, 84% |
| Plan to finish 20% early | +19%, 0% | +19%, 3.7% | +17%, 46% |
| Adjust power, perfect signal reading | +4%, 1.4% | +14%, 55% | +29%, 100% |
| Adjust power, slightly wrong reading | +6%, 99.5% | +15%, 99.5% | +30%, 100% |
| Adjust power and finish 10% early | +14%, 0.2% | +23%, 0.5% | +35%, 15% |

If the signal reading is perfect and the signal path is strong, power adjustment costs the least energy. With a small error in the reading, power adjustment fails in 99.5% of rounds or more. A plan that ends 10% early works when the signal path is strong. If the signal path is weaker, use both.

The CPU speed gives approximately 74% of the energy savings in the plan. The bandwidth split gives approximately 1.4%.

![Experiment 2 trade-off](results/exp2_tradeoff.png)

The signal changes at random and does not follow a real flight path. The method is not the exact method of the paper.

## Run the code

```
pip install numpy scipy matplotlib
python sim.py
```

The run takes approximately 30 seconds on a laptop. The output goes to `results/`.
