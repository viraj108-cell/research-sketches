# Drone federated learning: what happens to an energy-optimal plan when the link changes?

A small simulation built around one question from Yao, Cal, and Sun, *Resource Allocation for Federated Knowledge Distillation Learning in Internet of Drones* (IEEE Internet of Things Journal, 2025). That paper chooses CPU speed, transmit power, and bandwidth for each drone so a training round finishes on time with as little drone energy as possible, and it names drone mobility as future work.

A plan like that is made from the channel measured at the start of the round. Drones move, so the channel changes during the upload. I wanted to know how much reliability that costs, and which simple fix holds the deadline most cheaply.

## Model

Simplified from the paper's setting, with my own parameter choices:

- 10 drones, 50 to 150 m from the server, path gain −30 dB at 1 m with exponent 2.2.
- Noise density −114 dBm/Hz (as in the paper), 10 MHz shared bandwidth, 0.5 W power cap.
- Each drone trains locally, then uploads a 1 Mbit student model. Computing energy grows with the square of CPU frequency; upload rate follows the Shannon formula.
- A round has a 3 second deadline and **fails if any drone is late**.

The planner picks the bandwidth split and each drone's CPU speed and power to minimize energy, and checks that every plan respects the power cap.

During upload, the channel changes block by block (10 blocks), using Rician fading. The K-factor sets how strong the line of sight is: 15 dB is a strong line of sight, 5 dB is a weak one.

Strategies compared:

- **Static**: keep the planned power. Optionally plan for a shorter deadline (5%, 10%, or 20% slack).
- **Adaptive**: each block, raise or lower power to hold the planned rate, based on an estimate of the channel. The estimate is either perfect or has log-normal error (standard deviation 0.3 or 0.6).
- **Adaptive + 10% slack**: both.

## Results

**Experiment 1. Where the saving comes from** (40 layouts)

| Plan | Energy per round (J) |
|---|---|
| Optimized bandwidth, CPU, and power | 1.27 |
| Equal bandwidth, optimized CPU and power | 1.29 |
| Equal bandwidth, CPU at full speed | 4.82 |

In this setting, almost all of the saving (about 74%) comes from choosing CPU speed. Splitting bandwidth well adds only about 1.4%.

**Experiment 2. Reliability under a changing channel** (40 layouts × 25 channel draws per setting)

| Strategy | K = 15 dB: extra energy / rounds failed | K = 10 dB | K = 5 dB |
|---|---|---|---|
| Static, no slack | 0% / 100% | 0% / 100% | 0% / 100% |
| Static, 10% slack | +8% / 0.9% | +8% / 35% | +7% / 84% |
| Static, 20% slack | +19% / 0% | +19% / 3.7% | +17% / 46% |
| Adaptive, perfect estimate | +4% / 1.4% | +14% / 55% | +29% / 100% |
| Adaptive, estimate error 0.3 | +6% / 99.5% | +15% / 99.5% | +30% / 100% |
| Adaptive + 10% slack, error 0.3 | +14% / 0.2% | +23% / 0.5% | +35% / 15% |

![Experiment 2 trade-off](results/exp2_tradeoff.png)

What I took from it:

1. **An energy-optimal plan has no room for a changing channel.** With 10 drones, at least one drone was late in every round.
2. **Adjusting power works only with an accurate channel estimate and a strong line of sight.** With a perfect estimate at K = 15 dB, it held the deadline for about 4% extra energy, the cheapest option. Small estimate errors (0.3) broke it: the drone underestimates its needed power about half the time, so nearly every round failed.
3. **When the estimate is imperfect, plain slack beats adaptation.** At K = 15 dB, 10% slack gave 0.9% failed rounds for 8% extra energy, while adaptation with error 0.3 failed 99.5% of rounds.
4. **With a weaker line of sight, combining both is the only option that stays reliable**, at a higher energy cost.

The open question this raises, and the one I would most like to work on: how to plan the round knowing the channel will change and the estimate is imperfect, for example by planning against a reliability target instead of a fixed deadline, or by biasing the power estimate upward by an amount tied to its error.

## Limits

- Simplified model and assumed parameters. This is not the paper's exact formulation or algorithm.
- Compute workload is the same in every strategy; teacher and student training are not modeled separately.
- Channel changes are random per block, not tied to an actual flight path.
- The adaptive controller uses an unbiased (median) estimate; a biased estimator would behave differently.

## How to run

```
pip install numpy scipy matplotlib
python sim.py
```

About 30 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
