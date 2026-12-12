# Congestion at a swarm's collection zone: can a simple queueing model predict it?

Inspired by Gonzalez and Lu, *Congestion Mitigation for Foraging Robot Swarms Using Spiral Path Strategies* (IEEE IRCE 2025), which studies crowding near the central collection zone and compares spiral-like return paths with multiple entry points and congestion-aware rerouting in ARGoS.

**This is not the paper's setup.** I only had the abstract, so the return strategies are my own simple versions, without the paper's congestion detection or rerouting, in a small 2D simulation written from scratch rather than ARGoS. The question I wanted to try: can the delay near the collection zone be predicted from a simple queueing relationship fitted on small swarms?

## Model

- A 20 m by 20 m arena with a collection zone (nest) of radius 0.5 m at the center. Robots are discs of radius 0.085 m that move at up to 0.3 m/s. Time step 0.1 s; 15 simulated minutes per run with the first 2 minutes discarded; 3 runs per setting.
- Each robot repeats a cycle: search (a random time averaging 20 s, after which it is placed 3 to 9 m from the nest holding a resource), return, drop off (3 s, standing still inside the nest), and leave.
- Robots closer than 0.4 m push apart; robots dropping off act as fixed obstacles.
- Return strategies (mine):
  - **direct:** straight to the nest center.
  - **entries:** to whichever of 4 entry points on the nest edge has the best mix of distance and crowding.
  - **ring:** head to a one-way counterclockwise ring 1.2 m from the center, commit to the next of 4 exits, circulate to it, then go straight in.
- Measured near the nest: returns per minute, close-proximity events (two robots within 3 m of the nest coming closer than 0.22 m, counted again only after they separate), the approach delay W (from first coming within 2 m of the nest to finishing the drop-off), the arrival rate λ into that 2 m circle, and the time-averaged number of robots inside it, L.

**Model tested:** each robot near the nest slows the others a little, so W = S0 + b·L, with S0 and b fitted only on swarms of 10 to 40 robots. Combined with Little's law (L = λ·W), the same fit also forecasts W from the arrival rate alone: W = S0 / (1 − b·λ). As a check, λ·W / L came out between 0.99 and 1.01 in every run, so Little's law holds in the simulation.

## Results

![Swarm results](results/swarm.png)

Direct return:

| Robots | Returns per minute | Close-proximity events per returned resource | Robots near the nest (L) | W simulated | W from fitted line and measured L | W forecast from arrival rate |
|---|---|---|---|---|---|---|
| 5 | 6.0 | 0.03 | 0.8 | 8.0 s | 8.0 s | 8.0 s |
| 40 | 49.3 | 0.62 | 7.0 | 8.6 s | 8.6 s | 8.6 s |
| 80 | 96.2 | 1.50 | 15.1 | 9.4 s | 9.3 s | 9.3 s |
| 160 | 181.2 | 3.73 | 35.3 | 11.7 s | 11.2 s | 11.0 s |
| 240 | 251.1 | 6.90 | 62.6 | 15.0 s | 13.7 s | 12.9 s |

What I took from it:

1. **No single queue formed at the nest.** Robots drop off side by side, and throughput kept growing almost in proportion to swarm size up to 240 robots. A single server with the 8 s approach time as its service time would already be overloaded at about 10 robots.
2. **Crowding showed up first as close-proximity events, then as delay.** From 5 to 240 robots, events per returned resource rose more than 200-fold, while the approach delay rose about 85%.
3. **The linear crowding model held to about twice the fitted range, then underestimated.** Fitted on 10 to 40 robots, it was within 1% at 80 robots, 4% low at 160, and 8% low at 240 using the measured L (14% low when forecast from the arrival rate alone). Each extra robot near the nest costs more delay once the area is crowded, so the relationship curves upward. With my ring it curved the other way (the line overestimated), so the shape depends on the return strategy.
4. **My structured paths did not help.** Four entry points made little difference, and my one-way ring lengthened trips, lowered throughput (164.5 against 181.2 returns per minute at 160 robots), and did not reduce events. The paper's strategies add congestion detection and rerouting, which mine omit, and that is likely what makes structured paths pay off.

The question this leaves, and the one I would most like to work on: what form does delay take as a function of crowding near the nest, and can a model fitted on small swarms forecast collisions and delay well enough to choose a return strategy before running the full swarm?

## Limits

- My own simulation, not ARGoS, with simple push-apart avoidance and no sensing noise.
- My own return strategies, without the paper's congestion detection or rerouting.
- Search is abstracted as a random time; no real resource layout.
- Close-proximity events are a proxy for collisions, not physical contacts.

## How to run

```
pip install numpy matplotlib
python sim.py
```

About 5 minutes on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
