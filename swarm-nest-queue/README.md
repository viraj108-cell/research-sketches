# Predicting traffic jams at a robot swarm's nest

When a robot swarm brings things back to one spot, the robots crowd each other. Gonzalez and Lu (IEEE IRCE 2025) study ways to route around that. I asked something smaller: if you only measure small swarms, can a simple formula predict the delay in big ones?

I only had the paper's abstract, so the simulation and the return paths are mine. The formula says each robot near the nest slows the others by a fixed amount. I fitted it on 10 to 40 robots and tested it up to 240.

## What I found

It works up to about twice the size it was fitted on, then guesses too low.

| Robots | Returns per minute | Close calls per return | Real delay | Predicted |
|---|---|---|---|---|
| 5 | 6.0 | 0.03 | 8.0 s | 8.0 s |
| 40 | 49.3 | 0.62 | 8.6 s | 8.6 s |
| 80 | 96.2 | 1.50 | 9.4 s | 9.3 s |
| 160 | 181.2 | 3.73 | 11.7 s | 11.2 s |
| 240 | 251.1 | 6.90 | 15.0 s | 13.7 s |

Close calls show up long before delay does. From 5 to 240 robots they went up more than 200 times, while delay went up 85%.

The nest never turned into a single line. Robots unload next to each other, and returns kept growing with the swarm.

My two smarter paths didn't help. Four entry points changed little, and a one-way ring made trips longer. The paper's versions also detect jams and reroute, and mine don't.

![Swarm results](results/swarm.png)

## Limits

This is my own simple simulator, not ARGoS. Robots push apart without sensor noise, and searching is just a random wait. "Close calls" are near misses, not real collisions.

## Run it

```
pip install numpy matplotlib
python sim.py
```

About 5 minutes on a laptop. Output goes to `results/`.
