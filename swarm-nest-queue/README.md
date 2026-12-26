# Delay prediction at the nest of a robot swarm

Robots in a swarm get in the way of each other when they all return to one nest. Gonzalez and Lu (IEEE IRCE 2025) study paths that decrease this problem. I tested a smaller question: can a formula from small swarms predict the delay in large swarms?

I read only the abstract of the paper, so the simulation and the return paths are my own. The formula says that each robot near the nest slows the other robots by a constant amount. I fitted it on 10 to 40 robots and tested it with up to 240 robots.

## The formula works up to approximately 80 robots

Above that size, which is two times the largest fitted swarm, the predicted delay is too low.

| Robots | Returns per minute | Close calls per return | Real delay | Predicted |
|---|---|---|---|---|
| 5 | 6.0 | 0.03 | 8.0 s | 8.0 s |
| 40 | 49.3 | 0.62 | 8.6 s | 8.6 s |
| 80 | 96.2 | 1.50 | 9.4 s | 9.3 s |
| 160 | 181.2 | 3.73 | 11.7 s | 11.2 s |
| 240 | 251.1 | 6.90 | 15.0 s | 13.7 s |

Near misses increase before the delay increases. From 5 to 240 robots, near misses increased more than 200 times and the delay increased 85%.

The nest did not become a single line. Robots unload next to each other, and the number of returns continued to increase with the swarm.

I also tried two different return paths. Four entry points changed the delay very little, and a one-way ring made the trips longer. The paths in the paper also find traffic jams and change the route, and mine do not.

![Swarm results](results/swarm.png)

This is a simple simulator, not ARGoS. The robots push apart without sensor noise, and the search is a random wait. "Close calls" are near misses, not collisions.

## Run the code

```
pip install numpy matplotlib
python sim.py
```

The run takes approximately 5 minutes on a laptop. The output goes to `results/`.
