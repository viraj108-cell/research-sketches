# Two attacks on drone-made dummy locations

In SkyDummy (Kadali, Lim, Newaz, Chae and Lee, IEEE MASS 2024), a user sends the real location together with fake locations. A small drone near the user makes some of the fakes. The paper measures how far apart the fakes are, but it does not test an attack.

I tested two attacks:

- The middle attack selects the location nearest to the center.
- The path attack examines 40 queries and finds the path that moves at walking speed.

I built the three strategies of the paper from its description and added three of my own.

## Results

Each query has 6 locations, so a random guess is correct 16.7% of the time. The table shows how frequently each attack finds the user.

| Strategy | Middle guess | Walking path |
|---|---|---|
| Rand | 32% | 72% |
| Dist | 36% | 73% |
| Lazy | 28% | 18% |
| Lazy, location taken when sent (mine) | 31% | 82% |
| Fake walkers mixed with normal fakes (mine) | 13% | 79% |
| Fake walkers only (mine) | 17% | 15% |

Rand and Dist make new fakes for each query. Only the user moves like a person, so the path attack finds the user. The attack does not need the walking speed of the user.

Lazy resists the path attack because its drone waits approximately 19 seconds before it sends. The timestamps then do not agree with the locations. When I removed the delay error, the attack was correct 82% of the time.

Fake walkers resist the path attack only when no other type of fake is present. Their locations cover approximately 15 hectares.

![Attacks vs k](results/attacks_vs_k.png)

These are simplified versions of the strategies. Both attacks are simple, and neither one corrects for the delay in Lazy. The simulation has one user, who walks at random on open ground without streets.

## Run the code

```
pip install numpy scipy matplotlib
python sim.py
```

The run takes approximately 4 minutes on a laptop. The output goes to `results/`.
