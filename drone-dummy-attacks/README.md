# Can a server still find you among drone-made fake locations?

In SkyDummy (Kadali, Lim, Newaz, Chae and Lee, IEEE MASS 2024), a user hides their location by sending it along with fakes, some of them made by a small drone nearby. The paper measures how spread out the fakes are. It doesn't test an actual attack, so I tried two.

The first guesses that the real location is the one in the middle. The second looks across 40 queries for the path that moves at walking speed. I rebuilt the paper's three strategies from its description and added three of my own.

## What I found

Each query has 6 locations, so a blind guess is right 16.7% of the time.

| Strategy | Middle guess | Walking path |
|---|---|---|
| Rand | 32% | 72% |
| Dist | 36% | 73% |
| Lazy | 28% | 18% |
| Lazy, location taken when sent (mine) | 31% | 82% |
| Fake walkers mixed with normal fakes (mine) | 13% | 79% |
| Fake walkers only (mine) | 17% | 15% |

Rand and Dist fall to the path attack because the fakes are new every time. The user is the only one who moves like a person. The attack doesn't even need to know your walking speed.

Lazy holds up, but not because of where it puts the fakes. Its drone waits about 19 seconds before sending, so the timestamps no longer match the locations. When I removed that mismatch, the attack worked 82% of the time.

Fakes that walk like people also work, but only when sent alone, and they end up spread over about 15 hectares.

![Attacks vs k](results/attacks_vs_k.png)

## Limits

These are my simplified versions of the strategies. Both attacks are simple, and I didn't try one that accounts for Lazy's delay. It's one user walking randomly on open ground, with no streets.

## Run it

```
pip install numpy scipy matplotlib
python sim.py
```

About 4 minutes on a laptop. Output goes to `results/`.
