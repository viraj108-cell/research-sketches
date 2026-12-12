# Drone-assisted dummy locations against attackers that use geometry and movement

Builds on Kadali, Lim, Newaz, Chae, and Lee, *SkyDummy: Personal Drone-Assisted Dummy Generation Strategies for Preserving Location Privacy* (IEEE MASS 2024). In SkyDummy the user generates k − 1 dummy locations, a personal drone flying near the user generates k − 1 more, and the user sends its real location plus k − 1 of the pooled dummies to the location server. The paper measures privacy by the combined cloaking area and by how little the user's and the drone's cloaking areas overlap. It does not evaluate a specific inference attack, and it notes that a server might infer trajectories when dummies cluster.

I wanted to try two attacks a curious server could run on the queries it already stores: one based on where the real location sits among the dummies, and one based on how the real location moves from query to query. The full paper is on the lab's website, and I rebuilt the strategies from it.

## Rebuild

Settings taken from the paper: a 1,000 m by 1,000 m area, user speed 1 m/s (random waypoint), drone speed 2 m/s, communication radius r = 25 m, δ = 5°, mean query interval 50 s, k = 6 unless varied. The drone uses the paper's Circular mobility model (8 waypoints on a circle around the user's current position, flown anticlockwise). Dummy radii are drawn uniformly between their limits, as in the paper.

- **Rand:** drone dummies within r of the drone.
- **Dist:** drone dummies r/2 to r from the drone.
- **Lazy:** after the user's request, the drone waits until it is r/2 to r from the user and roughly perpendicular to the user's direction of travel, then generates its dummies. Drone dummies that land too close to a user dummy are moved a random distance along the line away from it, staying within r of the drone. Simplified from the paper's description.
- The real location is where the user was when it asked; the server sees the time the query is actually sent. For Lazy that is on average 19 s later.

My own choices where the paper's values were not in my reading: an orbit radius of 0.75 r, user legs of 50 to 300 m, user dummies within r of the user, a uniformly random pick of k − 1 dummies from the pool, and r/4 as "too close" for Lazy's relocation. Each setting is 200 runs of 40 queries (40 runs per point when varying k).

Variants I added, not in the paper:

- **Lazy, fresh location:** Lazy, but the user's location is taken when the query is sent.
- **Walkers:** k − 1 virtual walkers that start near the drone and then move exactly like the user. Their positions are either pooled like normal drone dummies (**Walkers, pooled**) or sent directly as all the dummies (**Walkers, direct**).

## Attacks (my additions)

The paper describes an untrusted server that may analyze stored queries, but it does not evaluate a specific inference attack. I tried two simple ones:

- **Center:** in each query, pick the location nearest the middle of the other k − 1.
- **Path:** find the sequence of locations, one per query, whose implied speed best matches a pedestrian, using dynamic programming over all 40 queries and the server's timestamps. I ran it with the true speed (1 m/s), with wrong guesses (0.7 and 1.4 m/s), and with the speed estimated from the queries themselves.

## Results

k = 6, so a random guess finds the user 16.7% of the time.

| Strategy | Pool cloaking area (m²) | Center attack | Path attack, speed known | Path attack, speed estimated |
|---|---|---|---|---|
| Rand | 766 | 32% | 72% | 70% |
| Dist | 970 | 36% | 73% | 71% |
| Lazy | 1,162 | 28% | 18% | 12% |
| Lazy, fresh location (mine) | 1,183 | 31% | 82% | 81% |
| Walkers, pooled (mine) | 151,122 | 13% | 79% | 76% |
| Walkers, direct (mine) | 154,163 | 17% | 15% | 15% |

![Attacks vs k](results/attacks_vs_k.png)

What I took from it:

1. **The pool cloaking areas ranked as in the paper:** Lazy largest, then Dist, then Rand. Lazy also had the lowest center-attack success of the three.
2. **Rand and Dist were exposed to linking over time.** The path attack found the user in about 72% of queries at k = 6, and still about 45 to 49% at k = 23, where a random guess gets 4%. Each query's dummies are drawn fresh around the user, so the only location that moves like a person from query to query is the user. The attack did not need to know the user's speed: estimating it from the queries gave almost the same result.
3. **Lazy resisted the path attack, but because of its waiting, not because of where it puts the dummies.** Lazy's drone waits about 19 s on average for a good position, so the server's timestamp no longer matches the moment the location was taken, and implied speeds stop making sense. When I took the location at send time instead, the same attack found the user 82% of the time.
4. **Dummies that move like people resisted both attacks only when sent on their own,** and then they wander far from the user (about 15 hectares). Pooled with fresh dummies they did not help against the path attack.

The questions this leaves, and the ones I would most like to work on: whether deliberately separating when a location is taken from when the query is sent is a cheap defense for any strategy, and whether a server that models that delay can undo it. Also, whether the drone could keep a few persistent virtual users near the user, so the dummies have a believable history without spreading across the map.

## Limits

- Simplified versions of the paper's strategies, from my reading of it. The Lazy relocation rule and the pool selection may differ from the original.
- The two attacks are mine and simple. The results describe these attacks only; a server that models Lazy's delay was not tested.
- Open ground, one user, random-waypoint movement. Real users follow roads, which could help or hurt the path attack.

## How to run

```
pip install numpy scipy matplotlib
python sim.py
```

About 4 minutes on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
