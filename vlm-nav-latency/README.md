# vlm-nav-latency

**Question.** When a slow high-level navigator (such as a vision-language model) steers a fast low-level controller, how do command delay and query interval each affect navigation, and does it matter which one makes commands old? Can the controller side make up for part of the delay?

**Work it builds on.** Chen Yuan Wang's MS thesis, "Vision-Language Guided Quadruped Navigation With Reinforcement Learning Control" (UTRGV, 2026, advised by Dr. Dongchul Kim), and the ICMLA 2026 paper of the same title (Wang, Lugo, Narcia-Macias, Masamba, Gu, Tang, Enriquez, Kim). A vision-language model reads a text task and a first-person image and outputs a heading and forward or stop commands, and a separately trained RL controller turns those into movement. The thesis abstract reports failure rates below 10% in open environments and 66% success in complex ones, and names obstacle avoidance and stop prediction as weak points. I have read the thesis abstract, not the full paper, so I do not know how far the paper already measures update rate or timing.

**This is a toy, not a reproduction.** There is no quadruped and no vision-language model here. The goal is to separate two timing effects cleanly before testing them on the real system.

## Setup

`nav.py` uses a 2D robot (0.5 m/s, turning up to 1 rad/s, controller at 20 Hz, radius 0.2 m) in a 10 x 10 m room with 6 to 9 round obstacles, and start and goal 8 to 9 m apart. The stand-in navigator is a local planner that sees obstacles within 2.5 m and returns a heading, plus "stop" when it believes the robot is within 0.5 m of the goal. Its heading has 15 degrees of noise, and 5% of answers are random, to imitate imperfect model outputs. The navigator is queried every `interval` seconds on what the robot sees at that moment, and each answer arrives `delay` seconds later. Queries may overlap, so delay and interval can be set separately. Every setting gets one fresh answer at the start, so start-up latency is excluded. Episodes end in success (stopping within 1 m of the goal), a collision, a wrong stop (stopping farther away) or a timeout (90 s). Each setting runs the same 300 rooms and seeds, so settings can be compared episode by episode.

## Results

![results](results/latency.png)

1. **At equal seconds, delay hurt more than a longer interval.** Starting from 64% success (no delay, a query every second), a 1-second delay dropped success to 39%, while asking every 2 seconds with no delay kept it at 46%. With a 3-second delay, no episode succeeded at any query rate.

2. **At equal average command age, frequent but stale answers did better than rare but fresh ones.** The average age of the command being followed is about delay + interval / 2. At an average age of 1.5 s, a query every 1 s with 1 s of delay succeeded 39% of the time, against 20% for a query every 3 s with no delay; at 1 s, 52% against 46%; at 2.5 s, 13% (2 s delay, 1 s interval) against 3% (no delay, 5 s interval). In this setup, how often the robot hears from the navigator matters as much as how old each answer is. Part of this comes from the noise model: each answer's heading error is independent, so frequent answers average it out.

3. **Predictive planning recovered most of the loss.** If the navigator plans from where the robot will be when the answer arrives (replaying the current command and any answers already in flight), while still seeing only the obstacles in range when the image was taken, success with a 2-second delay rose from 13% to 61% (142 rooms gained, none lost), and with a 3-second delay from 0% to 51%. The robot here has perfect odometry and deterministic motion, so the prediction is exact; a real legged robot would make it less accurate.

4. **Wrong stops appeared with long delays.** With 2 to 3 s of delay, 1% to 5% of episodes ended with the robot stopping more than 1 m from the goal, because a "stop" planned near the goal arrived after the robot had moved on. A local stop check using the controller's own position (exact here, so an oracle) helped only slightly (2 s delay: 13% to 20%), because collisions, not stops, caused most failures.

Waiting for each answer before asking again (interval equal to delay) gave 39%, 4% and 0% at 1, 2 and 3 s.

**How I would test this on the real system.** Add controlled delay to the navigator's commands in the thesis's simulator while keeping the query rate fixed, and the reverse, and measure success, collisions, wrong stops and completion time over the same grid. Then measure real delay for local and remote model inference and place each on that grid.

## Limits

- The navigator is a noisy local planner, not a vision-language model; real model errors are probably correlated from one answer to the next and depend on the image, which would weaken the averaging effect in result 2.
- The robot is kinematic with perfect odometry, which flatters predictive planning and the local stop check.
- Absolute success rates depend on my obstacle layouts and noise settings, and rooms are not checked for a feasible path. The comparisons between settings, on the same rooms, are the point.

## Run

```
pip install numpy matplotlib
python3 nav.py    # about 5 minutes
python3 plot.py
```
