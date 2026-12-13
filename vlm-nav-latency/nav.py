"""When a slow high-level navigator steers a fast low-level controller: command delay versus how often
the navigator is asked.

Builds on Chen Yuan Wang's MS thesis "Vision-Language Guided Quadruped Navigation With Reinforcement
Learning Control" (UTRGV, 2026; advisor Dongchul Kim) and the ICMLA 2026 paper of the same title. A
vision-language model reads the task and a first-person image and outputs a heading and forward/stop
commands, and a separately trained RL controller turns those commands into movement.

This is not a quadruped or a VLM. It is a 2D kinematic robot (0.5 m/s, turn rate up to 1 rad/s,
controller at 20 Hz, radius 0.2 m) and a stand-in navigator: a local planner that sees obstacles within
2.5 m of the pose it is given and returns a heading (15 degrees of noise, and a 5% chance of a random
heading, to mimic imperfect model outputs) and "stop" when it believes the robot is within 0.5 m of
the goal. The navigator is queried every `interval` seconds on the observation at query time, and each
answer arrives `delay` seconds later. Queries can overlap, so delay and interval are set independently.
Every configuration gets one fresh answer at t = 0, so start-up latency is excluded.

Episode: a 10 x 10 m room, 6 to 9 round obstacles, start and goal 8 to 9 m apart. Termination reasons:
success (stops within 1 m of the goal), collision (obstacle or wall), wrong stop (stops more than 1 m
away), timeout (90 s).
Mitigations:
  predictive planning: the navigator plans from the pose predicted `delay` seconds ahead, replaying the
      current command and any answers already in flight at their arrival times; it still sees only the
      obstacles within range of where the robot actually was when the image was taken;
  local stop: the controller also stops when its own position estimate is within 0.5 m of the goal.
      Here that estimate is exact, so this is an oracle-assisted check that supplements, not replaces,
      the navigator's stop.
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
DT, SPEED, TURN, R_ROBOT, SENSE = 0.05, 0.5, 1.0, 0.2, 2.5
N_EP = 300

def make_world(rng):
    while True:
        start = np.array([1.0, rng.uniform(1, 9)]); goal = np.array([9.0, rng.uniform(1, 9)])
        if 8 <= np.linalg.norm(goal - start) <= 9:
            break
    obs, n_obs = [], int(rng.integers(6, 10))
    while len(obs) < n_obs:
        c = rng.uniform([2.5, 0.5], [7.5, 9.5]); r = rng.uniform(0.4, 0.9)
        if np.linalg.norm(c - start) > r + 1 and np.linalg.norm(c - goal) > r + 1:
            obs.append((c, r))
    return start, goal, obs

def visible(pos, obs):
    return [(c, r) for c, r in obs if np.linalg.norm(pos - c) - r < SENSE]

def navigator(pos, heading, goal, seen, rng):
    """Returns (heading command, stop flag) from a pose and the obstacles seen."""
    to_goal = goal - pos
    d = np.linalg.norm(to_goal)
    if d < 0.5:
        return heading, True
    f = to_goal / d
    for c, r in seen:
        v = pos - c; nv = max(np.linalg.norm(v), 1e-6); dist = nv - r
        if dist < SENSE:
            w = 1 / max(dist, 0.05) - 1 / SENSE
            f += 1.2 * (v / nv) * w
            t = np.array([-v[1], v[0]]) / nv           # slide around on the goal side
            if np.dot(t, to_goal) < 0:
                t = -t
            f += 0.8 * t * w
    cmd = np.arctan2(f[1], f[0]) + np.deg2rad(15) * rng.standard_normal()
    if rng.random() < 0.05:
        cmd = rng.uniform(-np.pi, np.pi)
    return cmd, False

def step_pose(p, h, cmd, stop):
    dh = (cmd - h + np.pi) % (2 * np.pi) - np.pi
    h = h + np.clip(dh, -TURN * DT, TURN * DT)
    if not stop:
        p = p + SPEED * DT * np.array([np.cos(h), np.sin(h)])
    return p, h

def episode(world, delay, interval, rng, predictive=False, local_stop=False, t_max=90.0):
    start, goal, obs = world
    pos, heading = start.copy(), float(np.arctan2(*(goal - start)[::-1]))
    cmd_heading, stop = navigator(pos, heading, goal, visible(pos, obs), rng)   # fresh answer at t = 0
    pending = []                                         # (arrival time, heading, stop)
    next_query, t = interval, 0.0
    while t < t_max - 1e-9:
        if t >= next_query - 1e-9:
            seen = visible(pos, obs)
            p, h = pos.copy(), heading
            if predictive and delay > 0:
                c, s = cmd_heading, stop
                q = list(pending)
                for k in range(int(round(delay / DT))):
                    while q and q[0][0] <= t + k * DT + 1e-9:
                        _, c, s = q.pop(0)
                    p, h = step_pose(p, h, c, s)
            pending.append((t + delay, *navigator(p, h, goal, seen, rng)))
            next_query += interval
        while pending and pending[0][0] <= t + 1e-9:
            _, cmd_heading, stop = pending.pop(0)
        if local_stop and np.linalg.norm(goal - pos) < 0.5:
            stop = True
        if stop:
            d = float(np.linalg.norm(goal - pos))
            return dict(reason="success" if d < 1.0 else "wrong_stop", time=t)
        pos, heading = step_pose(pos, heading, cmd_heading, False)
        t += DT
        if any(np.linalg.norm(pos - c) < r + R_ROBOT for c, r in obs) or \
           not (R_ROBOT <= pos[0] <= 10 - R_ROBOT and R_ROBOT <= pos[1] <= 10 - R_ROBOT):
            return dict(reason="collision", time=t)
    return dict(reason="timeout", time=t_max)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]

def evaluate(delay, interval, **kw):
    rs = [episode(make_world(np.random.default_rng(10_000 + k)), delay, interval, np.random.default_rng(k), **kw) for k in range(N_EP)]
    reasons = [r["reason"] for r in rs]
    k = reasons.count("success")
    ok_t = [r["time"] for r in rs if r["reason"] == "success"]
    return dict(success=k / N_EP, ci=wilson(k, N_EP), **{x: reasons.count(x) / N_EP for x in ("collision", "wrong_stop", "timeout")},
                median_time=float(np.median(ok_t)) if ok_t else None, outcomes=[r == "success" for r in reasons])

def paired(a, b):
    """Episodes where only a succeeded / only b succeeded (same rooms and seeds)."""
    return dict(only_first=int(sum(x and not y for x, y in zip(a, b))), only_second=int(sum(y and not x for x, y in zip(a, b))))

if __name__ == "__main__":
    res, grid = {}, {}
    delays = [0.0, 0.5, 1.0, 2.0, 3.0]
    intervals = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    for d in delays:
        for i in intervals:
            r = evaluate(d, i)
            grid[f"{d}|{i}"] = r
            print(f"delay {d} interval {i}: success {r['success']:.3f} collision {r['collision']:.3f} wrong stop {r['wrong_stop']:.3f} timeout {r['timeout']:.3f}", flush=True)
    res["grid"] = {k: {a: b for a, b in v.items() if a != "outcomes"} for k, v in grid.items()}
    # one query at a time: interval equals delay
    res["sequential"] = {}
    for d in [1.0, 2.0, 3.0]:
        r = evaluate(d, d); res["sequential"][d] = {a: b for a, b in r.items() if a != "outcomes"}
        print("sequential", d, round(r["success"], 3), flush=True)
    # mitigations at interval 1 s
    mit = {}
    for d in [1.0, 2.0, 3.0]:
        base = grid[f"{d}|1.0"]
        for name, kw in [("predictive", dict(predictive=True)), ("local_stop", dict(local_stop=True)),
                         ("both", dict(predictive=True, local_stop=True))]:
            r = evaluate(d, 1.0, **kw)
            mit[f"{d}|{name}"] = dict({a: b for a, b in r.items() if a != "outcomes"}, vs_no_mitigation=paired(r["outcomes"], base["outcomes"]))
            print("mitigation", d, name, round(r["success"], 3), mit[f"{d}|{name}"]["vs_no_mitigation"], flush=True)
    res["mitigations"] = mit
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
