"""SkyDummy-style drone-assisted dummies against attackers that use geometry and movement.

Builds on Kadali, Lim, Newaz, Chae, and Lee, "SkyDummy: Personal Drone-Assisted Dummy Generation
Strategies for Preserving Location Privacy" (IEEE MASS 2024). In SkyDummy the user generates k-1
dummy locations, a personal drone flying near the user generates k'-1 more, and the user sends its
real location plus k''-1 of the pooled dummies to the location server (k = k' = k''). The paper
measures privacy by the combined cloaking area (convex hull) and how little the user's and the
drone's hulls overlap, and notes that it does not model a specific inference attack.

My rebuild, using the paper's stated settings where given:
  * 1,000 m x 1,000 m area, user speed 1 m/s (random waypoint, legs 50 to 300 m, no pause),
    drone speed 2 m/s, communication radius r = 25 m, delta = 5 degrees, mean query interval 50 s
    (exponential), k = 6 unless varied.
  * Drone mobility: Circular (the paper's main model): N = 8 waypoints at equal angles on a circle
    of radius 0.75 r around the user's current position, flown anticlockwise. (The circle radius is
    my choice; the paper's value was not in my reading.)
  * User dummies: uniform in a disc of radius r around the user.
  * Drone dummies:
      Rand  uniform in a disc of radius r around the drone
      Dist  around the drone at distance between r/2 and r
      Lazy  like Dist, but after receiving a request the drone waits until it is r/2..r from the
            user and roughly perpendicular to the user's motion (90 or 270 degrees, +-delta), then
            generates its dummies. Drone dummies closer than r/4 (my threshold) to a user dummy are
            moved a random distance along the line away from that user dummy, staying within r
            of the drone. (Simplified from the paper's description.)
  Radii are drawn uniformly between their limits, as in the paper.
  * The user sends its real location plus k-1 dummies picked at random from the 2k-2 pooled ones.
  * Walk-pooled and Walk (MY additions, not in the paper): k-1 persistent virtual walkers that start
    within r of the drone and then move exactly like the user (random waypoint, 1 m/s). In
    Walk-pooled they replace the drone's dummies and go into the pool like any other drone dummies;
    in Walk they are sent directly as the k-1 dummies. They are computed coordinates.
  * Server timestamps are the time the query is actually sent (for Lazy, after the drone has
    waited for a suitable position), while the real location is where the user was when it asked.

Attackers (none of these is in the paper; they are my additions):
  uniform  picks one of the k locations at random: 1/k
  center   picks the location nearest the centroid of the other k-1
  outlier  picks the location farthest from the centroid of the other k-1
  path     finds the sequence of locations, one per query, whose implied speed best matches a
           pedestrian (1 m/s), by dynamic programming (Viterbi) over all queries; reports how often
           that path goes through the real location. Also run with a wrong speed guess (0.7 and
           1.4 m/s), and with the speed estimated from the queries themselves (the speed in
           0.5..2.0 m/s whose best path fits best).
Each setting: 200 runs of 40 queries.
"""
import json, os
import numpy as np
from scipy.spatial import ConvexHull

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
AREA, V_USER, V_DRONE, R, DELTA, MEAN_GAP = 1000.0, 1.0, 2.0, 25.0, np.radians(5), 50.0
N_WP, ORBIT = 8, 0.75 * R
DT = 0.5                                       # simulation step (s)

def disc(rng, center, radius, n, rmin=0.0, area_uniform=False):
    """Random points around center. As in the paper, the radius is drawn uniformly (not uniform
    over area) unless area_uniform is set."""
    a = rng.uniform(0, 2 * np.pi, n)
    rr = np.sqrt(rng.uniform(rmin ** 2, radius ** 2, n)) if area_uniform else rng.uniform(rmin, radius, n)
    return center + np.c_[rr * np.cos(a), rr * np.sin(a)]

def simulate(rng, strategy, k=6, n_queries=40, real_at_send=False):
    t_query = np.cumsum(rng.exponential(MEAN_GAP, n_queries))
    user = rng.uniform(100, AREA - 100, 2); wp = None
    drone = user + np.array([ORBIT, 0.0]); wp_idx = 1
    heading = np.array([1.0, 0.0]); waiting = None; waits = []; t_sent = []; pool_hull = []; n_capped = [0]
    walkers = disc(rng, drone, R, k - 1); wwp = [None] * (k - 1)
    q = 0; t = 0.0
    real, sent = [], []
    while q < n_queries:
        # user: random waypoint with legs of 50-300 m
        if wp is None or np.linalg.norm(wp - user) < V_USER * DT:
            while True:
                cand = user + disc(rng, np.zeros(2), 300.0, 1, rmin=50.0, area_uniform=True)[0]
                if (0 <= cand).all() and (cand <= AREA).all():
                    wp = cand; break
        heading = (wp - user) / np.linalg.norm(wp - user)
        user = user + heading * V_USER * DT
        # drone: circular waypoints around the user's current position, anticlockwise
        target = user + ORBIT * np.array([np.cos(2 * np.pi * wp_idx / N_WP), np.sin(2 * np.pi * wp_idx / N_WP)])
        d = target - drone; dist = np.linalg.norm(d)
        if dist <= V_DRONE * DT:
            drone = target; wp_idx = (wp_idx + 1) % N_WP
        else:
            drone = drone + d / dist * V_DRONE * DT
        if strategy.startswith("Walk"):
            for j in range(k - 1):
                if wwp[j] is None or np.linalg.norm(wwp[j] - walkers[j]) < V_USER * DT:
                    while True:
                        cand = walkers[j] + disc(rng, np.zeros(2), 300.0, 1, rmin=50.0, area_uniform=True)[0]
                        if (0 <= cand).all() and (cand <= AREA).all():
                            wwp[j] = cand; break
                h = (wwp[j] - walkers[j]) / np.linalg.norm(wwp[j] - walkers[j])
                walkers[j] = walkers[j] + h * V_USER * DT
        t += DT
        if waiting is None and t >= t_query[q]:
            waiting = dict(real=user.copy(), ud=disc(rng, user, R, k - 1))   # user asks the drone
        if waiting is not None:
            rel = drone - user; dd = np.linalg.norm(rel)
            ready = True
            if strategy == "Lazy":
                # the drone waits until it is r/2..r from the user and roughly perpendicular to the
                # user's direction of travel, then generates its dummies (paper's Lazy timing)
                ready = R / 2 <= dd <= R and abs(np.arccos(np.clip(rel @ heading / dd, -1, 1)) - np.pi / 2) <= DELTA
                if not ready and t - t_query[q] > 120:                         # safety cap, rarely hit
                    ready = True; n_capped[0] += 1
            if ready:
                ud = waiting["ud"]
                if strategy == "Rand":
                    dd_ = disc(rng, drone, R, k - 1)
                elif strategy in ("Dist", "Lazy"):
                    dd_ = disc(rng, drone, R, k - 1, rmin=R / 2)
                else:                                                          # Walk / Walk-pooled
                    dd_ = walkers.copy()
                if strategy == "Lazy":
                    # relocate drone dummies that sit too close (< r/4, my threshold) to a user dummy:
                    # move them a random distance along the line from that user dummy, staying
                    # within r of the drone
                    for i in range(len(dd_)):
                        for u in ud:
                            v = dd_[i] - u; nv = np.linalg.norm(v)
                            if nv < R / 4:
                                dirn = v / nv if nv > 0 else np.array([1.0, 0.0])
                                # largest step s with |dd_ + s*dirn - drone| <= R
                                w = dd_[i] - drone; b = w @ dirn; c = w @ w - R * R
                                smax = max(-b + np.sqrt(max(b * b - c, 0)), 0)
                                dd_[i] = dd_[i] + dirn * rng.uniform(0, smax)
                                break
                pool = np.vstack([ud, dd_])
                pick = walkers.copy() if strategy == "Walk" else pool[rng.choice(len(pool), k - 1, replace=False)]
                if real_at_send:
                    waiting["real"] = user.copy()
                locs = np.vstack([waiting["real"], pick])
                perm = rng.permutation(k)
                real.append(int(np.argmin(perm))); sent.append(locs[perm]); t_sent.append(t); waits.append(t - t_query[q])
                pool_hull.append(ConvexHull(np.vstack([waiting["real"], pool])).volume)
                waiting = None; q += 1
    simulate.last_waits = waits
    return np.array(t_sent), np.array(sent), np.array(real), float(np.mean(pool_hull))

def center_attack(sent, real, farthest=False):
    k = sent.shape[1]
    loo = (sent.sum(axis=1, keepdims=True) - sent) / (k - 1)
    d = np.linalg.norm(sent - loo, axis=2)
    return float(np.mean((np.argmax(d, axis=1) if farthest else np.argmin(d, axis=1)) == real))

def path_attack(t_query, sent, real, v=V_USER):
    n, k, _ = sent.shape
    cost = np.zeros(k); back = np.zeros((n, k), int)
    for t in range(1, n):
        gap = t_query[t] - t_query[t - 1]
        dist = np.linalg.norm(sent[t][:, None, :] - sent[t - 1][None, :, :], axis=2)   # (k_now, k_prev)
        step = (dist / gap - v) ** 2
        tot = cost[None, :] + step
        back[t] = np.argmin(tot, axis=1); cost = tot[np.arange(k), back[t]]
    path = np.zeros(n, int); path[-1] = int(np.argmin(cost))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return float(np.mean(path == real))

def path_cost(t_query, sent, v):
    n, k, _ = sent.shape; cost = np.zeros(k)
    for t in range(1, n):
        gap = t_query[t] - t_query[t - 1]
        dist = np.linalg.norm(sent[t][:, None, :] - sent[t - 1][None, :, :], axis=2)
        cost = (cost[None, :] + (dist / gap - v) ** 2).min(axis=1)
    return cost.min()

def path_attack_estimated(t_query, sent, real):
    """Attacker does not know the speed: tries 0.5..2.0 m/s and keeps the best-fitting one."""
    grid = np.arange(0.5, 2.01, 0.1)
    v = grid[int(np.argmin([path_cost(t_query, sent, g) for g in grid]))]
    return path_attack(t_query, sent, real, v)

def areas(sent, real):
    comb = np.mean([ConvexHull(s).volume for s in sent])
    return float(comb)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    strategies = ["Rand", "Dist", "Lazy", "Lazy-fresh", "Walk-pooled", "Walk"]
    def sim_for(rng, s, **kw):
        # Lazy-fresh: Lazy, but the user's location is taken when the query is actually sent
        return simulate(rng, "Lazy", real_at_send=True, **kw) if s == "Lazy-fresh" else simulate(rng, s, **kw)
    res = {}
    for s in strategies:
        rows = []; waits = []
        for rep in range(200):
            tq, sent, real, ph = sim_for(np.random.default_rng(rep), s)
            waits.append(float(np.mean(simulate.last_waits)))
            rows.append(dict(center=center_attack(sent, real), outlier=center_attack(sent, real, True), pool_hull=ph,
                             path=path_attack(tq, sent, real), path_v07=path_attack(tq, sent, real, 0.7),
                             path_v14=path_attack(tq, sent, real, 1.4), path_est=path_attack_estimated(tq, sent, real),
                             sent_hull=areas(sent, real)))
        res[s] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        res[s]["mean_wait_s"] = float(np.mean(waits))
        res[s]["path_ci95"] = float(1.96 * np.std([r["path"] for r in rows]) / np.sqrt(len(rows)))
        res[s]["center_ci95"] = float(1.96 * np.std([r["center"] for r in rows]) / np.sqrt(len(rows)))
        print(s, {kk: round(vv, 3) for kk, vv in res[s].items()}, flush=True)
    ks = [3, 6, 9, 13, 17, 23]
    byk = {}
    for s in strategies:
        for k in ks:
            rows = []
            for rep in range(40):
                tq, sent, real, _ = sim_for(np.random.default_rng(1000 + rep), s, k=k)
                rows.append(dict(center=center_attack(sent, real), path=path_attack(tq, sent, real)))
            byk[f"{s}|{k}"] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        print(s, {k: (round(byk[f'{s}|{k}']['center'], 2), round(byk[f'{s}|{k}']['path'], 2)) for k in ks}, flush=True)
    json.dump(dict(k6=res, by_k=byk), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    cols = {"Rand": "#718096", "Dist": "#2b6cb0", "Lazy": "#2f855a", "Lazy-fresh": "#68d391", "Walk-pooled": "#d69e2e", "Walk": "#c05621"}
    for s in strategies:
        axes[0].plot(ks, [100 * byk[f"{s}|{k}"]["center"] for k in ks], "o-", color=cols[s], label=s if not s.startswith("Walk") else s + " (mine)")
        axes[1].plot(ks, [100 * byk[f"{s}|{k}"]["path"] for k in ks], "o-", color=cols[s], label=s)
    for ax in axes:
        ax.plot(ks, [100 / k for k in ks], ":", color="#2d3748", label="random guess (1/k)")
        ax.set_xlabel("k (locations per query)"); ax.set_ylabel("Attacker finds the real location (%)")
    axes[0].set_title("Center attack: location nearest the middle of the rest", fontsize=10)
    axes[1].set_title("Path attack: sequence that best matches walking speed", fontsize=10)
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "attacks_vs_k.png"), dpi=150); plt.close()
