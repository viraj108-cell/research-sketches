"""Congestion at a swarm's collection zone: can a queueing model predict it?

Motivation: Gonzalez and Lu, "Congestion Mitigation for Foraging Robot Swarms Using Spiral Path
Strategies" (IEEE IRCE 2025), which studies crowding near the central collection zone and compares
square and circular congestion-aware return paths in ARGoS. I only had the abstract, so the return
strategies below are MY OWN simple versions, in a simple 2D simulation (not ARGoS).

Model
  * 20 m x 20 m arena, collection zone (nest) of radius 0.5 m at the center. Robots are discs of
    radius 0.085 m moving at up to 0.3 m/s (roughly iAnt-sized), time step 0.1 s.
    Robots dropping off stay put and act as obstacles for the others.
  * Each robot alternates: search (a random time, mean 20 s, standing in for finding a resource
    somewhere in the arena; the robot is placed at a random spot 3 to 9 m from the nest), return to
    the nest, drop off (3 s inside the nest), leave outward.
  * Local avoidance: robots closer than 0.4 m push apart.
  * Return strategies:
      direct     head straight for the nest center
      entries    4 entry points on the nest edge; head for the nearest free-ish one (least crowded
                 within 1 m), then into the nest
      ring       head for a counterclockwise ring 1.2 m from the center; on reaching it, commit to the
                 next of 4 exits ahead, circulate to it, then go straight in (a one-way lane, my
                 version of a circular path)
Measured: returns per minute (throughput), close-proximity events within 3 m of the nest (a pair
closer than 0.22 m, counted again only after it separates beyond 0.4 m), the approach delay (time
from first coming within 2 m of the nest to finishing the drop-off), arrivals into the 2 m circle,
and the time-averaged number of robots within 2 m (returning or dropping).

Crowding model, fitted only on swarms of 10 to 40 robots and checked on larger ones: each robot
near the nest slows the others, W = S0 + b * L, with L the time-averaged number of robots within 2 m
(measured). Combined with Little's law (L = lambda * W) it forecasts W from the arrival rate alone:
W = S0 / (1 - b * lambda). The first 120 s of each run are discarded as warm-up.
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
HALF, NEST, RAD, V, DT = 10.0, 0.5, 0.085, 0.3, 0.1
SAFE, RING, NEAR = 0.4, 1.2, 2.0
DROP = 3.0                               # time to drop off a resource inside the nest (s)
CONTACT = 0.22                          # centers closer than this count as a contact (near-collision)
ENTRIES = NEST * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)

def simulate(n, strategy, duration=900.0, warmup=120.0, seed=0, mean_search=20.0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-HALF, HALF, (n, 2))
    state = np.zeros(n, int)               # 0 search, 1 return, 2 drop, 3 leave
    phase = np.zeros(n, int)               # ring only: 0 approach ring, 1 circulate, 2 enter
    exit_ang = np.zeros(n)
    timer = rng.exponential(mean_search, n)
    target_entry = np.full(n, -1)
    t_near = np.full(n, np.nan)
    arrivals_near, returns, delays, events = 0, 0, [], 0
    occupancy = 0.0
    close = np.zeros((n, n), bool)
    steps = int(duration / DT); w0 = int(warmup / DT)
    entry_angles = np.array([0, np.pi / 2, np.pi, -np.pi / 2])
    for step in range(steps):
        t = step * DT; measuring = step >= w0
        # --- drop-offs in progress (robots stay put while dropping) ---
        dropping = state == 2
        timer[dropping] -= DT
        done = dropping & (timer <= 0)
        if done.any():
            if measuring:
                returns += done.sum()
                ok = done & ~np.isnan(t_near)
                delays += list(t - t_near[ok])
            t_near[done] = np.nan
            state[done] = 3
        # --- search ---
        s0 = state == 0
        timer[s0] -= DT
        found = s0 & (timer <= 0)
        if found.any():
            k = found.sum(); ang = rng.uniform(0, 2 * np.pi, k); r = rng.uniform(3, 9, k)
            pos[found] = np.c_[r * np.cos(ang), r * np.sin(ang)]
            state[found] = 1; target_entry[found] = -1; phase[found] = 0
        dist_c = np.linalg.norm(pos, axis=1)
        newly_near = (state == 1) & (dist_c < NEAR) & np.isnan(t_near)
        t_near[newly_near] = t
        if measuring:
            arrivals_near += newly_near.sum()
            occupancy += np.sum(((state == 1) & (dist_c < NEAR)) | (state == 2)) * DT
        arrived = (state == 1) & (dist_c < NEST)
        state[arrived] = 2; timer[arrived] = DROP
        leaving = state == 3
        back_out = leaving & (dist_c > 2.5)
        state[back_out] = 0; timer[back_out] = rng.exponential(mean_search, back_out.sum())
        # --- desired velocity ---
        vel = np.zeros((n, 2))
        ret = np.where(state == 1)[0]
        if len(ret):
            p = pos[ret]; dc = np.maximum(np.linalg.norm(p, axis=1), 1e-9)
            if strategy == "direct":
                goal = -p
            elif strategy == "entries":
                busy = np.where((state == 1) | (state == 2))[0]
                for j, i in enumerate(ret):
                    if target_entry[i] < 0 or dc[j] > NEAR:
                        crowd = np.array([np.sum(np.linalg.norm(pos[busy] - e, axis=1) < 1.0) for e in ENTRIES])
                        dist_e = np.linalg.norm(ENTRIES - p[j], axis=1)
                        target_entry[i] = int(np.argmin(dist_e + 0.5 * crowd))
                goal = ENTRIES[target_entry[ret]] * 0.5 - p
            else:  # ring with explicit phases: approach, circulate counterclockwise, enter at the committed exit
                ang = np.arctan2(p[:, 1], p[:, 0])
                goal = np.zeros_like(p)
                for j, i in enumerate(ret):
                    if phase[i] == 0 and dc[j] <= RING + 0.05:
                        phase[i] = 1
                        ahead = (entry_angles - ang[j]) % (2 * np.pi)            # next exit counterclockwise
                        ahead[ahead < 0.2] += 2 * np.pi
                        exit_ang[i] = ang[j] + ahead.min()
                    if phase[i] == 1:
                        rem = (exit_ang[i] - ang[j]) % (2 * np.pi)
                        if rem < 0.08 or rem > 2 * np.pi - 0.08:
                            phase[i] = 2
                    if phase[i] == 0:
                        goal[j] = -p[j]
                    elif phase[i] == 1:
                        tangent = np.array([-p[j, 1], p[j, 0]]) / dc[j]
                        goal[j] = tangent - 2.0 * (dc[j] - RING) * p[j] / dc[j]
                    else:
                        goal[j] = -p[j]
            vel[ret] = goal / np.maximum(np.linalg.norm(goal, axis=1, keepdims=True), 1e-9) * V
        lv = state == 3
        if lv.any():
            p = pos[lv]; vel[lv] = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9) * V
        # --- avoidance near the nest: dropping robots act as fixed obstacles ---
        active = np.where(state != 0)[0]
        if len(active) > 1:
            pa = pos[active]
            d = pa[:, None, :] - pa[None, :, :]
            dist = np.linalg.norm(d, axis=2) + np.eye(len(active)) * 1e9
            unit = d / np.maximum(dist, 1e-6)[:, :, None]
            push = np.where((dist < SAFE)[:, :, None], unit * (SAFE - dist)[:, :, None], 0).sum(axis=1)
            movable = state[active] != 2
            vel[active[movable]] += 1.0 * push[movable]
            sp = np.linalg.norm(vel[active], axis=1, keepdims=True)
            vel[active] = np.where(sp > V, vel[active] / np.maximum(sp, 1e-9) * V, vel[active])
            # close-proximity events near the nest, with hysteresis: a pair counts once when it comes
            # closer than CONTACT, and can count again only after separating beyond SAFE
            near_nest = np.linalg.norm(pa, axis=1) < 3.0
            pair_near = near_nest[:, None] & near_nest[None, :]
            sub_close = close[np.ix_(active, active)]
            new_ev = (dist < CONTACT) & ~sub_close & pair_near
            if measuring:
                events += int(np.triu(new_ev).sum())
            sub_close = (sub_close | (dist < CONTACT)) & (dist < SAFE)
            close[:] = False
            close[np.ix_(active, active)] = sub_close
        else:
            close[:] = False
        vel[state == 2] = 0.0
        pos += vel * DT
    T = duration - warmup
    return dict(throughput=returns / (T / 60), events=events / (T / 60),
                delay_mean=float(np.mean(delays)) if delays else float("nan"),
                arrivals_per_s=arrivals_near / T, occupancy=occupancy / T)

def md1_wait(lam, s):
    rho = lam * s
    return float("inf") if rho >= 1 else lam * s * s / (2 * (1 - rho))

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ns = [5, 10, 20, 40, 80, 120, 160, 240]
    strategies = ["direct", "entries", "ring"]
    res = {}
    for s in strategies:
        for n in ns:
            rs = [simulate(n, s, seed=k) for k in range(3)]
            res[f"{s}|{n}"] = {key: float(np.mean([r[key] for r in rs])) for key in rs[0]}
            print(s, n, {k: round(v, 3) for k, v in res[f"{s}|{n}"].items()}, flush=True)
    # Crowding model, fitted only on swarms of 10 to 40 robots: each robot near the nest adds delay,
    # W = S0 + b * L, with L the time-averaged number of robots near the nest MEASURED in the simulation.
    # Check 1: does W vs measured L stay linear at larger swarms?  Check 2 (forecast): combine with
    # Little's law, L = lambda * W, to predict W from the arrival rate alone: W = S0 / (1 - b * lambda).
    pred = {}
    for s in strategies:
        small = [n for n in ns if 10 <= n <= 40]
        L = np.array([res[f"{s}|{n}"]["occupancy"] for n in small]); W = np.array([res[f"{s}|{n}"]["delay_mean"] for n in small])
        b, S0 = np.polyfit(L, W, 1)
        for n in ns:
            lam = res[f"{s}|{n}"]["arrivals_per_s"]; Lm = res[f"{s}|{n}"]["occupancy"]
            pred[f"{s}|{n}"] = dict(from_measured_L=float(S0 + b * Lm),
                                    from_arrival_rate=float(S0 / (1 - b * lam)) if b * lam < 1 else float("inf"),
                                    littles_law_check=float(lam * res[f"{s}|{n}"]["delay_mean"] / max(Lm, 1e-9)),
                                    S0=float(S0), b=float(b))
    json.dump(dict(sim=res, predictions=pred), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for s in strategies:
        print(s, [(n, round(res[f"{s}|{n}"]["delay_mean"], 2), round(pred[f"{s}|{n}"]["from_measured_L"], 2), round(pred[f"{s}|{n}"]["from_arrival_rate"], 2), round(pred[f"{s}|{n}"]["littles_law_check"], 2)) for n in ns])
    cols = {"direct": "#c53030", "entries": "#dd6b20", "ring": "#2b6cb0"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for s in strategies:
        axes[0].plot(ns, [res[f"{s}|{n}"]["throughput"] for n in ns], "o-", color=cols[s], label=s)
        axes[1].plot(ns, [res[f"{s}|{n}"]["events"] / res[f"{s}|{n}"]["throughput"] for n in ns], "o-", color=cols[s], label=s)
        axes[2].plot([res[f"{s}|{n}"]["occupancy"] for n in ns], [res[f"{s}|{n}"]["delay_mean"] for n in ns], "o-", color=cols[s], label=f"{s}: simulated")
        Ls = np.array([res[f"{s}|{n}"]["occupancy"] for n in ns])
        axes[2].plot(Ls, pred[f"{s}|5"]["S0"] + pred[f"{s}|5"]["b"] * Ls, "--", color=cols[s], lw=1, label=f"{s}: line fitted on 10-40 robots")
    axes[0].set_ylabel("Returns per minute"); axes[1].set_ylabel("Close-proximity events near the nest\nper returned resource")
    axes[2].set_ylabel("Approach delay W (s)"); axes[2].set_xlabel("Robots near the nest, time-averaged (L)")
    for ax in axes[:2]: ax.set_xlabel("Robots")
    axes[0].legend(fontsize=8); axes[2].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "swarm.png"), dpi=150); plt.close()
