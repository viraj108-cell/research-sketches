"""Bootstrapped reward shaping in a gridworld: where the speedup comes from, how far past the proven
range the shaping scale can go, and what a two-state example says about that bound.

Builds on Adamczyk, Makarenko, Tiomkin, and Kulkarni, "Bootstrapped Reward Shaping" (AAAI 2025;
arXiv 2501.00989). BSRS uses the agent's current value estimate as the shaping potential,
Phi_n(s) = eta * max_a Q_n(s, a). In the tabular case the paper iterates
    T Q(s,a) = r(s,a) - eta * V(s) + gamma (1 + eta) V(s'),   V(s) = max_a Q(s, a)
on a 7 x 7 gridworld with gamma = 0.8 and proves convergence for -1 < eta < (1 - gamma)/(1 + gamma),
about 0.111 here.

Two layouts: "maze", read from the paper's Figure 3 (blocked cells in row 2, columns 0-4 and row 4,
columns 2-6; start (1, 1); goal (5, 5)), and "open", the same grid with no walls and the goal in the
corner. Reward and goal handling are my choice (the paper does not specify them): reward 1 for any
action taken in the goal cell, 0 elsewhere; moves into walls or the edge keep the agent in place.
Exact iteration treats this as a continuing problem (the goal keeps paying); Q-learning treats the
goal as terminal.

Experiments
 1. Exact iteration: sweeps to converge vs eta (20 random inits + a zero init), failures split into
    numerical divergence and timeouts, distance to the analytical fixed point
    Q* - eta/(1+eta) V*, and a prediction from the dominant local error mode.
 2. Fixed potentials at the same eta: eta/(1+eta) V* (same fixed point as BSRS), eta V*, and the
    former with noise.
 3. Two-state cycle: the worst case for the paper's bound.
 4. Q-learning, 1,000 paired seeds per eta: first episode whose greedy policy follows a shortest path,
    in episodes and in environment steps, with a paired bootstrap for changes in mean and spread.
"""
import json, os, sys
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
N, GAMMA = 7, 0.8
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
A = 4
LAYOUTS = {
    "maze": dict(walls={(2, c) for c in range(0, 5)} | {(4, c) for c in range(2, 7)}, start=(1, 1), goal=(5, 5)),
    "open": dict(walls=set(), start=(0, 0), goal=(6, 6)),
}

class Grid:
    def __init__(self, name):
        L = LAYOUTS[name]
        self.name = name
        self.cells = [(r, c) for r in range(N) for c in range(N) if (r, c) not in L["walls"]]
        idx = {rc: i for i, rc in enumerate(self.cells)}
        self.S = len(self.cells)
        self.start, self.goal = idx[L["start"]], idx[L["goal"]]
        self.NEXT = np.zeros((self.S, A), int)
        for i, (r, c) in enumerate(self.cells):
            for a, (dr, dc) in enumerate(MOVES):
                self.NEXT[i, a] = idx.get((r + dr, c + dc), i)
        self.R = np.zeros((self.S, A)); self.R[self.goal, :] = 1.0
        Q = np.zeros((self.S, A))
        while True:
            Qn = self.R + GAMMA * Q.max(1)[self.NEXT]
            if np.abs(Qn - Q).max() < 1e-13:
                break
            Q = Qn
        self.QSTAR, self.VSTAR = Qn, Qn.max(1)
        self.OPT = [set(np.flatnonzero(np.isclose(Qn[s], Qn[s].max(), atol=1e-9))) for s in range(self.S)]
        # shortest path length from start to goal (BFS)
        dist = {self.start: 0}; frontier = [self.start]
        while frontier:
            nxt = []
            for s in frontier:
                for a in range(A):
                    t = self.NEXT[s, a]
                    if t not in dist:
                        dist[t] = dist[s] + 1; nxt.append(t)
            frontier = nxt
        self.shortest = dist[self.goal]

    def iterate(self, eta, Q0, potential="bootstrap", phi_fixed=None, tol=1e-6, max_iter=5000):
        """Returns (sweeps or None, final Q, status) with status 'converged', 'diverged' or 'timeout'."""
        Q = Q0.copy()
        for it in range(1, max_iter + 1):
            phi = eta * Q.max(1) if potential == "bootstrap" else phi_fixed
            Qn = self.R - phi[:, None] + GAMMA * (phi[self.NEXT] + Q.max(1)[self.NEXT])
            if not np.isfinite(Qn).all() or np.abs(Qn).max() > 1e8:
                return None, Q, "diverged"
            if np.abs(Qn - Q).max() < tol:
                return it, Qn, "converged"
            Q = Qn
        return None, Q, "timeout"

    def policy_optimal(self, Q):
        return all(int(np.argmax(Q[s])) in self.OPT[s] for s in range(self.S) if s != self.goal)

    def two_cycle_share(self, Q):
        g = Q.argmax(1); n = self.NEXT
        return float(np.mean([n[s, g[s]] != s and n[n[s, g[s]], g[n[s, g[s]]]] == s for s in range(self.S)]))

    def q_learning(self, eta, seed, episodes=400, alpha=0.5, eps=0.1, max_steps=300):
        """Returns (first episode, counted from 1, whose greedy policy follows a shortest path; total
        environment steps up to then). Episodes = episodes + 1 and steps = None if never reached."""
        rng = np.random.default_rng(seed)
        Q = rng.uniform(0, 1, (self.S, A)) * 0.01
        steps_total = 0
        for ep in range(episodes):
            s = self.start
            for _ in range(max_steps):
                a = rng.integers(A) if rng.random() < eps else int(np.argmax(Q[s] + 1e-9 * rng.random(A)))
                s2 = self.NEXT[s, a]; done = (s == self.goal)
                v, v_next = Q[s].max(), (0.0 if done else Q[s2].max())
                shaped = self.R[s, a] + eta * (GAMMA * v_next - v)
                Q[s, a] += alpha * (shaped + GAMMA * v_next - Q[s, a])
                steps_total += 1
                if done:
                    break
                s = s2
            g, k = self.start, 0
            while g != self.goal and k <= self.shortest:
                g = self.NEXT[g, int(np.argmax(Q[g]))]; k += 1
            if g == self.goal and k == self.shortest:
                return ep + 1, steps_total
        return episodes + 1, None

def amplification(g, eta, horizon=200):
    """Worst-case growth of an error under the linearized update with the optimal greedy policy held
    fixed: max over sweeps n of ||M^n|| (max row sum), M = gamma(1 + eta) P - eta I. Also returns the
    longest path to the goal under that policy."""
    nxt = g.NEXT[np.arange(g.S), g.QSTAR.argmax(1)]
    P = np.zeros((g.S, g.S)); P[np.arange(g.S), nxt] = 1
    M = GAMMA * (1 + eta) * P - eta * np.eye(g.S)
    Mn, peak = np.eye(g.S), 1.0
    for _ in range(horizon):
        Mn = M @ Mn; peak = max(peak, float(np.abs(Mn).sum(1).max()))
    longest = 0
    for s in range(g.S):
        k, t = 0, s
        while t != g.goal:
            t = nxt[t]; k += 1
        longest = max(longest, k)
    return peak, longest, float(max(abs(np.linalg.eigvals(M))))

def predicted_sweeps(eta, base):
    """Dominant local error mode: a uniform shift of all values. Without shaping it shrinks by gamma per
    sweep; under BSRS by gamma(1 + eta) - eta."""
    return base * np.log(GAMMA) / np.log(GAMMA - eta * (1 - GAMMA))

def two_state(eta, steps=40):
    """Two states that map to each other, zero reward. The alternating error (+e, -e) is multiplied by
    -(gamma(1 + eta) + eta) per sweep; the paper's bound is where its size reaches 1."""
    v = np.array([1.0, -1.0]); traj = [1.0]
    for _ in range(steps):
        v = GAMMA * (1 + eta) * v[::-1] - eta * v; traj.append(float(np.abs(v).max()))
    return traj

def run_grid(name, etas, n_seeds_q):
    g = Grid(name)
    inits = [np.random.default_rng(k).uniform(0, 1, (g.S, A)) for k in range(20)]
    exp1 = {}
    for eta in etas:
        its, opt, stat, cyc, dist = [], 0, {"converged": 0, "diverged": 0, "timeout": 0}, [], []
        qinf = g.QSTAR - eta / (1 + eta) * g.VSTAR[:, None] if eta > -1 else None
        for Q0 in inits:
            it, Q, st = g.iterate(eta, Q0)
            stat[st] += 1
            if st == "converged":
                its.append(it); opt += g.policy_optimal(Q); dist.append(float(np.abs(Q - qinf).max()))
            else:
                cyc.append(g.two_cycle_share(Q))
        z = g.iterate(eta, np.zeros((g.S, A)))
        exp1[f"{eta:.2f}"] = dict(mean_sweeps=float(np.mean(its)) if its else None, sd_sweeps=float(np.std(its)) if its else None,
                                 **stat, policy_optimal=int(opt), zero_init=z[2], zero_init_sweeps=z[0],
                                 max_dist_to_fixed_point=max(dist) if dist else None,
                                 two_cycle_share_in_failed_runs=float(np.mean(cyc)) if cyc else None)
    base = exp1["0.00"]["mean_sweeps"]
    for e in exp1:
        exp1[e]["predicted_sweeps"] = float(predicted_sweeps(float(e), base))
    ok = [e for e in exp1 if exp1[e]["converged"] == 20 and float(e) > 0]
    best = min(ok, key=lambda e: exp1[e]["mean_sweeps"])
    first_fail = min((float(e) for e in exp1 if exp1[e]["converged"] < 20 and float(e) > 0), default=None)
    print(name, "baseline", base, "best no-failure eta", best, exp1[best]["mean_sweeps"], "first failure at", first_fail, flush=True)

    exp2 = {}
    rng = np.random.default_rng(7)
    for eta in [0.1, 0.2, 0.25, 0.3, 0.4]:
        row = {}
        for label, phi in [("bootstrap", None), ("fixed eta/(1+eta) V*", eta / (1 + eta) * g.VSTAR), ("fixed eta V*", eta * g.VSTAR),
                           ("fixed eta/(1+eta) V* + noise 0.3", eta / (1 + eta) * (g.VSTAR + 0.3 * rng.standard_normal(g.S)))]:
            res = [g.iterate(eta, Q0, potential="bootstrap" if phi is None else "fixed", phi_fixed=phi) for Q0 in inits]
            conv = [r[0] for r in res if r[2] == "converged"]
            row[label] = dict(mean_sweeps=float(np.mean(conv)) if conv else None, failed=20 - len(conv))
        exp2[f"{eta:.2f}"] = row

    exp4 = {}
    if n_seeds_q:
        q_etas = [0.0, 0.1, 0.2, 0.3, -0.3]
        raw = {eta: [g.q_learning(eta, s) for s in range(n_seeds_q)] for eta in q_etas}
        boot = np.random.default_rng(99)
        base_ep = np.array([r[0] for r in raw[0.0]], float)
        for eta in q_etas:
            ep = np.array([r[0] for r in raw[eta]], float)
            st = np.array([r[1] if r[1] is not None else np.nan for r in raw[eta]], float)
            d_mean, d_sd = [], []
            for _ in range(2000):
                i = boot.integers(0, n_seeds_q, n_seeds_q)      # paired: same seeds for both settings
                d_mean.append(ep[i].mean() - base_ep[i].mean()); d_sd.append(ep[i].std(ddof=1) - base_ep[i].std(ddof=1))
            exp4[str(eta)] = dict(mean=float(ep.mean()), median=float(np.median(ep)), sd=float(ep.std(ddof=1)),
                                  p90=float(np.percentile(ep, 90)), p99=float(np.percentile(ep, 99)),
                                  never=int(np.isnan(st).sum()), median_steps=float(np.nanmedian(st)),
                                  mean_change_vs_0_ci=[float(np.percentile(d_mean, 2.5)), float(np.percentile(d_mean, 97.5))],
                                  sd_change_vs_0_ci=[float(np.percentile(d_sd, 2.5)), float(np.percentile(d_sd, 97.5))])
            print(name, "q-learning eta", eta, {k: (np.round(v, 1) if not isinstance(v, int) else v) for k, v in exp4[str(eta)].items()}, flush=True)
    amp = {f"{eta:.2f}": dict(zip(("peak", "longest_path", "spectral_radius"), amplification(g, eta))) for eta in [0.1, 0.2, 0.3, 0.4, 0.5]}
    return dict(states=g.S, shortest_path=g.shortest, amplification=amp, best_no_failure_eta=best, first_failure_eta=first_fail,
                exp1=exp1, exp2=exp2, exp4=exp4)

if __name__ == "__main__":
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    etas = sorted(set([round(-0.5 + 0.05 * i, 2) + 0.0 for i in range(25)] + [round(0.2 + 0.01 * i, 2) for i in range(16)]))
    out = dict(bound=(1 - GAMMA) / (1 + GAMMA),
               two_state={f"{e:.4f}": two_state(e) for e in [0.10, 1 / 9, 0.12, 0.28]})
    for name in ["maze", "open"]:
        out[name] = run_grid(name, etas, n_q)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    import plot; plot.main()
