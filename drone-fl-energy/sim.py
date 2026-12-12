"""Drone federated distillation: when does adjusting power during upload stop paying off?

Model (simplified from the setting in Yao, Cal, Sun, IEEE IoT Journal 2025):
  - Each drone trains locally (C_i CPU cycles). At CPU frequency f, compute time C_i/f,
    compute energy kappa * C_i * f^2.
  - Each drone uploads its student model (S bits) over bandwidth b_i at power p:
    rate = b_i * log2(1 + p * g * h / (N0 * b_i)), where g is the path gain measured at
    the start of the round and h is how the channel changes afterwards.
  - Every drone must finish within the round deadline T. A round fails if any drone is late.

Planning (Experiment 1): choose the bandwidth split and, per drone, CPU speed and power to
minimize total energy subject to the deadline and the power cap (feasibility is checked).

Experiment 2: during upload the channel changes block by block (block fading). Strategies:
  A. static:    keep the planned power for the whole upload
  B. slack s:   plan for a deadline of (1 - s) * T, then keep that power
  C. adaptive:  each block, set power to hold the planned rate, using an estimate of the
                block's channel; the estimate has log-normal error with std sigma_e
                (sigma_e = 0 means perfect knowledge). Power is capped at P_MAX.
"""
import json, os, warnings
import numpy as np
from scipy.optimize import minimize_scalar, minimize

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

N = 10
B_TOTAL = 10e6                       # 10 MHz shared
N0 = 10 ** (-114 / 10) * 1e-3        # -114 dBm/Hz, as in the paper
KAPPA = 1e-28
F_MAX = 2e9
P_MAX = 0.5
T = 3.0
S = 1e6                              # 1 Mbit student model
BLOCKS = 10                          # channel blocks during one upload

def layout(rng):
    dist = rng.uniform(50, 150, N)
    g = 1e-3 * dist ** (-2.2)        # -30 dB at 1 m, path-loss exponent 2.2
    C = rng.uniform(0.6e9, 1.4e9, N)
    return g, C

def power_for(t_x, b, g):
    return (N0 * b / g) * (2 ** (S / (b * t_x)) - 1)

def best_split(C, b, g, Tdl):
    """minimum-energy (f, p) for one drone with bandwidth b and deadline Tdl; None if infeasible."""
    t_c_min = C / F_MAX
    # largest upload time is Tdl - t_c_min; check the power cap there
    if t_c_min >= Tdl or power_for(Tdl - t_c_min, b, g) > P_MAX:
        return None
    # smallest feasible upload time under the power cap (bisection)
    lo, hi = 1e-6, Tdl - t_c_min
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_for(mid, b, g) > P_MAX else (lo, mid)
    t_x_min = hi
    def energy(t_c):
        t_x = Tdl - t_c
        return KAPPA * C ** 3 / t_c ** 2 + power_for(t_x, b, g) * t_x
    res = minimize_scalar(energy, bounds=(t_c_min, Tdl - t_x_min), method="bounded", options={"xatol": 1e-7})
    t_c = res.x; t_x = Tdl - t_c
    return dict(E=res.fun, f=C / t_c, p=power_for(t_x, b, g), t_c=t_c, t_x=t_x, b=b)

def plan_round(g, C, Tdl, equal_bw=False):
    if equal_bw:
        b = np.full(N, B_TOTAL / N)
        plans = [best_split(C[i], b[i], g[i], Tdl) for i in range(N)]
        return plans if all(plans) else None
    def obj(w):
        w = np.abs(w) / np.abs(w).sum()
        tot = 0
        for i in range(N):
            pl = best_split(C[i], w[i] * B_TOTAL, g[i], Tdl)
            tot += pl["E"] if pl else 1e3
        return tot
    res = minimize(obj, np.ones(N) / N, method="SLSQP", bounds=[(1e-3, 1)] * N,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 300, "ftol": 1e-12})
    w = np.abs(res.x) / np.abs(res.x).sum()
    plans = [best_split(C[i], w[i] * B_TOTAL, g[i], Tdl) for i in range(N)]
    return plans if all(plans) else None

def max_cpu_baseline(g, C):
    """equal bandwidth, CPU at full speed, lowest power that meets the deadline."""
    b = B_TOTAL / N; E = 0
    for i in range(N):
        t_x = T - C[i] / F_MAX
        p = power_for(t_x, b, g[i])
        if p > P_MAX: return None
        E += KAPPA * C[i] * F_MAX ** 2 + p * t_x
    return E

def channel_blocks(rng, K_db):
    """per-block Rician fading power (mean 1). K = line-of-sight to scattered power ratio.
    Air-to-ground drone links usually have a strong line of sight (K around 5 to 15 dB)."""
    K = 10 ** (K_db / 10)
    los = np.sqrt(K / (K + 1))
    sc = np.sqrt(1 / (2 * (K + 1))) * (rng.standard_normal((N, BLOCKS)) + 1j * rng.standard_normal((N, BLOCKS)))
    return np.abs(los + sc) ** 2

def run_upload(pl, g, h_blocks, mode, sigma_e, rng):
    """simulate one drone's upload block by block; returns (energy, finish_time)."""
    b, p_plan = pl["b"], pl["p"]
    rate_plan = S / pl["t_x"]
    block_len = pl["t_x"] / BLOCKS                 # blocks are paced on the planned upload time
    sent, t, E = 0.0, pl["t_c"], KAPPA * (pl["f"] ** 2) * (pl["f"] * pl["t_c"])
    k = 0
    while sent < S - 1e-6:
        h = h_blocks[min(k, BLOCKS - 1)]           # after the planned blocks, the last state persists
        if mode == "adaptive":
            h_est = h * np.exp(sigma_e * rng.standard_normal())
            p = min(P_MAX, p_plan / h_est)
        else:
            p = p_plan
        r = b * np.log2(1 + p * g * h / (N0 * b))
        dt = min(block_len, (S - sent) / r)
        sent += r * dt; E += p * dt; t += dt; k += 1
    return E, t

def experiment1(rng, layouts=40):
    rows = []
    while len(rows) < layouts:
        g, C = layout(rng)
        opt = plan_round(g, C, T)
        eq = plan_round(g, C, T, equal_bw=True)
        mx = max_cpu_baseline(g, C)
        if opt is None or eq is None or mx is None:
            continue
        rows.append((sum(p["E"] for p in opt), sum(p["E"] for p in eq), mx, np.mean([p["p"] / P_MAX for p in opt])))
    return np.array(rows)

def experiment2(rng, layouts=40, reps=25, severities=(15, 10, 5),
                slacks=(0.0, 0.05, 0.10, 0.20), sigma_es=(0.0, 0.3, 0.6)):
    plans = {}
    pool = []
    while len(pool) < layouts:
        g, C = layout(rng)
        base = {s: plan_round(g, C, T * (1 - s)) for s in slacks}
        if all(base.values()):
            pool.append((g, C, base))
    res = []
    for sev in severities:
        for (g, C, base) in pool:
            for _ in range(reps):
                H = channel_blocks(rng, sev)
                def round_outcome(plan_set, mode, se=0.0):
                    E, late = 0.0, []
                    for i in range(N):
                        e, tf = run_upload(plan_set[i], g[i], H[i], mode, se, rng)
                        E += e; late.append(max(0.0, tf - T))
                    return E, max(late) > 1e-9, max(late)
                for s in slacks:
                    E, fail, lmax = round_outcome(base[s], "static")
                    res.append(dict(sev=sev, strategy=f"static, slack {int(s*100)}%", E=E, fail=fail, late=lmax))
                for se in sigma_es:
                    E, fail, lmax = round_outcome(base[0.0], "adaptive", se)
                    res.append(dict(sev=sev, strategy=f"adaptive, est. error {se}", E=E, fail=fail, late=lmax))
                E, fail, lmax = round_outcome(base[0.10], "adaptive", 0.3)
                res.append(dict(sev=sev, strategy="adaptive + 10% slack, est. error 0.3", E=E, fail=fail, late=lmax))
    return res, pool

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(11)
    r1 = experiment1(rng)
    m1 = r1[:, :3].mean(axis=0)
    summary = {"exp1": {"optimized_J": m1[0], "equal_bw_optimized_cpu_power_J": m1[1], "equal_bw_max_cpu_J": m1[2],
                        "saving_vs_equal_bw_pct": float(100 * (1 - r1[:, 0] / r1[:, 1]).mean()),
                        "saving_vs_max_cpu_pct": float(100 * (1 - r1[:, 0] / r1[:, 2]).mean()),
                        "layouts": len(r1), "mean_planned_power_fraction_of_cap": float(r1[:, 3].mean())}}
    res, pool = experiment2(rng)
    strategies = sorted(set(r["strategy"] for r in res), key=lambda s: (not s.startswith("static"), s))
    sevs = sorted(set(r["sev"] for r in res))
    summary["exp2"] = {}
    for sev in sevs:
        base_E = np.mean([r["E"] for r in res if r["sev"] == sev and r["strategy"] == "static, slack 0%"])
        summary["exp2"][str(sev)] = {}
        for st in strategies:
            rr = [r for r in res if r["sev"] == sev and r["strategy"] == st]
            E = np.mean([r["E"] for r in rr]); fail = 100 * np.mean([r["fail"] for r in rr])
            p95 = float(np.percentile([r["late"] for r in rr], 95))
            summary["exp2"][str(sev)][st] = dict(energy_vs_static_pct=float(100 * (E / base_E - 1)),
                                                round_failure_pct=float(fail), p95_lateness_ms=1000 * p95)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(["Optimized\n(bandwidth, CPU, power)", "Equal bandwidth,\noptimized CPU and power", "Equal bandwidth,\nCPU at full speed"],
           m1, color=["#2b6cb0", "#63b3ed", "#bee3f8"])
    ax.set_ylabel("Energy per round, 10 drones (J)")
    ax.set_title(f"Experiment 1: mean over {len(r1)} feasible layouts")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp1_energy.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.6))
    sev = 10
    colors = {"static": "#c53030", "adaptive": "#2b6cb0"}
    for st in strategies:
        d = summary["exp2"][str(sev)][st]
        c = colors["static" if st.startswith("static") else "adaptive"]
        ax.scatter(d["energy_vs_static_pct"], d["round_failure_pct"], color=c, s=50)
        short = st.replace("est. error", "err").replace("adaptive", "adapt")
        off = (6, -12) if "0.6" in st else (6, 4)
        ax.annotate(short, (d["energy_vs_static_pct"], d["round_failure_pct"]), fontsize=8,
                    xytext=off, textcoords="offset points")
    ax.set_xlim(-2, 32)
    ax.set_xlabel("Extra energy vs. static plan with no slack (%)")
    ax.set_ylabel("Rounds where any drone is late (%)")
    ax.set_title("Experiment 2 (Rician K = 10 dB): energy vs. reliability")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp2_tradeoff.png"), dpi=150); plt.close()
    print(json.dumps(summary, indent=1, default=float))
