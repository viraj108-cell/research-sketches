"""How does an iteration-budget guarantee for parallel restarts translate into running time, and what
happens when processors run at different speeds?

Builds on Bin Fu, "Adaptivity via a Parallel Architecture for Stochastic Gradient Methods" (arXiv
2607.28902). A static method GD(x0, T) needs an iteration budget T chosen in advance. With p
processors, processor j runs stages i = 0, 1, 2, ... with budgets
    T_{j,i} = b^(i p + j) T0,   b = (p + 1)^(1/p),
restarting from x0 at each stage. For every T >= T0 some processor reaches a stage with budget at
least T while its cumulative work stays below alpha_p T, with alpha_p = (1 + 1/p)(1 + p)^(1/p).

Part 1 checks the guarantee with integer budgets (exact integer rounding up), evaluating every integer
target up to 10^6 through its breakpoints: between consecutive stage budgets the time to cover T is
constant while T grows, so the worst ratio in each gap is at T = (stage budget) + 1.
Part 2 runs the framework with an illustrative workload (a static SGD on logistic regression whose
step size depends on T; not the paper's specific step-size scheme or its stationarity measure), with 2
real worker processes and simulated for larger p from measured per-iteration times.
Part 3 asks what unequal processor speeds do to the guarantee in wall-clock terms, and tests a
speed-aware schedule derived below.

Speed-aware schedule. Keep k processors with speeds s_j (fastest = 1). Each processor's budgets grow by
q = k + 1 per stage, so finishing a stage of budget B costs about c B / s_j time, c = q / (q - 1).
For a target ratio R, that stage covers the targets T in [c B / (R s_j), B], an interval of width
w_j = log(R s_j / c) on a log scale. The k processors cover every target once their intervals tile one
period log q, i.e. sum_j w_j = log q, which gives
    R = alpha_k / (s_1 s_2 ... s_k)^(1/k),
the paper's alpha_k divided by the geometric mean speed (equal speeds give alpha_k back). Each w_j must
be nonnegative, so processors that are too slow are dropped; I keep the k fastest for the best k.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool, Event

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
MAX_BUDGET = 2_000_000                     # a stage larger than this counts as failure (no success)

def alpha(p):
    return (1 + 1 / p) * (1 + p) ** (1 / p)

def iroot_ceil(x, p):
    """Smallest integer n with n^p >= x, for a positive integer x."""
    lo, hi = 0, 1 << (x.bit_length() // p + 2)        # binary search on integers (exact for any size)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid ** p >= x:
            hi = mid
        else:
            lo = mid
    return hi

def budgets(p, T0, n_stages, offsets=None, integer=True):
    """budgets[j][i] for processor j, stage i. Standard offsets 0..p-1 use exact integer arithmetic:
    the smallest n with n^p >= T0^p (p + 1)^(i p + j). Other offsets (in exponent units of b) use
    floating point with a guard against rounding up an exact value."""
    if offsets is None and integer:
        return np.array([[iroot_ceil(T0 ** p * (p + 1) ** (i * p + j), p) for i in range(n_stages)] for j in range(p)], dtype=float)
    b = (p + 1) ** (1 / p)
    off = np.arange(p) if offsets is None else np.asarray(offsets, float)
    B = np.array([[b ** (i * p + off[j]) * T0 for i in range(n_stages)] for j in range(p)])
    return np.ceil(B * (1 - 1e-12)) if integer else B

def worst_ratio(p, T0=1, Tmax=10 ** 6, integer=True, speeds=None, offsets=None):
    """max over integer targets T0 <= T <= Tmax of (time until some processor finishes a stage with
    budget >= T) / (time for the fastest processor to run exactly T iterations), via breakpoints."""
    speeds = np.ones(p) if speeds is None else np.asarray(speeds, float)
    n = int(np.ceil(np.log(Tmax / T0) / np.log(p + 1))) + 3
    B = budgets(p, T0, n, offsets, integer)
    cum = np.cumsum(B, 1)
    cand = B.ravel() + (1 if integer else 1e-9)
    Ts = np.unique(np.concatenate([[T0], cand[(cand >= T0) & (cand <= Tmax)]]))
    best = np.full(len(Ts), np.inf)
    for j in range(p):
        idx = np.searchsorted(B[j], Ts, side="left")              # first stage with budget >= T
        ok = idx < B.shape[1]
        t = np.full(len(Ts), np.inf)
        t[ok] = cum[j, idx[ok]] / speeds[j]
        best = np.minimum(best, t)
    r = best / (Ts / speeds.max())
    k = int(np.argmax(r))
    return float(r[k]), float(Ts[k])

def speed_aware(speeds):
    """Analytic offsets for the k fastest processors (best k). Returns (kept indices, offsets in
    exponent units of b_k, predicted ratio)."""
    s = np.asarray(speeds, float) / max(speeds)
    order = np.argsort(-s)
    best = None
    for k in range(1, len(s) + 1):
        keep = order[:k]; sk = s[keep]
        R = alpha(k) / np.exp(np.mean(np.log(sk)))
        c = (k + 1) / k
        w = np.log(R * sk / c)
        if (w < -1e-12).any():
            continue
        if best is None or R < best[2]:
            L = np.concatenate([[0.0], np.cumsum(w[1:])])          # log positions of each processor's budgets
            off = L / np.log((k + 1) ** (1 / k))
            best = (keep, off, R)
    return best

# --- Part 2: an illustrative static SGD -----------------------------------------------------------------
def make_problem(seed=0, n=4000, d=50):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d) / np.sqrt(d)
    X = rng.standard_normal((n, d))
    y = (rng.random(n) < 1 / (1 + np.exp(-3 * X @ w))).astype(float)
    return X, y

X_, Y_ = make_problem()

def full_loss(w):
    z = X_ @ w
    return float(np.mean(np.logaddexp(0, z) - Y_ * z))

def static_sgd(args):
    """GD(x0, T): T steps of SGD (batch 8) with the fixed step size c / sqrt(T), returning the average
    iterate's training loss and the elapsed time. The budget decides the step size."""
    T, seed, c = args
    rng = np.random.default_rng(seed)
    w = np.zeros(X_.shape[1]); avg = np.zeros_like(w)
    lr = c / np.sqrt(T)
    t0 = time.perf_counter()
    for k in range(int(T)):
        i = rng.integers(0, len(Y_), 8)
        z = X_[i] @ w
        w -= lr * X_[i].T @ (1 / (1 + np.exp(-z)) - Y_[i]) / 8
        avg += (w - avg) / (k + 1)
    return full_loss(avg), time.perf_counter() - t0

_STOP = None
def _init(ev):
    global _STOP
    _STOP = ev

def worker_stages(args):
    """One processor run for real. Checks a shared stop flag before each stage and sets it on success,
    so the other worker stops after its current stage. Returns (success time or None, budget, stop time)."""
    j, p, T0, target, t_start = args
    B = budgets(p, T0, 40)[j]
    for i in range(len(B)):
        if _STOP.is_set() or B[i] > MAX_BUDGET:
            return None, None, time.perf_counter() - t_start
        loss, _ = static_sgd((int(B[i]), 7000 + 100 * j + i, 1.0))
        if loss <= target:
            _STOP.set()
            t = time.perf_counter() - t_start
            return t, int(B[i]), t
    return None, None, time.perf_counter() - t_start

def run_real(p, T0, target):
    ev = Event()
    with Pool(p, initializer=_init, initargs=(ev,)) as pool:
        t0 = time.perf_counter()
        outs = pool.map(worker_stages, [(j, p, T0, target, t0) for j in range(p)])
    hits = [(o[0], j, o[1]) for j, o in enumerate(outs) if o[0] is not None]
    el, j, T = min(hits)
    return dict(elapsed_s=el, budget=T, worker=j, all_stopped_s=max(o[2] for o in outs))

def first_success(p, T0, target, per_iter, seed, speeds=None, offsets=None, max_stage=40):
    """Event simulation with real SGD outcomes: each (processor, stage) gets its own random seed, and
    its duration is budget * per_iter / speed. Returns (elapsed, total work, budget) or infinities."""
    speeds = np.ones(p) if speeds is None else np.asarray(speeds, float)
    B = budgets(p, T0, max_stage, offsets)
    events = []
    for j in range(p):
        t = 0.0
        for i in range(max_stage):
            if B[j, i] > MAX_BUDGET:
                break
            t += B[j, i] * per_iter / speeds[j]
            events.append((t, j, i))
    events.sort()
    for t, j, i in events:
        T = int(B[j, i])
        if static_sgd((T, seed + 1000 * j + i, 1.0))[0] <= target:
            work = 0.0
            for k in range(p):
                ends = np.concatenate([[0.0], np.cumsum(B[k]) * per_iter / speeds[k]])
                done = np.concatenate([[0.0], np.cumsum(B[k])])
                work += float(np.interp(t, ends, done))
            return t, work, T
    return np.inf, np.inf, None

if __name__ == "__main__":
    res = {}
    # Part 1
    p1 = {}
    for p in [1, 2, 3, 4, 8, 16]:
        r_real, _ = worst_ratio(p, integer=False)
        r_int, at = worst_ratio(p, integer=True)
        r_int10, at10 = worst_ratio(p, T0=10, integer=True)
        p1[p] = dict(alpha=alpha(p), worst_real=r_real, worst_int_T0_1=r_int, at_T=at, worst_int_T0_10=r_int10, at_T_10=at10,
                     int_excess_pct=100 * (max(r_int, r_int10) / alpha(p) - 1))
        print("p", p, {k: round(v, 6) if isinstance(v, float) else v for k, v in p1[p].items()}, flush=True)
    res["guarantee"] = p1
    # Part 2. The target is the 25th percentile of losses from a pilot sweep of single runs.
    _, t1 = static_sgd((20000, 0, 1.0)); per_iter = t1 / 20000
    Ts = np.unique(np.geomspace(50, 200000, 40).astype(int))
    losses = [static_sgd((int(T), 1000 + int(T), 1.0))[0] for T in Ts]
    target = float(np.quantile(losses, 0.25))
    res["sgd"] = dict(per_iter_us=per_iter * 1e6, pilot_budgets=Ts.tolist(), pilot_losses=losses, target=target)
    print("per-iteration", round(per_iter * 1e6, 2), "us; target loss", round(target, 4), flush=True)
    curve = {}
    grid = np.unique(np.concatenate([np.geomspace(2000, 120000, 14), [20000, 22000, 24000, 26000, 28000, 30000, 32000]]).astype(int))
    with Pool(2) as pool:
        for T in grid:
            out = pool.map(static_sgd, [(int(T), 50000 + s, 1.0) for s in range(40)])
            curve[int(T)] = float(np.mean([o[0] <= target for o in out]))
    res["success_curve"] = curve
    T50 = min([T for T, v in curve.items() if v >= 0.5])
    res["T50"] = T50
    print("success curve", curve, "T50", T50, flush=True)
    res["real_2proc"] = run_real(2, 50, target)
    print("real 2 processes", res["real_2proc"], flush=True)
    sim = {}
    for p in [1, 2, 4, 8, 16]:
        rows = [first_success(p, 50, target, per_iter, 3000 + 100 * s) for s in range(12)]
        el = np.array([r[0] for r in rows]); ok = np.isfinite(el)
        T50_time = T50 * per_iter
        sim[p] = dict(failed=int((~ok).sum()), elapsed_over_T50_median=float(np.median(el[ok] / T50_time)),
                      elapsed_over_T50_q25=float(np.percentile(el[ok] / T50_time, 25)), elapsed_over_T50_q75=float(np.percentile(el[ok] / T50_time, 75)),
                      budget_median=float(np.median([r[2] for r in rows if r[2]])),
                      work_over_found_budget=float(np.median([r[1] / r[2] for r in rows if r[2]])))
        print("sim p", p, {k: round(v, 3) for k, v in sim[p].items()}, flush=True)
    res["sim"] = sim
    # Part 3: unequal speeds, same evaluation range (T up to 10^5) for every strategy
    rng = np.random.default_rng(5)
    prof = {"equal": np.ones(8), "one at half speed": np.r_[np.ones(7), 0.5],
            "two at half speed": np.r_[np.ones(6), 0.5, 0.5], "spread (lognormal, sd 0.3)": np.exp(0.3 * rng.standard_normal(8))}
    TM = 10 ** 5
    p3 = {}
    for name, s in prof.items():
        s = s / s.max()
        base, _ = worst_ratio(8, speeds=s, Tmax=TM)
        best = (base, np.arange(8, dtype=float))
        for _ in range(600):
            cand = best[1] + rng.normal(0, 0.3, 8)
            v, _ = worst_ratio(8, speeds=s, offsets=cand, Tmax=TM)
            if v < best[0]:
                best = (v, cand)
        order = np.argsort(-s)
        drops = {k: worst_ratio(k, speeds=s[order[:k]], Tmax=TM)[0] for k in range(1, 9)}
        kbest = min(drops, key=drops.get)
        keep, off, R = speed_aware(s)
        aware, _ = worst_ratio(len(keep), speeds=s[keep], offsets=off, Tmax=TM)
        p3[name] = dict(speeds=s.tolist(), worst_original=base, worst_searched=best[0], worst_drop_best=drops[kbest], drop_kept=kbest,
                        speed_aware_predicted=float(R), speed_aware_measured=aware, speed_aware_kept=len(keep), alpha_8=alpha(8))
        print("speeds", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p3[name].items() if k != "speeds"}, flush=True)
    res["speeds"] = p3
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
