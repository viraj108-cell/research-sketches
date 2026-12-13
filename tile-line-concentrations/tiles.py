"""How sensitive is an optimal probabilistic line to tile concentrations that are slightly off?

Builds on Bajaj, Fu, Schweller, "How Many Tiles Does It Take to Build a Line in Expectation and with
Confidence?" (arXiv 2612.01022). The paper's one-pad construction writes M = N - 1 in "positive base
three" (digits 1, 2, 3) and, for every digit after the first, adds three equally likely tiles at that
digit's glue: one that advances to the next digit and two that reset growth back to auxiliary glues A
or B. It reaches expected length exactly N with at most 3 log_3 N + 1 tile entries, counting
multiplicity, assuming each entry is drawn exactly in proportion to its multiplicity.

Real tile concentrations are not exact. Here each entry's effective concentration is its
multiplicity times (1 + e), with e drawn independently with relative spread sigma. I compute the
expected length exactly by solving the linear equations of the growth chain, the full length
distribution by propagating probability through the chain, and how both shift with sigma and N.
"""
import json, os, sys
import numpy as np
from scipy.signal import fftconvolve

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

def positive_ternary(M):
    digits = []
    while M > 0:
        a = 1 + (M - 1) % 3
        digits.append(a); M = (M - a) // 3
    return digits[::-1]

def build(N):
    """Returns (entries, states): entries are (west, east, multiplicity), states are glue names; the seed
    exposes A. Follows Section 3.1.1 of the paper."""
    if N == 1:
        return [], ["A"]
    d = positive_ternary(N - 1)
    k = len(d)
    g = [f"g{i + 1}" for i in range(k)]
    E = []
    if d[0] == 1:
        E += [("A", g[0], 1)]
        B_alias = g[0]
    elif d[0] == 2:
        E += [("A", "B", 1), ("B", g[0], 1)]; B_alias = "B"
    else:
        E += [("A", "B", 1), ("B", "C", 1), ("C", g[0], 1)]; B_alias = "B"
    for i in range(1, k):
        resets = {1: ["B", "B"], 2: ["A", "B"], 3: ["A", "A"]}[d[i]]
        E.append((g[i - 1], g[i], 1))
        for r in resets:
            E.append((g[i - 1], B_alias if r == "B" else "A", 1))
    # merge identical (west, east) pairs into multiplicities, as the paper's tables do
    merged = {}
    for w, e, m in E:
        merged[(w, e)] = merged.get((w, e), 0) + m
    entries = [(w, e, m) for (w, e), m in merged.items()]
    states = sorted({w for w, _, _ in entries} | {e for _, e, _ in entries})
    return entries, states

def transition(entries, states, conc=None):
    """Row-stochastic transition matrix over exposed glues; rows with no compatible tile are terminal."""
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    W = np.zeros((n, n))
    c = np.array([m for _, _, m in entries], float) if conc is None else conc
    for (w, e, _), ci in zip(entries, c):
        W[idx[w], idx[e]] += ci
    rs = W.sum(1)
    P = np.divide(W, rs[:, None], out=np.zeros_like(W), where=rs[:, None] > 0)
    return P, rs > 0, idx

def expected_length(entries, states, conc=None):
    P, live, idx = transition(entries, states, conc)
    L = np.flatnonzero(live)
    A = np.eye(len(L)) - P[np.ix_(L, L)]
    E = np.zeros(len(states))
    E[L] = np.linalg.solve(A, np.ones(len(L)))
    return 1 + E[idx["A"]]

def length_pmf(entries, states, n_max, conc=None):
    """P(L = n) for n = 1..n_max by propagating the chain one attachment at a time."""
    P, live, idx = transition(entries, states, conc)
    v = np.zeros(len(states)); v[idx["A"]] = 1.0
    pmf = np.zeros(n_max + 1)
    dead = ~live
    for n in range(1, n_max + 1):
        pmf[n] = v[dead].sum()          # probability the assembly has stopped with n tiles
        v = np.where(live, v, 0) @ P
    return pmf

def moments(entries, states, conc=None):
    """Exact mean and variance of the number of attachments T (L = 1 + T), from the fundamental matrix
    of the absorbing chain, so no truncation is involved."""
    P, live, idx = transition(entries, states, conc)
    L = np.flatnonzero(live)
    if idx["A"] not in set(L):
        return 0.0, 0.0
    Fm = np.linalg.inv(np.eye(len(L)) - P[np.ix_(L, L)])
    m = Fm.sum(1)
    v = (2 * Fm - np.eye(len(L))) @ m - m ** 2
    a = list(L).index(idx["A"])
    return float(m[a]), float(v[a])

def exact_expected_length(N):
    """Nominal expected length with exact rational arithmetic (checks the floating-point solver)."""
    from fractions import Fraction as Fr
    ent, st = build(N)
    idx = {s_: i for i, s_ in enumerate(st)}
    out = {}
    for w, e, m in ent:
        out.setdefault(w, []).append((e, m))
    live = [s_ for s_ in st if s_ in out]
    li = {s_: i for i, s_ in enumerate(live)}
    n = len(live)
    M = [[Fr(0)] * (n + 1) for _ in range(n)]
    for s_ in live:
        tot = sum(m for _, m in out[s_])
        i = li[s_]
        M[i][i] += 1; M[i][n] = Fr(1)
        for e, m in out[s_]:
            if e in li:
                M[i][li[e]] -= Fr(m, tot)
    for c in range(n):                                  # Gauss-Jordan on rationals
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]; M[c] = [x / piv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]; M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return 1 + M[li["A"]][n]

def advance_mask(ent):
    """Digit-to-digit advance entries g(i-1) -> g(i); everything else at a digit glue is a reset."""
    return np.array([e.startswith("g") and w.startswith("g") and int(e[1:]) == int(w[1:]) + 1 for w, e, _ in ent])

def cost(entries):
    return 1 + sum(m for _, _, m in entries)

if __name__ == "__main__":
    res = {}
    # 1. check the construction against the paper; the float solver against exact rational arithmetic
    check = {}
    for N in [2, 10, 100, 1000, 10 ** 4, 10 ** 6, 10 ** 9]:
        ent, st = build(N)
        check[N] = dict(expected_float=expected_length(ent, st), expected_exact=float(exact_expected_length(N)),
                        exact_equals_N=bool(exact_expected_length(N) == N), cost=cost(ent), bound=3 * np.log(N) / np.log(3) + 1)
    res["check"] = check
    print("construction check", {N: (v["expected_float"], v["exact_equals_N"], v["cost"]) for N, v in check.items()}, flush=True)
    # 2. mean length under independent concentration errors
    rng = np.random.default_rng(0)
    sens = {}
    for N in [100, 1000, 10 ** 4, 10 ** 6]:
        ent, st = build(N)
        mult = np.array([m for _, _, m in ent], float)
        for sigma in [0.01, 0.05, 0.10]:
            ratios = []
            for _ in range(2000):
                conc = mult * np.clip(1 + sigma * rng.standard_normal(len(mult)), 0.05, None)
                ratios.append(expected_length(ent, st, conc) / N)
            ratios = np.array(ratios)
            sens[f"{N}|{sigma}"] = dict(median=float(np.median(ratios)), mean=float(np.mean(ratios)), p5=float(np.percentile(ratios, 5)),
                                        p95=float(np.percentile(ratios, 95)), sd_log=float(np.std(np.log(ratios))),
                                        share_within_10pct=float(np.mean(np.abs(ratios - 1) <= 0.10)))
            print(N, sigma, {k: round(v, 4) for k, v in sens[f"{N}|{sigma}"].items()}, flush=True)
    res["mean_sensitivity"] = sens
    # 3. elasticities d log E[L] / d log c per entry, N = 10^4
    N = 10 ** 4
    ent, st = build(N)
    mult = np.array([m for _, _, m in ent], float)
    base = expected_length(ent, st)
    grads = []
    for i in range(len(ent)):
        c = mult.copy(); c[i] *= 1.001
        grads.append((np.log(expected_length(ent, st, c)) - np.log(base)) / np.log(1.001))
    res["elasticities"] = [dict(west=w, east=e, mult=m, elasticity=float(gv)) for (w, e, m), gv in zip(ent, grads)]
    print("elasticities N=1e4", [(w, e, m, round(gv, 3)) for (w, e, m), gv in zip(ent, grads)], flush=True)
    res["predicted_sd_log_per_sigma_N1e4"] = float(np.sqrt(np.sum(np.square(grads))))
    print("predicted sd of log mean per unit sigma, N=1e4:", round(res["predicted_sd_log_per_sigma_N1e4"], 3), flush=True)
    # 4. the line's own spread, exact moments (no truncation), N = 1000 and 10^4
    for N in [1000, 10 ** 4]:
        ent, st = build(N)
        m, v = moments(ent, st)
        nmax = 14 * N
        pmf = length_pmf(ent, st, nmax)
        res[f"distribution_N{N}"] = dict(mean=1 + m, sd=float(np.sqrt(v)), p_within_10pct=float(pmf[int(0.9 * N):int(1.1 * N) + 1].sum()),
                                        mass_beyond_14N=float(1 - pmf.sum()))
        print("distribution", N, res[f"distribution_N{N}"], flush=True)
    # 5. shared bias: every advance entry drawn (1 - b) as often as intended, resets exact
    bias = {}
    for N in [100, 10 ** 4, 10 ** 6]:
        ent, st = build(N)
        adv = advance_mask(ent)
        mult = np.array([m for _, _, m in ent], float)
        for b in [0.01, 0.02, 0.05]:
            bias[f"{N}|{b}"] = float(expected_length(ent, st, mult * np.where(adv, 1 - b, 1.0)) / N)
            print("systematic bias", N, b, round(bias[f"{N}|{b}"], 4), flush=True)
    res["systematic_bias"] = bias
    # 6. bounded errors (Section 7's open question): every concentration within +-eta of nominal.
    #    Expected length is largest when advance entries are all low and resets all high, and smallest
    #    the other way round. I check that claim against random corners of the error box.
    bounded = {}
    for N in [100, 10 ** 4, 10 ** 6]:
        ent, st = build(N)
        adv = advance_mask(ent)
        mult = np.array([m for _, _, m in ent], float)
        for eta in [0.01, 0.02, 0.05]:
            hi = expected_length(ent, st, mult * np.where(adv, 1 - eta, 1 + eta)) / N
            lo = expected_length(ent, st, mult * np.where(adv, 1 + eta, 1 - eta)) / N
            corners = [expected_length(ent, st, mult * (1 + eta * rng.choice([-1, 1], len(mult)))) / N for _ in range(3000)]
            bounded[f"{N}|{eta}"] = dict(min=float(lo), max=float(hi), random_corner_min=float(min(corners)), random_corner_max=float(max(corners)),
                                         extremes_hold=bool(min(corners) >= lo - 1e-12 and max(corners) <= hi + 1e-12))
            print("bounded", N, eta, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in bounded[f"{N}|{eta}"].items()}, flush=True)
    res["bounded_errors"] = bounded
    # 7. the paper's confidence technique (Section 6): remove the seeds, concatenate s blocks whose
    #    attachment targets split N - 1 as evenly as possible; one seed for the whole assembly
    N = 10 ** 4
    conc_res = {}
    for s_ in [1, 4, 16, 64]:
        q, r = divmod(N - 1, s_)
        sizes = [q + 1] * r + [q] * (s_ - r)                  # attachment targets, sum = N - 1
        blocks = [build(n + 1) for n in sizes]
        total_cost = 1 + sum(cost(e) - 1 for e, _ in blocks)
        nominal_mean = 1 + sum(moments(e, st)[0] for e, st in blocks)
        nominal_sd = float(np.sqrt(sum(moments(e, st)[1] for e, st in blocks)))
        out = {}
        for label, kind in [("exact", None), ("independent 5%", "ind"), ("shared 2% advance bias", "sys")]:
            within, means, lost = [], [], []
            reps = 1 if kind != "ind" else 40
            for _ in range(reps):
                total = np.array([1.0]); mean_T = 0.0
                for (ent, st), n in zip(blocks, sizes):
                    mult = np.array([m for _, _, m in ent], float)
                    if kind == "ind":
                        conc = mult * np.clip(1 + 0.05 * rng.standard_normal(len(mult)), 0.05, None)
                    elif kind == "sys":
                        conc = mult * np.where(advance_mask(ent), 0.98, 1.0)
                    else:
                        conc = mult
                    mean_T += moments(ent, st, conc)[0]        # exact block mean
                    nm = 14 * n + 50
                    p = length_pmf(ent, st, nm, conc)[1:nm + 1]   # P(attachments = 0..nm-1)
                    total = np.clip(fftconvolve(total, p), 0, None)[: 14 * N]
                lost.append(float(1 - total.sum()))
                means.append(1 + mean_T)
                within.append(float(total[int(0.9 * N) - 1:int(1.1 * N)].sum()))   # index = L - 1
            out[label] = dict(p_within_10pct=float(np.mean(within)), mean_shift_pct=float(100 * (np.mean(means) - nominal_mean) / nominal_mean),
                              sd_across_systems_pct=float(100 * np.std(means) / nominal_mean), max_truncated_mass=float(max(lost)))
        conc_res[s_] = dict(entries=total_cost, nominal_mean=nominal_mean, nominal_sd=nominal_sd, **out)
        print("blocks", s_, conc_res[s_], flush=True)
    res["concatenated"] = conc_res
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
