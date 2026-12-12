"""How fast does the average relative entropy between random states approach its large-size limit?

Builds on Lu Wei, "Average relative entropy of random states" (J. Phys. A, 2026; arXiv 2509.21846),
which derives exact formulas for E[D(rho||sigma)] between two independent random density matrices
of dimension m, and their limits as m and n_i grow with c_i = n_i / m fixed. For two Hilbert-Schmidt
states (rho = Y Y^dagger / tr(Y Y^dagger), Y an m x n_i complex Gaussian matrix), the paper's
Proposition 1 gives
    E[D] = psi(m n2) - psi(m n1 + 1) + psi(n1) - (n2 psi(n2) - a2 psi(a2)) / m + (m + 2 n1 + 1) / (2 n1)
with a2 = n2 - m, and the limit (its Corollary 1)
    E[D] -> (c2 - 1) ln(1 - 1/c2) + 1/(2 c1) + 1.
Note: when n2 = m, a2 = 0 and the term a2 psi(a2) must be read as its limit, -1.

This script
  1. checks the exact formula against Monte Carlo sampling at a few small sizes,
  2. expands the formula for large m (asymptotic series of psi, done with SymPy; see README):
        n2 > m (c2 > 1):  E[D] = limit + A2 / m^2 + O(1/m^4), with no 1/m term, where
            A2 = -5/(12 c2) - 1/(12 (c2 - 1)) - 1/(2 c1) - 1/(12 c1^2)
        n2 = m  (c2 = 1):  E[D] = limit - 1/(2m) - (5 c1^2 + 6 c1 + 1) / (12 c1^2 m^2) + O(1/m^4)
    (the O(1/m^4) remainders are checked numerically below; the 1/m^3 terms cancel)
  3. compares those corrections with the exact formula (evaluated with mpmath) up to m = 4096.
"""
import json, os
import numpy as np
import mpmath as mp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
mp.mp.dps = 40

def apsi(a):
    return mp.mpf(-1) if a == 0 else a * mp.digamma(a)

def exact(m, n1, n2):
    m, n1, n2 = mp.mpf(m), mp.mpf(n1), mp.mpf(n2)
    return (mp.digamma(m * n2) - mp.digamma(m * n1 + 1) + mp.digamma(n1)
            - (n2 * mp.digamma(n2) - apsi(n2 - m)) / m + (m + 2 * n1 + 1) / (2 * n1))

def limit(c1, c2):
    c1, c2 = mp.mpf(c1), mp.mpf(c2)
    return (0 if c2 == 1 else (c2 - 1) * mp.log(1 - 1 / c2)) + 1 / (2 * c1) + 1

def correction(m, c1, c2):
    c1, c2 = mp.mpf(c1), mp.mpf(c2)
    if c2 == 1:
        return -1 / (2 * mp.mpf(m)) - (5 * c1**2 + 6 * c1 + 1) / (12 * c1**2 * mp.mpf(m) ** 2)
    A2 = -5 / (12 * c2) - 1 / (12 * (c2 - 1)) - 1 / (2 * c1) - 1 / (12 * c1**2)
    return A2 / mp.mpf(m) ** 2

def hs_state(m, n, rng):
    Y = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))) / np.sqrt(2)
    R = Y @ Y.conj().T
    return R / np.trace(R).real

def rel_entropy(r, s):
    er, vr = np.linalg.eigh(r); es, vs = np.linalg.eigh(s)
    er = np.clip(er, 1e-300, None); es = np.clip(es, 1e-300, None)       # guard against round-off
    lr = (vr * np.log(er)) @ vr.conj().T; ls = (vs * np.log(es)) @ vs.conj().T
    return float(np.trace(r @ (lr - ls)).real)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    mc = []
    for (m, n1, n2) in [(2, 2, 2), (3, 4, 5), (4, 6, 4), (5, 5, 8), (6, 12, 6)]:
        N = 40000
        vals = np.array([rel_entropy(hs_state(m, n1, rng), hs_state(m, n2, rng)) for _ in range(N)])
        mc.append(dict(m=m, n1=n1, n2=n2, monte_carlo=float(vals.mean()), mc_se=float(vals.std(ddof=1) / np.sqrt(N)),
                       exact=float(exact(m, n1, n2))))
        print(mc[-1], flush=True)
    cases = [(1, 1), (2, 1), (1, 1.5), (2, 2), (1, 4), (4, 1.25)]
    ms = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    conv = {}
    for c1, c2 in cases:
        rows = []
        for m in ms:
            n1, n2 = c1 * m, c2 * m
            if abs(n1 - round(n1)) > 1e-9 or abs(n2 - round(n2)) > 1e-9:
                continue
            ex = exact(m, int(round(n1)), int(round(n2))); lim = limit(c1, c2)
            gap = ex - lim; pred = correction(m, c1, c2)
            rows.append(dict(m=m, exact=float(ex), gap=float(gap), predicted_gap=float(pred),
                             remaining_after_correction=float(gap - pred)))
        conv[f"{c1}|{c2}"] = rows
        print((c1, c2), [(r["m"], f"{r['gap']:.2e}", f"{r['remaining_after_correction']:.1e}") for r in rows[::3]], flush=True)
    json.dump(dict(monte_carlo_check=mc, convergence=conv), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    cols = ["#c53030", "#dd6b20", "#2f855a", "#2b6cb0", "#805ad5", "#718096"]
    for (key, rows), c in zip(conv.items(), cols):
        c1, c2 = key.split("|")
        ax.loglog([r["m"] for r in rows], [abs(r["gap"]) for r in rows], "o-", color=c, ms=4, label=f"c1 = {c1}, c2 = {c2}")
        ax.loglog([r["m"] for r in rows], [abs(r["predicted_gap"]) for r in rows], ":", color=c, lw=1)
    ax.set_xlabel("Dimension m"); ax.set_ylabel("|exact average - large-m limit|")
    ax.set_title("Gap to the limit (dots: exact; dotted: leading correction)", fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "convergence.png"), dpi=150); plt.close()
