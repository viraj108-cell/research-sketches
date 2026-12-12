"""Experiment C: the classic structure-aware attack (logistic regression on a product of linear
delay models, after Ruhrmair et al. 2010), against the same-challenge XOR PUF and the bit-permuted
version, when the attacker knows the public permutations.

Each component's delay is linear in its own parity features, so for an attacker who knows the
design, a permuted XOR PUF has exactly the same form as an ordinary one. This checks whether the
extra data the neural network needed in Experiment B is a real security gain or a weakness of
that particular attack.
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from puf import XorPUF, NSTAGE, OUT

SIZES = (1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 400000)
TARGET = 0.95

def comp_feats(p, c):
    from puf import features
    return np.stack([features(p.comp_challenge(c, i)) for i in range(len(p.w))])   # (k, n, 65)

def fit(X, y, rng, restarts=8):
    k, n, d = X.shape
    def loss_grad(wflat):
        W = wflat.reshape(k, d)
        z = np.einsum("knd,kd->kn", X, W)            # component outputs
        f = np.prod(z, axis=0)
        m = -y * f
        loss = np.mean(np.logaddexp(0, m))
        s = -y * expit(m)                             # dloss/df per sample (times n), overflow-safe
        g = np.empty_like(W)
        for i in range(k):
            others = np.prod(np.delete(z, i, axis=0), axis=0)
            g[i] = (s * others) @ X[i] / n
        return loss, g.ravel()
    best = None; fit.converged = False
    for _ in range(restarts):
        w0 = rng.standard_normal(k * d) * 0.1
        r = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
        if best is None or r.fun < best.fun:
            best = r
        fit.converged = fit.converged or bool(r.success)
        if best.fun < 0.05:
            break
    return best.x.reshape(k, d)

def predict(W, X):
    return np.sign(np.prod(np.einsum("knd,kd->kn", X, W), axis=0))

KS = (2, 3, 4, 5)
TRANSFORMS = ("none", "perm", "indep")

if __name__ == "__main__":
    # Nested training sets (prefixes of one large set); a validation set decides when 95% is first
    # reached, and a separate test set gives the accuracy reported at that size.
    res = []
    for k in KS:
        for transform in TRANSFORMS:
            for seed in (0, 1, 2):
                rng = np.random.default_rng(5000 + 100 * k + seed)
                p = XorPUF(k, rng, transform)
                width = NSTAGE * (k if transform == "indep" else 1)
                draw = lambda n: rng.choice([-1, 1], size=(n, width))
                cv, ct, call = draw(20000), draw(20000), draw(SIZES[-1])
                yv, yt, yall = p.respond(cv), p.respond(ct), p.respond(call)
                Xv, Xt = comp_feats(p, cv), comp_feats(p, ct)
                for n in SIZES:
                    t0 = time.time()
                    W = fit(comp_feats(p, call[:n]), yall[:n], rng)
                    val = float(np.mean(predict(W, Xv) == yv)); test = float(np.mean(predict(W, Xt) == yt))
                    res.append(dict(k=k, transform=transform, seed=seed, crps=n, val_acc=val, test_acc=test,
                                    converged=fit.converged, secs=round(time.time() - t0, 1)))
                    print(res[-1], flush=True)
                    if val >= TARGET:
                        break
    table = {}
    for k in KS:
        for tr in TRANSFORMS:
            row = []
            for seed in (0, 1, 2):
                hit = [r for r in res if (r["k"], r["transform"], r["seed"]) == (k, tr, seed) and r["val_acc"] >= TARGET]
                row.append(dict(crps=hit[0]["crps"], test_acc=hit[0]["test_acc"]) if hit else dict(crps=f">{SIZES[-1]}", test_acc=None))
            table[f"{k}|{tr}"] = row
    json.dump(dict(first_crossing_by_seed=table, runs=res), open(os.path.join(OUT, "lr_attack.json"), "w"), indent=1)
    print(json.dumps(table, indent=1))
