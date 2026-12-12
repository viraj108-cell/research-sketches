"""XOR arbiter PUFs in simulation: reliability vs. resistance to a learning attack.

Model: the standard additive delay model of an arbiter PUF (Lim et al. 2005; Ruhrmair et al. 2010).
  A 64-stage arbiter PUF with challenge c in {-1,1}^64 gives response sign(w . phi(c)),
  where phi_i(c) = prod_{j>=i} c_j (plus a bias term), and w ~ N(0, 1) per chip.
  Measurement noise: each evaluation adds N(0, sigma_noise^2) to every delay weight.
  A k-XOR PUF XORs k independent arbiter PUFs.

Ways to feed the components (component i sees a transformed challenge):
  - none: every component sees c (the classic XOR arbiter PUF)
  - mask: c * m_i, a fixed random +-1 mask per component. This turns out to be no defense at all:
          phi(c * m) = phi(c) * phi(m) elementwise, so the masked PUF is exactly an ordinary XOR
          PUF with some weight signs flipped.
  - perm: a fixed random permutation of the challenge bits per component (component 0 unpermuted),
          my simple stand-in for "differently challenged" components. NOT the CDC-XOR design.

Attackers:
  - naive: uses the parity features of the raw challenge (65 inputs)
  - aware: knows the public transforms and feeds each component's own parity features (k x 65)

Experiment A: reliability. Fraction of challenges whose response flips between two noisy
  evaluations, for k = 1..6 and three noise levels, plus a check at k = 4 that the transforms do
  not change it.
Experiment B: modeling attack with a small neural network (sklearn MLP, 3 hidden layers of 2^k
  tanh units), 3 seeds per setting, training size grown until 95% accuracy on fresh challenges.
(Experiment C, the structure-aware logistic regression attack, is in lr_attack.py.)
"""
import json, os, time
import numpy as np
from sklearn.neural_network import MLPClassifier

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
NSTAGE = 64

def features(c):
    # parity features: phi_i = prod_{j>=i} c_j, plus a constant bias column
    phi = np.cumprod(c[:, ::-1], axis=1)[:, ::-1]
    return np.hstack([phi, np.ones((len(c), 1))])

class XorPUF:
    def __init__(self, k, rng, transform="none"):
        self.w = rng.standard_normal((k, NSTAGE + 1))
        self.transform = transform
        self.masks = rng.choice([-1, 1], size=(k, NSTAGE))
        self.perms = [np.arange(NSTAGE) if i == 0 else rng.permutation(NSTAGE) for i in range(k)]
    def comp_challenge(self, c, i):
        if self.transform == "indep":                  # c holds k*64 bits; component i uses its own slice
            return c[:, i * NSTAGE:(i + 1) * NSTAGE]
        if self.transform == "mask":
            return c * self.masks[i]
        if self.transform == "perm":
            return c[:, self.perms[i]]
        return c
    def delays(self, c, noise=0.0, rng=None):
        out = []
        for i in range(len(self.w)):
            f = features(self.comp_challenge(c, i))
            d = f @ self.w[i]
            if noise:
                # independent noise on every weight, freshly drawn for every evaluation of every CRP;
                # since all features are +-1, that adds N(0, noise^2 * 65) to each delay
                d = d + noise * np.sqrt(f.shape[1]) * rng.standard_normal(len(d))
            out.append(d)
        return np.array(out)                       # shape (k, N)
    def aware_features(self, c):
        """features an attacker who knows the (public) design would use: each component's own parity features."""
        return np.hstack([features(self.comp_challenge(c, i)) for i in range(len(self.w))])
    def respond(self, c, noise=0.0, rng=None):
        return np.prod(np.sign(self.delays(c, noise, rng)), axis=0)

def experiment_a(rng, n=20000, ks=range(1, 7), noises=(0.02, 0.05, 0.1)):
    res = {}
    for s in noises:
        res[str(s)] = {}
        for k in ks:
            flips = []
            for _ in range(5):
                p = XorPUF(k, rng)
                c = rng.choice([-1, 1], size=(n, NSTAGE))
                flips.append(np.mean(p.respond(c, s, rng) != p.respond(c, s, rng)))
            res[str(s)][k] = float(100 * np.mean(flips))
    return res

SCHEMES = [("none", "naive"), ("none", "aware"), ("mask", "naive"), ("perm", "naive"), ("perm", "aware")]
SIZES = (2000, 5000, 10000, 20000, 50000, 100000, 200000, 400000)
TARGET = 0.95

def experiment_b(ks=(2, 3, 4), seeds=(0, 1, 2), test=20000):
    """For each scheme and seed: a fresh PUF instance and a fresh network initialization.
    Training sizes grow until the attack reaches TARGET accuracy on fresh challenges (then we stop,
    to save time), or until the largest size."""
    res = []
    for k in ks:
        for transform, attacker in SCHEMES:
            for seed in seeds:
                rng = np.random.default_rng(1000 * k + seed)
                p = XorPUF(k, rng, transform)
                feat = features if attacker == "naive" else p.aware_features
                c_test = rng.choice([-1, 1], size=(test, NSTAGE))
                y_test = p.respond(c_test)
                sizes = SIZES if (transform, attacker) != ("perm", "naive") else SIZES[:5]
                for n in sizes:
                    c = rng.choice([-1, 1], size=(n, NSTAGE))
                    y = p.respond(c)
                    t0 = time.time()
                    clf = MLPClassifier(hidden_layer_sizes=(2 ** k, 2 ** k, 2 ** k), activation="tanh",
                                        max_iter=300, early_stopping=True, n_iter_no_change=15, random_state=seed)
                    clf.fit(feat(c), y)
                    acc = float((clf.predict(feat(c_test)) == y_test).mean())
                    res.append(dict(k=k, transform=transform, attacker=attacker, seed=seed, crps=n,
                                    test_acc=acc, secs=round(time.time() - t0, 1)))
                    print(res[-1], flush=True)
                    if acc >= TARGET:
                        break
    return res

def crps_to_target(b, k, tr, at):
    out = []
    for seed in sorted({r["seed"] for r in b}):
        hit = [r["crps"] for r in b if (r["k"], r["transform"], r["attacker"], r["seed"]) == (k, tr, at, seed)
               and r["test_acc"] >= TARGET]
        tried = [r["crps"] for r in b if (r["k"], r["transform"], r["attacker"], r["seed"]) == (k, tr, at, seed)]
        out.append(min(hit) if hit else (f">{max(tried)}" if tried else None))
    return out

def reliability_by_transform(n=20000, k=4, noise=0.05, reps=5):
    rng = np.random.default_rng(77); out = {}
    for tr in ("none", "mask", "perm", "indep"):
        flips = []
        for _ in range(reps):
            p = XorPUF(k, rng, tr); c = rng.choice([-1, 1], size=(n, NSTAGE * (k if tr == "indep" else 1)))
            flips.append(np.mean(p.respond(c, noise, rng) != p.respond(c, noise, rng)))
        out[tr] = float(100 * np.mean(flips))
    return out

if __name__ == "__main__":
    import sys
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a = experiment_a(np.random.default_rng(5))
    a_tr = reliability_by_transform()
    if "--reliability-only" in sys.argv:          # rerun experiment A only and keep B's saved results
        old = json.load(open(os.path.join(OUT, "summary.json")))
        old["reliability_flip_pct"] = a; old["reliability_k4_noise0.05_by_transform"] = a_tr
        json.dump(old, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for s_, c in zip(a, ["#2f855a", "#2b6cb0", "#c53030"]):
            ks = sorted(int(x) for x in a[s_]); ax.plot(ks, [a[s_][kk] for kk in ks], "o-", color=c, label=f"noise {s_}")
        ax.set_xlabel("Number of XORed arbiter PUFs (k)"); ax.set_ylabel("Responses that flip between\ntwo evaluations (%)")
        ax.set_title("Experiment A: XOR makes responses less stable"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "reliability.png"), dpi=150); plt.close()
        print(a, a_tr); sys.exit()
    b = experiment_b()
    table = {f"{k}|{tr}|{at}": crps_to_target(b, k, tr, at) for k in (2, 3, 4) for tr, at in SCHEMES}
    json.dump({"reliability_flip_pct": a, "reliability_k4_noise0.05_by_transform": a_tr,
               "crps_to_95pct_by_seed": table, "attack": b},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for s, c in zip(a, ["#2f855a", "#2b6cb0", "#c53030"]):
        ks = sorted(int(x) for x in a[s]); ax.plot(ks, [a[s][kk] for kk in ks], "o-", color=c, label=f"noise {s}")
    ax.set_xlabel("Number of XORed arbiter PUFs (k)"); ax.set_ylabel("Responses that flip between\ntwo evaluations (%)")
    ax.set_title("Experiment A: XOR makes responses less stable"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "reliability.png"), dpi=150); plt.close()
    names = {("none", "naive"): "same challenge", ("none", "aware"): "same challenge, per-component input",
             ("mask", "naive"): "per-component +-1 mask", ("perm", "naive"): "bit permutation, attacker ignores it",
             ("perm", "aware"): "bit permutation, attacker knows it"}
    cols = ["#2d3748", "#718096", "#c05621", "#2f855a", "#2b6cb0"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, k in zip(axes, (2, 3, 4)):
        for (tr, at), c in zip(SCHEMES, cols):
            best = {}
            for r in b:
                if (r["k"], r["transform"], r["attacker"]) == (k, tr, at):
                    best.setdefault(r["crps"], []).append(r["test_acc"])
            xs = sorted(best)
            # after a seed reaches the target we stop training it; carry its last accuracy forward
            ys = []
            for n in xs:
                vals = []
                for seed in (0, 1, 2):
                    rs = [r for r in b if (r["k"], r["transform"], r["attacker"], r["seed"]) == (k, tr, at, seed) and r["crps"] <= n]
                    if rs: vals.append(max(rs, key=lambda r: r["crps"])["test_acc"])
                ys.append(100 * np.median(vals))
            ax.plot(xs, ys, "o-", color=c, label=names[(tr, at)], ms=4)
        ax.axhline(100 * TARGET, color="#a0aec0", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_title(f"k = {k}"); ax.set_xlabel("Challenge-response pairs")
        ax.set_ylim(45, 101)
    axes[0].set_ylabel("Attack accuracy, median of 3 (%)"); axes[0].legend(fontsize=7)
    fig.suptitle("Experiment B: neural-network modeling attack on 64-stage XOR arbiter PUFs")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "attack.png"), dpi=150); plt.close()  # per-size detail
    print(json.dumps(a, indent=1)); print(a_tr); print(json.dumps(table, indent=1))
