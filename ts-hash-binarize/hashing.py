"""How much does sign binarization cost a vMF-trained time series hash, and what does the kappa
downscaling actually change?

Builds on Perez, Garcia, Berry, Song, Gao, "Adaptive von Mises-Fisher Likelihood Loss for Supervised
Deep Time Series Hashing" (arXiv 2509.19625). The model maps each series to an L2-normalized embedding z
in M dimensions; each class c is a von Mises-Fisher distribution with mean direction mu_c (the
normalized sum of that class's embeddings) and concentration kappa_c estimated from the mean resultant
length r_c by kappa = (M r - r^3) / (1 - r^2). The loss is cross-entropy over the classes' vMF
log-likelihoods kappa_c mu_c^T z + log C_M(kappa_c). During training kappa is divided by alpha
(typically 2 or more), which the paper calls an implicit margin. Codes are sign(z), compared by Hamming
distance, and retrieval is scored by mAP.

This is a small CPU version: fixed MiniRocket features (aeon) and a learned linear projection to M
dimensions (instead of the paper's ResNet), trained with autograd. Datasets bundled with aeon:
JapaneseVowels (9 classes, 270 train / 370 test) and PickupGestureWiimoteZ (10 classes, 50 / 50).
Queries are test series, the database is the training set. The 5 seeds vary the projection's
initialization; MiniRocket features and the noise draw are fixed.

Measured for alpha in {1, 2, 4, 8} and M in {16, 32, 64}, plus a control with the same loss but one
fixed kappa for every class (a plain cosine softmax):
  1. mAP with continuous embeddings (cosine) and with binary codes (Hamming), and the gap between them
  2. how close coordinates sit to zero (median |z_k| sqrt(M); sign flips easily when small)
  3. bits flipped when the test series get Gaussian noise (sd 0.1 of the series' own sd)
"""
import json, os, sys
import numpy as np
import autograd.numpy as anp
from autograd import grad
from autograd.tracer import getval
from scipy.special import ive
from aeon.datasets import load_japanese_vowels, load_from_ts_file
from aeon.transformations.collection.convolution_based import MiniRocket
import aeon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(os.path.dirname(aeon.__file__), "datasets", "data")

def pad(xs, L=None):
    L = L or max(x.shape[1] for x in xs)
    return np.stack([np.pad(x, ((0, 0), (0, L - x.shape[1])), mode="edge") for x in xs]).astype(np.float64), L

def load(name):
    if name == "JapaneseVowels":
        Xtr, ytr = load_japanese_vowels(split="train"); Xte, yte = load_japanese_vowels(split="test")
        L = max(x.shape[1] for x in Xtr)                           # pad to the longest training series
        Xte = [x[:, :L] for x in Xte]                              # (test series longer than that are cut)
        noise_rng = np.random.default_rng(1)                       # noise added before padding
        Xn = [x + 0.1 * x.std(axis=1, keepdims=True) * noise_rng.standard_normal(x.shape) for x in Xte]
        Xtr, _ = pad(Xtr, L); Xte, _ = pad(Xte, L); Xn, _ = pad(Xn, L)
        cls = sorted(set(ytr)); m = {c: i for i, c in enumerate(cls)}
        return Xtr, np.array([m[c] for c in ytr]), Xte, np.array([m[c] for c in yte]), Xn
    else:
        Xtr, ytr = load_from_ts_file(os.path.join(DATA, "PickupGestureWiimoteZ", "PickupGestureWiimoteZ_eq_TRAIN.ts"))
        Xte, yte = load_from_ts_file(os.path.join(DATA, "PickupGestureWiimoteZ", "PickupGestureWiimoteZ_eq_TEST.ts"))
        Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
        noise_rng = np.random.default_rng(1)
        Xn = Xte + 0.1 * Xte.std(axis=2, keepdims=True) * noise_rng.standard_normal(Xte.shape)
    cls = sorted(set(ytr)); m = {c: i for i, c in enumerate(cls)}
    return Xtr, np.array([m[c] for c in ytr]), Xte, np.array([m[c] for c in yte]), Xn

def log_cm(kappa, M):
    nu = M / 2 - 1
    return nu * np.log(kappa) - (M / 2) * np.log(2 * np.pi) - (np.log(ive(nu, kappa)) + kappa)

def kappa_hat(rbar, M, approx_high=False):
    rbar = np.clip(rbar, 1e-6, 1 - 1e-6)
    k = (M * rbar - rbar ** 3) / (1 - rbar ** 2)
    if approx_high:                                          # the paper's optional formula for rbar > 0.9
        k = np.where(rbar > 0.9, -0.4 + 1.39 * rbar + 0.43 / (1 - rbar), k)
    return k

def embed(W, F):
    H = anp.dot(F, W)
    return H / anp.sqrt(anp.sum(H ** 2, 1, keepdims=True) + 1e-12)

def loss_fn(W, F, y, C, M, alpha, fixed_kappa=None, shared=False, approx_high=False, record=None):
    Z = embed(W, F)
    Y = np.eye(C)[y]
    R = anp.dot(Y.T, Z)                                     # class sums
    Rn = anp.sqrt(anp.sum(R ** 2, 1, keepdims=True))
    mu = R / (Rn + 1e-12)
    if fixed_kappa is None:
        rbar = getval(Rn).ravel() / Y.sum(0)
        kap = kappa_hat(rbar, M, approx_high) / alpha        # kappa treated as a constant in the gradient
        if shared:
            kap = np.full(C, kap.mean())                     # one estimated kappa for every class
    else:
        kap = np.full(C, fixed_kappa)
    if record is not None:
        record.append(float(np.mean(kap)))
    logits = anp.dot(Z, mu.T) * kap + log_cm(kap, M)
    lse = anp.log(anp.sum(anp.exp(logits - anp.max(logits, 1, keepdims=True)), 1)) + anp.max(logits, 1)
    return anp.mean(lse - anp.sum(logits * Y, 1))

def train(F, y, C, M, alpha, seed, fixed_kappa=None, shared=False, approx_high=False, steps=400, lr=0.01):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((F.shape[1], M)) / np.sqrt(F.shape[1])
    g = grad(loss_fn)
    m = np.zeros_like(W); v = np.zeros_like(W)
    for t in range(1, steps + 1):                          # full-batch Adam
        G = g(W, F, y, C, M, alpha, fixed_kappa, shared, approx_high)
        m = 0.9 * m + 0.1 * G; v = 0.999 * v + 0.001 * G ** 2
        W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    rec = []
    final = float(loss_fn(W, F, y, C, M, alpha, fixed_kappa, shared, approx_high, rec))
    return W, final, rec[0]

def mean_ap(Dist, yq, ydb, rng):
    """mAP over the whole database ranking; ties broken at random."""
    aps = []
    for i in range(len(yq)):
        order = np.lexsort((rng.random(Dist.shape[1]), Dist[i]))
        rel = (ydb[order] == yq[i]).astype(float)
        if rel.sum() == 0:
            continue
        prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        aps.append(float((prec * rel).sum() / rel.sum()))
    return float(np.mean(aps))

def evaluate(W, Ftr, ytr, Fte, yte, Fte_noisy, seed):
    rng = np.random.default_rng(seed)
    Ztr, Zte, Zn = (np.asarray(embed(W, F)) for F in (Ftr, Fte, Fte_noisy))
    Btr, Bte, Bn = (np.where(Z > 0, 1.0, -1.0) for Z in (Ztr, Zte, Zn))
    M = W.shape[1]
    cont = mean_ap(-Zte @ Ztr.T, yte, ytr, rng)
    ham = mean_ap((M - Bte @ Btr.T) / 2, yte, ytr, rng)
    return dict(map_cosine=cont, map_hamming=ham, gap=cont - ham,
                median_abs_coord=float(np.median(np.abs(Zte)) * np.sqrt(M)),
                bits_flipped_noise=float(np.mean(Bte != Bn)))

if __name__ == "__main__":
    res = {}
    for name in ["JapaneseVowels", "PickupGestureWiimoteZ"]:
        Xtr, ytr, Xte, yte, Xn = load(name)
        C = int(ytr.max()) + 1
        mr = MiniRocket(random_state=0).fit(Xtr)
        Ftr, Fte, Fn = (np.asarray(mr.transform(X), float) for X in (Xtr, Xte, Xn))
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
        Ftr, Fte, Fn = (Ftr - mu) / sd, (Fte - mu) / sd, (Fn - mu) / sd
        print(name, "features", Ftr.shape, "classes", C, flush=True)
        for M in [16, 32, 64]:
            settings = [(f"alpha={a}", dict(alpha=a)) for a in [1, 2, 4, 8]] + [("fixed kappa=16", dict(alpha=1, fixed_kappa=16.0))]
            if M == 32:                                      # ablations at 32 bits
                settings += [("shared kappa, alpha=8", dict(alpha=8, shared=True)),
                             ("paper high-r formula, alpha=1", dict(alpha=1, approx_high=True)),
                             ("paper high-r formula, alpha=8", dict(alpha=8, approx_high=True))]
            for label, kw in settings:
                rows = []
                for s in range(5):
                    W, final_loss, kap = train(Ftr, ytr, C, M, seed=s, **kw)
                    r = evaluate(W, Ftr, ytr, Fte, yte, Fn, s); r.update(train_loss=final_loss, mean_kappa_end=kap)
                    rows.append(r)
                agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
                res[f"{name}|{M}|{label}"] = agg
                print(name, M, label, {k: tuple(round(x, 3) for x in v) for k, v in agg.items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
