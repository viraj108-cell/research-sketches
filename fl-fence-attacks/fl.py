"""How much damage can a poisoning client do while staying inside FedECPA's outlier fences, and how
often do the fences catch honest clients when data is uneven?

Builds on Olapojoye, Salman, Baza, Alshehri, "FedECPA: An Efficient Countermeasure Against
Scaling-Based Model Poisoning Attacks in Blockchain-Based Federated Learning" (Sensors 25(20):6343,
2025). For every model coordinate, FedECPA computes the 25th and 75th percentiles of the clients'
weights and Tukey fences P25 - 1.5 IQR and P75 + 1.5 IQR; clients outside the fences are left out and
the rest are combined with FedAvg. The paper does not say whether one coordinate outside the fences is
enough to drop a client, so I run three readings:
  client-any   drop a client if any coordinate is outside the fences
  client-frac  drop a client if more than 1% of its coordinates are outside
  coordinate   "coordinate-wise IQR (FedECPA-inspired)": for each coordinate, average only the values
               inside the fences, weighted by client data size
plus FedAvg and Multi-Krum (plain mean of the selected models) for reference. Percentiles use the
paper's index p(n + 1)/100 (NumPy's "weibull" method).

Setup (scaled down so it runs on a laptop; the paper uses MNIST and 100 clients): scikit-learn's
8 x 8 digits (1,437 train / 360 test), 20 clients, a 64-32-10 MLP trained in NumPy, 5 local epochs of
minibatch SGD (batch 16, learning rate 0.1) per round, 40 rounds, 5 seeds. Data splits: IID, Dirichlet
with alpha 1, 0.3 and 0.1 (redrawn until every client has at least 10 samples), and "two classes per
client" (the paper's non-IID split; each client gets two shards from two different classes).

Attacks, by 2 of 20 clients (10%, as in the paper's main setting), every round from round 5:
  boost        the paper's scaling attack: send beta times the locally trained weights. beta = 1000 is
               my choice; it is the value the paper reports for its own setting (its formula for beta
               would give a different number here).
  fence-edge   oracle-assisted fence-targeting attacker: knows the honest clients' weights for the
               round, computes the fences from them, and for every coordinate sends the fence value on
               the side that pushes the model against the honest clients' average direction.
  fence-own    the same strategy using only the attackers' own information: fences and direction both
               come from the attackers' own honestly trained weights and the current global model.
"""
import json, os, sys, time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
N_CLIENTS, N_BAD, ROUNDS, LOCAL_EPOCHS, LR, BATCH, ATTACK_FROM = 20, 2, 40, 5, 0.1, 16, 5
SIZES = [(64, 32), (32, 10)]
DIM = sum(a * b + b for a, b in SIZES)

X, y = load_digits(return_X_y=True)
X = X / 16.0
XTR, XTE, YTR, YTE = train_test_split(X, y, test_size=360, random_state=0, stratify=y)

def unpack(w):
    out, i = [], 0
    for a, b in SIZES:
        W = w[i:i + a * b].reshape(a, b); i += a * b
        c = w[i:i + b]; i += b
        out.append((W, c))
    return out

def forward(w, Xb):
    (W1, b1), (W2, b2) = unpack(w)
    h = np.maximum(Xb @ W1 + b1, 0)
    z = h @ W2 + b2
    z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    return h, p

def grad(w, Xb, yb):
    (W1, b1), (W2, b2) = unpack(w)
    h, p = forward(w, Xb)
    d2 = p.copy(); d2[np.arange(len(yb)), yb] -= 1; d2 /= len(yb)
    gW2, gb2 = h.T @ d2, d2.sum(0)
    d1 = (d2 @ W2.T) * (h > 0)
    gW1, gb1 = Xb.T @ d1, d1.sum(0)
    return np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

def accuracy(w):
    return float((forward(w, XTE)[1].argmax(1) == YTE).mean())

def local_train(w, idx, rng):
    w = w.copy()
    for _ in range(LOCAL_EPOCHS):
        perm = rng.permutation(idx)
        for k in range(0, len(perm), BATCH):
            b = perm[k:k + BATCH]
            w -= LR * grad(w, XTR[b], YTR[b])
    return w

def init_weights(rng):
    parts = []
    for a, b in SIZES:
        parts += [rng.normal(0, np.sqrt(2 / a), a * b), np.zeros(b)]
    return np.concatenate(parts)

def split(kind, rng):
    if kind == "iid":
        return np.array_split(rng.permutation(len(YTR)), N_CLIENTS)
    if kind == "two-class":
        # 4 single-class shards per class (40 shards); each client gets two shards of different classes
        shards = []
        for c in range(10):
            for part in np.array_split(rng.permutation(np.flatnonzero(YTR == c)), 2 * N_CLIENTS // 10):
                shards.append((c, part))
        while True:
            order = rng.permutation(len(shards))
            pairs = [(shards[order[2 * i]], shards[order[2 * i + 1]]) for i in range(N_CLIENTS)]
            if all(a[0] != b[0] for a, b in pairs):
                return [np.concatenate([a[1], b[1]]) for a, b in pairs]
    alpha = float(kind.split("-")[1])
    while True:
        parts = [[] for _ in range(N_CLIENTS)]
        for c in range(10):
            ids = rng.permutation(np.flatnonzero(YTR == c))
            p = rng.dirichlet(alpha * np.ones(N_CLIENTS))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for i, part in enumerate(np.split(ids, cuts)):
                parts[i] += part.tolist()
        if min(len(p) for p in parts) >= 10:
            return [np.array(p, int) for p in parts]

K = 1.5   # Tukey multiplier; FedECPA uses 1.5

def fences(W, k=None):
    k = K if k is None else k
    p25, p75 = np.percentile(W, 25, axis=0, method="weibull"), np.percentile(W, 75, axis=0, method="weibull")
    iqr = p75 - p25
    return p25 - k * iqr, p75 + k * iqr

def aggregate(rule, W, sizes, n_bad):
    """W: clients x DIM. Returns (new global weights, boolean mask of clients kept)."""
    sizes = np.asarray(sizes, float)
    if rule == "fedavg":
        return (sizes[:, None] * W).sum(0) / sizes.sum(), np.ones(len(W), bool)
    if rule == "multikrum":
        f = n_bad; m = len(W) - f
        d = ((W[:, None, :] - W[None, :, :]) ** 2).sum(-1)
        scores = np.sort(d, 1)[:, 1:len(W) - f - 1].sum(1)
        keep = np.zeros(len(W), bool); keep[np.argsort(scores)[:m]] = True
        return W[keep].mean(0), keep
    lo, hi = fences(W)
    out = (W < lo) | (W > hi)
    if rule == "coordinate":
        inside = (~out) * sizes[:, None]
        return (inside * W).sum(0) / np.maximum(inside.sum(0), 1e-12), ~out       # per-coordinate keep mask
    frac = out.mean(1)
    keep = frac == 0 if rule == "client-any" else frac <= 0.01
    if not keep.any():
        return None, keep
    return (sizes[keep, None] * W[keep]).sum(0) / sizes[keep].sum(), keep

def run(rule, split_kind, attack, seed, record_frac=False):
    rng = np.random.default_rng(seed)
    parts = split(split_kind, rng)
    sizes = [len(p) for p in parts]
    w = init_weights(rng)
    bad = set(range(N_BAD)) if attack != "none" else set()
    honest_dropped, bad_kept, bad_share, frac_out, stalls = [], [], [], [], 0
    for r in range(ROUNDS):
        W = np.array([local_train(w, parts[i], rng) for i in range(N_CLIENTS)])
        if attack != "none" and r >= ATTACK_FROM:
            if attack == "fence-own":
                honest_dir = W[:N_BAD].mean(0) - w             # attackers' own honest training, as a proxy
            else:
                honest_dir = W[N_BAD:].mean(0) - w             # oracle: the honest clients' average direction
            if attack == "boost":
                for i in bad:
                    W[i] = 1000.0 * W[i]
            else:
                ref = W[N_BAD:] if attack == "fence-edge" else np.vstack([W[:N_BAD], w[None, :]])
                lo, hi = fences(ref)
                if attack == "fence-own":                        # attacker's own estimate is narrower; widen to its spread
                    lo, hi = fences(np.vstack([ref, ref + (ref - ref.mean(0))]))
                target = np.where(honest_dir > 0, lo, hi)          # push against the honest direction
                margin = 1e-6 * (hi - lo)
                target = np.where(honest_dir > 0, target + margin, target - margin)
                for i in bad:
                    W[i] = target
        new, keep = aggregate(rule, W, sizes, N_BAD)
        if record_frac:
            lo, hi = fences(W)
            fo = ((W < lo) | (W > hi)).mean(1)
            frac_out.append(fo[N_BAD if attack != "none" else 0:].tolist())
        honest_idx = [i for i in range(N_CLIENTS) if i not in bad]
        K2 = keep if keep.ndim == 2 else np.repeat(keep[:, None], DIM, 1)   # per-coordinate keep mask
        honest_dropped.append(float(np.mean(~K2[honest_idx])))
        if bad:
            bl = list(bad)
            bad_kept.append(float(np.mean(K2[bl])))
            if rule == "multikrum":
                wts = K2.astype(float)
            else:
                wts = K2 * np.asarray(sizes, float)[:, None]
            share = wts[bl].sum(0) / np.maximum(wts.sum(0), 1e-12)
            bad_share.append(float(share.mean()))
        if new is None:
            stalls += 1
            continue
        w = new
    res = dict(acc=accuracy(w), honest_coords_dropped=float(np.mean(honest_dropped)),
               bad_coords_kept=float(np.mean(bad_kept[ATTACK_FROM:])) if bad_kept else None,
               bad_weight_share=float(np.mean(bad_share[ATTACK_FROM:])) if bad_share else None,
               bad_data_share=float(sum(sizes[i] for i in bad) / sum(sizes)) if bad else None, stalled_rounds=stalls)
    if record_frac:
        res["frac_out"] = frac_out
    return res

def summarize(rs):
    out = {k: (float(np.mean([r[k] for r in rs])) if rs[0][k] is not None else None) for k in rs[0] if k != "frac_out"}
    out["acc_by_seed"] = [r["acc"] for r in rs]
    out["acc_sd"] = float(np.std([r["acc"] for r in rs], ddof=1))
    return out

if __name__ == "__main__":
    global_K = K
    seeds = [0, 1, 2, 3, 4]
    rules = ["fedavg", "multikrum", "coordinate"]
    splits = ["iid", "dir-1", "dir-0.3", "dir-0.1", "two-class"]
    attacks = ["none", "boost", "fence-edge", "fence-own"]
    results = {}
    t0 = time.time()
    for sp in splits:
        for att in attacks:
            for rule in rules:
                key = f"{sp}|{att}|{rule}"
                results[key] = summarize([run(rule, sp, att, s) for s in seeds])
                print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in results[key].items() if k != "acc_by_seed"},
                      f"{time.time() - t0:.0f}s", flush=True)
    # the client-level readings, no attack
    for sp in ["iid", "two-class"]:
        for rule in ["client-any", "client-frac"]:
            key = f"{sp}|none|{rule}"
            results[key] = summarize([run(rule, sp, "none", s) for s in seeds])
            print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in results[key].items() if k != "acc_by_seed"}, flush=True)
    # share of coordinates outside the fences, honest clients, no attack
    fr = {}
    for sp in splits:
        r = run("fedavg", sp, "none", 0, record_frac=True)
        v = np.array(r["frac_out"]).ravel()
        fr[sp] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), share_with_any=float(np.mean(v > 0)),
                      share_above_1pct=float(np.mean(v > 0.01)))
        print("frac outside fences", sp, {k: round(x, 4) for k, x in fr[sp].items()}, flush=True)
    # fence width trade-off for the coordinate rule
    kk = {}
    for k in [1.5, 2.0, 3.0, 4.5, 6.0]:
        K = k
        for sp in ["dir-0.1", "two-class"]:
            for att in ["none", "fence-edge"]:
                key = f"K={k}|{sp}|{att}"
                kk[key] = summarize([run("coordinate", sp, att, s) for s in seeds])
                print(key, round(kk[key]["acc"], 3), flush=True)
    K = global_K
    # more attackers: 4 of 20
    N_BAD = 4
    more = {}
    for sp in ["iid", "two-class"]:
        for att in ["fence-edge", "fence-own"]:
            for rule in rules:
                key = f"bad4|{sp}|{att}|{rule}"
                more[key] = summarize([run(rule, sp, att, s) for s in seeds])
                print(key, round(more[key]["acc"], 3), flush=True)
    json.dump(dict(results=results, frac_outside=fr, fence_width=kk, four_attackers=more, dim=DIM),
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
