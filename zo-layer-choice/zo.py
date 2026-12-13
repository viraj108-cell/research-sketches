"""Why would zeroth-order fine-tuning favor one layer, and does a layer-only update forget less?

Builds on Yu, Wang, Wang, Almalky, Zuo, Niu, Lin, Rakin, Fan, Yang, "Dominant-Layer ZO: A Single
Layer Dominates Zeroth-Order Fine-Tuning of LLMs" (arXiv 2606.05516). Zeroth-order (ZO) fine-tuning
in the MeZO style estimates a gradient from two forward passes with a random perturbation z:
    g_hat = [L(theta + eps z) - L(theta - eps z)] / (2 eps) * z.
The paper finds that perturbing and updating a single decoder layer matches or beats full-model ZO
on LLaMA2-7B and Qwen3-8B, and that this layer is the first one with activation outliers.

I have no GPU or LLM here, so this is a small CPU test of one possible mechanism. For a perturbed
parameter set S with d_S parameters, the estimate's expected squared size is about (d_S + 2) times
the squared size of the true gradient on S, so the best possible first step lowers the loss by an
amount proportional to
    G_S = ||grad_S L||^2 / (d_S + 2)       (gradient energy per perturbed parameter).
If one layer has much more G_S than the whole model, single-layer ZO should win. I check this on a
residual MLP pretrained on scikit-learn digits and fine-tuned with ZO to a shifted version of the
task, then test forgetting over a sequence of two shifts.

Network: 64 inputs -> 64-wide embedding -> 6 residual blocks h <- h + relu(h W + b) -> 10 outputs,
about 30,000 parameters, pretrained with backprop. Shift A: images rotated 90 degrees with added
noise; shift B: images mirrored left-right with added noise.
"""
import json, os, sys, time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
W_, BLOCKS = 64, 6
NAMES = ["embed"] + [f"block{i + 1}" for i in range(BLOCKS)] + ["head"]

X, y = load_digits(return_X_y=True)
X = X / 16.0
XTR, XTE, YTR, YTE = train_test_split(X, y, test_size=500, random_state=0, stratify=y)

def shift(Xs, kind, seed):
    rng = np.random.default_rng(seed)
    imgs = Xs.reshape(-1, 8, 8)
    if kind == "rot":
        imgs = np.rot90(imgs, 1, axes=(1, 2))
    elif kind == "flip":
        imgs = imgs[:, :, ::-1]
    return np.clip(imgs.reshape(-1, 64) + 0.15 * rng.standard_normal((len(Xs), 64)), 0, 1)

def init(rng):
    P = {"embed": [rng.normal(0, np.sqrt(2 / 64), (64, W_)), np.zeros(W_)]}
    for i in range(BLOCKS):
        P[f"block{i + 1}"] = [rng.normal(0, 0.5 * np.sqrt(2 / W_), (W_, W_)), np.zeros(W_)]
    P["head"] = [rng.normal(0, np.sqrt(1 / W_), (W_, 10)), np.zeros(10)]
    return P

def forward(P, Xb, keep=False):
    h = Xb @ P["embed"][0] + P["embed"][1]
    cache = [("embed", Xb, None)]
    for i in range(BLOCKS):
        W, b = P[f"block{i + 1}"]
        pre = h @ W + b
        cache.append((f"block{i + 1}", h, pre))
        h = h + np.maximum(pre, 0)
    z = h @ P["head"][0] + P["head"][1]
    cache.append(("head", h, None))
    return (z, cache) if keep else z

def loss(P, Xb, yb):
    z = forward(P, Xb)
    z = z - z.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(yb)), yb]))

def grads(P, Xb, yb):
    z, cache = forward(P, Xb, keep=True)
    z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    dz = p; dz[np.arange(len(yb)), yb] -= 1; dz /= len(yb)
    G = {}
    _, hlast, _ = cache[-1]
    G["head"] = [hlast.T @ dz, dz.sum(0)]
    dh = dz @ P["head"][0].T
    for name, hin, pre in reversed(cache[1:-1]):
        dpre = dh * (pre > 0)
        G[name] = [hin.T @ dpre, dpre.sum(0)]
        dh = dh + dpre @ P[name][0].T
    G["embed"] = [cache[0][1].T @ dh, dh.sum(0)]
    return G

def acc(P, Xs, ys):
    return float((forward(P, Xs).argmax(1) == ys).mean())

def copy(P):
    return {k: [a.copy() for a in v] for k, v in P.items()}

def pretrain(seed, epochs=60, lr=0.05):
    rng = np.random.default_rng(seed)
    P = init(rng)
    for _ in range(epochs):
        perm = rng.permutation(len(YTR))
        for k in range(0, len(perm), 32):
            b = perm[k:k + 32]
            G = grads(P, XTR[b], YTR[b])
            for n in P:
                for i in range(2):
                    P[n][i] -= lr * G[n][i]
    return P

def zo_finetune(P0, Xs, ys, subset, steps, lr, eps=1e-3, batch=64, seed=0):
    """MeZO-style SPSA on the parameters in `subset`; returns the fine-tuned model and seconds per step."""
    rng = np.random.default_rng(seed)
    P = copy(P0)
    params = [P[n][i] for n in subset for i in range(2)]
    t0 = time.perf_counter()
    for _ in range(steps):
        b = rng.integers(0, len(ys), batch)
        zs = [rng.standard_normal(a.shape) for a in params]
        for a, z in zip(params, zs):
            a += eps * z
        lp = loss(P, Xs[b], ys[b])
        for a, z in zip(params, zs):
            a -= 2 * eps * z
        lm = loss(P, Xs[b], ys[b])
        g = (lp - lm) / (2 * eps)
        for a, z in zip(params, zs):
            a += eps * z - lr * g * z
    return P, (time.perf_counter() - t0) / steps

def fo_finetune(P0, Xs, ys, subset, steps, lr, batch=64, seed=0):
    rng = np.random.default_rng(seed)
    P = copy(P0)
    for _ in range(steps):
        b = rng.integers(0, len(ys), batch)
        G = grads(P, Xs[b], ys[b])
        for n in subset:
            for i in range(2):
                P[n][i] -= lr * G[n][i]
    return P

def n_params(P, subset):
    return int(sum(P[n][i].size for n in subset for i in range(2)))

def energy_per_param(P, Xs, ys, subset):
    G = grads(P, Xs, ys)
    e = sum(float((G[n][i] ** 2).sum()) for n in subset for i in range(2))
    return e, e / (n_params(P, subset) + 2)

def outlier_ratio(P, Xs):
    """Per block: largest |activation| of the residual stream after the block, over its mean |activation|
    (the paper's ratio; it calls a layer an outlier layer when this exceeds 1,000)."""
    _, cache = forward(P, Xs, keep=True)
    out = {}
    h = cache[1][1]
    for name, hin, pre in cache[1:-1]:
        hout = hin + np.maximum(pre, 0)
        out[name] = float(np.abs(hout).max() / np.mean(np.abs(hout)))
    return out

def zo_trajectory(P0, Xs, ys, subset, steps, lr, evals, eps=1e-3, batch=64, seed=0, every=250):
    """ZO fine-tuning that records accuracy on each (X, y) in `evals` every `every` steps."""
    traj = []
    P = P0
    done = 0
    while done < steps:
        k = min(every, steps - done)
        P, _ = zo_finetune(P, Xs, ys, subset, k, lr, eps, batch, seed + done)
        done += k
        traj.append([acc(P, X, Y) for X, Y in evals])
    return P, traj

if __name__ == "__main__":
    STEPS, LRS, SEEDS = 4000, [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [0, 1, 2, 3, 4]
    subsets = {"full": NAMES, **{n: [n] for n in NAMES}}
    res = dict(per_seed=[])
    for seed in SEEDS:
        P0 = pretrain(seed)
        XA, XAte = shift(XTR, "rot", 10 + seed), shift(XTE, "rot", 20 + seed)
        XB, XBte = shift(XTR, "flip", 30 + seed), shift(XTE, "flip", 40 + seed)
        tr, va = slice(300, None), slice(0, 300)             # validation split for choosing learning rates
        rec = dict(seed=seed, base_acc=acc(P0, XTE, YTE), shifted_acc_before=acc(P0, XAte, YTE),
                   outliers=outlier_ratio(P0, XTR), zo={}, fo={})
        print("seed", seed, "pretrained", round(rec["base_acc"], 3), "on shift A before", round(rec["shifted_acc_before"], 3), flush=True)
        for sname, sub in subsets.items():
            e, epp = energy_per_param(P0, XA, YTR, sub)
            best = None
            for lr in LRS:                                       # full-length runs; pick on validation
                P, sps = zo_finetune(P0, XA[tr], YTR[tr], sub, STEPS, lr, seed=seed)
                v = acc(P, XA[va], YTR[va])
                if best is None or v > best[0]:
                    best = (v, lr, P, sps)
            _, lr, P, sps = best
            rec["zo"][sname] = dict(n_params=n_params(P0, sub), grad_energy=e, energy_per_param=epp, lr=lr, val_acc=best[0],
                                    acc_A=acc(P, XAte, YTE), acc_original_after=acc(P, XTE, YTE), sec_per_step=sps)
            # first-order on the same subset, same number of steps, learning rate picked the same way
            bf = None
            for flr in [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
                Q = fo_finetune(P0, XA[tr], YTR[tr], sub, 300, flr, seed=seed)
                v = acc(Q, XA[va], YTR[va])
                if bf is None or v > bf[0]:
                    bf = (v, flr, Q)
            rec["fo"][sname] = dict(lr=bf[1], acc_A=acc(bf[2], XAte, YTE))
            print(" ", sname, "ZO", round(rec["zo"][sname]["acc_A"], 3), "lr", lr, "FO", round(rec["fo"][sname]["acc_A"], 3),
                  "energy/param", round(epp, 4), "s/step", round(sps * 1e3, 3), "ms", flush=True)
        # forgetting: track original-task and shift-A accuracy along training, then continue to shift B
        blocks = [n for n in NAMES if n != "head"]
        pick = max(blocks, key=lambda n: rec["zo"][n]["val_acc"])        # chosen on validation, not test
        evals = [(XTE, YTE), (XAte, YTE), (XBte, YTE)]
        traj = {}
        for label, sub, lr in [("ZO full", NAMES, rec["zo"]["full"]["lr"]), (f"ZO {pick} only", [pick], rec["zo"][pick]["lr"])]:
            P, tA = zo_trajectory(P0, XA, YTR, sub, STEPS, lr, evals, seed=seed + 7)
            _, tB = zo_trajectory(P, XB, YTR, sub, STEPS, lr, evals, seed=seed + 9)
            traj[label] = tA + tB
        rec["trajectory"] = traj; rec["picked_layer"] = pick
        print("  picked (by validation)", pick, {k: [[round(a, 2) for a in v[i]] for i in (7, 15, 23, 31) if i < len(v)] for k, v in traj.items()}, flush=True)
        res["per_seed"].append(rec)
    # convergence ablation: does full-model ZO catch up with more steps? accuracy on a validation split
    # vs number of forward passes, full model vs embedding layer only, learning rates 1e-5 .. 3e-3
    abl = {}
    for seed in [0, 1, 2]:
        P0 = pretrain(seed)
        XA, XAte = shift(XTR, "rot", 10 + seed), shift(XTE, "rot", 20 + seed)
        tr, va = slice(300, None), slice(0, 300)
        for label, sub in [("full", NAMES), ("embed", ["embed"])]:
            for lr in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]:
                P, curve, done = P0, [], 0
                for ck in [1000, 2000, 4000, 8000, 16000]:
                    P, _ = zo_finetune(P, XA[tr], YTR[tr], sub, ck - done, lr, seed=seed + done)
                    done = ck
                    curve.append((acc(P, XA[va], YTR[va]), acc(P, XAte, YTE)))
                abl[f"{seed}|{label}|{lr}"] = curve
            best = max((k for k in abl if k.startswith(f"{seed}|{label}|")), key=lambda k: max(c[0] for c in abl[k]))
            print("ablation", best, [tuple(round(x, 3) for x in c) for c in abl[best]], flush=True)
    res["ablation"] = abl
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
