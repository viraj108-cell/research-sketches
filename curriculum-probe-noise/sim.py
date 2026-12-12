"""How many probe samples does a closed-loop GRPO curriculum need?

Builds on Pant, Tonmoy, and Fu, "When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis
on Countdown" (arXiv 2610.39056). Their controller samples training problems from four difficulty
buckets (2 to 5 operands) with a Gaussian-shaped weighting whose center moves from easy to hard at
a pace set by an exponent beta_t, with spread sigma_t. Every 100 optimizer steps it measures greedy
accuracy on 100 held-out problems per bucket (a "probe") and nudges beta and sigma from those
accuracies. The controller below follows the paper's update rules and constants.

Training a 3B model is out of reach here, so the learner is a TOY: each bucket has a skill level,
accuracy is a logistic function of skill, and skill grows only from GRPO groups that contain both a
correct and an incorrect answer (with 4 generations per prompt, the chance of a mixed group is
1 - A^4 - (1 - A)^4). Training on one bucket also helps its neighbors a little, and skill on buckets
that are not being practiced slowly decays. The toy is calibrated so that the fixed schedule ends
roughly near the paper's per-bucket accuracies for Fixed E2H-G (73/41/16/10%); a small grid
search over the learning rate, the slowdown for harder buckets, forgetting, and starting accuracy
picked the values below, but it is not a model of Llama or of Countdown.

The question: probe accuracy is estimated from m samples, so it is noisy. How does that noise
change the controller's decisions and the final accuracy, and how few probe samples can it use?
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---- paper's settings ----
K, T, PROBE_EVERY = 4, 1600, 100
BATCH, GROUP = 16, 4                      # prompts per optimizer step, generations per prompt
P_MIN = 0.01
H = np.array([0.60, 0.30, 0.15, 0.08]); L = np.array([0.30, 0.10, 0.04, 0.02])
W_UP = np.array([0.25, 0.75, 1.0, 1.0]); W_DN = np.array([1.0, 1.0, 0.75, 0.25])
BETA_REF, SIGMA_REF = 0.5, 0.5
ETA_B, LAM = 0.5, 0.3

# ---- toy learner (my assumptions) ----
A0 = np.array([0.35, 0.12, 0.06, 0.04])          # starting accuracy per bucket (my guess)
TRANSFER = np.array([[1.0, 0.3, 0.1, 0.0],
                     [0.3, 1.0, 0.3, 0.1],
                     [0.1, 0.3, 1.0, 0.3],
                     [0.0, 0.1, 0.3, 1.0]])
LR_SKILL, FORGET = 0.001, 0.0005
RATE_DECAY = 0.5                                  # harder buckets learn more slowly: rate x RATE_DECAY^k

def logit(p): return np.log(p / (1 - p))
def sigm(x): return 1 / (1 + np.exp(-x))

def weights(t, beta, sigma):
    """Paper's sampler: center x_t = (t/(T-1))^beta * (K-1), Gaussian weights plus a floor."""
    x = (t / (T - 1)) ** beta[:, None] * (K - 1)
    w = np.exp(-(np.arange(K)[None, :] - x) ** 2 / (2 * sigma[:, None] ** 2)) + P_MIN
    return w / w.sum(axis=1, keepdims=True)

def run(method, m=100, runs=400, seed=0, persistence=None):
    """persistence=None: each probe draws m fresh problems (binomial noise).
    persistence=rho: like the paper, the probe set is a fixed set of m problems per bucket. Each
    problem has a latent score g_i ~ N(0, 1). At each probe its effective score is
    rho * g_i + sqrt(1 - rho^2) * noise, and the model solves it if Phi(score) < true accuracy.
    The solve probability of every problem therefore averages exactly to the true accuracy, and rho
    sets how much the outcomes on the same problems persist between probes (rho = 1: answers only
    change when skill changes; rho = 0: like fresh samples)."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    R = runs
    if persistence is not None:
        g = rng.standard_normal((R, K, m))
    skill = np.zeros((R, K)); base = logit(A0)
    beta = np.full(R, BETA_REF); sigma = np.full(R, SIGMA_REF)
    best = np.zeros((R, K)); best_true = np.zeros((R, K)); probe_err = []; beta_hist = []; sigma_hist = []
    f_noisy = []; f_true = []; u_noisy = []; u_true = []; flips = []; prev_solved = None
    for t in range(T):
        acc = sigm(base + skill)
        if method == "grpo":
            p = np.full((R, K), 1 / K)
        else:
            p = weights(t, beta, sigma)
        # sample the batch's buckets, then whether each GRPO group has mixed rewards
        counts = np.array([rng.multinomial(BATCH, pr) for pr in p])                  # (R, K)
        mixed = 1 - acc ** GROUP - (1 - acc) ** GROUP
        useful = rng.binomial(counts, mixed)                                          # groups with signal
        skill += LR_SKILL * (useful @ TRANSFER) * RATE_DECAY ** np.arange(K)
        skill -= FORGET * (1 - p) * np.maximum(skill, 0)                              # slow forgetting
        if method in ("closed", "closed-margin") and (t + 1) % PROBE_EVERY == 0:
            true = sigm(base + skill)
            if persistence is not None:
                rho = persistence
                score = rho * g + np.sqrt(1 - rho ** 2) * rng.standard_normal((R, K, m))
                solved = score < norm.ppf(true)[:, :, None]
                if prev_solved is not None:
                    flips.append(float(np.mean(solved != prev_solved)))
                prev_solved = solved
                A = solved.mean(axis=2)
            else:
                A = true if m is None else rng.binomial(m, true) / m
            probe_err.append(np.abs(A - true).mean())
            up = (W_UP * np.maximum(A - H, 0)).sum(axis=1)
            dn = (W_DN * np.maximum(L - A, 0)).sum(axis=1)
            u_b = up - dn
            u_t = (W_UP * np.maximum(true - H, 0)).sum(axis=1) - (W_DN * np.maximum(L - true, 0)).sum(axis=1)
            u_noisy.append(u_b); u_true.append(u_t)
            b_target = np.clip(BETA_REF - ETA_B * u_b, 0.35, 0.70)
            beta = (1 - LAM) * beta + LAM * b_target
            best = np.maximum(best, A)
            F = np.maximum(best - A, 0)[:, :2].max(axis=1)
            if method == "closed-margin" and m is not None:
                # my heuristic: only count a drop as forgetting if it exceeds two standard errors
                se = np.sqrt(2 * np.clip(A, 0.02, 0.98) * (1 - np.clip(A, 0.02, 0.98)) / m)
                F = np.maximum(best - A - 2 * se, 0)[:, :2].max(axis=1)
            best_true = np.maximum(best_true, true)
            f_noisy.append(F); f_true.append(np.maximum(best_true - true, 0)[:, :2].max(axis=1))
            s_target = np.clip(SIGMA_REF + 0.5 * 2.0 * F, 0.40, 0.80)
            sigma = (1 - LAM) * sigma + LAM * s_target
            beta_hist.append(beta.copy()); sigma_hist.append(sigma.copy())
    final = sigm(base + skill)
    out = dict(final_by_bucket=final.mean(axis=0).tolist(), final_mean=float(final.mean()),
               final_sd_across_runs=float(final.mean(axis=1).std()))
    if beta_hist:
        out["forgetting_signal_noisy"] = float(np.mean(f_noisy)); out["forgetting_signal_true"] = float(np.mean(f_true))
        out["flip_rate_between_probes"] = float(np.mean(flips)) if flips else None
        out["pace_signal_abs_error"] = float(np.mean(np.abs(np.array(u_noisy) - np.array(u_true))))
        out["beta_traj"] = np.array(beta_hist)          # (probes, R)
        out["sigma_traj"] = np.array(sigma_hist)
    return out

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    res = {}
    res["GRPO (uniform)"] = run("grpo")
    res["Fixed E2H-G"] = run("fixed")
    ms = [None, 400, 100, 50, 25, 10, 5]
    for m in ms:
        res[f"closed, m={m or 'exact'}"] = run("closed", m=m)
    for m in (100, 25):
        res[f"closed with 2-SE margin, m={m}"] = run("closed-margin", m=m)
    for rho in (1.0, 0.95, 0.8, 0.5, 0.0):
        res[f"closed, fixed set of 100, persistence {rho}"] = run("closed", m=100, persistence=rho)
    ref_b = res["closed, m=exact"]["beta_traj"]; ref_s = res["closed, m=exact"]["sigma_traj"]
    summary = {}
    for name, r in res.items():
        row = dict(final_mean=r["final_mean"], final_sd=r["final_sd_across_runs"], final_by_bucket=r["final_by_bucket"])
        if "beta_traj" in r:
            row["beta_dev_from_exact"] = float(np.abs(r["beta_traj"] - ref_b.mean(axis=1, keepdims=True)).mean())
            row["sigma_dev_from_exact"] = float(np.abs(r["sigma_traj"] - ref_s.mean(axis=1, keepdims=True)).mean())
            row["final_beta_mean"] = float(r["beta_traj"][-1].mean())
            row["mean_sigma"] = float(r["sigma_traj"].mean())
            for key in ("forgetting_signal_noisy", "forgetting_signal_true", "pace_signal_abs_error", "flip_rate_between_probes"):
                row[key] = r[key]
        summary[name] = row
        print(name, {k: (round(v, 3) if isinstance(v, float) else v if v is None else [round(x, 3) for x in v]) for k, v in row.items()}, flush=True)
    # probe cost relative to training generations (paper: 100 problems x 4 buckets every 100 steps)
    train_gens = BATCH * GROUP * PROBE_EVERY
    summary["probe_generations_per_100_steps"] = {str(m): 4 * (m or 0) for m in ms[1:]}
    summary["training_generations_per_100_steps"] = train_gens
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    xs = [m for m in ms[1:]]
    axes[0].plot(xs, [100 * summary[f"closed, m={m}"]["final_mean"] for m in xs], "o-", color="#2b6cb0", label="closed loop")
    for name, c in (("Fixed E2H-G", "#2f855a"), ("GRPO (uniform)", "#c53030"), ("closed, m=exact", "#2d3748")):
        axes[0].axhline(100 * summary[name]["final_mean"], color=c, ls="--" if name != "closed, m=exact" else ":", lw=1, label=name.replace("closed, m=exact", "closed loop, exact probes"))
    axes[0].set_xscale("log"); axes[0].invert_xaxis(); axes[0].set_xlabel("Probe samples per bucket (m)")
    axes[0].set_ylabel("Final mean accuracy, toy learner (%)"); axes[0].legend(fontsize=7)
    axes[1].plot(xs, [summary[f"closed, m={m}"]["beta_dev_from_exact"] for m in xs], "o-", color="#2b6cb0", label="pace (beta)")
    axes[1].plot(xs, [summary[f"closed, m={m}"]["sigma_dev_from_exact"] for m in xs], "o-", color="#c05621", label="spread (sigma)")
    axes[1].plot([100, 25], [summary[f"closed with 2-SE margin, m={m}"]["sigma_dev_from_exact"] for m in (100, 25)], "s--",
                 color="#c05621", mfc="white", label="spread, with 2-SE margin (mine)")
    axes[1].set_xscale("log"); axes[1].invert_xaxis(); axes[1].set_xlabel("Probe samples per bucket (m)")
    axes[1].set_ylabel("Mean distance from the exact-probe\ncontroller's setting"); axes[1].legend(fontsize=8)
    fig.suptitle("Probe noise and the closed-loop controller (paper's update rules, toy learner, 400 runs each)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "probe_noise.png"), dpi=150); plt.close()
