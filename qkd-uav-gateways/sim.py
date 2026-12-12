"""One QKD-equipped UAV serving more and more ground gateways: where does the deadline break?

Builds on Le, Tran, and Mengel, "Finite-Key Readiness and Authentication-Key Replenishment in
QKD-Assisted UAV Edge Computing" (arXiv 2611.14461). In that paper a stationary UAV serves two
stations, A then B. Before each task it must finish a fresh finite-key BB84 run with that station
(acquire the optical link, send a block of N pulses, post-process), and only then encrypt, upload,
compute, and download. The paper reports that with fresh keys the 95th-percentile round time goes
from about 10.4 s to about 28.7 s, that P(both done within 35 s) is about 0.98, and that only
0.2 dB of extra loss drops that to about 0.55.

I do not have the authors' code. This is a simplified rebuild:
  * Parameters stated in the paper are used as given (50 MHz, N = 357.0 M pulses, intensities and
    probabilities, 26 dB loss, p_acq = 0.99 with 1 s acquisition, 40/80 Mbit inputs, results half
    size, 1,500 cycles/bit at 30 Gcycles/s, 40 MHz RF channel, mean SNR 29.4 dB, Nakagami m = 2,
    no retries, one optical receiver).
  * Block acceptance follows the paper's sample-sufficiency rule: the block must supply N_Z and
    N_X retained samples, each set at 95% of the expected sifted count at the 26 dB design point,
    and the Z error fraction must stay within the expected value plus 0.01. The decoy-state bound
    tests are not modeled.
  * Two timing constants I could not rebuild are fitted to two of the paper's numbers:
      - a fixed per-station overhead (encryption, protocol messages) -> p95 = 10.37 s, pre-existing keys
      - QKD post-processing time per block                          -> p95 = 28.65 s, fresh keys
    The loss cliff is NOT fitted: P2(35 s) at +0.15, +0.2, +0.25 dB is compared with the paper's
    0.978, 0.552, 0.0003 as a check.

Experiments
  1. Validation against the paper's two-station numbers, and where the time goes.
  2. K = 1..8 gateways (alternating 40 and 80 Mbit tasks), four service policies:
       sequential      the paper's policy: finish station i completely before starting i+1
       overlap         start station i+1's QKD while station i encrypts, uploads, computes, downloads
       overlap+order   same, in the order given by Johnson's rule for two-stage flow shops
       overlap+retry   same order, but a failed acquisition is retried after a 5 s timeout,
                       and an aborted block is followed by a fresh acquisition and a new block,
                       instead of failing the round (key budget ignored here; see experiment 4)
  3. How the 0.2 dB loss cliff compounds with K.
  4. What retries cost in authentication key: each QKD attempt burns 1,440 pre-shared bits, an
     accepted block returns l - 512 = 2,077 - 512 bits, and each link starts with 14,400 bits
     (the paper's numbers). Run consecutive rounds until some link cannot fund another attempt.
"""
import json, os
import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---- parameters from the paper ----
F_REP, N_PULSES = 50e6, 357.0e6
MU, P_MU = np.array([0.327, 0.136]), np.array([0.357, 0.643])
P_Z = 0.544
Q_W = 2 * 200 * 2e-9                      # 2 detectors x (100 dark + 100 background)/s x 2 ns gate
LOSS_DB = 26.0
P_ACQ, T_ACQ, T_ACQ_TIMEOUT = 0.99, 1.0, 60.0
CYCLES_PER_BIT, CPU = 1500, 30e9
BW, SNR_DB, NAKAGAMI_M = 40e6, 29.4, 2
D_PAPER = 35.0
T_BLOCK = N_PULSES / F_REP                # 7.14 s of pulses
E_MIS, EC_MARGIN, RETAINED = 0.01, 0.01, 0.95
AUTH_POOL, AUTH_PER_ATTEMPT, KEY_PER_BLOCK, APP_BITS = 14400, 1440, 2077, 512

def clicks(loss_db):
    """Per-pulse click probability q and Z error fraction (misalignment plus half of noise clicks)."""
    eta = 10 ** (-loss_db / 10)                # 26 dB effective loss already includes detection
    qc = 1 - np.exp(-MU * eta)
    q = float(np.sum(P_MU * (1 - (1 - qc) * (1 - Q_W))))
    err = float(np.sum(P_MU * (E_MIS * qc + 0.5 * Q_W))) / q
    return q, err

Q0, ERR0 = clicks(LOSS_DB)
N_Z = int(RETAINED * N_PULSES * P_Z ** 2 * Q0)          # retained samples required, set at design point
N_X = int(RETAINED * N_PULSES * (1 - P_Z) ** 2 * Q0)
EC_BUDGET = ERR0 + EC_MARGIN

def p_accept(loss_db):
    """Paper's Eq. (10) without the decoy-bound term and without p_acq."""
    q, err = clicks(loss_db)
    pz = binom.sf(N_Z - 1, int(N_PULSES), P_Z ** 2 * q)
    px = binom.sf(N_X - 1, int(N_PULSES), (1 - P_Z) ** 2 * q)
    pec = binom.cdf(int(EC_BUDGET * N_Z), N_Z, err)
    return float(pz * px * pec), float(pz), float(px)

def task_times(rng, bits, n):
    """Upload + compute + download for one station, n Monte Carlo draws (RF fading is random)."""
    snr = 10 ** (SNR_DB / 10)
    rate = lambda: BW * np.log2(1 + snr * rng.gamma(NAKAGAMI_M, 1 / NAKAGAMI_M, n))
    return bits / rate() + bits * CYCLES_PER_BIT / CPU + (bits / 2) / rate()

def simulate(rng, sizes, policy, n, overhead, t_post, extra_loss=0.0, fresh=True, retry_timeout=5.0):
    """Returns round completion time (inf where the round failed) and a per-part time breakdown."""
    k = len(sizes)
    pacc = p_accept(LOSS_DB + extra_loss)[0]
    s1 = np.zeros((k, n)); s2 = np.zeros((k, n)); ok = np.ones(n, bool)
    for i, b in enumerate(sizes):
        s2[i] = overhead + task_times(rng, b, n)
        if not fresh:
            continue
        if policy == "overlap+retry":
            if pacc <= 0:
                ok[:] = False; continue
            blocks = rng.geometric(pacc, n)                      # blocks until one is accepted
            acq_fail = rng.negative_binomial(blocks, P_ACQ)      # failed acquisitions before each block
            s1[i] = acq_fail * retry_timeout + blocks * (T_ACQ + T_BLOCK + t_post)
        else:
            acq_ok = rng.random(n) < P_ACQ
            blk_ok = rng.random(n) < pacc
            ok &= acq_ok & blk_ok
            s1[i] = np.where(acq_ok, T_ACQ + T_BLOCK + t_post, T_ACQ_TIMEOUT)
    if policy == "sequential":
        t = (s1 + s2).sum(axis=0)
    else:
        f1 = np.zeros(n); f2 = np.zeros(n)
        for i in range(k):
            f1 = f1 + s1[i]
            f2 = np.maximum(f1, f2) + s2[i]
        t = f2
    return np.where(ok, t, np.inf), dict(qkd=s1.mean(axis=1).sum(), task=s2.mean(axis=1).sum())

def johnson_order(s1_mean, s2_mean):
    jobs = list(range(len(s1_mean)))
    first = sorted([j for j in jobs if s1_mean[j] <= s2_mean[j]], key=lambda j: s1_mean[j])
    last = sorted([j for j in jobs if s1_mean[j] > s2_mean[j]], key=lambda j: -s2_mean[j])
    return first + last

def p95(t):
    """Paper's definition: failed rounds count as infinite time; value at rank ceil(0.95 n)."""
    t = np.sort(t)
    return float(t[int(np.ceil(0.95 * len(t))) - 1])

def key_budget(rng, k, extra_loss, retry, rounds=300, reps=2000):
    """Consecutive rounds per link with the authentication pool. Returns, per rep, the number of
    rounds attempted before some link cannot fund another attempt (capped at `rounds`), and how
    many of those rounds served every gateway."""
    pacc = p_accept(LOSS_DB + extra_loss)[0]
    pool = np.full((reps, k), float(AUTH_POOL)); alive = np.ones(reps, bool); done = np.zeros(reps, int); good = np.zeros(reps, int)
    for _ in range(rounds):
        round_ok = alive.copy()
        for g in range(k):
            if retry:
                attempts = np.zeros(reps, int); success = np.zeros(reps, bool)
                while True:
                    can = round_ok & ~success & (pool[:, g] >= AUTH_PER_ATTEMPT)
                    if not can.any(): break
                    pool[can, g] -= AUTH_PER_ATTEMPT
                    acc = can & (rng.random(reps) < pacc)
                    pool[acc, g] += KEY_PER_BLOCK - APP_BITS
                    success |= acc
                round_ok &= success
            else:
                can = round_ok & (pool[:, g] >= AUTH_PER_ATTEMPT)
                pool[can, g] -= AUTH_PER_ATTEMPT
                acc = can & (rng.random(reps) < pacc)
                pool[acc, g] += KEY_PER_BLOCK - APP_BITS
                round_ok &= acc
        exhausted = (pool < AUTH_PER_ATTEMPT).any(axis=1)
        done += alive & ~exhausted
        good += alive & round_ok
        alive &= ~exhausted
    return done, good

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = 200_000
    two = [40e6, 80e6]

    # ---- fit the two timing constants (failed rounds count as infinite, as in the paper) ----
    overhead = brentq(lambda o: p95(simulate(np.random.default_rng(1), two, "sequential", n, o, 0, fresh=False)[0]) - 10.37, 0, 10)
    t_post = brentq(lambda tp: p95(simulate(np.random.default_rng(1), two, "sequential", n, overhead, tp)[0]) - 28.65, 0, 10)
    fit = dict(overhead_s=overhead, t_post_s=t_post, N_Z=N_Z, N_X=N_X, ec_budget=EC_BUDGET,
               p_accept={str(e): p_accept(LOSS_DB + e) for e in (0.0, 0.15, 0.2, 0.25)})
    print("fit", fit)

    # ---- experiment 1: validation and time breakdown ----
    rng = np.random.default_rng(2)
    t_pre, _ = simulate(rng, two, "sequential", n, overhead, t_post, fresh=False)
    t_fresh, parts = simulate(rng, two, "sequential", n, overhead, t_post)
    snr = 10 ** (SNR_DB / 10)
    mean_rate = BW * np.mean(np.log2(1 + snr * np.random.default_rng(3).gamma(2, 0.5, 10 ** 6)))
    breakdown = dict(acquisition=2 * T_ACQ, pulses=2 * T_BLOCK, post_processing=2 * t_post,
                     overhead=2 * overhead, radio=1.5 * sum(two) / mean_rate,
                     compute=sum(two) * CYCLES_PER_BIT / CPU)
    paper_cliff = {0.0: 0.981, 0.15: 0.978, 0.2: 0.552, 0.25: 0.0003}
    cliff = {str(e): dict(rebuild=float(np.mean(simulate(rng, two, "sequential", n, overhead, t_post, extra_loss=e)[0] <= D_PAPER)),
                          paper=v) for e, v in paper_cliff.items()}
    exp1 = dict(p95_pre_existing=p95(t_pre), p95_fresh=p95(t_fresh), P2_35_vs_extra_loss=cliff,
                mean_breakdown_s=breakdown)
    print("exp1", exp1)

    # ---- experiment 2: more gateways ----
    policies = ["sequential", "overlap", "overlap+order", "overlap+retry"]
    ks = list(range(1, 9)); deadlines = [60.0, 90.0]

    def ordered(sizes):
        s1m = [T_ACQ + T_BLOCK + t_post] * len(sizes)
        s2m = [overhead + 1.5 * b / mean_rate + b * CYCLES_PER_BIT / CPU for b in sizes]
        return [sizes[j] for j in johnson_order(s1m, s2m)]

    exp2 = {}
    for k in ks:
        sizes = [40e6 if i % 2 == 0 else 80e6 for i in range(k)]
        for pol in policies:
            order = sizes if pol in ("sequential", "overlap") else ordered(sizes)
            t, _ = simulate(np.random.default_rng(10 + k), order, pol, n, overhead, t_post)
            exp2[f"{k}|{pol}"] = dict(p_completed=float(np.isfinite(t).mean()), p95=p95(t),
                                      p95_completed_only=p95(t[np.isfinite(t)]),
                                      **{f"P_within_{int(d)}s": float(np.mean(t <= d)) for d in deadlines})
        print("exp2", k, {p: {kk: round(v, 3) for kk, v in exp2[f'{k}|{p}'].items()} for p in policies}, flush=True)

    # ---- experiment 3: loss margin vs number of gateways ----
    extras = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    exp3 = {}
    for k in (2, 4, 6):
        sizes = ordered([40e6 if i % 2 == 0 else 80e6 for i in range(k)])
        for pol in ("overlap+order", "overlap+retry"):
            for e in extras:
                t, _ = simulate(np.random.default_rng(99), sizes, pol, 50_000, overhead, t_post, extra_loss=e)
                exp3[f"{k}|{pol}|{e}"] = dict(P_within_90s=float(np.mean(t <= 90)), p_accept=p_accept(LOSS_DB + e)[0])
    print("exp3", {kk: round(v["P_within_90s"], 3) for kk, v in exp3.items()})

    # ---- experiment 4: retries against the authentication key budget ----
    exp4 = {}
    for k in (2, 6):
        for e in (0.0, 0.15, 0.2):
            for retry in (False, True):
                d, g = key_budget(np.random.default_rng(7), k, e, retry)
                exp4[f"{k}|{e}|{'retry' if retry else 'no retry'}"] = dict(
                    median_rounds_before_keys_run_out=float(np.median(d)), median_fully_served_rounds=float(np.median(g)),
                    share_lasting_300_rounds=float(np.mean(d >= 300)))
    print("exp4", exp4)

    json.dump(dict(fit=fit, exp1=exp1, exp2=exp2, exp3=exp3, exp4=exp4), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    cols = {"sequential": "#c53030", "overlap": "#dd6b20", "overlap+order": "#2b6cb0", "overlap+retry": "#2f855a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for pol in policies:
        axes[0].plot(ks, [100 * exp2[f"{k}|{pol}"]["P_within_60s"] for k in ks], "o-", color=cols[pol], label=pol)
        axes[1].plot(ks, [exp2[f"{k}|{pol}"]["p95_completed_only"] for k in ks], "o-", color=cols[pol], label=pol)
    axes[0].axhline(95, color="#a0aec0", ls=":", lw=0.8)
    axes[0].set_ylabel("Rounds finishing within 60 s (%)"); axes[1].set_ylabel("95th percentile round time,\ncompleted rounds only (s)")
    for ax in axes: ax.set_xlabel("Gateways served by one UAV")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 2: adding gateways (fresh keys, 26 dB loss)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp2_gateways.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for k, c in zip((2, 4, 6), ["#2f855a", "#2b6cb0", "#c53030"]):
        for pol, ls in (("overlap+order", "-"), ("overlap+retry", "--")):
            ax.plot(extras, [100 * exp3[f"{k}|{pol}|{e}"]["P_within_90s"] for e in extras], "o" + ls, color=c,
                    label=f"{k} gateways, " + ("no retries" if pol == "overlap+order" else "with retries"), ms=4)
    ax.set_xlabel("Extra optical loss beyond the 26 dB design point (dB)"); ax.set_ylabel("Rounds finishing within 90 s (%)")
    ax.set_title("Experiment 3: the loss cliff compounds with more gateways", fontsize=10); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp3_loss_margin.png"), dpi=150); plt.close()
