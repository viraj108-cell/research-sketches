"""Deadline-first vs. first-come-first-served at congested IoT forwarding nodes, as traffic gets burstier.

Motivation: Anjum et al.'s D-NDNoT builds deadline-aware scheduling into Named Data Networking
to improve timely delivery of IoT data. This sketch does NOT reproduce that protocol. It asks a
narrower question about the scheduling idea alone: how much does deadline-first ordering help at a
congested link, how does that change when arrivals are more variable than Poisson, and where should
packets that have already missed their deadline be dropped?

Experiment 1 (one link). Non-preemptive, exponential service times (mean 1). Gaps between arrivals
are Gamma distributed with shape a (mean gap 1/rho):
    a = 2    smoother than Poisson
    a = 1    Poisson
    a = 0.4  more variable (in my own measurements of transaction arrivals, a Gamma model fit
             better than the exponential one)
70% of packets have a tight deadline (2 mean service times after arrival), 30% a loose one (20).
Policies: FCFS, FCFS+drop, EDF, EDF+drop. "+drop" means a packet whose deadline has already passed
when it reaches the head of the queue is discarded instead of sent.

Experiment 2 (two hops). A main flow crosses link 1 then link 2 (same packet, same service time on
both links). Link 2 also carries a cross flow that enters there. Both flows use EDF. Expired packets
are either carried to the consumer, dropped only at link 2, or dropped at whichever link sees them
first. We measure end-to-end misses for each flow and how much of link 2's time is spent sending
packets that are already late.
"""
import heapq, json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
TIGHT_FRAC, TIGHT, LOOSE = 0.7, 2.0, 20.0


def link(arr, svc, dl, order, drop):
    """Serve one non-preemptive link. Returns finish times (nan if dropped) and wasted busy time
    (time spent transmitting packets that finish after their deadline, so the work was useless)."""
    n = len(arr)
    idx = np.argsort(arr, kind="stable")
    fin = np.full(n, np.nan)
    t, i, q, wasted = 0.0, 0, [], 0.0
    served = 0
    while served < n:
        if not q:
            t = max(t, arr[idx[i]])
        while i < n and arr[idx[i]] <= t:
            j = idx[i]
            heapq.heappush(q, (arr[j] if order == "FCFS" else dl[j], j)); i += 1
        _, j = heapq.heappop(q); served += 1
        if drop and t >= dl[j]:
            continue
        t += svc[j]
        fin[j] = t
        if t > dl[j]:
            wasted += svc[j]
    return fin, wasted


def traffic(rng, n, shape, rho, start=0.0, scale_deadline=1.0):
    gaps = rng.gamma(shape, (1.0 / rho) / shape, n)
    arr = start + np.cumsum(gaps)
    svc = rng.exponential(1.0, n)
    tight = rng.random(n) < TIGHT_FRAC
    dl = arr + np.where(tight, TIGHT, LOOSE) * scale_deadline
    return arr, svc, dl, tight


def exp1(shape, rho, policy, n=100_000, seed=0):
    rng = np.random.default_rng(seed)
    arr, svc, dl, tight = traffic(rng, n, shape, rho)
    order, drop = policy.split("+")[0], policy.endswith("+drop")
    fin, wasted = link(arr, svc, dl, order, drop)
    miss = np.isnan(fin) | (fin > dl)
    span = np.nanmax(fin) - arr[0]
    return dict(miss=miss.mean(), miss_tight=miss[tight].mean(), miss_loose=miss[~tight].mean(),
                wasted=wasted / span)


def exp2(shape, rho_main, rho_cross, where, n=60_000, seed=0):
    """where: 'consumer' (never drop), 'link2' (drop only at link 2), 'first' (drop at either link)."""
    rng = np.random.default_rng(seed)
    a1, s1, d1, _ = traffic(rng, n, shape, rho_main, scale_deadline=2.0)   # two hops: deadlines doubled
    n2 = int(n * rho_cross / rho_main)
    a2, s2, d2, _ = traffic(rng, n2, shape, rho_cross)
    f1, _ = link(a1, s1, d1, "EDF", where == "first")
    fwd = ~np.isnan(f1)
    arr = np.concatenate([f1[fwd], a2]); svc = np.concatenate([s1[fwd], s2])
    dl = np.concatenate([d1[fwd], d2])
    f2, wasted = link(arr, svc, dl, "EDF", where in ("link2", "first"))
    main_fin = np.full(n, np.nan); main_fin[fwd] = f2[:fwd.sum()]
    cross_fin = f2[fwd.sum():]
    miss_main = (np.isnan(main_fin) | (main_fin > d1)).mean()
    miss_cross = (np.isnan(cross_fin) | (cross_fin > d2)).mean()
    span = np.nanmax(f2) - min(a1[0], a2[0])
    return dict(miss_main=miss_main, miss_cross=miss_cross,
                miss_all=(miss_main * n + miss_cross * n2) / (n + n2), wasted_link2=wasted / span)


def mean_over_seeds(fn, seeds=3, **kw):
    rs = [fn(seed=s, **kw) for s in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}, \
           {k: float(np.std([r[k] for r in rs])) for k in rs[0]}


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    shapes = [2.0, 1.0, 0.4]
    loads = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.05]
    policies = ["FCFS", "FCFS+drop", "EDF", "EDF+drop"]
    r1 = {}
    for a in shapes:
        for rho in loads:
            for p in policies:
                m, s = mean_over_seeds(exp1, shape=a, rho=rho, policy=p)
                r1[f"{a}|{rho}|{p}"] = dict(mean=m, sd=s)
            print("exp1", a, rho, {p: round(100 * r1[f'{a}|{rho}|{p}']['mean']['miss'], 1) for p in policies}, flush=True)

    r2 = {}
    for a in shapes:
        for cross in [0.1, 0.2, 0.3]:
            for w in ["consumer", "link2", "first"]:
                m, s = mean_over_seeds(exp2, shape=a, rho_main=0.6, rho_cross=cross, where=w)
                r2[f"{a}|{cross}|{w}"] = dict(mean=m, sd=s)
            print("exp2", a, cross, {w: {k: round(100 * v, 1) for k, v in r2[f'{a}|{cross}|{w}']['mean'].items()}
                                     for w in ["consumer", "link2", "first"]}, flush=True)

    json.dump(dict(exp1=r1, exp2=r2), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    names = {2.0: "Smoother than Poisson (Gamma shape 2)", 1.0: "Poisson (shape 1)", 0.4: "More variable (shape 0.4)"}
    colors = {"FCFS": "#c53030", "FCFS+drop": "#dd6b20", "EDF": "#2b6cb0", "EDF+drop": "#2f855a"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, a in zip(axes, shapes):
        for p in policies:
            ax.plot(loads, [100 * r1[f"{a}|{rho}|{p}"]["mean"]["miss"] for rho in loads], "o-",
                    color=colors[p], label=p, ms=4)
        ax.axvline(1.0, color="#a0aec0", lw=0.8, ls=":")
        ax.set_title(names[a], fontsize=10); ax.set_xlabel("Link load")
    axes[0].set_ylabel("Packets missing their deadline (%)"); axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 1: one link (dotted line: full load; runs past it are finite, not steady state)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp1_miss_vs_load.png"), dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    crosses = [0.1, 0.2, 0.3]; wc = {"consumer": "#c53030", "link2": "#2b6cb0", "first": "#2f855a"}
    wl = {"consumer": "carry to consumer", "link2": "drop at link 2 only", "first": "drop at first link that sees it"}
    for w in wc:
        axes[0].plot([0.6 + c for c in crosses], [100 * r2[f"1.0|{c}|{w}"]["mean"]["miss_all"] for c in crosses],
                     "o-", color=wc[w], label=wl[w])
        axes[1].plot([0.6 + c for c in crosses], [100 * r2[f"1.0|{c}|{w}"]["mean"]["wasted_link2"] for c in crosses],
                     "o-", color=wc[w], label=wl[w])
    axes[0].set_ylabel("All packets missing deadline (%)"); axes[1].set_ylabel("Link 2 time spent on packets that arrive late (%)")
    for ax in axes: ax.set_xlabel("Total load on link 2 (main 0.6 + cross flow)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 2: two hops, Poisson arrivals, EDF at both links", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp2_two_hop.png"), dpi=150)
