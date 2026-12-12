"""Summary chart: challenge-response pairs at the first tested training-set size where validation accuracy
reached 95% (median of 3 seeds).
Reads results/summary.json (neural network attack) and results/lr_attack.json (logistic regression)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
mlp = json.load(open(os.path.join(OUT, "summary.json")))["crps_to_95pct_by_seed"]
lr = {k: [e["crps"] for e in v] for k, v in json.load(open(os.path.join(OUT, "lr_attack.json")))["first_crossing_by_seed"].items()}

def med(vals):
    """Median where '>N' counts as above N; returns (value, censored)."""
    nums = [(float(str(v).lstrip(">")), str(v).startswith(">")) for v in vals]
    nums.sort(key=lambda x: (x[0], x[1]))
    return nums[len(nums) // 2]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
series = [(axes[0], mlp, [("none|naive", "same challenge", "#2d3748"), ("mask|naive", "per-component +-1 mask", "#c05621"),
                         ("perm|aware", "per-component bit permutation", "#2b6cb0")], "Neural network attack (Experiment B)"),
          (axes[1], lr, [("none", "same challenge", "#2d3748"), ("perm", "per-component bit permutation", "#2b6cb0"),
                         ("indep", "independent challenge per component", "#2f855a")],
           "Logistic regression attack, attacker knows the design (Experiment C)")]
for ax, data, keys, title in series:
    ks = sorted({int(k.split("|")[0]) for k in data})
    for key, label, c in keys:
        xs, ys, cens = [], [], []
        for k in ks:
            full = f"{k}|{key}"
            if full in data:
                v, ce = med(data[full]); xs.append(k); ys.append(v); cens.append(ce)
        ax.plot(xs, ys, "s--" if key == "indep" else "o-", color=c, label=label, ms=7 if key == "indep" else 6, mfc="none" if key == "indep" else c)
        for x, y, ce in zip(xs, ys, cens):
            if ce:
                ax.annotate("not reached\nin budget", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7, color=c)
                ax.plot([x], [y], marker="^", color=c, ms=9)
    ax.set_yscale("log"); ax.set_ylim(1e3, 2e6); ax.set_xticks(ks); ax.set_xlabel("Number of XORed arbiter PUFs (k)"); ax.set_title(title, fontsize=9)
axes[0].set_ylabel("Pairs at first 95% crossing\n(median of 3 PUF instances)"); axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "crps_needed.png"), dpi=150)
