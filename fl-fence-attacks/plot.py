"""Draws results/fences.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))["results"]
splits = ["iid", "dir-1", "dir-0.3", "dir-0.1", "two-class"]
labels = ["IID", "Dir 1", "Dir 0.3", "Dir 0.1", "2 classes\nper client"]
rules = [("fedavg", "FedAvg", "#718096"), ("multikrum", "Multi-Krum", "#2f855a"), ("coordinate", "Coordinate-wise IQR\n(FedECPA-inspired)", "#2b6cb0")]
fig, ax = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
x = np.arange(len(splits)); wbar = 0.26
for k, (att, title) in enumerate([("none", "No attack"), ("boost", "Scaling attack (beta = 1000)"),
                                   ("fence-edge", "Fence-targeting attacker, oracle"), ("fence-own", "Fence-targeting attacker, own data only")]):
    for j, (r, name, c) in enumerate(rules):
        vals = [100 * d[f"{s}|{att}|{r}"]["acc"] for s in splits]
        sds = [100 * d[f"{s}|{att}|{r}"]["acc_sd"] for s in splits]
        ax[k].bar(x + (j - 1) * wbar, vals, wbar, color=c, label=name, yerr=sds, capsize=2, error_kw=dict(lw=0.7))
    ax[k].set_xticks(x); ax[k].set_xticklabels(labels, fontsize=8); ax[k].set_title(title, fontsize=10)
    ax[k].set_ylim(0, 100)
ax[0].set_ylabel("Final test accuracy (%), mean of 5 seeds"); ax[0].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "fences.png"), dpi=150); plt.close()
