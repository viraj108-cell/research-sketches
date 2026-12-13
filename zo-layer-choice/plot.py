"""Draws results/zo_layers.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
names = ["full", "embed", "block1", "block2", "block3", "block4", "block5", "block6", "head"]
labels = ["all\nlayers", "embed", "b1", "b2", "b3", "b4", "b5", "b6", "head"]
Z = np.array([[r["zo"][n]["acc_A"] for n in names] for r in d["per_seed"]]) * 100
F = np.array([[r["fo"][n]["acc_A"] for n in names] for r in d["per_seed"]]) * 100
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
x = np.arange(len(names)); w = 0.38
ax[0].bar(x - w / 2, Z.mean(0), w, yerr=Z.std(0, ddof=1), capsize=2, color="#2b6cb0", label="zeroth-order (4,000 steps)")
ax[0].bar(x + w / 2, F.mean(0), w, yerr=F.std(0, ddof=1), capsize=2, color="#a0aec0", label="first-order (300 steps)")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8); ax[0].set_ylim(50, 100)
ax[0].set_ylabel("Accuracy on shifted digits (%), mean of 5 seeds"); ax[0].legend(fontsize=7, loc="lower left")
ax[0].set_title("Which parameters to tune: all layers or a single one", fontsize=10)
for r in d["per_seed"]:
    t = r["trajectory"]
    full = np.array(t["ZO full"])[:16] * 100
    one = np.array([v for k, v in t.items() if k != "ZO full"][0])[:16] * 100
    ax[1].plot(full[:, 1], full[:, 0], "-", color="#718096", alpha=0.7, lw=1)
    ax[1].plot(one[:, 1], one[:, 0], "-", color="#2b6cb0", alpha=0.7, lw=1)
ax[1].plot([], [], color="#718096", label="ZO, all layers"); ax[1].plot([], [], color="#2b6cb0", label="ZO, best single layer")
ax[1].set_xlabel("Accuracy on the new (shifted) task (%)"); ax[1].set_ylabel("Accuracy on the original task (%)")
ax[1].set_title("Forgetting along training (each line is one seed)", fontsize=10); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "zo_layers.png"), dpi=150); plt.close()

# rank correlation between gradient energy per perturbed parameter and final ZO accuracy, per seed
from scipy.stats import spearmanr
for r in d["per_seed"]:
    layers = names[1:]
    a = spearmanr([r["zo"][n]["energy_per_param"] for n in layers], [r["zo"][n]["acc_A"] for n in layers])[0]
    b = spearmanr([r["zo"][n]["energy_per_param"] for n in layers[:-1]], [r["zo"][n]["acc_A"] for n in layers[:-1]])[0]
    print("seed", r["seed"], "rank correlation, all single layers", round(a, 2), "without output layer", round(b, 2))
