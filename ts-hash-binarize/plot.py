"""Draws results/hashing.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
sets = ["alpha=1", "alpha=2", "alpha=4", "alpha=8", "fixed kappa=16"]
labs = ["a=1", "a=2", "a=4", "a=8", "fixed\nkappa"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, name in enumerate(["JapaneseVowels", "PickupGestureWiimoteZ"]):
    x = np.arange(len(sets)); w = 0.13
    for i, (M, c) in enumerate(zip([16, 32, 64], ["#c05621", "#2b6cb0", "#2f855a"])):
        cos = [d[f"{name}|{M}|{s}"]["map_cosine"][0] for s in sets]
        ham = [d[f"{name}|{M}|{s}"]["map_hamming"][0] for s in sets]
        ax[k].bar(x + (2 * i - 2.5) * w, cos, w, color=c, alpha=0.35, label=f"{M} dims, continuous" if k == 0 else None)
        ax[k].bar(x + (2 * i - 1.5) * w, ham, w, color=c, label=f"{M} bits, binary" if k == 0 else None)
    ax[k].set_xticks(x); ax[k].set_xticklabels(labs, fontsize=8); ax[k].set_ylabel("mAP (test queries, train database)")
    ax[k].set_title(name, fontsize=10); ax[k].set_ylim(0.3, 1)
ax[0].legend(fontsize=6.5, ncol=3, loc="lower right")
for name, m in [("JapaneseVowels", "o"), ("PickupGestureWiimoteZ", "s")]:
    for M, c in zip([16, 32, 64], ["#c05621", "#2b6cb0", "#2f855a"]):
        ax[2].plot(range(len(sets)), [d[f"{name}|{M}|{s}"]["median_abs_coord"][0] for s in sets], m + "-", color=c, alpha=0.8, label=f"{name[:8]}, {M} bits")
ax[2].axhline(0.674, color="#718096", ls=":", lw=1); ax[2].text(0.05, 0.68, "random direction on the sphere (0.67)", fontsize=7, color="#4a5568")
ax[2].set_xticks(range(len(sets))); ax[2].set_xticklabels(labs, fontsize=8); ax[2].set_ylim(0.6, 0.85)
ax[2].set_ylabel("Median |coordinate| x sqrt(M)"); ax[2].legend(fontsize=6, ncol=2)
ax[2].set_title("How far coordinates sit from zero (where sign flips)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "hashing.png"), dpi=150); plt.close()
