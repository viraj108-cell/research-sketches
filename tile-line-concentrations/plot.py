"""Draws results/concentrations.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
Ns = [100, 1000, 10 ** 4, 10 ** 6]
for sigma, c in zip([0.01, 0.05, 0.10], ["#2f855a", "#2b6cb0", "#c53030"]):
    m = [d["mean_sensitivity"][f"{N}|{sigma}"] for N in Ns]
    ax[0].fill_between(Ns, [100 * (v["p5"] - 1) for v in m], [100 * (v["p95"] - 1) for v in m], color=c, alpha=0.18)
    ax[0].plot(Ns, [100 * (v["median"] - 1) for v in m], "o-", color=c, label=f"independent errors, sigma = {int(sigma * 100)}%")
ax[0].set_xscale("log"); ax[0].axhline(0, color="#718096", lw=0.8)
ax[0].set_xlabel("Target length N"); ax[0].set_ylabel("Error in expected length (%)\nmedian and 5th-95th percentile")
ax[0].set_title("Random concentration errors", fontsize=10); ax[0].legend(fontsize=7)
Nb = [100, 10 ** 4, 10 ** 6]
for eta, c in zip([0.01, 0.02, 0.05], ["#2f855a", "#2b6cb0", "#c53030"]):
    B = [d["bounded_errors"][f"{N}|{eta}"] for N in Nb]
    ax[1].fill_between(Nb, [100 * (v["min"] - 1) for v in B], [100 * (v["max"] - 1) for v in B], color=c, alpha=0.18,
                       label=f"every entry within +-{int(eta * 100)}%: full range")
    ax[1].plot(Nb, [100 * (d["systematic_bias"][f"{N}|{eta}"] - 1) for N in Nb], "o--", color=c, label=f"advance entries {int(eta * 100)}% low only")
ax[1].set_xscale("log"); ax[1].axhline(0, color="#718096", lw=0.8); ax[1].set_xlabel("Target length N"); ax[1].set_ylabel("Error in expected length (%)")
ax[1].set_title("Bounded errors: worst cases grow digit by digit", fontsize=10); ax[1].legend(fontsize=6)
st = sorted(d["concatenated"], key=int)
for label, c in [("exact", "#2d3748"), ("independent 5%", "#2b6cb0"), ("shared 2% advance bias", "#c53030")]:
    ax[2].plot([int(s) for s in st], [100 * d["concatenated"][s][label]["p_within_10pct"] for s in st], "o-", color=c, label=label)
ax[2].set_xscale("log", base=2); ax[2].set_xlabel("Blocks concatenated (paper's Section 6 technique, N = 10,000)")
ax[2].set_ylabel("Chance the line is within 10% of N (%)"); ax[2].legend(fontsize=7)
ax[2].set_title("The line's own spread dominates", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "concentrations.png"), dpi=150); plt.close()
