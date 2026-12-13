"""Draws results/latency.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
D = [0.0, 0.5, 1.0, 2.0, 3.0]; I = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
S = np.array([[100 * d["grid"][f"{a}|{b}"]["success"] for b in I] for a in D])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
im = ax[0].imshow(S, cmap="viridis", vmin=0, vmax=100, aspect="auto", origin="lower")
for r in range(len(D)):
    for c in range(len(I)):
        ax[0].text(c, r, f"{S[r, c]:.0f}", ha="center", va="center", fontsize=8, color="white" if S[r, c] < 55 else "black")
        ax[0].text(c, r - 0.3, f"age {D[r] + I[c] / 2:.2g} s", ha="center", va="center", fontsize=5.5, color="#e2e8f0" if S[r, c] < 55 else "#2d3748")
ax[0].set_xticks(range(len(I))); ax[0].set_xticklabels(I); ax[0].set_yticks(range(len(D))); ax[0].set_yticklabels(D)
ax[0].set_xlabel("Seconds between navigator queries"); ax[0].set_ylabel("Command delay (s)")
ax[0].set_title("Episodes reaching the goal (%), 300 rooms each;\n'age' = mean command age, delay + interval / 2", fontsize=9)
plt.colorbar(im, ax=ax[0], fraction=0.04)
x = np.arange(3); w = 0.27
base = [100 * d["grid"][f"{a}|1.0"]["success"] for a in [1.0, 2.0, 3.0]]
mit = d["mitigations"]
ax[1].bar(x - w, base, w, color="#718096", label="no mitigation")
ax[1].bar(x, [100 * mit[f"{a}|predictive"]["success"] for a in [1.0, 2.0, 3.0]], w, color="#2b6cb0", label="predictive planning")
ax[1].bar(x + w, [100 * mit[f"{a}|local_stop"]["success"] for a in [1.0, 2.0, 3.0]], w, color="#2f855a", label="local stop check (oracle position)")
ax[1].set_xticks(x); ax[1].set_xticklabels(["1 s", "2 s", "3 s"]); ax[1].set_xlabel("Command delay (queries every 1 s)")
ax[1].set_ylabel("Episodes reaching the goal (%)"); ax[1].legend(fontsize=7); ax[1].set_title("Controller-side mitigations", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "latency.png"), dpi=150); plt.close()
