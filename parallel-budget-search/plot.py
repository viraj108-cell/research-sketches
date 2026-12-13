"""Draws results/budget.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ps = sorted(int(p) for p in d["sim"])
pp = np.arange(1, 17)
ax[0].plot(pp, (1 + 1 / pp) * (1 + pp) ** (1 / pp), "--", color="#718096", label="alpha_p (worst case, from the paper)")
ax[0].plot(ps, [d["sim"][str(p)]["elapsed_over_T50_median"] for p in ps], "o-", color="#2b6cb0",
           label="simulated: time to first success / one run of T50")
ax[0].plot(ps, [d["sim"][str(p)]["work_over_found_budget"] for p in ps], "s-", color="#c05621",
           label="simulated: total work / budget that succeeded")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("Processors p")
ax[0].set_ylabel("Ratio"); ax[0].legend(fontsize=7); ax[0].set_title("Faster with more processors, at a cost in total work", fontsize=10)
names = list(d["speeds"])
x = np.arange(len(names)); w = 0.26
orig = [d["speeds"][n]["worst_original"] for n in names]
srch = [d["speeds"][n]["worst_searched"] for n in names]
drop = [d["speeds"][n]["worst_drop_best"] for n in names]
aware = [d["speeds"][n]["speed_aware_measured"] for n in names]
w = 0.2
ax[1].bar(x - 1.5 * w, orig, w, color="#718096", label="paper's schedule, all 8")
ax[1].bar(x - 0.5 * w, srch, w, color="#a0aec0", label="offsets tuned by random search")
ax[1].bar(x + 0.5 * w, drop, w, color="#2b6cb0", label="paper's schedule on the k fastest (best k)")
ax[1].bar(x + 1.5 * w, aware, w, color="#2f855a", label="speed-aware schedule (derived)")
ax[1].axhline(d["speeds"]["equal"]["alpha_8"], color="#c53030", ls=":", lw=1, label="alpha_8 with equal speeds")
ax[1].set_xticks(x); ax[1].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
ax[1].set_ylabel("Worst-case time / time for the fastest\nprocessor to run the needed budget"); ax[1].legend(fontsize=7)
ax[1].set_title("8 processors with unequal speeds", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "budget.png"), dpi=150); plt.close()
