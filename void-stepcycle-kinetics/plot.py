"""Draws results/kinetics.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
Ns = [20, 50, 100, 200]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for f, c in zip([0.55, 0.6, 0.7], ["#c53030", "#2b6cb0", "#2f855a"]):
    ax[0].plot(Ns, [100 * d["exact"][f"{n}|{f}"]["mass_action"] for n in Ns], "-", color=c, label=f"mass action, X starts at {int(f * 100)}%")
    ax[0].plot(Ns, [100 * d["exact"][f"{n}|{f}"]["uniform"] for n in Ns], "--", color=c, label=f"step-cycle simulation, X at {int(f * 100)}%")
    ax[0].plot(Ns, [100 * d["majority"][f"{n}|{f}"]["stepcycle"] for n in Ns], "o", color=c, ms=4)
ax[0].set_xscale("log"); ax[0].set_xlabel("Molecules n"); ax[0].set_ylabel("Chance the initial majority wins (%)")
ax[0].set_title("Approximate majority: same reachable outcomes, different odds\n(lines exact; dots simulated cycle by cycle)", fontsize=9)
ax[0].legend(fontsize=6.5)
f = 0.6
ax[1].plot(Ns, [d["cost"][f"{n}|{f}"]["reactions_mass_action"] for n in Ns], "o-", color="#2d3748", label="original CRN, mass action: reactions")
ax[1].plot(Ns, [d["cost"][f"{n}|{f}"]["reactions"] for n in Ns], "s-", color="#2b6cb0", label="step-cycle: simulated reactions")
ax[1].plot(Ns, [d["cost"][f"{n}|{f}"]["steps"] for n in Ns], "^-", color="#c05621", label="step-cycle: steps (10 per cycle)")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Molecules n (X starts at 60%)")
ax[1].set_ylabel("Count until the run ends"); ax[1].legend(fontsize=7)
ax[1].set_title("Cost of reaching consensus", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "kinetics.png"), dpi=150); plt.close()
