"""Draws results/shaping.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"maze": "#2b6cb0", "open": "#c05621"}

def main():
    d = json.load(open(os.path.join(HERE, "results", "summary.json")))
    bound = d["bound"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name in ("maze", "open"):
        e1 = d[name]["exp1"]; etas = sorted(e1, key=float)
        ok = [e for e in etas if e1[e]["converged"] == 20]
        ax[0].plot([float(e) for e in ok], [e1[e]["mean_sweeps"] for e in ok], "o", ms=3.5, color=COL[name], label=f"{name}: measured, no failures")
        pr = [e for e in etas if float(e) <= 0.35]
        ax[0].plot([float(e) for e in pr], [e1[e]["predicted_sweeps"] for e in pr], "--", lw=1, color=COL[name], label=f"{name}: predicted")
        ax[1].plot([float(e) for e in etas], [1 - e1[e]["converged"] / 20 for e in etas], "o-", ms=3, color=COL[name], label=f"{name}, random inits")
    for a in ax[:2]:
        a.axvline(bound, color="#718096", ls=":", lw=1)
    ax[0].set_xlabel("Shaping scale eta"); ax[0].set_ylabel("Sweeps to converge (mean of 20 inits)"); ax[0].legend(fontsize=7)
    ax[0].set_yscale("log"); ax[0].set_title("Speed: prediction holds up to about eta = 0.25", fontsize=10)
    ax[1].text(bound + 0.01, 0.5, "proven\nbound", color="#718096", fontsize=8)
    ax[1].set_xlim(-0.05, 0.72); ax[1].set_xlabel("Shaping scale eta"); ax[1].set_ylabel("Share of runs that fail"); ax[1].legend(fontsize=7)
    ax[1].set_title("Gridworlds fail well past the bound", fontsize=10)
    for k, c in zip(d["two_state"], ["#2f855a", "#718096", "#d69e2e", "#c53030"]):
        tr = d["two_state"][k]
        ax[2].semilogy(range(len(tr)), tr, color=c, label=f"eta = {float(k):.3f}" + (" (bound)" if abs(float(k) - 1 / 9) < 1e-6 else ""))
    ax[2].set_xlabel("Sweep"); ax[2].set_ylabel("Size of alternating error"); ax[2].legend(fontsize=7)
    ax[2].set_title("Two-state cycle: the bound is exact here", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "shaping.png"), dpi=150); plt.close()

if __name__ == "__main__":
    main()
