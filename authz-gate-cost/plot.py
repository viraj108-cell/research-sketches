"""Draws results/gate.png from results/summary.json."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "summary.json")))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
b = d["bench"]
sizes = ["3", "1000", "100000"]
for be, c, m in [("memory", "#2f855a", "o"), ("sqlite", "#2b6cb0", "s"), ("http", "#c05621", "^")]:
    for kind, ls in [("role", "-"), ("role+params", "--")]:
        ax[0].plot([3, 1000, 100000], [b[f"{n}|{be}|{kind}"]["median_us"] for n in sizes], ls, marker=m, color=c,
                   label=f"{be}, {'role only' if kind == 'role' else 'role + parameters'}")
ax[0].axhspan(447e3, 2470e3, color="#e2e8f0", alpha=0.8)
ax[0].text(5, 700e3, "paper's whole-pipeline medians (0.45-2.5 s)", fontsize=8, color="#4a5568")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Users in the policy store")
ax[0].set_ylabel("Median time per check (microseconds)"); ax[0].legend(fontsize=6.5, loc="center right")
ax[0].set_title("The gate on its own", fontsize=10)
s = d["sim"]
lvl = "daily"
modes = [("fail-closed|ttl=0", "fail-closed"), ("fail-open|ttl=0", "fail-open"), ("cache|ttl=60", "cache 1 min"),
         ("cache|ttl=3600", "cache 1 h"), ("cache|ttl=86400", "cache 1 day"), ("cache-stale-if-error|ttl=60", "stale-if-error"),
         ("tiered|ttl=60", "tiered")]
x = np.arange(len(modes)); w = 0.38
den = [100 * s[f"{lvl}|{k}"]["legit_denied_share"] for k, _ in modes]
forb = [100 * s[f"{lvl}|{k}"]["forbidden_run_share_attacker_outage"] for k, _ in modes]
ax[1].bar(x - w / 2, den, w, color="#2b6cb0", label="legitimate requests denied (%)")
ax2 = ax[1].twinx()
ax2.bar(x + w / 2, forb, w, color="#c53030", label="forbidden attempts that ran, removed user\ncuts the hub's connection first (%)")
ax[1].set_xticks(x); ax[1].set_xticklabels([l for _, l in modes], fontsize=8, rotation=20)
ax[1].set_ylabel("Legitimate requests denied (%)", color="#2b6cb0"); ax2.set_ylabel("Forbidden attempts that ran (%)", color="#c53030")
ax2.set_ylim(0, 150); ax[1].set_ylim(0, 2.0)
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center")
ax[1].set_title("When the policy store is unreachable (outages daily, 1.4% of the time)", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "gate.png"), dpi=150); plt.close()
