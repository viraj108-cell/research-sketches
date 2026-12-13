# authz-gate-cost

**Question.** An execution-time authorization gate stops prompt-injected smart-home actions. What does the gate cost on its own, and how should it behave when the policy store it depends on is slow or unreachable?

**Paper it builds on.** Zaman, Gyawali, Popoviciu, Jiang, Huang, Chataut, "Layered Role Authorization for LLM-Enabled Smart-Home Assistants: Execution-Time Enforcement Against Prompt Injection" (arXiv 2612.12274). A local model proposes a device action, and an application-controlled gate checks it against the authenticated user's role (owner, registered user, guest) just before dispatch. With the gate, no targeted attack succeeded in 1,200 adversarial trials per configuration. The paper reports whole-pipeline median latencies of 447 ms to 2,470 ms, notes that these are not the isolated cost of the gate, that the gate checks action names only (no parameter validation), and that device failures and network latency were not modeled.

## What I built

`gate.py`, in two parts.

1. **The gate alone.** The paper's role-action matrix, optionally plus the parameter validation the paper recommends (allowed thermostat range, device belongs to the home). The policy is held in process memory, in SQLite on disk, or behind a policy service on localhost HTTP. Households range from 3 to 100,000 users. Each check is timed individually, 3,000 checks per setting (1,000 for HTTP).
2. **When the policy store is unreachable.** A one-year discrete-event simulation of 100 households (about 730,000 legitimate requests, of which 70% are thermostat changes, 25% door unlocks and 5% power shutdowns). Two role changes per home per year remove someone's access, and that person then tries a now-forbidden unlock or shutdown three times over the next day. Policy-store outages last 20 minutes on average and happen every 30 days, every week or every day. I compare what the gate does when it cannot reach the store, and also score each forbidden attempt as if the removed person had first cut the home hub's connection to the store.

## Results

**1. The gate itself is negligible next to model inference.**

| Policy held in | Median per check, role only | Role + parameter validation | 99th percentile, role + parameters |
|---|---|---|---|
| Process memory | 0.27 to 1.2 µs | 0.67 to 2.4 µs | up to 4.9 µs |
| SQLite on disk | 3.3 to 5.6 µs | 8.5 to 15 µs | up to 61 µs |
| Policy service, localhost HTTP | 0.61 to 0.77 ms | 0.61 to 0.69 ms | up to 1.6 ms |

Ranges run from 3 to 100,000 users. Even the HTTP version's slowest median is under 0.2% of the paper's fastest pipeline median, and adding parameter validation costs microseconds in memory or SQLite (the HTTP differences are within run-to-run noise). On this setup, the more important question is where the policy lives and what happens when it cannot be reached.

**2. Every fallback trades lockouts against a specific attack.** Daily outages (store unreachable 1.4% of the time):

| Behavior when the store is unreachable | Legitimate requests denied | Forbidden attempts that ran | Same, if the removed user cuts the hub's connection first |
|---|---|---|---|
| Fail closed | 1.36% | 0% | 0% |
| Fail open | 0% | 1.4% | 100% |
| Cache decisions for 1 minute | 1.36% | 0% | 0% |
| Cache decisions for 1 hour | 1.23% | 2.3% | 2.3% |
| Cache decisions for 1 day | 0.32% | 96% | 96% |
| Cache 1 minute, use stale entries (up to 1 day) during outages | 0.07% | 0.4% | 96% |
| Tiered: stale entries only for thermostat changes, fail closed for unlock and shutdown | 0.42% | 0% | 0% |

In this simulation, serving stale cache entries during outages looks almost free under natural outages (0.07% lockouts, 0.4% forbidden actions), but a removed household member who unplugs the hub's internet connection gets 96% of forbidden actions through, because the cache still holds their old "allow" (the other 4% came after that entry's one-day staleness limit ran out). Long cache lifetimes have the same problem with no outage at all. The tiered rule, which uses stale permissions only for low-risk actions and always asks the store for sensitive ones, cut lockouts by 69% compared with failing closed while letting none of the forbidden unlocks or shutdowns through. With weekly outages the same pattern holds at a smaller scale (fail closed: 0.19% denied; tiered: 0.06%).

![results](results/gate.png)

## Checks

`tests.py` runs the same 11 allow/deny cases against all three policy backends (33 in total: sample role and action pairs, an unknown action, an out-of-range thermostat value, a device from another home, a device that cannot do the action, malformed payloads and an unknown user), plus three checks on the outage fallbacks; all pass (`results/tests.txt`). Two choices differ from the paper: requests from unknown identities are denied outright (the paper maps them to guest), and parameter checks use a per-device capability map, so a lock cannot be sent a thermostat setting.

## Limits

- Simulated households, request mix and outages; the outage rates are assumptions, not measurements.
- The forbidden attempts in the simulation are unlocks and shutdowns only, so the tiered rule blocks them by construction. A removed guest changing the thermostat during an outage would still go through, which I did not count as a harm.
- Timings are for one process on a 2-core cloud machine, not a home hub.
- Local network delay to a real policy service, and contention from many homes, are not modeled.

## Run

```
pip install numpy matplotlib
python3 gate.py all   # about 6 minutes
python3 tests.py
python3 plot.py
```
