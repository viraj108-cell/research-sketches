# What does a permission check cost a smart-home assistant?

If an AI assistant controls your home, a prompt injection could make it unlock a door. One fix is a gate that checks the user's role right before an action runs. [Zaman et al.](https://arxiv.org/abs/2612.12274) showed the gate works. I wanted to know how slow it is, and what should happen when it can't reach its own policy database.

I timed the gate with the policy in memory, in SQLite, and behind a local HTTP service. Then I simulated 100 homes for a year with the policy store going down now and then.

## What I found

The check is basically free. The slowest version (HTTP) took under 0.8 ms at the median. The paper's fastest full pipeline takes 447 ms.

What the gate does during an outage matters a lot more. This is with an outage every day:

| When the store is down | Real requests blocked | Forbidden actions let through | Same, if the person unplugs the internet first |
|---|---|---|---|
| Block everything | 1.36% | 0% | 0% |
| Allow everything | 0% | 1.4% | 100% |
| Use old cached answers | 0.07% | 0.4% | 96% |
| Old answers for the thermostat only | 0.42% | 0% | 0% |

Old cached answers look great until someone who lost access unplugs the hub. Then 96% of what they try goes through. Using the cache only for low-risk things like the thermostat avoids that, and still blocks far fewer real requests than blocking everything.

![results](results/gate.png)

## Limits

The homes, requests and outage rates are made up. The forbidden attempts are only unlocks and shutdowns, so the last row is safe by design. Timings are from a 2-core cloud machine, not a home hub.

## Run it

```
pip install numpy matplotlib
python3 gate.py all   # about 6 minutes
python3 tests.py
python3 plot.py
```
