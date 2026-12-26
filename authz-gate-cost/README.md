# Cost of a permission check in a smart-home assistant

A prompt injection can make a home assistant unlock a door. [Zaman et al.](https://arxiv.org/abs/2612.12274) put a gate in front of each action. The gate checks the role of the user. Their paper shows that the gate stops forbidden actions.

This simulation measures two other things: the delay that the gate adds, and the effect of an outage in the policy store.

## Delay

I timed the gate with the policy in memory, in SQLite, and behind a local HTTP service. HTTP was the slowest, with a median below 0.8 ms. The fastest full pipeline in the paper takes 447 ms.

## Outages

I simulated 100 homes for one year. The table shows the results for one outage each day.

| When the store is down | Real requests blocked | Forbidden actions let through | Same, if the person unplugs the internet first |
|---|---|---|---|
| Block everything | 1.36% | 0% | 0% |
| Allow everything | 0% | 1.4% | 100% |
| Use old cached answers | 0.07% | 0.4% | 96% |
| Old answers for the thermostat only | 0.42% | 0% | 0% |

An old cached answer is a risk when a person loses access and then disconnects the hub. In that case, 96% of the forbidden requests pass. If only the thermostat uses the cache, no forbidden request passes, and the gate blocks 0.42% of real requests.

![results](results/gate.png)

The homes, the requests and the outage rates are synthetic. The forbidden requests are only unlocks and shutdowns, so the last row is safe by design. I measured the times on a 2-core cloud machine, not on a home hub.

## Run the code

```
pip install numpy matplotlib
python3 gate.py all   # about 6 minutes
python3 tests.py
python3 plot.py
```
