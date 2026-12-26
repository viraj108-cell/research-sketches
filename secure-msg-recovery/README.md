# Is that message lost, or just late?

Gutierrez Carballo, Shin and Gomaa (ICSOFT 2026) designed connectors that recover when message security fails. I built a tiny connector of my own and broke messages on purpose, to see if the receiver asks for exactly the ones it needs. It isn't their design.

Every message has a number and an HMAC tag. A bad tag means it was corrupted, a repeated number means a duplicate, and a gap means something is missing. When there's a gap, the receiver waits a bit in case the message is only slow, then asks for it again.

## What I found

At 200 messages a second, it caught every message that needed a resend. The hard part is not asking for ones that were only late.

| Wait | Resends that were needed | Wasted resends per 1,000 | Time to recover (95th percentile) |
|---|---|---|---|
| 5 ms | 8% | 251 | 107 ms |
| 20 ms | 23% | 67 | 121 ms |
| 50 ms | 64% | 11 | 151 ms |
| 100 ms | 86% | 3.4 | 201 ms |
| 200 ms | 98% | 0.5 | 301 ms |
| 400 ms | 100% | 0.1 | 501 ms |

The wait has to cover the slowest normal delays, so the right number depends on your network. If the wait is too short, more traffic makes it worse. If it's long enough, traffic barely matters.

I also let the receiver learn its own wait. It did fine, but no better than a well-chosen fixed one. My guess is that it never sees the really late messages, because it has already given up on them.

If the last message in a stream is dropped, nothing reveals the gap. You'd need a heartbeat for that.

![Experiment 1](results/exp1_window.png)

![Experiment 2](results/exp2_rate.png)

## Limits

There's one sender, one receiver, a hard-coded key and no real network. Resends always arrive. It tests faults, not a real attacker.

## Run it

```
pip install numpy matplotlib
python sim.py
```

About 30 seconds on a laptop. Output goes to `results/`.
