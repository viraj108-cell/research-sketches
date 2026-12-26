# Wait time before a receiver requests a missing message

Gutierrez Carballo, Shin and Gomaa (ICSOFT 2026) designed connectors that recover after a failure in message security. I built a small connector of my own and caused faults in the messages. It is not their design.

Each message has a number and an HMAC tag. An incorrect tag shows corruption, a repeated number shows a duplicate, and a gap shows a missing message. When the receiver finds a gap, it waits, because the message can be slow. It then requests the message again.

## A short wait causes unnecessary requests

At 200 messages each second, the receiver found every message that it had to request again. The table shows how many requests were necessary for each wait.

| Wait | Resends that were needed | Wasted resends per 1,000 | Time to recover (95th percentile) |
|---|---|---|---|
| 5 ms | 8% | 251 | 107 ms |
| 20 ms | 23% | 67 | 121 ms |
| 50 ms | 64% | 11 | 151 ms |
| 100 ms | 86% | 3.4 | 201 ms |
| 200 ms | 98% | 0.5 | 301 ms |
| 400 ms | 100% | 0.1 | 501 ms |

The wait must be longer than the slowest usual delay, so the correct value depends on the network. If the wait is too short, more traffic causes more unnecessary requests. If the wait is sufficient, traffic has almost no effect.

I also tested a receiver that sets its own wait. It was not better than a good fixed wait. A possible cause is that the receiver stops the wait before the slowest messages arrive, so it does not measure them.

If the last message in a stream is lost, there is no gap to find. A heartbeat message is necessary for that case.

![Experiment 1](results/exp1_window.png)

![Experiment 2](results/exp2_rate.png)

The simulation has one sender, one receiver, a hard-coded key and no real network. A message that is sent again always arrives. The test includes faults but no attacker.

## Run the code

```
pip install numpy matplotlib
python sim.py
```

The run takes approximately 30 seconds on a laptop. The output goes to `results/`.
