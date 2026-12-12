# Testing a secure message connector's recovery by breaking things on purpose

Inspired by Gutierrez Carballo, Shin, and Gomaa, *Design of Secure Recovery Connectors for Asynchronous Message Communications in Distributed Applications* (ICSOFT 2026). In that design, separate sender-side and receiver-side connectors handle security, and a recovery manager steps in when security fails: it works out which messages were affected, plans recovery, and carries it out.

**This is not the paper's design.** It is my own minimal connector, built to try one question: if specific failures are injected on purpose, does the receiver pick out the messages that really need recovery, and what does that depend on?

## The connector (receiver side)

- Every message carries a per-sender sequence number and an HMAC-SHA256 tag over the sender, the sequence number, and the body.
- **Tag check fails:** the copy was corrupted. Reject it and ask the sender to resend that sequence number.
- **Sequence number already delivered:** a duplicate. Drop it.
- **Gap in sequence numbers:** a message is missing. In an asynchronous system it may only be late, so the receiver waits W ms after noticing the gap. If the message still has not arrived, it declares it lost and asks for a resend.

The key is hard-coded and sequence numbers are trusted, so this tests fault handling, not a real adversary.

## The harness

Each message is dropped with probability 1%. If it is not dropped, it is corrupted (one byte flipped) with probability 1%, duplicated with probability 1%, and delayed extra with probability 2% (an extra random delay averaging 20, 50, or 100 ms, which reorders it). Normal network delay is 20 ms plus a random amount averaging 10 ms. A resend takes 60 ms and always arrives intact.

A message **needs a resend** if no intact copy of it ever arrives (it was dropped, or its only copy was corrupted). The harness knows this ground truth, so it can score the receiver:

- **Resends that were needed:** the share of resend requests that targeted a message that needed one.
- **Detected:** the share of messages needing a resend that got one.
- **Unneeded resends per 1,000 messages.**
- **Latency of recovered messages:** send to final delivery, pooled across 5 runs.

**Sanity check:** with corruption alone or drops alone, and a 1 s wait (longer than every delay observed here), every message that needed a resend got one, there were no unneeded resends, and every message was delivered. With all four faults it was 99.8% needed: the rare unneeded resend is a corrupted copy whose intact duplicate arrived later.

## Experiment 1: how long to wait before calling a message lost

200 messages per second.

![Experiment 1](results/exp1_window.png)

Late messages delayed 50 ms on average:

| Wait W | Resends that were needed | Unneeded resends per 1,000 | 95th percentile latency, recovered messages |
|---|---|---|---|
| 5 ms | 8% | 251 | 107 ms |
| 20 ms | 23% | 67 | 121 ms |
| 50 ms | 64% | 11 | 151 ms |
| 100 ms | 86% | 3.4 | 201 ms |
| 200 ms | 98% | 0.5 | 301 ms |
| 400 ms | 100% | 0.1 | 501 ms |

Every message that needed a resend got one at every setting. The hard part is not catching faults, it is telling a lost message from a late one. A short wait recovers drops quickly but sends many unneeded resends; a long wait is accurate but slow. Since the wait has to cover the tail of the network's delays, the right setting depends on the network, not only on the connector.

## Experiment 2: message arrival rate

Late messages delayed 50 ms on average. There is no congestion or processing limit in this model, so this varies the arrival rate, not the system's capacity.

![Experiment 2](results/exp2_rate.png)

| Messages per second | W = 20 ms: unneeded per 1,000 | W = 100 ms: unneeded per 1,000 | W = 100 ms: 95th percentile latency |
|---|---|---|---|
| 50 | 33 | 2.8 | 236 ms |
| 200 | 67 | 3.4 | 201 ms |
| 1,600 | 109 | 3.2 | 186 ms |

1. **With a short wait, a higher rate means more unneeded resends.** Ordinary delay jitter reorders messages more often when they are closer together, so more gaps appear that close on their own.
2. **With a wait that covers the delay tail, the unneeded-resend rate holds steady as the rate grows.**
3. **A higher rate makes drop recovery faster.** A drop is noticed only when a later message arrives, and at higher rates that happens sooner.
4. **A drop at the very end of a stream is never noticed** without a heartbeat, because no later message reveals the gap (seen as an occasional missed message at 100 messages per second).

## Experiment 3: can the receiver learn the wait?

Halfway through the run, the network's late delays jump from 20 ms to 100 ms on average. The adaptive receiver sets its wait to 1.2 times the 99th percentile of how late gap messages have turned out to be (at least 10 ms).

| Wait | Unneeded resends per 1,000 | 95th percentile latency, recovered messages |
|---|---|---|
| fixed 50 ms | 9.0 | 150 ms |
| fixed 70 ms | 5.2 | 170 ms |
| adaptive | 5.6 | 189 ms |
| fixed 200 ms | 1.3 | 300 ms |

The adaptive wait landed between the fixed settings, but it did no better than a well-chosen fixed wait (70 ms gives fewer unneeded resends and lower latency). One likely reason: the receiver can only measure lateness for messages that show up, and a message later than the wait plus a resend never reveals how late it really was. So the delays the receiver learns from are biased low.

The question this leaves, and the one I would most like to explore with the real connector design: how should a recovery manager set its wait when the delays it can observe are cut off by its own timeouts? And for corruption, which here is always caught on arrival, how should recovery handle a key compromise, where every message since the compromise is suspect and the hard part is knowing when it started?

## Limits

- My own connector, not the paper's: one sender and one receiver, no encryption, authorization, or key management, and a trusted sequence number.
- Resends always arrive intact.
- No real network or message broker; delays come from simple distributions.

## How to run

```
pip install numpy matplotlib
python sim.py
```

About 30 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
