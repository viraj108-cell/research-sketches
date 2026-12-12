"""Fault-injection harness for a secure asynchronous messaging connector with recovery.

Motivation: Michael Shin's ICSOFT work on secure recovery connectors for asynchronous message
communication, where a security coordinator delivers messages and a recovery manager steps in when
security fails: it works out which messages were affected, plans recovery, and carries it out.
This is NOT the paper's design. It is my own minimal connector, built to test one question from my
statement: does the recovery manager identify exactly the affected messages, and what does that
cost as load grows?

Connector (receiver side):
  * Each message carries a per-sender sequence number and an HMAC-SHA256 tag over (sender, seq, body).
  * Tag fails             -> message is "tampered": reject it and request retransmission of that seq.
  * Seq already delivered  -> "duplicate": drop it silently.
  * Seq gap               -> a missing message. Because the network is asynchronous, a gap can also
                            be a message that is merely late. The manager waits W seconds after
                            noticing a gap; if the message has not arrived, it declares it "lost" and
                            requests retransmission.
Faults injected in the channel (independently per message): tamper (flip a byte), drop, duplicate,
and benign extra delay (reordering). Network delay: 20 ms base + exponential(mean 10 ms); a "late"
message gets an extra exponential(mean D) delay.

The harness knows the ground truth, so for each run it reports:
  precision  share of recovery actions that were really needed
  recall     share of truly affected messages that were recovered
  recovery delay  time from a fault to the recovered message being delivered
and how those depend on the wait window W, the reordering level, and the message rate.
"""
import hmac, hashlib, heapq, json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
KEY = b"demo-key-not-secret"

def tag(sender, seq, body):
    return hmac.new(KEY, f"{sender}|{seq}|".encode() + body, hashlib.sha256).digest()

def run(rate=200.0, n=4000, p_tamper=0.01, p_drop=0.01, p_dup=0.01, p_late=0.02, late_mean=0.05,
        window=0.05, rtt=0.06, seed=0, adaptive=None, late_mean_2=None):
    """One sender -> one receiver. adaptive=(quantile, factor, floor) makes the wait follow the
    lateness the receiver has observed so far. late_mean_2 switches the late-delay mean halfway."""
    rng = np.random.default_rng(seed)
    send_t = np.cumsum(rng.exponential(1 / rate, n))
    events = []                                   # (time, kind, seq, body, tag); kind 0 = network copy
    intact_arrives = np.zeros(n, bool)            # ground truth: does any intact copy ever arrive?
    for s in range(n):
        body = rng.bytes(64); tg = tag("A", s, body)
        lm = late_mean if (late_mean_2 is None or s < n // 2) else late_mean_2
        if rng.random() < p_drop:                 # dropped: no copy at all (other faults not applied)
            continue
        d = 0.02 + rng.exponential(0.01)
        if rng.random() < p_late:
            d += rng.exponential(lm)
        b = body
        if rng.random() < p_tamper:
            b = bytearray(body); b[rng.integers(64)] ^= 0xFF; b = bytes(b)
        else:
            intact_arrives[s] = True
        heapq.heappush(events, (send_t[s] + d, 0, s, b, tg))
        if rng.random() < p_dup:                  # duplicate of the original (intact) body
            heapq.heappush(events, (send_t[s] + d + rng.exponential(0.03), 0, s, body, tg))
            intact_arrives[s] = True
    needs = set(np.flatnonzero(~intact_arrives).tolist())     # messages that need a resend
    delivered = {}; requested = {}; pending_gap = {}
    highest = -1; observed_late = []
    cur_window = window
    while events:
        t, kind, s, b, tg = heapq.heappop(events)
        if kind == 1:                                      # timer: gap wait expired
            if s not in delivered and s in pending_gap and s not in requested:
                requested[s] = t
                heapq.heappush(events, (t + rtt, 2, s, None, None))
            continue
        if kind == 2:                                      # retransmission arrives intact
            pending_gap.pop(s, None)
            if s not in delivered:
                delivered[s] = t
            continue
        if not hmac.compare_digest(tg, tag("A", s, b)):    # tag check failed: corrupted copy
            if s not in requested and s not in delivered:
                requested[s] = t
                heapq.heappush(events, (t + rtt, 2, s, None, None))
            continue
        if s in delivered:
            continue                                       # duplicate, or late copy after a resend
        if s in pending_gap:                               # a gap closed on its own: record how late
            observed_late.append(t - pending_gap.pop(s))
            if adaptive and len(observed_late) >= 20:
                q, f, floor = adaptive
                cur_window = max(floor, f * float(np.quantile(observed_late[-500:], q)))
        delivered[s] = t
        if s > highest:
            for g in range(highest + 1, s):
                if g not in delivered and g not in pending_gap and g not in requested:
                    pending_gap[g] = t; heapq.heappush(events, (t + cur_window, 1, g, None, None))
            highest = s
    req = set(requested)
    lat = [delivered[s] - send_t[s] for s in needs if s in delivered]
    return dict(needed_share=len(req & needs) / len(req) if req else 1.0,
                detected=len(req & needs) / len(needs) if needs else 1.0,
                delivered=len(delivered) / n,
                unneeded_per_1000=1000 * len(req - needs) / n,
                latencies=lat)

def avg(**kw):
    """Mean over 5 seeds; latency percentiles pooled over all recovered messages of all seeds."""
    rs = [run(seed=s, **kw) for s in range(5)]
    out = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "latencies"}
    out.update({f"{k}_sd": float(np.std([r[k] for r in rs])) for k in ("needed_share", "unneeded_per_1000")})
    lat = np.concatenate([r["latencies"] for r in rs]) if any(len(r["latencies"]) for r in rs) else np.array([np.nan])
    out["recovered_latency_ms_mean"] = 1000 * float(np.mean(lat))
    out["recovered_latency_ms_p95"] = 1000 * float(np.percentile(lat, 95)) if np.isfinite(lat).all() else float("nan")
    return out

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fmt = lambda d: {k: round(v, 3) for k, v in d.items()}
    windows = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    lates = [0.02, 0.05, 0.1]
    exp1 = {}
    for lm in lates:
        for w in windows:
            exp1[f"{lm}|{w}"] = avg(window=w, late_mean=lm)
        print("exp1 late", lm, {w: (round(exp1[f'{lm}|{w}']['needed_share'], 3), round(exp1[f'{lm}|{w}']['recovered_latency_ms_p95'], 1)) for w in windows}, flush=True)
    rates = [50, 100, 200, 400, 800, 1600]
    exp2 = {}
    for r in rates:
        for w in (0.02, 0.1):
            exp2[f"{r}|{w}"] = avg(rate=r, window=w, n=int(20 * r))
        print("exp2 rate", r, {w: fmt(exp2[f'{r}|{w}']) for w in (0.02, 0.1)}, flush=True)
    # experiment 3: the network's late delays change halfway (20 ms -> 100 ms on average)
    exp3 = {name: avg(**kw) for name, kw in {
        "fixed 50 ms": dict(window=0.05),
        "fixed 70 ms": dict(window=0.07),
        "fixed 200 ms": dict(window=0.2),
        "fixed 400 ms": dict(window=0.4),
        "adaptive (1.2 x observed 99th percentile, at least 10 ms)": dict(window=0.05, adaptive=(0.99, 1.2, 0.01)),
    }.items() for _ in [0] for kw in [dict(kw, late_mean=0.02, late_mean_2=0.1, n=8000)]}
    print("exp3", {k: fmt(v) for k, v in exp3.items()})
    # sanity: each fault type alone, with a 1 s wait (longer than every delay observed here):
    # every message that needs a resend gets one, no unneeded resends, everything delivered
    sanity = {name: avg(window=1.0, **kw) for name, kw in {
        "tamper only": dict(p_tamper=0.02, p_drop=0, p_dup=0, p_late=0),
        "drop only": dict(p_tamper=0, p_drop=0.02, p_dup=0, p_late=0),
        "all four": dict(late_mean=0.05)}.items()}
    print("sanity", {k: fmt(v) for k, v in sanity.items()})
    json.dump(dict(exp1=exp1, exp2=exp2, exp3=exp3, sanity=sanity), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for lm, c in zip(lates, ["#2f855a", "#2b6cb0", "#c53030"]):
        axes[0].plot([1000 * w for w in windows], [exp1[f"{lm}|{w}"]["unneeded_per_1000"] for w in windows], "o-", color=c, label=f"late messages delayed {int(1000*lm)} ms on average")
        axes[1].plot([1000 * w for w in windows], [exp1[f"{lm}|{w}"]["recovered_latency_ms_p95"] for w in windows], "o-", color=c)
    for ax in axes: ax.set_xscale("log"); ax.set_xlabel("Wait before declaring a missing message lost (ms)")
    axes[0].set_yscale("symlog", linthresh=1); axes[0].set_ylabel("Unneeded resend requests per 1,000 messages")
    axes[1].set_ylabel("95th percentile latency of\nrecovered messages (ms)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Experiment 1: the wait trades unneeded resends for slower recovery (200 messages/s)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp1_window.png"), dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for w, c in zip((0.02, 0.1), ["#c53030", "#2b6cb0"]):
        axes[0].plot(rates, [exp2[f"{r}|{w}"]["unneeded_per_1000"] for r in rates], "o-", color=c, label=f"wait {int(1000*w)} ms")
        axes[1].plot(rates, [exp2[f"{r}|{w}"]["recovered_latency_ms_p95"] for r in rates], "o-", color=c)
    for ax in axes: ax.set_xscale("log"); ax.set_xlabel("Message arrival rate (messages/s)")
    axes[0].set_ylabel("Unneeded resend requests per 1,000 messages"); axes[1].set_ylabel("95th percentile latency of\nrecovered messages (ms)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 2: message arrival rate (late messages delayed 50 ms on average)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "exp2_rate.png"), dpi=150); plt.close()
