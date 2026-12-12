# One QKD-equipped UAV, more ground gateways: where does the deadline break?

Builds on Le, Tran, and Mengel, *Finite-Key Readiness and Authentication-Key Replenishment in QKD-Assisted UAV Edge Computing* (arXiv 2611.14461). In that paper a stationary UAV serves two ground stations, one after the other. Before each task it must finish a fresh finite-key BB84 run with that station, and only then encrypt, upload, compute, and download. Fresh keys raise the 95th-percentile round time from about 10.4 s to about 28.7 s, and 0.2 dB of extra optical loss drops the chance of meeting a 35 s deadline from about 0.98 to about 0.55.

The paper notes that acquisition alone caps the number of stations that can be served with 95% success at five. I wanted to see what happens as gateways are added one at a time: which part of the time grows, whether a smarter service order helps, and how the 0.2 dB cliff behaves with more gateways.

## What I rebuilt, and what I fitted

The paper mentions supplementary analysis scripts, but I could not find them linked from the arXiv page, so this is an independent, simplified rebuild.

- **Taken from the paper as stated:** 50 MHz pulses, N = 357.0 million pulses per block, decoy intensities and probabilities, 26 dB effective loss, 1% misalignment, acquisition success 0.99 taking 1 s (60 s timeout), 40 and 80 Mbit inputs with results half that size, 1,500 cycles per bit at 30 Gcycles/s, a 40 MHz radio channel with mean SNR 29.4 dB and Nakagami m = 2 fading, no retries, one optical receiver, and the authentication key numbers (14,400-bit starting pool per link, 1,440 bits burned per attempt, 2,077-bit key per accepted block of which 512 bits are used).
- **Block acceptance** follows the paper's sample-sufficiency rule: the block must supply N_Z and N_X retained samples, each set at 95% of the expected count at the design point, and the Z error fraction must stay within its expected value plus 0.01. The decoy-state bound tests are not modeled.
- **Fitted (two timing constants, two of the paper's numbers):**

| Unknown | Fitted to | Fitted value |
|---|---|---|
| Fixed per-station overhead (encryption, messages) | 95th percentile 10.37 s with pre-existing keys | 1.9 s |
| QKD post-processing time per block | 95th percentile 28.65 s with fresh keys | 1.0 s |

- **Checked, not fitted:** the chance of finishing both stations within 35 s as extra loss is added.

| Extra loss | Paper | This rebuild |
|---|---|---|
| 0 dB | 0.981 | 0.980 |
| 0.15 dB | 0.978 | 0.979 |
| 0.20 dB | 0.552 | 0.553 |
| 0.25 dB | 0.0003 | 0.0001 |

The nominal value mostly follows from the 0.99 acquisition probability, so it is a weak check. The loss curve is a stronger one, since nothing was tuned to it. At +0.2 dB, the X-basis sample count is the more common reason a block fails in the rebuild (15% of blocks, against 11% for the Z basis), which matches the paper's report that loss-induced aborts were mostly in the X basis.

## Experiment 1: where the time goes (two stations, fresh keys)

| Part | Mean time for the round |
|---|---|
| Sending the QKD pulses | 14.3 s |
| Computing | 6.0 s |
| Fixed overhead (fitted) | 3.8 s |
| Acquisition | 2.0 s |
| QKD post-processing (fitted) | 2.0 s |
| Radio upload and download | 0.5 s |

The pulse block is half of the round. At the paper's alternative 100 MHz repetition rate it would take 3.6 s per station instead of 7.1 s (simple arithmetic, not simulated). The radio link barely matters at this distance.

## Experiment 2: adding gateways

The paper already evaluates overlapping service and a doubled pulse rate for two stations, and discusses retries in its supplement. What this adds is how those choices behave as gateways are added. Gateways alternate between 40 and 80 Mbit tasks. Four service policies:

- **sequential:** the paper's policy. Each station is served completely before the next one starts.
- **overlap:** the optical receiver starts the next station's QKD while the current station is encrypting, uploading, computing, and downloading.
- **overlap + order:** the same, in the order given by Johnson's rule for two-stage flow shops. Here QKD is always the longer stage, so the rule puts the smallest task last.
- **overlap + retry:** the same order, but a failed acquisition is retried after a 5 s timeout, and an aborted block is followed by a new acquisition and a new block, instead of failing the round. The key budget is ignored here; Experiment 4 adds it.

![Experiment 2](results/exp2_gateways.png)

95th percentiles below are for completed rounds only. Under the paper's definition (failed rounds count as infinite time), the no-retry 95th percentile becomes infinite from 6 gateways on, because fewer than 95% of rounds complete.

| Gateways | Sequential: p95 (s) | Overlap + order: p95 (s) | Rounds completed, no retries | Rounds completed, unlimited retries |
|---|---|---|---|---|
| 2 | 28.6 | 22.4 | 97.9% | 100% |
| 4 | 57.2 | 40.6 | 96.1% | 100% |
| 6 | 85.8 | 58.9 | 94.1% | 100% |
| 8 | 114.4 | 77.2 | 92.3% | 100% |

1. **Each added gateway costs about 14 s when served sequentially and about 9 s with overlap.** With overlap, the optical receiver becomes the bottleneck, so the round time is close to the sum of the QKD stages plus the last task. Within a 60 s budget, the completed rounds fit 4 gateways sequentially, 5 with overlap, and 6 with overlap in Johnson order. At 6 gateways, though, only 94.1% of rounds complete without retries, just under the paper's 0.95 target.
2. **Order matters, but only a little.** Putting the smallest task last saves about 2 s, the difference between the two task sizes.
3. **The five-station cap comes from the no-retry policy, not from time.** Without retries, the chance that every acquisition succeeds is 0.99 to the power of K, which falls below 0.95 after five gateways, whatever the deadline. Retrying a failed acquisition after a short timeout removes that cap at a small time cost, as long as there is authentication key to pay for the extra attempts (Experiment 4).

In this rebuild the round time is nearly deterministic when nothing fails (only radio fading varies), so the deadline curves look like steps. The real system likely varies more.

## Experiment 3: the loss cliff with more gateways

![Experiment 3](results/exp3_loss_margin.png)

Rounds finishing within 90 s, with overlap and Johnson order:

| Extra loss | 2 gateways, no retries | 6 gateways, no retries | 6 gateways, with retries |
|---|---|---|---|
| 0.15 dB | 97.9% | 93.7% | 100% |
| 0.20 dB | 55.3% | 17.0% | 82.1% |
| 0.25 dB | 0% | 0% | 0% |

With the block size chosen for 26 dB, each block's acceptance probability falls from almost 1 to 0.75 at +0.2 dB and to 0.01 at +0.25 dB. Without retries, that 0.75 is raised to the power of the number of gateways. Retries buy back the +0.2 dB case but not +0.25 dB, where almost no block passes. So with more gateways, a fixed block size needs more loss margin, or the block size should be chosen per gateway from its own measured loss.

## Experiment 4: retries cost authentication key

Each QKD attempt burns 1,440 pre-shared authentication bits, and an accepted block gives back 2,077 − 512 = 1,565, so a link gains only 125 bits per successful attempt and loses 1,440 per failed one. I ran consecutive rounds (2,000 runs of up to 300 rounds) until some gateway's pool could no longer fund an attempt.

| Gateways, extra loss | Policy | Rounds before keys run out (median) | Rounds that served every gateway (median) |
|---|---|---|---|
| 2, 0.15 dB | either | 300+ | 300 |
| 2, 0.20 dB | no retries | 42 | 24 |
| 2, 0.20 dB | retries | 28 | 28 |
| 6, 0.20 dB | no retries | 42 | 7 |
| 6, 0.20 dB | retries | 20 | 20 |

At +0.2 dB the balance per attempt is negative, so the key pool, not the deadline, ends service within a few dozen rounds. Retries make each round succeed but drain the pools faster. With 6 gateways they still serve more complete rounds, because without retries almost every round has at least one failed gateway.

The question this leaves, and the one I would most like to explore: if each gateway's loss is measured during acquisition, can the UAV choose the block size per gateway (and the service order) so the round meets its deadline with a known probability, instead of designing for one worst-case loss?

## Limits

- Simplified finite-key test: sample counts and the error-correction budget, but no decoy-state bound tests or phase-error bound, so error-injection attacks are not covered.
- Click probabilities come from my own simple detector model; the paper's exact model is in its supplement.
- Every gateway has the same 26 dB loss and radio channel. A real deployment would have different distances.
- One stationary UAV, no flight between stations, energy not modeled.
- 200,000 rounds per point in Experiments 1 and 2, 50,000 in Experiment 3, 2,000 runs in Experiment 4.

## How to run

```
pip install numpy scipy matplotlib
python sim.py
```

About 10 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
