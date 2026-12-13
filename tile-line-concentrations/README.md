# tile-line-concentrations

**Question.** Section 7 of the paper below names robustness to concentration errors as an open problem. This sketch starts on it numerically for the one-pad construction: if every tile concentration is slightly off, how far can the expected length move, and how does that compare with the line's own randomness?

**Paper it builds on.** Bajaj, Fu, Schweller, "How Many Tiles Does It Take to Build a Line in Expectation and with Confidence?" (arXiv 2612.01022). The one-pad construction writes N - 1 in "positive base three" (digits 1, 2, 3) and, for every digit after the first, adds three equally likely tiles at that digit's glue: one advances to the next digit, two reset growth to earlier glues. It reaches expected length exactly N with at most 3 log_3 N + 1 entries, which is asymptotically optimal (for N = 100 it uses 13 entries; the paper shows the true minimum there is 12).

The authors already provide a simulator for their constructions (Linear Assembly Lab), so this sketch does not re-check their distributions.

## What I built

`tiles.py` builds the one-pad system for any N, following Section 3.1.1. For N = 100 it reproduces the paper's 13 entries and the expected future attachments (99, 98, 97, 96, 89, 67, 0) from Section 3.1.2. An exact rational-arithmetic solver confirms the expected length is exactly N up to N = 10^9 (the floating-point solver is off by about 9 parts in 10^9 there). The length's mean and variance come from the chain's fundamental matrix, with no truncation. Each entry's effective concentration is its multiplicity times (1 + e), with e chosen in three ways: independent random errors, a shared bias on all advance entries, or any error up to a fixed bound.

## Results

**1. Bounded errors (the Section 7 question).** If every concentration may be off by up to a fixed percentage, the expected length is largest when every advance entry is low and every reset entry is high, and smallest the other way round. Each advance entry lowers the expected length and each reset entry raises it (see the elasticities in point 3), so the extremes sit at those two corners. Checking 3,000 random corners of the error box never exceeded them.

| Every entry within | N = 100 | N = 10^4 | N = 10^6 |
|---|---|---|---|
| ±1% | -3.6% to +3.7% | -9.4% to +10.5% | -14% to +17% |
| ±2% | -7.0% to +7.7% | -18% to +22% | -27% to +37% |
| ±5% | -16% to +21% | -39% to +66% | -53% to +121% |

So even 2% accuracy on every strand cannot guarantee an expected length within 20% of N = 10,000. This is worst-case expected length only; it does not address the paper's broader question about the probability of a wrong length.

**2. Random independent errors mostly cancel.** With 5% independent errors, the median expected length stays near N, but the share of systems within 10% of N falls from 82% at N = 100 to 48% at N = 10^6:

| sigma | N = 100 | N = 10^4 | N = 10^6 |
|---|---|---|---|
| 1% | 100% within 10% | 99.9% | 99.8% |
| 5% | 82% | 58% | 48% |
| 10% | 51% | 31% | 26% |

**3. Where the sensitivity comes from.** At N = 10^4, a 1% rise in a digit's advance entry lowers the expected length by up to about 0.67%; the resets at that digit raise it by the same total amount, split by multiplicity (about +0.67% for a reset entry of multiplicity 2, +0.33% for one of multiplicity 1). Early digits matter less (the first digit's advance entry is about -0.44%). Adding these in quadrature predicts a spread in log expected length of 2.4 sigma (0.12 at sigma = 5%), against 0.124 measured. The number of digits grows like log_3 N, so these results suggest the spread grows roughly like the square root of log N.

**4. A shared bias does not average out.** If every advance entry is drawn 2% less often than intended (for example, one batch of strands made slightly short), the expected length comes out 3.8% long at N = 100, 10.6% at N = 10^4 and 17% at N = 10^6.

**5. For the expected-length design, the line's own spread is the bigger problem.** With exact concentrations, the length at N = 1,000 has a standard deviation of 993 and only 7.5% of lines land within 10% of N. Using the paper's own technique from Section 6 (remove the seeds and concatenate blocks whose targets split N - 1 evenly, with one seed for the whole line), 64 blocks at N = 10,000 take 833 entries and put 59% of lines within 10% of N. In that regime, independent 5% errors still mostly cancel (mean shift 0.7%, spread across systems 1.1%), but a 2% shared bias on advance entries moved the mean by 5.0% and lowered the 10% hit rate from 59% to 55%.

![results](results/concentrations.png)

**What I would look at next.** Whether a construction can be made less sensitive to bounded errors without many more entries. One hypothesis: an error that scales all competing concentrations at a digit by the same factor leaves the probabilities unchanged, so tiles that share a glue could be made from a shared stock. Pairing just two entries would not guarantee this in general, so the first step is to measure which kinds of correlated error the construction tolerates.

## Limits

- One-pad construction only; I did not implement the two-pad or flexible-glue constructions, and only used the Section 6 concatenation step of the confidence constructions.
- The bounded-error extremes are shown numerically for this construction (with the monotonicity argument above), not proved for other designs.
- My error model treats concentration errors as fixed per system; in a real experiment they may also drift during growth.

## Run

```
pip install numpy scipy matplotlib
python3 tiles.py   # about 10 minutes
python3 plot.py
```
