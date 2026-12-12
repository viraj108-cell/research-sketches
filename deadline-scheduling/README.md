# Deadline-first scheduling for IoT traffic: ordering or dropping?

A small queueing simulation inspired by the scheduling motivation behind Anjum et al.'s D-NDNoT (IEEE Internet of Things Journal, 2024), which builds deadline-aware scheduling into Named Data Networking to deliver time-sensitive IoT data on time. This is **not** a reproduction of D-NDNoT or of its critical-deadline-first scheduler. It isolates one idea, deadline-first ordering at a congested link, and asks three questions:

1. How much does deadline-first ordering help compared with first come, first served?
2. Does the answer change when arrivals are more variable than Poisson?
3. When a packet has already missed its deadline, where should it be dropped?

The second question comes from my own earlier statistics project: when I measured real transaction arrival times, the gaps between arrivals did not fit the exponential (Poisson) model, and a Gamma distribution did.

## Model

- Non-preemptive links, exponential service times (mean 1).
- Gaps between arrivals follow a Gamma distribution with shape 2 (smoother than Poisson), 1 (Poisson), or 0.4 (more variable). Shape times scale equals 1/load, so the average load is the same across shapes. These are renewal arrivals: gaps vary more, but there is no correlation between them, so this is not a model of long traffic bursts.
- 70% of packets have a tight deadline (2 mean service times after arrival), 30% a loose one (20).
- "+ drop" means a packet whose deadline has already passed when it reaches the front of the queue is discarded instead of sent. It still counts as a miss.
- 100,000 packets per run (60,000 in the two-hop runs), 3 seeds per point. Standard deviation across seeds is at most about 1 percentage point.

Even a perfect scheduler would miss about 9.5% of packets under these assumptions, because some packets take longer to send than their whole deadline (0.7·e^-2 + 0.3·e^-20).

## Experiment 1: one link, four policies

![Experiment 1](results/exp1_miss_vs_load.png)

Poisson arrivals, load 0.8:

| Policy | All packets missed | Tight missed | Loose missed |
|---|---|---|---|
| FCFS | 47.9% | 67.4% | 2.1% |
| FCFS + drop | 32.0% | 45.6% | 0.0% |
| EDF | 44.8% | 57.0% | 16.3% |
| EDF + drop | 29.0% | 41.1% | 0.6% |

What I took from it:

1. **Most of the gain comes from dropping, not from ordering.** Adding the drop rule cuts misses by 15 to 16 points under either ordering. Switching FCFS + drop to EDF + drop adds about 3 more.
2. **Plain EDF mostly moves misses around.** It saves tight packets by making loose ones late: loose-deadline misses go from 2% under FCFS to 16% under EDF.
3. **Near saturation, plain EDF does worse than FCFS, and more variable traffic makes that happen sooner.** In the loads I sampled, EDF first misses more deadlines than FCFS at load 0.95 with smooth arrivals, 0.9 with Poisson, and 0.8 with the more variable arrivals (so the crossover lies between the previous sampled load and that one). This is consistent with the known "domino effect" of EDF under overload, where time spent on doomed packets makes the next ones late too, though I did not measure that mechanism directly.

Runs past full load (1.05) are finite runs of an unstable queue, not steady-state numbers. They only show that without dropping, almost everything ends up late.

## Experiment 2: two hops, where to drop

A main flow (load 0.6) crosses link 1 and then link 2. A cross flow joins at link 2 and brings its total load to 0.7, 0.8, or 0.9. Main-flow deadlines are doubled to cover two hops. Both links use EDF.

![Experiment 2](results/exp2_two_hop.png)

| Arrivals, link 2 load 0.8 | Carry to consumer | Drop at link 2 only | Drop at first link that notices |
|---|---|---|---|
| Poisson: all packets missed | 41.0% | 27.5% | 26.7% |
| Poisson: link 2 time spent on late packets | 42.8% | 19.2% | 19.5% |
| More variable: all packets missed | 53.0% | 34.6% | 32.8% |

1. Carrying expired packets to the consumer is the worst choice by far. At link 2 load 0.9, almost 60% of that link's time goes to packets that arrive late anyway.
2. Dropping at the first link that notices helps a little more than dropping only at link 2: 0.4 to 2.2 points, and the gain is largest with the more variable arrivals. In this setup link 1 is lightly loaded, so few packets expire there; I would expect the gap to grow when the earlier hop is the congested one.

The question this leaves, and the one I would most like to explore: in a protocol like D-NDNoT, where caches and retransmissions are involved, what does dropping an expired packet early cost? In NDN a late Data packet can still be cached and serve a later request, so "useless" may depend on more than the deadline.

## Limits

- Two hops at most, one flow per link, no caching or Interest/Data exchange as in NDN.
- Two deadline classes with fixed ratios; real IoT deadlines vary more.
- Exponential packet sizes; real IoT packets are often small and similar in size.
- Renewal arrivals only (no correlated bursts).

## How to run

```
pip install numpy matplotlib
python sim.py
```

About 40 seconds on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
