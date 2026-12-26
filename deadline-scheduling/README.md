# Deadline-first scheduling: is it the order or the dropping?

D-NDNoT (Anjum, Agbaje, Hounsinou, Guizani and Olufowobi, IEEE IoT Journal 2024) uses deadlines to decide which IoT packets go first. I wanted to know how much of the benefit comes from the order, and how much from throwing away packets that are already late. This is a small queue simulation, not a copy of the D-NDNoT scheduler.

70% of packets have a tight deadline and 30% a loose one. I tried smooth, random and very uneven arrivals, because real transaction data I measured for a statistics project didn't fit the usual random (Poisson) model.

## What I found

It's mostly the dropping. With one link at 80% load:

| Policy | Missed deadlines | Tight | Loose |
|---|---|---|---|
| First come, first served | 47.9% | 67.4% | 2.1% |
| First come, first served + drop late | 32.0% | 45.6% | 0.0% |
| Deadline first | 44.8% | 57.0% | 16.3% |
| Deadline first + drop late | 29.0% | 41.1% | 0.6% |

Dropping late packets cuts misses by 15 to 16 points. Changing the order on top of that adds about 3. Without dropping, deadline-first mostly makes the loose packets late instead, and near full load it does worse than plain first come, first served.

About 9.5% of misses can't be avoided, because some packets take longer to send than their whole deadline.

![Experiment 1](results/exp1_miss_vs_load.png)

With two links in a row, carrying late packets all the way is by far the worst option. Dropping at the first link that notices beats waiting for the second by 0.4 to 2.2 points.

![Experiment 2](results/exp2_two_hop.png)

## Limits

There's no caching here. In a real named-data network a late packet can still be cached and answer a later request, so dropping it may cost something I don't measure. Arrivals are uneven but don't come in long bursts.

## Run it

```
pip install numpy matplotlib
python sim.py
```

About 40 seconds on a laptop. Output goes to `results/`.
