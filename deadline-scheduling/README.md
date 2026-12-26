# Packet order and late-packet drops in deadline scheduling

D-NDNoT (Anjum, Agbaje, Hounsinou, Guizani and Olufowobi, IEEE IoT Journal 2024) uses deadlines to set the order of IoT packets. A scheduler of this type can do two things: change the order, and drop packets that are already late. This queue simulation measures each one separately. It is not a copy of the D-NDNoT scheduler.

In the simulation, 70% of the packets have a tight deadline and 30% have a loose deadline. I used smooth, random and very uneven arrivals. Transaction data that I measured for a statistics project did not agree with a Poisson model.

## One link at 80% load

| Policy | Missed deadlines | Tight | Loose |
|---|---|---|---|
| First come, first served | 47.9% | 67.4% | 2.1% |
| First come, first served + drop late | 32.0% | 45.6% | 0.0% |
| Deadline first | 44.8% | 57.0% | 16.3% |
| Deadline first + drop late | 29.0% | 41.1% | 0.6% |

The drop rule decreases missed deadlines by 15 to 16 points. The deadline order decreases them by approximately 3 more points. Without the drop rule, the deadline order makes more loose packets late. Near full load, it is worse than first come, first served.

Approximately 9.5% of the misses are not avoidable. Those packets take longer to send than their full deadline.

![Experiment 1](results/exp1_miss_vs_load.png)

## Two links in a row

The worst policy sends late packets through both links. A drop at the first link that finds the late packet is better than a drop at the second link, by 0.4 to 2.2 points.

![Experiment 2](results/exp2_two_hop.png)

The simulation has no cache. In a real named-data network, a late packet can stay in a cache and answer a later request. A drop can thus have a cost that I did not measure. The arrivals are uneven, but they do not come in long bursts.

## Run the code

```
pip install numpy matplotlib
python sim.py
```

The run takes approximately 40 seconds on a laptop. The output goes to `results/`.
