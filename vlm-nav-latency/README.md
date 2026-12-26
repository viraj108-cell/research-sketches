# Delay and update rate in a slow robot navigator

The master's thesis of Chen Yuan Wang (UTRGV, 2026) uses a vision-language model to steer a robot dog. A paper with the same title (Wang et al., ICMLA 2026) does this too. Such models are slow, and that causes two problems: the answers arrive late, and there are few of them. This simulation measures each problem separately.

It has no robot dog and no vision model. A 2D robot moves in a room with obstacles, and a planner with noise gives the commands. I read only the abstract of the thesis, so the authors possibly measured some of this already.

## Delay is worse than a low update rate

With no delay and one question each second, the robot got to the goal 64% of the time. With 1 second of delay, this decreased to 39%. With one question every 2 seconds and no delay, it decreased to 46%. With 3 seconds of delay, the robot never got to the goal.

If the average age of the commands is the same, frequent late answers are better than rare new answers:

| Average age | Frequent but late | Rare but fresh |
|---|---|---|
| 1 s | 52% | 46% |
| 1.5 s | 39% | 20% |
| 2.5 s | 13% | 3% |

## A plan for the future position helps

The navigator can plan from the position where the robot will be when the answer arrives. With 2 seconds of delay, this increased success from 13% to 61%.

With long delays, the robot sometimes stopped in the wrong location, but most failures were crashes.

![results](results/latency.png)

The robot always knows its exact position, so this plan looks better here than on a real robot. The planner makes new random errors each time, so frequent questions average them. A real model probably repeats its errors. Use the comparisons between settings, not the success rates.

## Run the code

```
pip install numpy matplotlib
python3 nav.py    # about 5 minutes
python3 plot.py
```
