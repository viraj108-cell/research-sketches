# Slow robot navigator: is delay or update rate worse?

Chen Yuan Wang's master's thesis (UTRGV, 2026) and a paper with the same title (Wang et al., ICMLA 2026) use a vision-language model to steer a robot dog. Models like that are slow. I wanted to separate two problems: answers that arrive late, and answers that don't come often.

There's no robot dog and no vision model here. It's a 2D robot in a room with obstacles, and a noisy planner plays the navigator. I've only read the thesis abstract, so the authors may have measured some of this already.

## What I found

Delay is worse. With no delay and one question a second, the robot reached the goal 64% of the time. Adding 1 second of delay dropped that to 39%. Asking every 2 seconds instead dropped it to 46%. With 3 seconds of delay it never made it.

When the commands were equally old on average, frequent late answers beat rare fresh ones:

| Average age | Frequent but late | Rare but fresh |
|---|---|---|
| 1 s | 52% | 46% |
| 1.5 s | 39% | 20% |
| 2.5 s | 13% | 3% |

Planning ahead helps a lot. If the navigator plans from where the robot will be when the answer arrives, success with 2 seconds of delay goes from 13% to 61%.

Long delays also made the robot stop in the wrong place sometimes, but most failures were crashes.

![results](results/latency.png)

## Limits

The robot always knows exactly where it is, which makes planning ahead look better than it would on real legs. The planner's mistakes are random each time, so asking often averages them out. A real model probably repeats its mistakes. Only the comparisons mean much, not the success rates themselves.

## Run it

```
pip install numpy matplotlib
python3 nav.py    # about 5 minutes
python3 plot.py
```
