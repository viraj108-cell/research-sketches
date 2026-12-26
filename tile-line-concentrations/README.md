# Effect of concentration errors on DNA tile lines

[Bajaj, Fu and Schweller](https://arxiv.org/abs/2612.01022) show how to grow a line of tiles with a selected average length N from very few tile types. The method needs exact concentrations. Section 7 of the paper asks what occurs when the concentrations are not exact. I tested this on the one-pad construction.

My code gives the same 13 entries as the paper for N = 100. The average length is exactly N for values up to one billion.

## Worst-case errors

The table shows the change in average length when each concentration is wrong in the worst direction.

| Every entry within | N = 100 | N = 10,000 | N = 1,000,000 |
|---|---|---|---|
| 1% | -3.6% to +3.7% | -9.4% to +10.5% | -14% to +17% |
| 2% | -7.0% to +7.7% | -18% to +22% | -27% to +37% |
| 5% | -16% to +21% | -39% to +66% | -53% to +121% |

## Random and shared errors

Most random errors cancel. With a 1% random error, almost all systems stayed within 10% of the target. With a 5% error, 82% of them did at N = 100 and 48% at N = 1,000,000.

A shared error does not cancel. If all the tiles that extend the line are 2% short, the lines are 10.6% too long at N = 10,000.

## Variation between lines

Single lines have very different lengths, even with perfect concentrations. At N = 1,000, only 7.5% of the lines are within 10% of the target. The paper corrects this with many shorter blocks. With 64 blocks at N = 10,000, 59% of the lines are within 10%, and most random errors continue to cancel.

![results](results/concentrations.png)

I tested only the one-pad design. The worst cases have a numerical check but no proof. The concentrations stay constant here. In a laboratory, they change while the line grows.

## Run the code

```
pip install numpy scipy matplotlib
python3 tiles.py   # about 10 minutes
python3 plot.py
```
