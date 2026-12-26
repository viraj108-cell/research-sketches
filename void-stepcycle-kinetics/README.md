# Reaction probabilities in void step-cycle systems

Luchsinger, Massie, Schweller, Tomai and Wylie (LNCS 2025) study chemical systems where each reaction only removes molecules. They prove that these systems can simulate all chemical reaction networks and get to the same end states. I tested if the simulation also keeps the same probabilities. The paper does not claim this, so the result is not an error in the paper.

I modeled each ten-step cycle by its result and did not write each reaction. The paper does not use rates, so I gave all the selection reactions the same rate.

## The probabilities change

In usual chemistry, a reaction with more molecules occurs more frequently. In the simulation, all possible reactions have equal probability.

This has no effect when the answer does not depend on the order. A network that calculates a maximum was correct in all 300 runs.

It has a large effect on approximate majority, where the species that starts with more molecules must win. The table shows how frequently that species wins when it starts at 60%.

| Molecules | 20 | 50 | 100 | 200 |
|---|---|---|---|---|
| Normal chemistry | 82% | 92% | 98% | 99.8% |
| Simulation | 66% | 66% | 66% | 66% |

In usual chemistry, the larger species gets an advantage from its quantity. With equal probabilities, there is no such advantage, and more molecules do not help.

## The simulation is slower

At 200 molecules, it used approximately 10,800 reactions, and usual chemistry used 530. The cycles are not the cause, because each reaction uses only 1.02 to 1.23 of them. Without the advantage, the system moves at random.

![results](results/kinetics.png)

I did not build each reaction of the paper. I tried two small networks and examined all the end states only for very small inputs.

## Run the code

```
pip install numpy scipy matplotlib
python3 crn.py    # about 20 minutes
python3 plot.py
```
