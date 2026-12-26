# Same outcomes, different odds in simulated chemistry

Luchsinger, Massie, Schweller, Tomai and Wylie (LNCS 2025) show that a very limited kind of chemical system, one whose reactions only remove molecules, can simulate any chemical reaction network. They prove it can reach the same end states. I asked whether it also keeps the same probabilities. The paper never claims it does, so this isn't a flaw in it.

I modeled each ten-step cycle by its result instead of coding every reaction. I also assumed all the selection reactions run at the same rate, since the paper doesn't use rates.

## What I found

It doesn't keep the odds. In normal chemistry, reactions with more molecules happen more often. In the simulation, every possible reaction is equally likely.

That's fine when the answer doesn't depend on order. A network that computes a maximum was right in all 300 runs.

It's bad for approximate majority, where whichever species starts ahead should win. These are its chances when it starts at 60%:

| Molecules | 20 | 50 | 100 | 200 |
|---|---|---|---|---|
| Normal chemistry | 82% | 92% | 98% | 99.8% |
| Simulation | 66% | 66% | 66% | 66% |

Normally the leader pulls ahead because there's more of it. With equal odds that pull is gone, and adding molecules doesn't help.

It's also slower. At 200 molecules it took about 10,800 reactions to finish, against 530. The cycles aren't the problem, at 1.02 to 1.23 per reaction. The system just wanders.

![results](results/kinetics.png)

## Limits

I haven't built the paper's reactions one by one. I tried two small networks and only checked every end state for very small inputs.

## Run it

```
pip install numpy scipy matplotlib
python3 crn.py    # about 20 minutes
python3 plot.py
```
