# void-stepcycle-kinetics

**Question.** A (3, 1) void step-cycle CRN can simulate any CRN with polynomial overhead, in the sense of which configurations can be reached. If the simulation instead ran under stochastic kinetics, would it also keep the original network's probabilities? And how many ten-step cycles does each simulated reaction cost?

**Paper it builds on.** Luchsinger, Massie, Schweller, Tomai, Wylie, "Polynomial Simulations of CRN Models with Trimolecular Void Step-Cycle CRNs" (LNCS 2025). Its Theorem 1 simulates any CRN with a step-cycle CRN whose rules are all void rules of size at most (3, 1). One ten-step cycle makes one attempt: a single selector G picks a rule through G + G_i + g_i -> (nothing), markers test whether that rule's reactants are present, the rule is applied or its reactants restored, a rule that failed is kept from being chosen again until some rule succeeds, and everything resets. The paper's simulation results concern which configurations can be reached and how many steps a simulated transition takes; they do not claim to keep mass-action probabilities, so nothing here is a flaw in them. This asks what that extra property would require.

## What I built

`crn.py` models the construction at the level of its ten-step cycles. The paper gives the full construction as a table of reaction schemas over the ten steps; I abstract each cycle into its outcome (pick a rule, apply it or restore, block or unblock) rather than implementing every reaction. In the real construction the step cycle keeps running after the last rule fails, and a termination marker stops further selections; my model simply stops there. Under stochastic kinetics with equal rate constants, G meets each untried (G_i, g_i) pair at the same rate, since each has count 1. So each cycle picks uniformly among the untried rules, and the first applicable rule found is uniform among all applicable rules, whatever the species counts. The original CRN under mass action instead picks a rule in proportion to its propensity (for X + Y, the product of the two counts).

Two test networks:

- **max:** X1 -> Z1 + Y, X2 -> Z2 + Y, Z1 + Z2 -> K, K + Y -> (nothing). Y ends at max(x1, x2) under every fair order of reactions.
- **approximate majority** (Angluin, Aspnes, Eisenstat 2008): X + Y -> X + B, X + Y -> Y + B, X + B -> 2X, Y + B -> 2Y. Under mass action, the species that starts in the majority wins with high probability.

Checks: an exhaustive search shows the cycle-level model reaches the same terminal configurations as the original CRN on all 50 small inputs tried (largely by construction of the abstraction, so this checks my code rather than the paper), and max is correct on all of them. Winning probabilities are solved numerically from the exact absorbing Markov-chain equations, for both kinds of rule choice, and match runs of the cycle-level model (800 to 2,000 per setting).

## Results

**1. A deterministic computation is unaffected.** max gave the right answer in all 300 random runs under both kinetics, as expected for a network whose answer does not depend on the order of reactions.

**2. A probabilistic computation does much worse.** With approximate majority:

| X starts at | n = 20 | n = 50 | n = 100 | n = 200 |
|---|---|---|---|---|
| 55%, mass action | 68% | 80% | 84% | 92% |
| 55%, step-cycle simulation | 58% | 60% | 58% | 58% |
| 60%, mass action | 82% | 92% | 98% | 99.8% |
| 60%, step-cycle simulation | 66% | 66% | 66% | 66% |
| 70%, mass action | 97% | 99.8% | 100% | 100% |
| 70%, step-cycle simulation | 81% | 81% | 81% | 81% |

(At n = 50, "55%" is 28 of 50 molecules, since counts are whole numbers.) Under mass action, the majority's chance of winning rises toward 1 as n grows. In the step-cycle simulation it stays nearly unchanged over the sizes tested (58%, 66% and 81%), because the choice of reaction no longer depends on how many molecules of each kind there are. The set of possible outcomes is the same; only their odds change.

The reason is visible in one line. Let D = X - Y. While X, Y and B are all present, the four rules change D by +1, -1, +1 and -1. Under mass action their rates are XY, XY, XB and YB, so the expected change per reaction is B(X - Y) / (2XY + B(X + Y)), a drift toward whichever species is ahead. Under uniform choice the expected change is 0: the drift that amplifies the majority is gone.

**3. The cycles themselves are cheap; the extra simulated reactions are not.** The average number of cycles needed to find an applicable rule matched the uniform-choice formula (|rules| + 1) / (k + 1) for k applicable rules: 2.5 cycles with one applicable rule, 1.67 with two, and 1.0 with all four. Counting also the final failed attempts that detect termination, runs used 1.02 to 1.23 cycles per simulated reaction ("steps" below are step phases, 10 per cycle, not individual reaction firings). But because the choice of reaction ignores counts, the simulated run wanders: at n = 200 with X at 60%, it took about 10,800 simulated reactions to reach consensus, against 530 for the original network under mass action, and over n = 20 to 200 the growth is consistent with roughly n^2 versus close to linear, though four sizes do not establish the asymptotic rate.

![results](results/kinetics.png)

**What I would look at next.** Whether a small change to the selection step, for example letting the selector compete with copies of the reactant species so that more abundant reactants are picked more often, could keep mass-action probabilities while staying within (3, 1) void rules. That relates to the paper's open question about simulating coarse-rate CRNs.

## Limits

- Cycle-level model: I have not implemented the paper's reaction schemas one by one, which would check that each cycle behaves as abstracted. Equal rate constants for all selection reactions are my assumption, since the paper's model has no rates.
- Two small test networks; approximate majority is one example of a protocol that relies on mass-action probabilities.
- Exhaustive reachability checks only cover small inputs (up to 4 molecules of each input species).

## Run

```
pip install numpy scipy matplotlib
python3 crn.py    # about 20 minutes
python3 plot.py
```
