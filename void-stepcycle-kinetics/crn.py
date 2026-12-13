"""Does a void step-cycle simulation of a CRN keep the original's probabilities, or only its reachable
outcomes? And how many passes does each simulated reaction cost?

Builds on Luchsinger, Massie, Schweller, Tomai, Wylie, "Polynomial Simulations of CRN Models with
Trimolecular Void Step-Cycle CRNs" (LNCS 2025). Their Theorem 1 simulates any CRN with a step-cycle CRN
whose rules are all void rules of size at most (3, 1). One cycle of ten steps makes one attempt:
  step 0      a single selector G is added; G + G_i + g_i -> (nothing) picks a rule gamma_i (one token
              pair per rule)
  steps 1-4   markers test whether gamma_i's reactants are present (applicable or not)
  step 5      if applicable, its reactants are consumed and products added; otherwise reactants restored
  steps 6-9   clean-up; a rule that failed is kept from being picked again until some rule succeeds,
              then everything resets for the next cycle.
The paper's results are about reachability (which configurations can be reached), with nondeterministic
choice. Its full proofs are deferred to a longer version, so I model the construction at the level of
these ten-step cycles, not its individual void rules.

Question. If the same construction ran under stochastic kinetics with equal rate constants, G meets
each untried (G_i, g_i) pair at the same rate, since every one of them has count 1. So the simulated
rule is chosen uniformly among the rules still untried, and the first applicable rule found is uniform
among the applicable rules, whatever the species counts. The original CRN under mass action instead
picks a rule in proportion to its propensity (for X + Y, the product of the counts). This script checks:
  1. that the cycle-level model reaches exactly the same terminal outputs as the original CRN (BFS on
     small inputs), for two CRNs: max(x1, x2), which computes its answer under any fair order, and
     approximate majority, a probabilistic protocol;
  2. the outcome probabilities under mass action vs the step-cycle model;
  3. cycles per simulated reaction and total steps, against the uniform-selection formula
     (|G| + 1) / (k + 1) for k applicable rules out of |G|.
"""
import json, os, sys
from collections import Counter, deque
from math import comb
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
STEPS_PER_CYCLE = 10

def R(reac, prod):
    return (Counter(reac.split()), Counter(prod.split()) if prod else Counter())

CRNS = {
    # Y ends at max(x1, x2) under every fair execution (a stable computation)
    "max": [R("X1", "Z1 Y"), R("X2", "Z2 Y"), R("Z1 Z2", "K"), R("K Y", "")],
    # three-state approximate majority (Angluin, Aspnes, Eisenstat 2008): X wins with high probability
    # under mass action when it starts with a clear majority
    "majority": [R("X Y", "X B"), R("X Y", "Y B"), R("X B", "X X"), R("Y B", "Y Y")],
}

def applicable(c, rule):
    return all(c.get(s, 0) >= m for s, m in rule[0].items())

def apply(c, rule):
    c = dict(c)
    for s, m in rule[0].items():
        c[s] -= m
    for s, m in rule[1].items():
        c[s] = c.get(s, 0) + m
    return c

def propensity(c, rule):
    p = 1
    for s, m in rule[0].items():
        p *= comb(c.get(s, 0), m)
    return p

def key(c):
    return tuple(sorted((s, v) for s, v in c.items() if v))

def terminal_outputs(rules, c0):
    """All terminal configurations the CRN can reach (exhaustive search)."""
    seen, q, term = {key(c0)}, deque([c0]), set()
    while q:
        c = q.popleft()
        nxt = [apply(c, r) for r in rules if applicable(c, r)]
        if not nxt:
            term.add(key(c))
        for d in nxt:
            if key(d) not in seen:
                seen.add(key(d)); q.append(d)
    return term

def stepcycle_terminal_outputs(rules, c0):
    """Exhaustive search over the cycle-level model: state = (configuration, set of blocked rules)."""
    start = (key(c0), frozenset())
    seen, q, term = {start}, deque([(c0, frozenset())]), set()
    while q:
        c, blocked = q.popleft()
        free = [i for i in range(len(rules)) if i not in blocked]
        if not free:                                   # every rule tried and failed: terminal
            term.add(key(c)); continue
        for i in free:                                 # G may pick any untried rule
            if applicable(c, rules[i]):
                d, b = apply(c, rules[i]), frozenset()
            else:
                d, b = c, blocked | {i}
            if (key(d), b) not in seen:
                seen.add((key(d), b)); q.append((d, b))
    return term

def run_mass_action(rules, c0, rng):
    c, n = dict(c0), 0
    while True:
        p = np.array([propensity(c, r) for r in rules], float)
        if p.sum() == 0:
            return c, n
        c = apply(c, rules[rng.choice(len(rules), p=p / p.sum())]); n += 1

def run_stepcycle(rules, c0, rng):
    """Cycle-level model with equal-rate selection among untried rules."""
    c, blocked, cycles, fired, per = dict(c0), set(), 0, 0, []
    since = 0
    while True:
        free = [i for i in range(len(rules)) if i not in blocked]
        if not free:
            return c, fired, cycles, per
        i = free[rng.integers(len(free))]
        cycles += 1; since += 1
        if applicable(c, rules[i]):
            k = sum(applicable(c, r) for r in rules)
            per.append((k, since))
            c = apply(c, rules[i]); blocked = set(); fired += 1; since = 0
        else:
            blocked.add(i)

if __name__ == "__main__":
    res = {}
    rng = np.random.default_rng(0)
    # 1. same terminal outputs
    checks = []
    for x1 in range(0, 5):
        for x2 in range(0, 5):
            c0 = {"X1": x1, "X2": x2}
            a, b = terminal_outputs(CRNS["max"], c0), stepcycle_terminal_outputs(CRNS["max"], c0)
            ys = {dict(t).get("Y", 0) for t in a}
            checks.append(dict(crn="max", x1=x1, x2=x2, same=a == b, outputs_Y=sorted(ys), correct=ys == {max(x1, x2)}))
    for x in range(0, 5):
        for y in range(0, 5):
            c0 = {"X": x, "Y": y}
            a, b = terminal_outputs(CRNS["majority"], c0), stepcycle_terminal_outputs(CRNS["majority"], c0)
            checks.append(dict(crn="majority", x=x, y=y, same=a == b, n_terminal=len(a)))
    res["reachability"] = checks
    print("terminal sets identical in", sum(c["same"] for c in checks), "of", len(checks), "inputs;",
          "max correct in", sum(c.get("correct", False) for c in checks if c["crn"] == "max"), "of 25", flush=True)
    # 2. max under both kinetics: answer is always max(x1, x2)
    mx = []
    for _ in range(300):
        x1, x2 = int(rng.integers(0, 40)), int(rng.integers(0, 40))
        a, _ = run_mass_action(CRNS["max"], {"X1": x1, "X2": x2}, rng)
        b, *_ = run_stepcycle(CRNS["max"], {"X1": x1, "X2": x2}, rng)
        mx.append(a.get("Y", 0) == max(x1, x2) and b.get("Y", 0) == max(x1, x2))
    res["max_always_correct"] = bool(all(mx))
    print("max correct under both kinetics in", sum(mx), "of", len(mx), flush=True)
    # 3. majority: probability the initial majority wins, and cost
    maj, cost = {}, {}
    for n in [20, 50, 100, 200]:
        for frac in [0.55, 0.6, 0.7]:
            x = int(round(frac * n)); y = n - x
            wins_ma, wins_sc, cyc, fired, fired_ma = [], [], [], [], []
            per_k = {}
            trials = 2000 if n <= 100 else 800
            for _ in range(trials):
                a, nm = run_mass_action(CRNS["majority"], {"X": x, "Y": y}, rng)
                wins_ma.append(a.get("X", 0) == n); fired_ma.append(nm)
                b, f, cy, per = run_stepcycle(CRNS["majority"], {"X": x, "Y": y}, rng)
                wins_sc.append(b.get("X", 0) == n); cyc.append(cy); fired.append(f)
                for k, s in per:
                    per_k.setdefault(k, []).append(s)
            maj[f"{n}|{frac}"] = dict(mass_action=float(np.mean(wins_ma)), stepcycle=float(np.mean(wins_sc)), trials=trials)
            cost[f"{n}|{frac}"] = dict(reactions_mass_action=float(np.mean(fired_ma)), reactions=float(np.mean(fired)), cycles=float(np.mean(cyc)),
                                       cycles_per_reaction=float(np.sum(cyc) / np.sum(fired)), steps=float(STEPS_PER_CYCLE * np.mean(cyc)),
                                       by_k={k: dict(mean=float(np.mean(v)), formula=(4 + 1) / (k + 1), count=len(v)) for k, v in sorted(per_k.items())})
            print(n, frac, maj[f"{n}|{frac}"], {kk: round(vv, 2) for kk, vv in cost[f"{n}|{frac}"].items() if kk != "by_k"}, flush=True)
    res["majority"] = maj; res["cost"] = cost
    # exact winning probabilities by solving the absorbing chain over (x, y, b) with x + y + b = n,
    # for mass action (propensity-weighted) and for uniform choice among applicable rules
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    def exact_win(n, x0, mode):
        states = [(x, y, n - x - y) for x in range(n + 1) for y in range(n + 1 - x)]
        idx = {s_: k for k, s_ in enumerate(states)}
        A = lil_matrix((len(states), len(states))); rhs = np.zeros(len(states))
        for (x, y, b), k in idx.items():
            c = {"X": x, "Y": y, "B": b}
            app = [r for r in CRNS["majority"] if applicable(c, r)]
            A[k, k] = 1.0
            if not app:
                rhs[k] = 1.0 if (y == 0 and b == 0 and x > 0) else 0.0
                continue
            w = np.array([propensity(c, r) for r in app], float) if mode == "mass" else np.ones(len(app))
            w /= w.sum()
            for r, p in zip(app, w):
                d = apply(c, r)
                A[k, idx[(d["X"], d["Y"], d.get("B", 0))]] -= p
        v = spsolve(A.tocsr(), rhs)
        return float(v[idx[(x0, n - x0, 0)]])
    ex = {}
    for n in [20, 50, 100, 200]:
        for f in [0.55, 0.6, 0.7]:
            x0 = int(round(f * n))
            ex[f"{n}|{f}"] = dict(mass_action=exact_win(n, x0, "mass"), uniform=exact_win(n, x0, "uniform"))
            print("exact", n, f, {k: round(v, 4) for k, v in ex[f"{n}|{f}"].items()}, flush=True)
    res["exact"] = ex
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
