# How fast does the average relative entropy of random states reach its limit?

Builds on Lu Wei, *Average relative entropy of random states* (J. Phys. A, 2026; arXiv 2509.21846), which derives exact formulas for the average relative entropy E[D(ρ‖σ)] between two independent random density matrices of dimension m, and their limits as m and n grow with c = n/m fixed. The paper checks its formulas against simulation and notes that the averages approach their limits quickly. My question: exactly how quickly, and does the leading correction term describe the gap?

I worked with the Hilbert-Schmidt case (Proposition 1 and Corollary 1). ρ and σ are built from m × n₁ and m × n₂ complex Gaussian matrices, c₁ = n₁/m and c₂ = n₂/m.

## What I did

1. **Checked the exact formula by Monte Carlo** at five small sizes (40,000 samples each). One detail: when n₂ = m, the term α₂ψ(α₂) in the formula has α₂ = 0 and must be read as its limit, −1.
2. **Expanded the exact formula for large m** using the asymptotic series of the digamma function (with SymPy).
3. **Compared the expansion with the exact formula** evaluated with mpmath up to m = 4,096.

## Results

**Monte Carlo check:**

| m, n₁, n₂ | Monte Carlo | Exact formula |
|---|---|---|
| 2, 2, 2 | 1.0009 ± 0.0042 | 1.0000 |
| 3, 4, 5 | 0.6752 ± 0.0017 | 0.6761 |
| 4, 6, 4 | 1.1548 ± 0.0024 | 1.1589 |
| 5, 5, 8 | 0.8719 ± 0.0012 | 0.8723 |
| 6, 12, 6 | 1.1464 ± 0.0017 | 1.1475 |

All within two standard errors.

**Large-m expansion** (my derivation from the exact formula):

- **When n₂ > m (c₂ > 1),** there is no 1/m term:
  E[D] = limit + A₂/m² + O(1/m⁴), with
  A₂ = −5/(12c₂) − 1/(12(c₂ − 1)) − 1/(2c₁) − 1/(12c₁²).
- **When n₂ = m (c₂ = 1),** the correction is first order:
  E[D] = limit − 1/(2m) − (5c₁² + 6c₁ + 1)/(12c₁²m²) + O(1/m⁴).
  For c₁ = c₂ = 1 the formula reduces exactly to E[D] = 3/2 − 1/(2m) − 1/m².

![Convergence](results/convergence.png)

| c₁, c₂ | Gap to the limit at m = 32 | Gap at m = 2,048 | Left after the correction terms, m = 32 |
|---|---|---|---|
| 1, 1 | −1.7 × 10⁻² | −2.4 × 10⁻⁴ | 0 (exact) |
| 2, 1 | −1.6 × 10⁻² | −2.4 × 10⁻⁴ | −6.7 × 10⁻⁸ |
| 1, 1.5 | −1.0 × 10⁻³ | −2.5 × 10⁻⁷ | 1.1 × 10⁻⁷ |
| 2, 2 | −5.5 × 10⁻⁴ | −1.3 × 10⁻⁷ | 7.4 × 10⁻⁹ |
| 1, 4 | −7.0 × 10⁻⁴ | −1.7 × 10⁻⁷ | 8.3 × 10⁻⁸ |

What I took from it:

1. **When σ's environment is larger than its system (n₂ > m), the average reaches its limit fast,** with a gap that shrinks like 1/m², not 1/m. At m = 32 it is about 10⁻³ or smaller in the cases I tested.
2. **When n₂ = m, convergence is an order slower,** with a gap of about −1/(2m). At m = 32 that gap is about 15 to 30 times larger than in the n₂ > m cases.
3. **The two correction terms describe the gap almost exactly.** What remains after them shrinks like 1/m⁴ in every case tested (the 1/m³ terms cancel), so even at m = 4 the corrected formula is within about 10⁻³ of the exact value.
4. **The coefficient A₂ grows without bound as c₂ approaches 1,** through its 1/(12(c₂ − 1)) term. That signals the fixed-ratio expansion breaking down near n₂ = m rather than proving how the two regimes connect; holding n₂ − m fixed as m grows would be the way to study the crossover. For c₂ just above 1, the limit is a poor guide until m is large.

The questions this leaves, and the ones I would most like to work on: do the Bures-Hall and mixed-ensemble averages show the same switch between 1/m and 1/m² convergence at n = m, and does the variance of the relative entropy follow a similar pattern?

## Limits

- Hilbert-Schmidt case only. I started on a Bures-Hall sampler but could not yet match its parameterization to the paper's, so I left it out.
- The expansion is my own; it agrees with the exact formula numerically, but I have not seen it written in the paper.

## How to run

```
pip install numpy mpmath matplotlib sympy
python derive.py   # the large-m expansion
python sim.py      # Monte Carlo check and convergence
```

About 3 minutes on a laptop. Outputs go to `results/`.

## Credit

Built with AI assistance. I chose the question, reviewed the code, and checked the results.
