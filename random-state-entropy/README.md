# How fast does the average relative entropy settle down?

[Lu Wei](https://arxiv.org/abs/2509.21846) found exact formulas for the average relative entropy between two random quantum states, and what they approach as the states get large. The paper says they get there quickly. I wanted to know how quickly.

I checked the exact formula with random samples at five small sizes, and it matched within two standard errors each time. Then I expanded it for large dimension m and compared that with the exact values up to m = 4,096. Here c₁ = n₁/m and c₂ = n₂/m, where n₁ and n₂ are the environment sizes.

## What I found

It depends on whether the second state's environment is bigger than the state itself.

If it is (c₂ > 1), there's no 1/m term and the gap shrinks like 1/m²:

E[D] = limit + A₂/m² + O(1/m⁴), where A₂ = −5/(12c₂) − 1/(12(c₂ − 1)) − 1/(2c₁) − 1/(12c₁²)

If they're the same size (c₂ = 1), it's slower:

E[D] = limit − 1/(2m) − (5c₁² + 6c₁ + 1)/(12c₁²m²) + O(1/m⁴)

When all the sizes are equal, this is exact: E[D] = 3/2 − 1/(2m) − 1/m².

| c₁, c₂ | Gap at m = 32 | Left after the correction |
|---|---|---|
| 1, 1 | −1.7 × 10⁻² | 0 |
| 2, 1 | −1.6 × 10⁻² | −6.7 × 10⁻⁸ |
| 1, 1.5 | −1.0 × 10⁻³ | 1.1 × 10⁻⁷ |
| 2, 2 | −5.5 × 10⁻⁴ | 7.4 × 10⁻⁹ |
| 1, 4 | −7.0 × 10⁻⁴ | 8.3 × 10⁻⁸ |

One thing to watch if you code the exact formula: when n₂ = m, one term becomes 0 times infinity and has to be read as −1.

![Convergence](results/convergence.png)

## Limits

I only did the Hilbert-Schmidt case (Proposition 1 and Corollary 1). I derived the expansion from the exact formula and checked it numerically. I haven't written a formal proof of the error terms.

## Run it

```
pip install numpy mpmath matplotlib sympy
python derive.py   # the large-m expansion
python sim.py      # Monte Carlo check and convergence
```

About 3 minutes on a laptop. Output goes to `results/`.
