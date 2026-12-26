# Convergence rate of the average relative entropy

[Lu Wei](https://arxiv.org/abs/2509.21846) gives exact formulas for the average relative entropy between two random quantum states, and the limits for large states. The paper says that convergence is fast. I calculated the rate.

I compared the exact formula with random samples at five small sizes. Each result agreed within two standard errors. I then expanded the formula for large dimension m and compared it with exact values up to m = 4,096. In the formulas, c₁ = n₁/m and c₂ = n₂/m, where n₁ and n₂ are the environment sizes.

## The rate depends on c₂

If c₂ > 1, there is no 1/m term, and the difference from the limit decreases as 1/m²:

E[D] = limit + A₂/m² + O(1/m⁴), where A₂ = −5/(12c₂) − 1/(12(c₂ − 1)) − 1/(2c₁) − 1/(12c₁²)

If c₂ = 1, convergence is slower:

E[D] = limit − 1/(2m) − (5c₁² + 6c₁ + 1)/(12c₁²m²) + O(1/m⁴)

If all the sizes are equal, this formula is exact: E[D] = 3/2 − 1/(2m) − 1/m².

| c₁, c₂ | Gap at m = 32 | Left after the correction |
|---|---|---|
| 1, 1 | −1.7 × 10⁻² | 0 |
| 2, 1 | −1.6 × 10⁻² | −6.7 × 10⁻⁸ |
| 1, 1.5 | −1.0 × 10⁻³ | 1.1 × 10⁻⁷ |
| 2, 2 | −5.5 × 10⁻⁴ | 7.4 × 10⁻⁹ |
| 1, 4 | −7.0 × 10⁻⁴ | 8.3 × 10⁻⁸ |

If n₂ = m, one term in the exact formula becomes 0 times infinity. Use −1 for that term in code.

![Convergence](results/convergence.png)

I examined only the Hilbert-Schmidt case (Proposition 1 and Corollary 1). I derived the expansion from the exact formula and did a numerical check. I did not write a formal proof of the error terms.

## Run the code

```
pip install numpy mpmath matplotlib sympy
python derive.py   # the large-m expansion
python sim.py      # Monte Carlo check and convergence
```

The run takes approximately 3 minutes on a laptop. The output goes to `results/`.
