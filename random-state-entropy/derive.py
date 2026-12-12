"""Large-m expansion of the exact Hilbert-Schmidt formula (Proposition 1 of arXiv 2509.21846).
Uses psi(x) ~ ln x - 1/(2x) - 1/(12x^2), which is accurate enough for the 1/m and 1/m^2 terms."""
import sympy as sp

c1, e = sp.symbols("c1 epsilon", positive=True)                 # e = 1/m
c2 = 1 + sp.symbols("d", positive=True)                            # c2 > 1 explicitly

def psi_as(x):
    return sp.log(x) - 1 / (2 * x) - 1 / (12 * x ** 2)

def expand(E):
    ser = sp.series(sp.expand_log(E, force=True), e, 0, 3).removeO()
    return [sp.simplify(ser.subs(e, 0)), sp.simplify(ser.coeff(e, 1)), sp.simplify(ser.coeff(e, 2))]

m = 1 / e
# n2 > m: a2 = (c2 - 1) m grows with m
n1, n2, a2 = c1 * m, c2 * m, (c2 - 1) * m
E = psi_as(m * n2) - psi_as(m * n1 + 1) + psi_as(n1) - (n2 * psi_as(n2) - a2 * psi_as(a2)) / m + (m + 2 * n1 + 1) / (2 * n1)
print("c2 > 1:  limit, 1/m, 1/m^2 coefficients:", expand(E))
# n2 = m: a2 psi(a2) is replaced by its limit -1
n2 = m
E = psi_as(m * n2) - psi_as(m * n1 + 1) + psi_as(n1) - (n2 * psi_as(n2) + 1) / m + (m + 2 * n1 + 1) / (2 * n1)
print("c2 = 1:  limit, 1/m, 1/m^2 coefficients:", expand(E))
