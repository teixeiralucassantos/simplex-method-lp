"""Simplex method for linear programming - built from scratch -
maximizing `c . x` subject to `A x <= b`, `x >= 0`, by walking from
vertex to vertex of the feasible region along a tableau
representation, always moving to a neighboring vertex that
improves the objective until none does.

## The tableau and what a pivot does

One row per constraint holds that constraint's coefficients, one
slack variable column per constraint (so each constraint starts as
an equality `A_i . x + slack_i = b_i`), and a final objective row
holding the *negated* objective coefficients - negated so that
"all entries are non-negative" is exactly the stopping condition
for a maximization problem. A pivot on row `r`, column `e` divides
row `r` through by its entry in column `e` (making that entry 1),
then subtracts the right multiple of row `r` from every other row
(the objective row included) to zero out column `e` everywhere
else - exactly the row-reduction step that moves the current basic
feasible solution to an adjacent, better vertex.

## Choosing which column enters and which row leaves

The entering column is whichever has the most negative entry in
the objective row (Dantzig's rule) - the variable whose increase
would improve the objective fastest, per unit. The leaving row is
found by the minimum-ratio test: among rows with a positive entry
in the entering column, the one with the smallest ratio of
right-hand side to that entry, which is exactly the row whose
basic variable would be the first to hit zero as the entering
variable increases - pivoting on any other row would make that
variable negative, leaving the feasible region.
"""

from __future__ import annotations

__all__ = ["solve_simplex"]

_TOLERANCE = 1e-9


def solve_simplex(c: list, A: list, b: list) -> tuple:
    """Maximizes `c . x` subject to `A x <= b`, `x >= 0`. Requires
    every entry of `b` to be non-negative, so the all-slack basic
    solution `x = 0` is itself feasible as a starting vertex.

    Returns `(optimal_value, solution)`.
    """
    if any(bi < 0 for bi in b):
        raise ValueError("this implementation requires b >= 0 (a feasible all-slack start)")

    n = len(c)
    m = len(A)
    total_cols = n + m + 1

    tableau = []
    for i in range(m):
        row = list(A[i]) + [1.0 if j == i else 0.0 for j in range(m)] + [float(b[i])]
        tableau.append(row)
    tableau.append([-float(ci) for ci in c] + [0.0] * m + [0.0])

    while True:
        objective_row = tableau[-1]
        entering = min(range(n + m), key=lambda j: objective_row[j])
        if objective_row[entering] >= -_TOLERANCE:
            break

        leaving = None
        best_ratio = None
        for i in range(m):
            coeff = tableau[i][entering]
            if coeff > _TOLERANCE:
                ratio = tableau[i][-1] / coeff
                if best_ratio is None or ratio < best_ratio - _TOLERANCE:
                    best_ratio = ratio
                    leaving = i

        if leaving is None:
            raise ValueError("the problem is unbounded")

        pivot_value = tableau[leaving][entering]
        tableau[leaving] = [v / pivot_value for v in tableau[leaving]]
        for i in range(m + 1):
            if i == leaving:
                continue
            factor = tableau[i][entering]
            if factor != 0:
                tableau[i] = [tableau[i][j] - factor * tableau[leaving][j] for j in range(total_cols)]

    solution = [0.0] * n
    for j in range(n):
        column = [tableau[i][j] for i in range(m)]
        ones = [i for i, v in enumerate(column) if abs(v - 1) < 1e-6]
        if len(ones) == 1 and all(abs(column[i]) < 1e-6 for i in range(m) if i != ones[0]):
            solution[j] = tableau[ones[0]][-1]

    return tableau[-1][-1], solution
