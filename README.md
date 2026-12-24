# simplex-method-lp

The simplex method - built entirely from scratch - maximizes
`c . x` subject to `A x <= b`, `x >= 0`, by walking from vertex to
vertex of the feasible region along a tableau representation,
always moving to a neighboring vertex that improves the objective
until none does.

## Decisions worth knowing

- **The tableau and what a pivot does**: one row per constraint
  (each starting as an equality via a slack variable), plus a
  negated-objective row so "all entries non-negative" is the
  stopping condition. A pivot divides its row by the pivot entry,
  then subtracts the right multiple of that row from every other
  row (objective included) to zero out the pivot column elsewhere
  - exactly the step that moves to an adjacent, better vertex.
- **Dantzig's rule and the minimum-ratio test**: the entering
  column is the most negative entry in the objective row (fastest
  per-unit improvement); the leaving row is found by the smallest
  ratio of right-hand side to entering-column entry, among rows
  with a positive entry there - the row whose basic variable would
  be the first to go negative as the entering variable increases.

## Usage

```python
from simplex_method_lp import solve_simplex

# maximize 40*tables + 30*chairs
# s.t. 2*tables + chairs <= 100 (labor), tables + 2*chairs <= 80 (wood)
value, solution = solve_simplex([40, 30], [[2, 1], [1, 2]], [100, 80])
# value == 2200.0, solution == [40.0, 20.0]
```

## Tests

`pytest` (8 tests, including two classic textbook problems with
known optimal solutions) plus an end-to-end demo: a resource-
allocation scenario and a three-variable problem checked for
constraint satisfaction.

- `test_many_random_two_variable_problems_match_vertex_enumeration`
  is the strongest available correctness check - on 2-variable
  problems, where brute-force vertex enumeration (intersecting
  every pair of constraint lines, keeping feasible points) is a
  reliable ground truth since an LP optimum always sits at a
  vertex, the tableau's result is checked against it across many
  random problems.

## Known limitations

- Requires `b >= 0` so the all-slack start is itself feasible -
  this implementation has no two-phase method or artificial
  variables for problems that don't start feasible, and raises
  `ValueError` on a negative entry instead.
- Maximization with `<=` constraints only; minimization or `>=`/`=`
  constraints must be converted by the caller (negate `c` for
  minimization, negate a `>=` row for `<=`) before calling.
