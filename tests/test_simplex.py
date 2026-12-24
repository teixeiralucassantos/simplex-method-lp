import random

import pytest

from simplex_method_lp import solve_simplex


def _brute_force_2var_lp(c, A, b):
    """Vertex enumeration: intersect every pair of constraint
    lines (including the axes x=0, y=0), keep the feasible
    intersections, and return the best objective value among them
    - a reliable, independent ground truth for small 2-variable
    linear programs, since an LP optimum always sits at a vertex
    of the feasible region."""
    lines = list(A) + [[1, 0], [0, 1]]
    rhs = list(b) + [0, 0]
    best = None
    n = len(lines)
    for i in range(n):
        for j in range(i + 1, n):
            a1, b1 = lines[i]
            a2, b2 = lines[j]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-12:
                continue
            r1, r2 = rhs[i], rhs[j]
            x = (r1 * b2 - r2 * b1) / det
            y = (a1 * r2 - a2 * r1) / det
            if x < -1e-6 or y < -1e-6:
                continue
            if not all(A[k][0] * x + A[k][1] * y <= b[k] + 1e-6 for k in range(len(A))):
                continue
            value = c[0] * x + c[1] * y
            if best is None or value > best:
                best = value
    return best


class TestSolveSimplex:
    def test_rejects_a_negative_right_hand_side(self):
        with pytest.raises(ValueError):
            solve_simplex([1], [[1]], [-1])

    def test_detects_an_unbounded_problem(self):
        with pytest.raises(ValueError):
            solve_simplex([1, 0], [[0, 1]], [5])

    def test_a_single_variable_single_constraint_problem(self):
        value, sol = solve_simplex([2], [[1]], [10])
        assert value == pytest.approx(20)
        assert sol[0] == pytest.approx(10)

    def test_a_classic_two_variable_textbook_problem(self):
        # maximize 3x + 5y s.t. x<=4, 2y<=12, 3x+2y<=18
        c = [3, 5]
        A = [[1, 0], [0, 2], [3, 2]]
        b = [4, 12, 18]
        value, sol = solve_simplex(c, A, b)
        assert value == pytest.approx(36)
        assert sol[0] == pytest.approx(2)
        assert sol[1] == pytest.approx(6)

    def test_a_second_classic_textbook_problem(self):
        # maximize 5x1 + 4x2 s.t. 6x1+4x2<=24, x1+2x2<=6
        c = [5, 4]
        A = [[6, 4], [1, 2]]
        b = [24, 6]
        value, sol = solve_simplex(c, A, b)
        assert value == pytest.approx(21)
        assert sol[0] == pytest.approx(3)
        assert sol[1] == pytest.approx(1.5)

    def test_a_three_variable_problem(self):
        # maximize x+2y+3z s.t. x+y+z<=10, 2x+y<=15, z<=4
        c = [1, 2, 3]
        A = [[1, 1, 1], [2, 1, 0], [0, 0, 1]]
        b = [10, 15, 4]
        value, sol = solve_simplex(c, A, b)
        assert sum(c[i] * sol[i] for i in range(3)) == pytest.approx(value)
        assert all(sum(A[i][j] * sol[j] for j in range(3)) <= b[i] + 1e-6 for i in range(3))

    def test_the_solution_satisfies_every_constraint(self):
        c = [4, 3]
        A = [[2, 3], [1, 1], [0, 1]]
        b = [12, 5, 3]
        value, sol = solve_simplex(c, A, b)
        assert all(x >= -1e-9 for x in sol)
        assert all(sum(A[i][j] * sol[j] for j in range(2)) <= b[i] + 1e-6 for i in range(len(A)))


class TestRandomStressAgainstVertexEnumeration:
    def test_many_random_two_variable_problems_match_vertex_enumeration(self):
        """The core correctness property: on 2-variable problems,
        where brute-force vertex enumeration is a reliable ground
        truth (an LP optimum always sits at a feasible-region
        vertex), the simplex tableau's result must match it across
        many random problems - exactly what the pivoting rule and
        minimum-ratio test must guarantee."""
        rng = random.Random(0)
        checked = 0
        for _ in range(60):
            A = [[rng.uniform(0.5, 5), rng.uniform(0.5, 5)] for _ in range(rng.randint(2, 4))]
            b = [rng.uniform(5, 30) for _ in A]
            c = [rng.uniform(0.5, 10), rng.uniform(0.5, 10)]

            value, _sol = solve_simplex(c, A, b)
            expected = _brute_force_2var_lp(c, A, b)
            if expected is None:
                continue
            assert value == pytest.approx(expected, abs=1e-3)
            checked += 1

        assert checked > 30
