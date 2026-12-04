"""Regression checks for fixed-matrix LP reuse and primal feasibility batching."""
import itertools

import numpy
import pytest

from src.ppopt.mplp_program import MPLP_Program
from src.ppopt.mpqp_program import MPQP_Program
from src.ppopt.solver import Solver
from src.ppopt.mp_solvers import mpqp_combinatorial as serial
from src.ppopt.mp_solvers import mpqp_parrallel_combinatorial as parallel
from src.ppopt.mp_solvers import mpqp_parallel_combinatorial_exp as experimental
from src.ppopt.solver_interface.gurobi_solver_interface import solve_lp_batch_gurobi, solve_lp_gurobi


@pytest.mark.parametrize("get_duals", [True, False])
def test_lp_batch_resets_equalities_after_infeasible_members(get_duals):
    A = numpy.vstack((numpy.eye(2), -numpy.eye(2)))
    b = numpy.array([[1.], [1.], [0.], [0.]])
    c = numpy.array([[1.], [2.]])
    sets = [[], [0], [0, 2], [1], [-1], [0, 0], [], [2, 3]]
    actual = solve_lp_batch_gurobi(c, A, b, sets, get_duals=get_duals)
    expected = [solve_lp_gurobi(c, A, b, ids, get_duals=get_duals) for ids in sets]
    for result, reference in zip(actual, expected):
        assert (result is None) == (reference is None)
        if reference is not None:
            numpy.testing.assert_allclose(result.sol, reference.sol, atol=1e-9)
            numpy.testing.assert_allclose(result.slack, reference.slack, atol=1e-9)
            assert result.obj == pytest.approx(reference.obj)
            if get_duals:
                numpy.testing.assert_allclose(result.dual, reference.dual, atol=1e-9)
            else:
                assert result.dual is None


def test_solver_batch_preserves_custom_scalar_override():
    calls = []

    class CustomSolver(Solver):
        def solve_lp(self, c, A, b, equality_constraints=None, verbose=False, get_duals=True):
            calls.append((equality_constraints, verbose, get_duals))
            return tuple(equality_constraints)

    solver = CustomSolver()
    assert solver.solve_lp_batch(None, None, None, [[], [1], [0]], True, False) == [(), (1,), (0,)]
    assert calls == [([], True, False), ([1], True, False), ([0], True, False)]


def box_program(linear=False, equality=False):
    A = numpy.vstack((numpy.eye(2), -numpy.eye(2), numpy.eye(2)))
    box = numpy.vstack((numpy.eye(2), -numpy.eye(2)))
    args = (A, numpy.ones((6, 1)), numpy.zeros((2, 1)), -numpy.eye(2))
    kwargs = dict(F=numpy.zeros((6, 2)), equality_indices=[0] if equality else [], post_process=False)
    if linear:
        program = MPLP_Program(*args, box, 2*numpy.ones((4, 1)), **kwargs)
    else:
        program = MPQP_Program(*args, numpy.eye(2), box, 2*numpy.ones((4, 1)), **kwargs)
    program.solver.solvers['lp'] = 'gurobi'
    return program


@pytest.mark.parametrize("linear,equality", itertools.product((False, True), repeat=2))
def test_primal_batch_preserves_feasible_order_and_infeasible_subsets(linear, equality):
    program = box_program(linear, equality)
    prefix = program.equality_indices
    supports = [prefix + list(ids) for k in range(4-len(prefix))
                for ids in itertools.combinations(range(len(prefix), 6), k)]
    feasible = [s for s in supports if program.check_feasibility(s)]
    reference = serial.CombinationTester()
    for support in supports:
        if not program.check_feasibility(support):
            reference.add_combo(support)
    actual = serial.CombinationTester()
    assert serial.check_child_feasibility(program, supports, actual) == feasible
    assert actual.combos == reference.combos


@pytest.mark.parametrize("gen_children", [False, True])
def test_parallel_batch_preserves_worker_outputs_and_pruning_snapshot(gen_children):
    program = box_program()
    supports = [[]] + [[i] for i in range(6)] + [list(ids) for ids in itertools.combinations(range(6), 2)]
    checker = serial.CombinationTester()
    checker.add_combo([0, 4])
    before = checker.combos.copy()
    expected = [parallel.full_process(program, support, checker, gen_children) for support in supports]
    actual = parallel.full_process_batch(program, supports, checker, gen_children)
    assert checker.combos == before
    for (region, pruned, children), (reference, ref_pruned, ref_children) in zip(actual, expected):
        assert pruned == ref_pruned and children == ref_children
        assert (region is None) == (reference is None)
        if reference is not None:
            for field in ('A', 'b', 'C', 'd', 'E', 'f'):
                numpy.testing.assert_allclose(getattr(region, field), getattr(reference, field), atol=1e-9)
            for field in ('active_set', 'omega_set', 'lambda_set', 'regular_set'):
                assert getattr(region, field) == getattr(reference, field)


@pytest.mark.parametrize("parent", [[], [0], [1], [0, 1]])
def test_experimental_batch_matches_custom_scalar_path(parent):
    program = box_program()
    actual_children, actual_regions = experimental.full_process(program, parent)
    # Storing the original bound hook on the instance selects the scalar path
    # without changing any feasibility decisions.
    program.check_feasibility = program.check_feasibility
    expected_children, expected_regions = experimental.full_process(program, parent)
    assert actual_children == expected_children
    assert len(actual_regions) == len(expected_regions)
    for actual, expected in zip(actual_regions, expected_regions):
        for field in ('A', 'b', 'C', 'd', 'E', 'f'):
            numpy.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=1e-9)
        assert actual.active_set == expected.active_set
