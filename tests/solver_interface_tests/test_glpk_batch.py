import numpy
import pytest

from src.ppopt.solver import Solver
from src.ppopt.solver_interface import glpk_solver_interface as native
from src.ppopt.solver_interface.cvxopt_interface import solve_lp_cvxopt


def box():
    return numpy.vstack((numpy.eye(3), -numpy.eye(3))), numpy.ones((6, 1))


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
@pytest.mark.parametrize("get_duals", [True, False])
def test_batch_recovers_after_infeasible_member(get_duals):
    A, b = box()
    c = numpy.array([[1.], [2.], [3.]])
    sets = [[], [0], [0, 3], [], [1], [2, 5], [2], []]
    actual = native.solve_lp_batch_glpk(c, A, b, sets, get_duals=get_duals)
    expected = [solve_lp_cvxopt(c, A, b, ids, get_duals=get_duals) for ids in sets]
    for value, reference in zip(actual, expected):
        assert (value is None) == (reference is None)
        if reference is not None:
            numpy.testing.assert_allclose(value.sol, reference.sol, atol=1e-8)
            numpy.testing.assert_allclose(value.slack, reference.slack, atol=1e-8)
            assert value.obj == pytest.approx(reference.obj)
            if get_duals:
                numpy.testing.assert_allclose(value.dual, reference.dual, atol=1e-8)
            else:
                assert value.dual is None


def test_missing_native_binding_uses_cvxopt(monkeypatch):
    A, b = box()
    monkeypatch.setattr(native, 'glp', None)
    actual = native.solve_lp_batch_glpk(None, A, b, [[], [0]])
    assert all(value is not None for value in actual)


def test_custom_scalar_solver_override_is_preserved():
    calls = []

    class CustomSolver(Solver):
        def solve_lp(self, c, A, b, equality_constraints=None, verbose=False, get_duals=True):
            calls.append(equality_constraints)
            return tuple(equality_constraints)

    solver = CustomSolver({'lp': 'glpk'})
    assert solver.solve_lp_batch(None, None, None, [[], [0]]) == [(), (0,)]
    assert calls == [[], [0]]


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
def test_workspace_disposes_on_input_error_and_owns_data():
    A, b = box()
    with native._GLPKWorkspace(None, A, b) as workspace:
        A[:] = 0
        b[:] = -10
        assert workspace.solve([]) is not None
    assert workspace.problem is None
    with pytest.raises(RuntimeError):
        workspace.solve([])
    with pytest.raises(IndexError):
        with native._GLPKWorkspace(None, *box()) as workspace:
            workspace.solve([100])
    assert workspace.problem is None


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
@pytest.mark.parametrize("failure", ["return_code", "unresolved_status"])
def test_nondecisive_status_uses_scalar_fallback(monkeypatch, failure):
    A, b = box()
    if failure == "return_code":
        monkeypatch.setattr(native.glp, 'glp_simplex', lambda *args: native.glp.GLP_EITLIM)
    else:
        monkeypatch.setattr(native.glp, 'glp_get_status', lambda *args: native.glp.GLP_UNDEF)
    values = native.solve_lp_batch_glpk(None, A, b, [[], [0]])
    assert all(value is not None for value in values)


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
def test_one_native_model_per_batch(monkeypatch):
    create = native.glp.glp_create_prob
    delete = native.glp.glp_delete_prob
    counts = [0, 0]

    def counted_create():
        counts[0] += 1
        return create()

    def counted_delete(problem):
        counts[1] += 1
        return delete(problem)

    monkeypatch.setattr(native.glp, 'glp_create_prob', counted_create)
    monkeypatch.setattr(native.glp, 'glp_delete_prob', counted_delete)
    A, b = box()
    values = native.solve_lp_batch_glpk(None, A, b, [[], [0], [0, 3], [1], []])
    assert values[2] is None and values[-1] is not None
    assert counts == [1, 1]


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
def test_invalid_basis_is_reset_once(monkeypatch):
    simplex = native.glp.glp_simplex
    calls = []

    def first_invalid(*args):
        calls.append(1)
        return native.glp.GLP_EBADB if len(calls) == 1 else simplex(*args)

    monkeypatch.setattr(native.glp, 'glp_simplex', first_invalid)
    A, b = box()
    values = native.solve_lp_batch_glpk(None, A, b, [[], [0]])
    assert all(value is not None for value in values)
    assert len(calls) == 3


@pytest.mark.skipif(native.glp is None, reason="swiglpk is optional")
def test_unusual_indices_and_full_system_keep_scalar_conventions():
    A, b = box()
    for ids in ([-1], [0, 0]):
        value = native.solve_lp_batch_glpk(None, A, b, [ids])[0]
        reference = solve_lp_cvxopt(None, A, b, ids)
        numpy.testing.assert_allclose(value.sol, reference.sol)
        numpy.testing.assert_allclose(value.dual, reference.dual)
    A, b, c = numpy.eye(2), numpy.ones((2, 1)), numpy.ones((2, 1))
    value = native.solve_lp_batch_glpk(c, A, b, [[0, 1]])[0]
    reference = solve_lp_cvxopt(c, A, b, [0, 1])
    assert value.sol.shape == reference.sol.shape
    numpy.testing.assert_allclose(value.dual, reference.dual)


def test_empty_batch_and_empty_problem():
    assert native.solve_lp_batch_glpk(None, None, None, []) == []
    assert native.solve_lp_batch_glpk(None, None, None, [[], [0]]) == [None, None]
