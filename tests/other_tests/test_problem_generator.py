import numpy
import pytest

from src.ppopt.problem_generator import generate_mplp, generate_mpqp


def test_mplp_problem_generator():
    # check that this won't give out infeasible problems
    assert generate_mplp(2, 2, 40).feasible_theta_point() is not None


def test_mpqp_problem_generator():
    # check that this won't give out infeasible problems
    assert generate_mpqp(2, 2, 40).feasible_theta_point() is not None


@pytest.mark.parametrize("generator", [generate_mplp, generate_mpqp])
def test_problem_generator_accepts_complex_dtype_from_general_eigenvalues(monkeypatch, generator):
    original_eigvals = numpy.linalg.eigvals

    def complex_eigvals(matrix):
        return original_eigvals(matrix).astype(complex)

    # General eigvals may return complex dtype even when the spectrum is real.
    monkeypatch.setattr(numpy.linalg, 'eigvals', complex_eigvals)
    program = generator(2, 2, 40, seed=42)
    assert numpy.isrealobj(program.A)
    assert numpy.isrealobj(program.F)
    assert numpy.isrealobj(program.b_t)
    assert program.feasible_theta_point() is not None
