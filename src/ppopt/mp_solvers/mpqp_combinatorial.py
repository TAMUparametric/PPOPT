from typing import List
from types import MethodType

import numpy

from ..mplp_program import MPLP_Program
from ..mpqp_program import MPQP_Program
from ..solution import Solution
from ..solver import Solver
from ..utils.constraint_utilities import is_full_rank
from ..utils.general_utils import ppopt_block
from ..utils.mpqp_utils import gen_cr_from_active_set
from .solver_utils import CombinationTester, generate_children_sets


def solve(program: MPQP_Program) -> Solution:
    """
    Solves the MPQP program with a modified algorithm described in Gupta et al. 2011.
    The algorithm is described in this paper https://www.sciencedirect.com/science/article/pii/S0005109811003190

    :param program: MPQP to be solved
    :return: the solution of the MPQP
    """
    murder_list = CombinationTester()

    to_check = []

    solution = Solution(program, [])

    max_depth = max(program.num_x(), program.num_t()) - len(program.equality_indices)
    # breath first to optimize the elimination

    root_node = generate_children_sets(program.equality_indices, program.num_constraints(), murder_list)

    to_check.extend(root_node)

    for i in range(max_depth):
        # if there are no other active sets to check break out of loop
        # print(len(to_check))

        future_sets = []
        # creates the list of feasible active sets

        # if this is a mpLP we can do a reduction on the active sets
        # this is not required but will give a perf boost
        if type(program) is MPLP_Program:
            condition = lambda child: child[-1] >= len(child) + program.num_constraints() - program.num_x()
            to_check = [child for child in to_check if not condition(child)]

        feasible_sets = check_child_feasibility(program, to_check, murder_list)

        for child_set in feasible_sets:

            # soln = check_optimality(program, equality_indices=child_set)
            # The active set is optimal try to build a critical region

            # if soln is not None:
            if program.check_optimality(child_set):
                critical_region = gen_cr_from_active_set(program, child_set)
                # Check the dimensions of the critical region
                if critical_region is not None:
                    solution.add_region(critical_region)

            # propagate sets

            if i + 1 != max_depth:
                future_sets.extend(generate_children_sets(child_set, program.num_constraints(), murder_list))

        to_check = future_sets

    if program.check_feasibility(program.equality_indices):
        if program.check_optimality(program.equality_indices):
            region = gen_cr_from_active_set(program, program.equality_indices)
            if region is not None:
                if region.is_full_dimension():
                    solution.add_region(region)

    return solution


def check_child_feasibility(program: MPQP_Program, set_list: List[List[int]], combination_checker: CombinationTester) -> \
        List[List[int]]:
    """
    Checks the feasibility of a list of active set combinations, if infeasible add to the combination checker and returns all feasible active set combinations

    :param program: An MPQP Program
    :param set_list: The list of active sets
    :param combination_checker: The combination checker that prunes
    :return: The list of all feasible active sets
    """
    if _can_batch_primal(program):
        return _check_child_feasibility_batch(program, set_list, combination_checker)

    output = []
    for child in set_list:
        if program.check_feasibility(child):
            output.append(child)
        else:
            combination_checker.add_combo(child)

    return output


def _check_child_feasibility_batch(program, set_list, combination_checker):
    """Reuse fixed-matrix primal LPs, bounding temporary solver output storage."""
    output = []
    matrix = rhs = objective = None
    for start in range(0, len(set_list), 256):
        children = set_list[start:start + 256]
        full_rank = [is_full_rank(program.A, child) for child in children]
        independent = [child for child, keep in zip(children, full_rank) if keep]
        if independent and matrix is None:
            matrix = ppopt_block([[program.A, -program.F],
                                 [numpy.zeros((program.A_t.shape[0], program.num_x())), program.A_t]])
            rhs = ppopt_block([[program.b], [program.b_t]])
            objective = numpy.zeros((program.num_x() + program.num_t(), 1))
        results = (program.solver.solve_lp_batch(objective, matrix, rhs, independent)
                   if independent else [])
        decisions = iter(results)
        for child, keep in zip(children, full_rank):
            if keep and next(decisions) is not None:
                output.append(child)
            else:
                combination_checker.add_combo(child)
        del results, decisions
    return output


def _can_batch_primal(program):
    """Keep custom program and solver hooks on their original scalar path."""
    if type(program) not in (MPQP_Program, MPLP_Program) or type(program.solver) is not Solver:
        return False
    methods = (
        (program.check_feasibility, MethodType(MPLP_Program.check_feasibility, program)),
        (program.solver.solve_lp, MethodType(Solver.solve_lp, program.solver)),
        (program.solver.solve_lp_batch, MethodType(Solver.solve_lp_batch, program.solver)),
    )
    return all(isinstance(actual, MethodType) and actual == standard
               for actual, standard in methods)
