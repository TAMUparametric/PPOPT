import time
from random import shuffle
from typing import List, Optional, Set, Tuple

# noinspection PyProtectedMember
from pathos.multiprocessing import ProcessingPool as Pool

from ..critical_region import CriticalRegion
from ..mplp_program import MPLP_Program
from ..mpqp_program import MPQP_Program
from ..solution import Solution
from ..utils.general_utils import num_cpu_cores
from ..utils.mpqp_utils import gen_cr_from_active_set
from .solver_utils import CombinationTester, generate_children_sets
from .mpqp_combinatorial import _can_batch_primal, check_child_feasibility


def full_process(program: MPQP_Program, active_set: List[int], murder_list, gen_children, _primal_feasible=None) -> Tuple[Optional[CriticalRegion], Set[Tuple[int,...]], List[List[int]]]:
    """

    This is the fundamental building block of the parallel combinatorial algorithm, here we branch off of a known feasible active set combination\\
    and then


    :param program: A multiparametric program
    :param active_set: the active set combination that we are expanding on
    :param murder_list: the list containing all previously found
    :param gen_children: A boolean flag, that determines if we should generate the children subsets
    :return: a list of the following form [Optional[CriticalRegion], pruned active set combination,Possibly Feasible Active set combinations]
    """
    t_set: Tuple[int, ...] = tuple(active_set)

    candidate_cr: Optional[CriticalRegion] = None
    pruned_active_sets: Set[Tuple[int,...]] = set()
    child_active_sets: List[List[int]] = []

    is_feasible_ = (program.check_feasibility(active_set) if _primal_feasible is None
                    else _primal_feasible)

    if not is_feasible_:
        pruned_active_sets.add(t_set)
        return candidate_cr, pruned_active_sets, child_active_sets

    is_optimal_ = program.check_optimality(active_set)  # is_optimal(program, equality_indices)

    if not is_optimal_:
        if gen_children:
            child_active_sets = generate_children_sets(active_set, program.num_constraints(), murder_list)

            # filter children
            if type(program) is MPLP_Program:
                condition = lambda child: child[-1] >= len(child) + program.num_constraints() - program.num_x()
                child_active_sets = [child for child in child_active_sets if not condition(child)]

        return candidate_cr, pruned_active_sets, child_active_sets

    candidate_cr = gen_cr_from_active_set(program, active_set)

    if candidate_cr is None:
        pruned_active_sets.add(t_set)
        return candidate_cr, pruned_active_sets, child_active_sets

    if gen_children:
        child_active_sets = generate_children_sets(active_set, program.num_constraints(), murder_list)

    return candidate_cr, pruned_active_sets, child_active_sets


def solve(program: MPQP_Program, num_cores=-1) -> Solution:
    """
    Solves the MPQP program with a modified algorithm described in Gupta et al. 2011

    This is the parallel version of the combinatorial.

    url: https://www.sciencedirect.com/science/article/pii/S0005109811003190

    :param num_cores: Sets the number of cores that are allocated to run this algorithm
    :param program: MPQP to be solved
    :return: the solution of the MPQP
    """
    # thread pool that we will be using
    start = time.time()

    if num_cores == -1:
        num_cores = num_cpu_cores()

    print(f'Spawned threads across {num_cores}')

    pool = Pool(num_cores)

    murder_list = CombinationTester()

    to_check = []

    solution = Solution(program, [])

    max_depth = max(program.num_x(), program.num_t()) - len(program.equality_indices)

    # breath first to increase efficiency of elimination
    root_node = generate_children_sets(program.equality_indices, program.num_constraints())

    to_check.extend(root_node)

    for i in range(max_depth):
        print(f'Time at depth test {i + 1}, {time.time() - start}')
        print(f'Number of active sets to be considered is {len(to_check)}')

        depth_time = time.time()

        gen_children = i + 1 != max_depth

        f = lambda chunk: full_process_batch(program, chunk, murder_list, gen_children)

        future_list = []

        shuffle(to_check)

        # Keep several tasks per worker, with a hard bound on LP batch storage.
        size = min(256, max(1, (len(to_check) + 4 * num_cores - 1) // (4 * num_cores)))
        chunks = [to_check[start:start + size] for start in range(0, len(to_check), size)]
        outputs = [output for group in pool.map(f, chunks) for output in group]

        print(f'Time to run all tasks in parallel {time.time() - depth_time}')
        depth_time = time.time()

        if i + 1 == max_depth:
            for output in outputs:
                if output[0] is not None:
                    solution.add_region(output[0])
            break

        for output in outputs:
            murder_list.add_combos(output[1])
            future_list.extend(output[2])
            if output[0] is not None:
                solution.add_region(output[0])

        print(f'Time to process all depth outputs {time.time() - depth_time}')

        to_check = future_list

        # If there are not more active sets to check we are done
        if len(to_check) == 0:
            break

    # we never actually tested the program base active set
    if program.check_feasibility(program.equality_indices):
        if program.check_optimality(program.equality_indices):
            region = gen_cr_from_active_set(program, program.equality_indices)
            if region is not None:
                solution.add_region(region)

    # pool.clear()

    return solution


def full_process_batch(program, active_sets, murder_list, gen_children):
    """Batch primal checks without changing the layer's pruning snapshot."""
    if len(active_sets) <= 1 or not _can_batch_primal(program):
        return [full_process(program, active, murder_list, gen_children) for active in active_sets]
    # Failures are returned to the parent, not merged into murder_list here.
    local_checker = CombinationTester()
    feasible = {tuple(active) for active in
                check_child_feasibility(program, active_sets, local_checker)}
    return [full_process(program, active, murder_list, gen_children,
                         _primal_feasible=tuple(active) in feasible) for active in active_sets]
