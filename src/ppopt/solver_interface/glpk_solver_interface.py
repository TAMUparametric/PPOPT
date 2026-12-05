"""Optional fixed-matrix GLPK batches with process-local simplex reuse."""
import numpy

try:
    import swiglpk as glp
except ImportError:
    glp = None

from .cvxopt_interface import solve_lp_cvxopt
from .solver_interface_utils import SolverOutput


class _GLPKFailure(RuntimeError):
    pass


class _GLPKWorkspace:
    def __init__(self, c, A, b, verbose=False, get_duals=True):
        self.A = numpy.array(A, dtype=float, copy=True)
        self.b = numpy.array(b, dtype=float, copy=True).reshape(-1)
        if self.A.ndim != 2 or min(self.A.shape) < 1 or len(self.b) != len(self.A):
            raise ValueError("Expected a nonempty matrix and matching RHS")
        rows, columns = self.A.shape
        self.c = (numpy.zeros(columns) if c is None
                  else numpy.array(c, dtype=float, copy=True).reshape(-1))
        if len(self.c) != columns or not all(numpy.all(numpy.isfinite(v)) for v in (self.A, self.b, self.c)):
            raise ValueError("LP data must be finite and dimensionally consistent")
        self.get_duals = get_duals
        self.previous = set()
        self.problem = glp.glp_create_prob()
        try:
            glp.glp_set_obj_dir(self.problem, glp.GLP_MIN)
            glp.glp_add_rows(self.problem, rows)
            glp.glp_add_cols(self.problem, columns)
            for i, rhs in enumerate(self.b, 1):
                glp.glp_set_row_bnds(self.problem, i, glp.GLP_UP, 0., float(rhs))
            for j, cost in enumerate(self.c, 1):
                glp.glp_set_col_bnds(self.problem, j, glp.GLP_FR, 0., 0.)
                glp.glp_set_obj_coef(self.problem, j, float(cost))
            row, column = numpy.nonzero(self.A)
            ia = glp.intArray(len(row) + 1)
            ja = glp.intArray(len(row) + 1)
            values = glp.doubleArray(len(row) + 1)
            for k, (i, j) in enumerate(zip(row, column), 1):
                ia[k] = int(i) + 1
                ja[k] = int(j) + 1
                values[k] = float(self.A[i, j])
            glp.glp_load_matrix(self.problem, len(row), ia, ja, values)
            self.parameters = glp.glp_smcp()
            glp.glp_init_smcp(self.parameters)
            self.parameters.msg_lev = glp.GLP_MSG_ALL if verbose else glp.GLP_MSG_OFF
            self.parameters.it_lim = 1_000_000
            self.parameters.presolve = glp.GLP_OFF
            self.parameters.meth = glp.GLP_PRIMAL
        except Exception:
            self.close()
            raise

    def close(self):
        if self.problem is not None:
            glp.glp_delete_prob(self.problem)
            self.problem = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def solve(self, equalities):
        if self.problem is None:
            raise RuntimeError("The GLPK workspace is closed")
        selected = [False] * len(self.b)
        for index in equalities:
            selected[index] = True
        current = {i for i, flag in enumerate(selected) if flag}
        for i in self.previous.symmetric_difference(current):
            kind = glp.GLP_FX if i in current else glp.GLP_UP
            glp.glp_set_row_bnds(self.problem, i + 1, kind, float(self.b[i]), float(self.b[i]))
        self.previous = current
        code = glp.glp_simplex(self.problem, self.parameters)
        if code in (glp.GLP_EBADB, glp.GLP_ESING, glp.GLP_ECOND):
            glp.glp_std_basis(self.problem)
            code = glp.glp_simplex(self.problem, self.parameters)
        if code:
            raise _GLPKFailure(f"GLPK simplex failed with code {code}")
        status = glp.glp_get_status(self.problem)
        if status in (glp.GLP_NOFEAS, glp.GLP_UNBND):
            return None
        if status != glp.GLP_OPT:
            raise _GLPKFailure(f"GLPK returned unresolved status {status}")
        point = numpy.array([glp.glp_get_col_prim(self.problem, j + 1) for j in range(self.A.shape[1])])
        slack = self.b - self.A @ point
        if current:
            slack[list(current)] = 0.
        dual = numpy.array([glp.glp_get_row_dual(self.problem, i + 1) for i in range(len(self.b))])
        active = numpy.flatnonzero((numpy.abs(slack) <= 1e-10) | (dual != 0))
        return SolverOutput(obj=glp.glp_get_obj_val(self.problem), sol=point, slack=slack,
                            dual=dual if self.get_duals else None, active_set=active)


def solve_lp_batch_glpk(c, A, b, equality_sets, verbose=False, get_duals=True):
    """Reuse one GLPK model per batch; preserve the CVXOPT scalar fallback."""
    equality_sets = [list(ids) for ids in equality_sets]
    if not equality_sets:
        return []
    if glp is None:
        return [solve_lp_cvxopt(c, A, b, ids, verbose, get_duals) for ids in equality_sets]
    if A is None or b is None or numpy.size(A) == 0 or numpy.size(b) == 0:
        return [None] * len(equality_sets)
    results = []
    with _GLPKWorkspace(c, A, b, verbose, get_duals) as workspace:
        for ids in equality_sets:
            # Preserve legacy scalar conventions for unusual index selections
            # and the fully constrained direct-system shortcut.
            if len(ids) == len(b) or any(i < 0 for i in ids) or len(set(ids)) != len(ids):
                results.append(solve_lp_cvxopt(c, A, b, ids, verbose, get_duals))
                continue
            try:
                results.append(workspace.solve(ids))
            except _GLPKFailure:
                results.append(solve_lp_cvxopt(c, A, b, ids, verbose, get_duals))
                glp.glp_std_basis(workspace.problem)
    return results
