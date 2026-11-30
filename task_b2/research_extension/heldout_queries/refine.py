"""Independent rational convex-hull check of a public stopping decision."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import gcd, lcm
from label_tasks import EPS


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def primitive(row):
    den = lcm(*(x.denominator for x in row))
    ints = [int(x*den) for x in row]
    divisor = gcd(*ints)
    return tuple(x//divisor for x in ints)


def kernel(rows, width):
    mat = [list(map(F, row)) for row in rows]
    pivots = []
    for col in range(width):
        i = len(pivots)
        j = next((j for j in range(i, len(mat)) if mat[j][col]), None)
        if j is None:
            continue
        mat[i], mat[j] = mat[j], mat[i]
        mat[i] = [x/mat[i][col] for x in mat[i]]
        for other in range(len(mat)):
            if other != i and (factor := mat[other][col]):
                mat[other] = [x-factor*y for x, y in zip(mat[other], mat[i])]
        pivots.append(col)
    basis = []
    for free in set(range(width)).difference(pivots):
        v = [0]*width
        v[free] = 1
        for i, p in enumerate(pivots):
            v[p] = -mat[i][free]
        basis.append(primitive(v))
    return basis, pivots


def difference(a, b):
    return tuple(x-y for x, y in zip(a, b))


class FoundWitness(Exception):
    pass


def hull_stop(oracle, state):
    """V_full is a maximum of convex LP value functions, so its maximum is at a vertex."""
    from rl_query.solver.lp import solve_standard
    sys = oracle.engine.moments.build(state)
    rows = [sys.edge_row(e) for e in state.missing]
    dim = len(rows)
    threshold = oracle.value(state) + EPS
    if threshold >= 1:
        return True
    tested = set()

    @lru_cache(None)
    def support(direction):
        cost = tuple(-dot(direction, col) for col in zip(*rows))
        proof = solve_standard(sys.problem(cost))
        s = sys.complete(proof.primal)
        point = tuple(dict(s.observed)[e] for e in state.missing)
        if point not in tested:
            if oracle.exceeds(s, threshold):
                raise FoundWitness()
            tested.add(point)
        return point

    def search():
        # Establish the affine span via exact LP support in both normal directions.
        base = support((0,)*dim)
        simplex = [base]
        while True:
            normals, axes = kernel([difference(x, base) for x in simplex[1:]], dim)
            new = None
            for n in normals:
                for sign in (1, -1):
                    y = support(tuple(sign*t for t in n))
                    if dot(n, difference(y, base)):
                        new = y
                        break
                if new is not None:
                    break
            if new is None:
                break
            simplex.append(new)
        rank = len(axes)
        if not rank:
            return
        if rank == 1:
            for sign in (1, -1):
                support(tuple(sign*(i == axes[0]) for i in range(dim)))
            return
        project = lambda x: tuple(x[i] for i in axes)
        vertices = list(map(project, simplex))
        interior = tuple(sum(v)/len(vertices) for v in zip(*vertices))
        facets = {}
        proved = set()

        def add_face(indices):
            a = vertices[indices[0]]
            ns, _ = kernel([difference(vertices[i], a) for i in indices[1:]], rank)
            if len(ns) != 1:
                raise ArithmeticError("degenerate horizon facet")
            n = ns[0]
            if dot(n, difference(interior, a)) > 0:
                n = tuple(-v for v in n)
            b = dot(n, a)
            if dot(n, interior) >= b:
                raise ArithmeticError("interior orientation")
            facets[indices] = (n, b)

        for f in combinations(range(rank+1), rank):
            add_face(f)
        while True:
            facet = next((h for h in facets.values() if h not in proved), None)
            if facet is None:
                return
            n, b = facet
            direction = [0]*dim
            for i, a in zip(axes, n):
                direction[i] = a
            x = project(support(tuple(direction)))
            height = dot(n, x)
            if height == b:
                proved.add(facet)
                continue
            if height < b:
                raise ArithmeticError("support below existing facet")
            visible = [f for f, (nf, bf) in facets.items() if dot(nf, x) > bf]
            horizon = set()
            for f in visible:
                del facets[f]
                for ridge in combinations(f, rank-1):
                    if ridge in horizon:
                        horizon.remove(ridge)
                    else:
                        horizon.add(ridge)
            idx = len(vertices)
            vertices.append(x)
            for ridge in sorted(horizon):
                add_face((*ridge, idx))

    try:
        search()
    except FoundWitness:
        return False
    return True
