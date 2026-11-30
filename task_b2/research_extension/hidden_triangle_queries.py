"""Exact population-moment and decision-tree checks for one hidden triangle.

All K classifiers have accuracy 3/4. The three internal pairs of a uniformly
chosen triple have joint error zero, and every other pair has joint error 1/12.
For tolerance below 1/8, even a single missing internal edge has a compatible
counterexample. Thus a valid policy must read all three internal pairs.
The fixed order comparator may stop early. The exact programs are exponential
in the number of possible queries and are intended for small K.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb


def verify_population(k):
    """Enumerate error states for triangle (0,1,2) and missing edge (1,2)."""
    pairs = list(combinations(range(k), 2))
    triples = ((F(3, 4), F(1, 3)), (F(1, 4), F(0)))
    alternatives = ((F(1, 4), F(1, 2)), (F(3, 4), F(1, 6)))
    for witness, mixture in ((False, triples), (True, alternatives)):
        law = {}
        for state in product((0, 1), repeat=k):
            core = state[:3]
            outside = sum(state[3:])
            mass = F(0)
            for prob, v in mixture:
                if witness:
                    core_prob = {(1, 0, 0): v, (0, 1, 1): v, (0, 0, 0): 1 - 2*v}.get(core, 0)
                else:
                    core_prob = {0: 1 - 3*v, 1: v}.get(sum(core), 0)
                mass += prob * core_prob * v**outside * (1-v)**(k-3-outside)
            law[state] = mass
        assert min(law.values()) >= 0 and sum(law.values()) == 1
        for i in range(k):
            assert sum(mass*z[i] for z, mass in law.items()) == F(1, 4)
        for i, j in pairs:
            expected = F(0) if j < 3 else F(1, 12)
            if witness and (i, j) == (1, 2):
                expected = F(1, 4)
            assert sum(mass*z[i]*z[j] for z, mass in law.items()) == expected
        if witness:
            paired = sum(min(mass, law[tuple(1-x for x in z)]) for z, mass in law.items()) / 2
            assert paired >= F(1, 8)


def query_costs(k):
    if k < 3:
        raise ValueError("The benchmark needs at least three classifiers.")
    edges = list(combinations(range(k), 2))
    bits = {edge: 1 << i for i, edge in enumerate(edges)}
    triangles = [sum(bits[e] for e in combinations(t, 2)) for t in combinations(range(k), 3)]
    all_edges = (1 << len(edges)) - 1

    @lru_cache(None)
    def adaptive(remaining):
        # Up to the first hit, all queried edges have been ordinary.
        candidates = [t for t in triangles if t & remaining == t]
        if not candidates:
            return 0, 0, 0
        options = []
        for bit in bits.values():
            hits = sum(bool(t & bit) for t in candidates)
            if not hits:
                continue
            other_sum, other_depth, other_minimax = adaptive(remaining ^ bit)
            # After a first hit, each informative test probes one candidate
            # third vertex. A final test certifies its second incident edge.
            # Total cost is doubled to avoid rounding half-integral means.
            twice_sum = 2*len(candidates) + hits*(hits+3) + other_sum
            depth = 1 + max(hits+1, other_depth)
            minimax = 1 + max(hits+1, other_minimax)
            options.append((twice_sum, depth, minimax))
        best_sum, best_depth = min((s, d) for s, d, _ in options)
        return best_sum, best_depth, min(w for _, _, w in options)

    @lru_cache(None)
    def fixed(remaining):
        if not remaining:
            return 0
        # Each unfinished triangle pays for the next test in the common order.
        unfinished = sum(bool(t & remaining) for t in triangles)
        return unfinished + min(fixed(remaining ^ b) for b in bits.values() if remaining & b)

    total, depth, minimax = adaptive(all_edges)
    fixed_mean = F(fixed(all_edges), len(triangles))
    assert fixed_mean == F(3*k*k-k+6, 10)
    return F(total, 2*len(triangles)), depth, minimax, fixed_mean, comb(k, 2)


def hidden_cycle_costs(k, length):
    """Uniform undirected simple cycles; exact certification requires all cycle edges."""
    if not 3 <= length <= k or length % 2 != 1:
        raise ValueError("Choose an odd cycle length between 3 and K.")
    edges = list(combinations(range(k), 2))
    bits = {edge: 1 << i for i, edge in enumerate(edges)}
    cycles = []
    for vertices in combinations(range(k), length):
        for tail in permutations(vertices[1:]):
            if tail[0] > tail[-1]:
                continue  # Keep one orientation, starting at the smallest vertex.
            order = (vertices[0],) + tail
            cycles.append(sum(bits[tuple(sorted((v, order[i-1])))] for i, v in enumerate(order)))

    @lru_cache(None)
    def search(candidates, confirmed):
        if len(candidates) == 1:
            return ((candidates[0] & ~confirmed).bit_count(),) * 3
        options = []
        for bit in bits.values():
            yes = tuple(c for c in candidates if c & bit)
            no = tuple(c for c in candidates if not c & bit)
            if not yes or not no:
                # Forced confirmations can wait until the cycle is identified.
                continue
            y_sum, y_depth, y_minimax = search(yes, confirmed | bit)
            n_sum, n_depth, n_minimax = search(no, confirmed)
            options.append((len(candidates) + y_sum + n_sum,
                            1 + max(y_depth, n_depth), 1 + max(y_minimax, n_minimax)))
        best_sum, best_depth = min((s, d) for s, d, _ in options)
        return best_sum, best_depth, min(w for _, _, w in options)

    @lru_cache(None)
    def fixed(unqueried):
        if not unqueried:
            return 0
        unfinished = sum(bool(c & unqueried) for c in cycles)
        return unfinished + min(fixed(unqueried ^ b) for b in bits.values() if unqueried & b)

    total, depth, minimax = search(tuple(cycles), 0)
    return F(total, len(cycles)), depth, minimax, F(fixed(sum(bits.values())), len(cycles)), len(edges)


if __name__ == "__main__":
    print("K  adaptive_mean  worst_at_best_mean  minimax  fixed_mean  fixed_worst")
    for k in range(3, 7):
        verify_population(k)
        costs = query_costs(k)
        if k <= 5:
            assert costs == hidden_cycle_costs(k, 3)
        print(k, *costs)
    print("K=5 hidden pentagon:", *hidden_cycle_costs(5, 5))
