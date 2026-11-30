"""Reproduce the population witnesses, hidden-motif costs and triangle bounds."""

from functools import lru_cache
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb

from hidden_triangle_queries import query_costs


def bipartition(edges, size):
    neighbors = [[] for _ in range(size)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    color = {}
    for root in range(size):
        if root in color:
            continue
        color[root] = 0
        stack = [root]
        while stack:
            i = stack.pop()
            for j in neighbors[i]:
                if j not in color:
                    color[j] = 1 - color[i]
                    stack.append(j)
                elif color[j] == color[i]:
                    return None
    return color


def pair_atoms(s, marginal, joints):
    """Realize the prescribed core moments using empty, singleton and pair atoms."""
    mass = {frozenset(e): value for e, value in joints.items()}
    for i in range(s):
        mass[frozenset([i])] = marginal - sum(v for e, v in joints.items() if i in e)
    mass[frozenset()] = 1 - sum(mass.values())
    assert min(mass.values()) >= 0
    return mass


def check_mixture(s, mixture, edges, marginal, joint):
    """Given a core atom, outsiders are independent with the branch's error rate."""
    pairs = list(combinations(range(s), 2))
    assert sum(weight for weight, _, _ in mixture) == 1
    assert sum(w*v for w, v, _ in mixture) == marginal
    assert sum(w*v*v for w, v, _ in mixture) == joint
    for i in range(s):
        marg = cross = F(0)
        for weight, v, law in mixture:
            mass = weight * sum(prob for atom, prob in law.items() if i in atom)
            marg += mass
            cross += mass*v
        assert marg == marginal and cross == joint
    for e in pairs:
        got = sum(w*p for w, _, law in mixture for atom, p in law.items()
                  if e[0] in atom and e[1] in atom)
        assert got == (0 if e in edges else joint)


def verify_witness(s, motif):
    pairs = list(combinations(range(s), 2))
    b = F(1, 2*((s-1)**2 + 1))
    m = s*b
    u = F(1, s)
    active = s*m
    real_law = pair_atoms(s, u, {e: u*u for e in pairs if e not in motif})
    check_mixture(s, [(active, u, real_law), (1-active, 0, {frozenset(): 1})], motif, m, b)

    a = F(1, 2*(s-1))
    checked = 0
    for length in range(len(motif)+1):
        for red in combinations(sorted(motif), length):
            colors = bipartition(red, s)
            if colors is None:
                continue
            color_law = {frozenset(i for i in range(s) if colors[i] == side): F(1, 2)
                         for side in (0, 1)}
            low_pairs = {e: 2*a*a for e in pairs if colors[e[0]] != colors[e[1]] and e not in red}
            low_law = pair_atoms(s, a, low_pairs)
            check_mixture(s, [(2*b, F(1, 2), color_law), (1-2*b, a, low_law)], red, m, b)
            checked += 1
    return checked


def motif_costs(k, s, motif):
    """Uniform distinct embeddings; stop as soon as observed positive edges contain an odd cycle."""
    edges = list(combinations(range(k), 2))
    bits = {edge: 1 << i for i, edge in enumerate(edges)}
    embeddings = set()
    for labeling in permutations(range(k), s):
        embeddings.add(sum(bits[tuple(sorted((labeling[i], labeling[j])))] for i, j in motif))

    @lru_cache(None)
    def certified(red):
        return bipartition([e for e in edges if red & bits[e]], k) is None

    @lru_cache(None)
    def search(candidates, red):
        if certified(red):
            return 0, 0, 0
        options = []
        for bit in bits.values():
            if red & bit:
                continue
            yes = tuple(g for g in candidates if g & bit)
            if not yes:
                continue
            no = tuple(g for g in candidates if not g & bit)
            y = search(yes, red | bit)
            n = search(no, red) if no else (0, 0, 0)
            options.append((len(candidates)+y[0]+n[0], 1+max(y[1], n[1]), 1+max(y[2], n[2])))
        best_sum, worst_at_mean = min((cost, depth) for cost, depth, _ in options)
        return best_sum, worst_at_mean, min(w for _, _, w in options)

    @lru_cache(None)
    def capped_sum(candidates, red, budget):
        if certified(red):
            return 0
        if budget == 0:
            return None
        costs = []
        for bit in bits.values():
            if red & bit:
                continue
            yes = tuple(g for g in candidates if g & bit)
            if not yes:
                continue
            no = tuple(g for g in candidates if not g & bit)
            y = capped_sum(yes, red | bit, budget-1)
            if y is None:
                continue
            n = capped_sum(no, red, budget-1) if no else 0
            if n is not None:
                costs.append(len(candidates)+y+n)
        return min(costs, default=None)

    start = tuple(sorted(embeddings))
    total, depth, minimax = search(start, 0)
    capped = total if depth == minimax else capped_sum(start, 0, minimax)
    return F(total, len(embeddings)), depth, minimax, F(capped, len(embeddings))


def hierarchical_mean_bound(blocks=63):
    """Upper bound for limsup E[first hit]/N from a fixed binary merge forest."""
    merges = []

    def split(n):
        if n > 1:
            left = (9*n + 10)//20
            right = n-left
            split(left)
            split(right)
            merges.append((n, left, right))

    split(blocks)
    time = F(1, blocks)
    bound = F(3, 2*blocks**2)
    for n, left, right in sorted(merges):
        width = F(2*left*right, blocks**2)
        bound += 3*(1-F(n, blocks))*width*(time+width/2)
        time += width
    assert time == 1
    return bound


if __name__ == "__main__":
    triangle = {(0, 1), (0, 2), (1, 2)}
    motifs = [
        ("triangle", 3, triangle),
        ("pentagon", 5, {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}),
        ("diamond", 4, triangle | {(0, 3), (1, 3)}),
        ("butterfly", 5, triangle | {(0, 3), (0, 4), (3, 4)}),
        ("clique4", 4, set(combinations(range(4), 2))),
    ]
    print("K=5 costs: best mean, worst at best mean, minimax, best mean at minimax")
    for name, s, motif in motifs:
        # Use the same error marginals and ordinary pair value in the K=5 comparison.
        count = verify_witness(5, motif)
        print(name, "bipartite witnesses:", count, "K=5 costs:", *motif_costs(5, s, motif))
    for k in range(3, 7):
        assert query_costs(k)[2] == k*k//4 + 1
    alpha = hierarchical_mean_bound()
    print("triangle asymptotic mean upper:", alpha, float(alpha))
