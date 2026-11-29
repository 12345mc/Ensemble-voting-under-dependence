"""V1 baselines that consume public state and a public planning capability."""

from fractions import Fraction as F
from itertools import combinations
from random import Random

from ..core import EdgeIndex
from ..env.planning import InfeasiblePrediction
from ..legacy import LegacyBackend
from ..solver.certification.analytic import common_error
from .conditioning import ConditionalAnswers


def actions(public):
    return tuple(i for i, legal in enumerate(public.observation.action_mask) if legal)


def _gap(assessed, epsilon):
    return min(F(1), max(F(0), assessed.certification.u_upper - assessed.robust.lower - epsilon))


class RandomPolicy:
    def reset(self, public, *, seed):
        self.random = Random(seed)
        self.fallbacks = 0
        self.unresolved_predictions = 0

    def act(self, public):
        return self.random.choice(actions(public))

    def best(self, scores):
        best_value = max(scores.values())
        return self.random.choice([action for action, score in scores.items() if score == best_value])


class FixedOrder(RandomPolicy):
    def __init__(self, order=None):
        self.explicit = order

    def reset(self, public, *, seed):
        super().reset(public, seed=seed)
        self.order = self.explicit if self.explicit is not None else self.choose_order(public.state)
        if set(self.order) != set(range(len(public.observation.action_mask))) or len(self.order) != len(set(self.order)):
            raise ValueError("Fixed policy must specify an edge permutation")

    def choose_order(self, state):
        index = EdgeIndex(len(state.p))
        return tuple(index.to_action(edge) for edge in sorted(
            index.edges, key=lambda edge: (-sum(state.p[i] for i in edge), edge),
        ))

    def act(self, public):
        return next(action for action in self.order if public.observation.action_mask[action])


class StrongThree(FixedOrder):
    def choose_order(self, state):
        index = EdgeIndex(len(state.p))
        top = set(sorted(range(index.n), key=lambda i: (-state.p[i], i))[:3])
        return tuple(sorted(super().choose_order(state), key=lambda action: not top.issuperset(index.to_edge(action))))


class Triangle(RandomPolicy):
    def act(self, public):
        state = public.state
        index = EdgeIndex(len(state.p))
        known = dict(state.observed)
        scores = {}
        for members in combinations(range(index.n), 3):
            edges = tuple(combinations(members, 2))
            missing = [edge for edge in edges if edge not in known]
            if not missing:
                continue
            lower = sum(common_error(state, edge, known[edge]) if edge in known
                        else max(F(0), 1 - state.p[edge[0]] - state.p[edge[1]]) for edge in edges)
            score = (1 - lower - public.robust_lower) / len(missing)
            if score > 0:
                for i, j in missing:
                    action = index.to_action((i, j))
                    rank = score, state.p[i] + state.p[j]
                    scores[action] = max(rank, scores.get(action, rank))
        if scores:
            return self.best(scores)
        self.fallbacks += 1
        return super().act(public)


class VWQ(RandomPolicy):
    def __init__(self):
        self.backend = LegacyBackend()

    def act(self, public):
        index = EdgeIndex(len(public.state.p))
        return self.best({action: self.backend.vwq_score(public.state, index.to_edge(action)) for action in actions(public)})


class ProductMyopic(RandomPolicy):
    def __init__(self, planning):
        self.planning = planning

    def act(self, public):
        scores = {}
        state = public.state
        index = EdgeIndex(len(state.p))
        for action in actions(public):
            i, j = index.to_edge(action)
            try:
                successor = self.planning.hypothetical(state, (i, j), state.p[i] * state.p[j])
            except InfeasiblePrediction:
                self.fallbacks += 1
                continue
            self.unresolved_predictions += successor.certification.status == "UNRESOLVED"
            scores[action] = successor.robust.lower
        if scores:
            return self.best(scores)
        return super().act(public)


class ExpectedOne(RandomPolicy):
    def __init__(self, planning):
        self.planning = planning

    def reset(self, public, *, seed):
        super().reset(public, seed=seed)
        self.predictor = ConditionalAnswers(self.planning, seed)

    def successors(self, state, action):
        index = EdgeIndex(len(state.p))
        edge = index.to_edge(action)
        rows = []
        for answer, weight in self.predictor.predict(state, edge):
            future = self.planning.hypothetical(state, edge, answer)
            self.unresolved_predictions += future.certification.status == "UNRESOLVED"
            rows.append((weight, future))
        self.fallbacks = self.predictor.fallbacks
        return rows

    def act(self, public):
        scores = {}
        for action in actions(public):
            outcomes = self.successors(public.state, action)
            passed = sum(weight for weight, future in outcomes if future.certification.status == "PASS")
            gap = sum(weight * _gap(future, public.epsilon) for weight, future in outcomes)
            scores[action] = passed, -gap
        return self.best(scores)


class LookaheadTwo(ExpectedOne):
    @staticmethod
    def leaf(future, epsilon):
        if future.certification.status == "PASS":
            return F(0)
        remaining = len(future.state.missing)
        return 1 + max(0, remaining - 1) * _gap(future, epsilon)

    def act(self, public):
        index = EdgeIndex(len(public.state.p))

        def second(future):
            if future.certification.status == "PASS":
                return F(0)
            return min(1 + sum(weight * self.leaf(leaf, public.epsilon) for weight, leaf in
                               self.successors(future.state, index.to_action(edge)))
                       for edge in future.state.missing)

        scores = {action: -1 - sum(weight * second(future) for weight, future in self.successors(public.state, action))
                  for action in actions(public)}
        return self.best(scores)


def policy_names():
    return ("random", "fixed", "strong3", "triangle", "vwq", "product_myopic", "expected1", "lookahead2",
            "finite_dp", "optimal_fixed")


def build_policy(name, planning, *, dp=None, fixed_order=None):
    simple = {"random": RandomPolicy, "fixed": FixedOrder, "strong3": StrongThree, "triangle": Triangle, "vwq": VWQ}
    planning_policies = {"product_myopic": ProductMyopic, "expected1": ExpectedOne, "lookahead2": LookaheadTwo}
    if name in simple:
        return simple[name]()
    if name in planning_policies:
        return planning_policies[name](planning.view())
    if name == "finite_dp" and dp is not None:
        return dp
    if name == "optimal_fixed" and fixed_order is not None:
        return FixedOrder(fixed_order)
    raise ValueError(f"Unknown policy or missing finite-reference authorization: {name}")
