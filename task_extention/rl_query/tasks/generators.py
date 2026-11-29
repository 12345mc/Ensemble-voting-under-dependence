"""Fixed-marginal five-model V1 populations and deterministic split sampling."""

from fractions import Fraction as F
from itertools import combinations_with_replacement

import numpy as np

from ..core import probability
from .model import TaskBank, TaskSpec


ATOMS = 120
GENERATOR_VERSION = "general5-v1"
GRID = tuple(F(x, ATOMS) for x in range(84, 103, 3))
FAMILIES = ("F1", "F2", "F3", "F4")
PERTURBATIONS = (0, 3, 12, 30)
BASE_SEED = 20261129
SPLITS = ("pilot", "train", "validation", "test-id", "test-conditional", "test-ood")


class TaskGenerator:
    def generate(self, p, *, family, rng, perturbations=None):
        if len(p) != 5 or family not in FAMILIES:
            raise ValueError("Expected five marginals and a V1 family")
        p = tuple(map(probability, p))
        counts = tuple(ATOMS * (1 - x) for x in p)
        if any(value.denominator != 1 or not 0 < value < ATOMS for value in counts):
            raise ValueError("Marginals must correspond to nonzero error and correct counts out of 120")
        counts = tuple(map(int, counts))
        k = (int(rng.choice(PERTURBATIONS)) if family != "F2" else 0) if perturbations is None else perturbations
        if type(k) is not int or not 0 <= k <= ATOMS or (family == "F2" and k):
            raise ValueError("Invalid perturbation")
        errors = np.zeros((ATOMS, 5), dtype=np.bool_)
        independent = set(range(5))
        metadata = {"perturbations": k, "generator": GENERATOR_VERSION}

        def nested(members):
            order = rng.permutation(ATOMS)
            for member in members:
                errors[order[:counts[member]], member] = True

        if family == "F1":
            nested(range(5))
            independent.clear()
        elif family == "F3":
            members = tuple(sorted(map(int, rng.choice(5, size=3, replace=False))))
            independent.difference_update(members)
            metadata["hidden_triple"] = list(members)
            atoms = rng.permutation(ATOMS)
            offset = 0
            for member in members:
                end = offset + counts[member]
                if end > ATOMS:
                    raise ValueError("The requested errors cannot be mutually disjoint")
                errors[atoms[offset:end], member] = True
                offset = end
        elif family == "F4":
            order = rng.permutation(5)
            cut = int(rng.integers(1, 5))
            nested(order[:cut])
            nested(order[cut:])
            independent.clear()
            metadata["groups"] = [sorted(map(int, order[:cut])), sorted(map(int, order[cut:]))]

        for member in sorted(independent):
            errors[rng.choice(ATOMS, counts[member], replace=False), member] = True
        for column in errors.T:
            bad = np.flatnonzero(column)
            good = np.flatnonzero(~column)
            for _ in range(k):
                i, j = rng.integers([len(bad), len(good)])
                column[bad[i]], column[good[j]] = False, True
                bad[i], good[j] = good[j], bad[i]

        codes = (~errors).astype(np.int64) @ np.array([16, 8, 4, 2, 1])
        law = tuple(F(int(count), ATOMS) for count in np.bincount(codes, minlength=32))
        task = TaskSpec.from_law(law, 5, family, metadata=metadata)
        if task.public_marginals() != tuple(p):
            raise ArithmeticError("Generator changed fixed marginals")
        return task


def _rng(seed, split):
    return np.random.default_rng(np.random.SeedSequence([seed, SPLITS.index(split)]))


def _add(generator, tasks, seen, draws, *, rng, random_order=True):
    for p, family, perturbations in draws:
        for _ in range(256):
            ordered = tuple(p[i] for i in rng.permutation(5)) if random_order else p
            task = generator.generate(ordered, family=family, rng=rng, perturbations=perturbations)
            key = task.equivalence_key
            if key not in seen:
                seen.add(key)
                tasks.append(task)
                break
        else:
            raise RuntimeError(f"Distinct task generation exhausted at {p}, {family}")


def build_pilot(seed=BASE_SEED, size=256):
    if type(size) is not int or size <= 0 or size % len(FAMILIES):
        raise ValueError("Pilot size must be a positive multiple of four")
    rng = _rng(seed, "pilot")
    families = [FAMILIES[i] for i in rng.permutation(size) % len(FAMILIES)]
    draws = [(tuple(GRID[i] for i in rng.integers(len(GRID), size=5)), family, None) for family in families]
    tasks = []
    _add(TaskGenerator(), tasks, set(), draws, rng=rng)
    return TaskBank.create("pilot", tasks)


def build_splits(seed=BASE_SEED, *, train_profiles=48, held_profiles=12,
                 tasks_per_profile=32, ood_size=256, pilot_size=256):
    if (type(tasks_per_profile) is not int or tasks_per_profile <= 0 or tasks_per_profile % 4
            or type(train_profiles) is not int or type(held_profiles) is not int
            or not 0 < held_profiles <= train_profiles or type(ood_size) is not int or ood_size <= 0):
        raise ValueError("Invalid split sizes")
    pilot = build_pilot(seed, pilot_size)
    seen = {task.equivalence_key for task in pilot.tasks}
    generator = TaskGenerator()
    all_profiles = tuple(combinations_with_replacement(GRID, 5))
    indices = _rng(seed, "train").permutation(len(all_profiles))
    if train_profiles + 2 * held_profiles > len(all_profiles):
        raise ValueError("Not enough distinct marginal profiles")
    train = tuple(all_profiles[i] for i in indices[:train_profiles])
    validation = tuple(all_profiles[i] for i in indices[train_profiles:train_profiles + held_profiles])
    test = tuple(all_profiles[i] for i in indices[train_profiles + held_profiles:train_profiles + 2 * held_profiles])
    conditional = tuple(train[i] for i in _rng(seed, "test-conditional").permutation(train_profiles)[:held_profiles])
    banks = {"pilot": pilot}
    for split, profiles in zip(SPLITS[1:5], (train, validation, test, conditional), strict=True):
        tasks = []
        draws = ((profile, FAMILIES[i % 4], None) for profile in profiles for i in range(tasks_per_profile))
        _add(generator, tasks, seen, draws, rng=_rng(seed, split))
        banks[split] = TaskBank.create(split, tasks)

    # Each OOD task has one marginal outside the ID range, plus more F3/F4 cases.
    rng = _rng(seed, "test-ood")
    draws = [((F(7, 8), *(GRID[i] for i in rng.integers(len(GRID), size=4))),
              ("F1", "F2", "F3", "F3", "F4", "F4")[i % 6], None) for i in range(ood_size)]
    tasks = []
    _add(generator, tasks, seen, draws, rng=rng)
    banks["test-ood"] = TaskBank.create("test-ood", tasks)
    return banks
