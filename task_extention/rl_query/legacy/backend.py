"""Concentrate legacy implementations and validate their source paths."""

from functools import cache
import importlib.util
from pathlib import Path
import sys
from threading import RLock


ROOT = Path(__file__).resolve().parents[3]
MODULES = {
    "ensemble_lp": "part4",
    "robust_weighted": "part5",
    "pair_query": "research_extension",
    "joint_design": "part6_joint_design",
    "adaptive_policies": "part6_joint_design",
}
IMPORT_LOCK = RLock()


def source_path(root, name):
    legacy = root / "task_b2"
    path = legacy / MODULES[name] / f"{name}.py"
    if path.resolve() != path or not path.is_file():
        raise ImportError(f"Invalid legacy source: {path}")
    return path


@cache
def load(root, name):
    with IMPORT_LOCK:
        path = source_path(root, name)
        existing = sys.modules.get(name)
        if existing is not None:
            if getattr(existing, "__file__", None) != str(path):
                raise ImportError(f"Conflicting legacy module {name}")
            return existing

        for dependency in MODULES:
            if dependency == name:
                break
            load(root, dependency)

        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        old_path = sys.path[:]
        old_bytecode = sys.dont_write_bytecode
        sys.modules[name] = module
        try:
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        finally:
            sys.path[:] = old_path
            sys.dont_write_bytecode = old_bytecode
        return module


class LegacyBackend:
    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()

    def state_table(self, n):
        return load(self.root, "ensemble_lp").state_table(n)

    def enumerate_rules(self, n):
        return load(self.root, "robust_weighted").enumerate_rules(n)

    def optimize_weights(self, state, *, certify=True):
        return load(self.root, "robust_weighted").optimize_weights(
            state.p, dict(state.observed), certify=certify,
        )

    def fixed_rule_bounds(self, state, rule, *, certify=True):
        return load(self.root, "robust_weighted").fixed_rule_bounds(
            state.p, rule.payoff, dict(state.observed), certify=certify,
        )

    def vwq_score(self, state, edge):
        return load(self.root, "adaptive_policies").score_myopic_vwq(state.p, dict(state.observed), edge)
