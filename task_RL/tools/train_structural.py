"""Run resumable R07/R08 structural experiments from the repository root."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock

from audit_inputs import save
from train_coverage import atomic_torch
from rl_stage2.adapters.legacy import digest, local_path, read_json
from rl_structural.pairbench import fixture
from rl_structural.edge_index import EdgeIndex
from rl_structural.environment import Episode, verify_end
from rl_structural.network import StructuralGraph, StructuralLearner
from rl_structural.replay import FIELDS, StructuralReplay

CONFIG = "configs/n7/structural.json"
ROOT = "artifacts/runs/structural"
EVIDENCE = "artifacts/verification"
VARIANTS = {
    "pretrain": {5: ("b3_hidden_5",)},
    "direct": {7: ("b3_hidden_7",)},
    "transfer": {7: ("b3_hidden_7",)},
    "mixed": {5: ("b3_hidden_5",), 7: ("b3_hidden_7",)},
    "biased": {5: ("b3_biased_5",), 7: ("b3_biased_7",)},
    "structural": {5: ("b4_redundancy_5", "b34_mixed_5"), 7: ("b4_redundancy_7", "b34_mixed_7")},
}
STAGE = {name: "r07" if name in ("pretrain", "direct", "transfer") else "r08" for name in VARIANTS}
INITIALIZATION = {"transfer": "pretrain", "mixed": "pretrain", "biased": "mixed", "structural": "biased"}


@dataclass
class Trajectory:
    fixture: str
    task: object
    actions: list
    states: list
    unresolved: int


def rollout(model, jobs, *, rng=None, epsilon=0.0):
    episodes = [Episode.from_fixture(fx, task) for fx, task in jobs]
    histories = [[] for _ in jobs]
    open_rows = list(range(len(jobs)))
    unresolved = [0] * len(jobs)
    while open_rows:
        states = [episodes[row].features for row in open_rows]
        for row, state in zip(open_rows, states, strict=True):
            env = episodes[row]
            histories[row].append(((env.p, env.observed, env.profile, env.epsilon), state))
            unresolved[row] += env.assessment.proof.status == "UNRESOLVED"
        inputs = [torch.from_numpy(np.stack([getattr(state, field) for state in states]))
                  for field in FIELDS]
        *features, mask = inputs
        with torch.inference_mode():
            choices = model(*features).masked_fill(~mask, -torch.inf).argmax(1).numpy()
        if rng is not None:
            for i in np.flatnonzero(rng.random(len(choices)) < epsilon):
                choices[i] = rng.choice(np.flatnonzero(states[i].action_mask))
        remaining = []
        for row, action in zip(open_rows, choices, strict=True):
            env = episodes[row]
            if env.step(int(action)).proof.status == "PASS":
                histories[row].append(((env.p, env.observed, env.profile, env.epsilon), env.features))
            else:
                remaining.append(row)
        open_rows = remaining
    return [Trajectory(fx.name, task, env.actions, states, count)
            for (fx, task), env, states, count in zip(jobs, episodes, histories, unresolved, strict=True)]


def evaluate(model, name):
    fx = fixture(name)
    rows = []
    actions_by_history = {}
    for task, prior in zip(fx.bank.tasks, fx.bank.probabilities, strict=True):
        # A changing batch shape can shift numerical ties as other episodes end.
        path, = rollout(model, [(fx, task)])
        for (public, _), action in zip(path.states[:-1], path.actions, strict=True):
            if actions_by_history.setdefault(public, action) != action:
                raise ArithmeticError("Greedy action depends on information outside its public history")
        result = verify_end(path.task, fx.profile, fx.epsilon, path.actions)
        rows.append({"task": path.task.task_id, "prior": str(prior), "actions": path.actions,
                     "cost": len(path.actions), "proof": result.proof.method, "lower": str(result.lower),
                     "unresolved": path.unresolved})
    mean = sum(Fraction(row["prior"]) * row["cost"] for row in rows)
    if name in ("b3_hidden_5", "b3_hidden_7") and mean < Fraction(fx.reference["values"]["optimal_mean_cost"]):
        raise ArithmeticError("Greedy cost contradicts the frozen finite-prior reference")
    return {"fixture": name, "dataset": fx.bank.dataset_id, "certified": len(rows), "mean": str(mean),
            "actor": "cpu-float32-single-episode",
            "worst": max(row["cost"] for row in rows), "episodes": rows}


class Updates:
    """Replay identical fixed batch shapes while the population grows."""

    def __init__(self, learner, replay, batch, device, capture):
        self.learner = learner
        self.replay = replay
        self.sample = torch.zeros(batch, dtype=torch.long, device=device)
        self.graph = None
        self.capture = capture

    def computation(self):
        model = self.learner
        current, actions, successor, rewards, mask, terminal = self.replay.batch(self.sample)
        with torch.no_grad():
            chosen = model.online(*successor).masked_fill(~mask, -torch.inf).argmax(1)
            value = model.target(*successor).gather(1, chosen[:, None]).flatten()
            expected = rewards + torch.where(terminal, 0.0, value)
        predicted = model.online(*current).gather(1, actions[:, None]).flatten()
        loss = torch.nn.functional.smooth_l1_loss(predicted, expected)
        model.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.online.parameters(), 10.0)
        torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "Non-finite structural update")
        model.optimizer.step()
        return loss.detach()

    def run(self, rng):
        sample = rng.integers(0, self.replay.size, size=self.sample.numel(), dtype=np.int64)
        self.sample.copy_(torch.from_numpy(sample))
        if self.graph is None and self.capture and self.learner.steps >= 8:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = self.computation()
        if self.graph is None:
            self.loss = self.computation()
        else:
            self.graph.replay()
        self.learner.steps += 1
        if self.learner.steps % self.learner.target_sync == 0:
            self.learner.target.load_state_dict(self.learner.online.state_dict())


def grouped_trials(variant, seed, smoke):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown structural trial: {variant}")
    stage = STAGE[variant]
    config = read_json(local_path(CONFIG))
    settings = config[stage]
    steps = ([1024, 1500] if smoke else settings["formal" if variant in ("direct", "transfer") else variant])
    suffix = "-smoke-v2" if smoke else ""
    run = f"{ROOT}/{variant}-{seed}{suffix}"
    return config, settings, steps, run


def policy_path(variant, seed):
    _, _, limits, directory = grouped_trials(variant, seed, False)
    return local_path(f"{directory}/policy-{limits[-1]}.pt")


def read_weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)["weights"]


def validation_names(variant):
    names = [name for group in VARIANTS[variant].values() for name in group]
    if variant == "biased":
        names.extend(("b3_shift_5", "b3_shift_7", "b3_hidden_5", "b3_hidden_7"))
    elif variant == "structural":
        names.extend(("b3_hidden_5", "b3_hidden_7"))
    return names


class Trial:
    def __init__(self, variant, seed, smoke, device, capture):
        config, settings, self.limits, self.directory = grouped_trials(variant, seed, smoke)
        source = policy_path(INITIALIZATION[variant], seed) if variant in INITIALIZATION else None
        self.scope = {"config_sha256": digest(local_path(CONFIG)), "variant": variant, "seed": seed,
                      "raw_cost": True, "queries_and_updates": self.limits, "capture": capture,
                      "device": device, "torch": str(torch.__version__),
                      "source_sha256": None if source is None else digest(source),
                      "fixtures": {name: fixture(name).manifest_sha256 for name in validation_names(variant)}}
        self.settings = settings
        self.config = config
        self.seed = seed
        self.variant = variant
        self.fixtures = {n: [fixture(name) for name in names] for n, names in VARIANTS[variant].items()}
        self.actor = StructuralGraph().eval()
        torch.manual_seed(seed)
        self.learner = StructuralLearner(None if source is None else read_weights(source), device)
        if device == "cuda":
            self.learner.optimizer = torch.optim.AdamW(self.learner.online.parameters(), lr=0.0003,
                                                        weight_decay=1e-5, fused=True, capturable=capture)
        self.replays = {n: StructuralReplay(n, self.limits[-1] + 21, device) for n in self.fixtures}
        self.updates = {n: Updates(self.learner, replay, config["batch"], device, capture)
                        for n, replay in self.replays.items()}
        self.explore = np.random.default_rng(np.random.SeedSequence([seed, 7001]))
        self.draw = np.random.default_rng(np.random.SeedSequence([seed, 7002]))
        self.sample = np.random.default_rng(np.random.SeedSequence([seed, 7003]))
        self.counts = Counter()
        self.coverage = Counter()
        self.rows = []
        self.elapsed = 0.0
        self.started = perf_counter()

    def sync_actor(self):
        self.actor.load_state_dict({name: value.detach().cpu()
                                    for name, value in self.learner.online.state_dict().items()})

    @property
    def queries(self):
        return sum(replay.size for replay in self.replays.values())

    def choose_jobs(self, n, count):
        jobs = []
        for _ in range(count):
            bank = self.fixtures[n][self.draw.integers(len(self.fixtures[n]))]
            prior = [float(v) for v in bank.bank.probabilities]
            task = bank.bank.tasks[self.draw.choice(len(prior), p=prior)]
            jobs.append((bank, task))
        return jobs

    def collect(self, until):
        n = min(self.replays, key=lambda size: self.replays[size].size)
        self.sync_actor()
        options = self.config["exploration"]
        progress = min(self.queries / (self.limits[-1] * options["decay_fraction"]), 1)
        epsilon = options["start"] + (options["floor"] - options["start"]) * progress
        max_actions = len(EdgeIndex(n).edges)
        count = min(self.config["rollout_episodes"], max(1, (until - self.queries) // max_actions))
        accepted = rollout(self.actor, self.choose_jobs(n, count), rng=self.explore, epsilon=epsilon)
        for path in accepted:
            self.counts[f"{path.fixture}.episodes"] += 1
            self.counts[f"{path.fixture}.queries"] += len(path.actions)
            self.counts[f"{path.fixture}.unresolved"] += path.unresolved
            self.coverage[f"{path.fixture}:{path.task.task_id}"] += 1
        self.replays[n].add(accepted)

    def train_to(self, limit, budget):
        while self.learner.steps < limit:
            if self.seconds() > self.settings["wall_seconds"]:
                raise TimeoutError(f"{self.variant} seed {self.seed} exceeded the frozen wall budget")
            if self.queries < limit:
                self.collect(limit)
            if any(replay.size < self.config["batch"] for replay in self.replays.values()):
                continue
            desired = min(limit, max(0, self.queries - self.config["warmup_queries"]))
            if self.queries >= limit:
                desired = limit
            sizes = tuple(self.updates)
            while self.learner.steps < desired:
                n = sizes[self.learner.steps % len(sizes)]
                self.updates[n].run(self.sample)
            if self.learner.steps >= budget:
                self.save_last()
                budget += 5000

    def seconds(self):
        return self.elapsed + perf_counter() - self.started

    def save_last(self):
        data = {"scope": self.scope, "learner": self.learner.state_dict(),
                "replay": {n: replay.state_dict() for n, replay in self.replays.items()},
                "rng": [generator.bit_generator.state for generator in (self.explore, self.draw, self.sample)],
                "counts": dict(self.counts), "coverage": dict(self.coverage),
                "rows": self.rows, "wall_seconds": self.seconds()}
        atomic_torch(f"{self.directory}/last.pt", data)

    def restore(self, last):
        with torch.serialization.safe_globals([Fraction]):
            data = torch.load(last, map_location="cpu", weights_only=True)
        if data["scope"] != self.scope:
            raise ValueError(f"Structural checkpoint scope changed: {last}")
        self.learner.load_state_dict(data["learner"])
        for n, replay in self.replays.items():
            replay.load_state_dict(data["replay"][n])
        for generator, state in zip((self.explore, self.draw, self.sample), data["rng"], strict=True):
            generator.bit_generator.state = state
        self.counts.update(data["counts"])
        self.coverage.update(data["coverage"])
        self.rows = data["rows"]
        self.elapsed = data["wall_seconds"]

    def run(self):
        directory = local_path(self.directory)
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(directory / "run.lock", timeout=0):
            last = directory / "last.pt"
            if last.exists():
                self.restore(last)
            for limit in self.limits[len(self.rows):]:
                self.train_to(limit, (self.learner.steps // 5000 + 1) * 5000)
                self.sync_actor()
                held = {name: evaluate(self.actor, name) for name in validation_names(self.variant)}
                model = f"{self.directory}/policy-{limit}.pt"
                atomic_torch(model, {"weights": self.actor.state_dict(), "scope": self.scope, "updates": limit})
                row = {"budget": limit, "queries": self.queries, "updates": self.learner.steps,
                       "size_queries": {n: replay.size for n, replay in self.replays.items()},
                       "size_updates": {n: limit // len(self.updates) for n in self.updates},
                       "fixture_counts": dict(self.counts), "coverage": dict(self.coverage),
                       "seconds": self.seconds(), "model": model, "model_sha256": digest(local_path(model)),
                       "validation": held}
                self.rows.append(row)
                self.save_last()
                print(self.variant, self.seed, limit, "seconds", round(self.seconds(), 1),
                      {name: result["mean"] for name, result in held.items()}, flush=True)
            result = {"scope": self.scope, "checkpoints": self.rows, "complete": True}
            save(f"{self.directory}/summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", choices=tuple(VARIANTS), nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA learner is unavailable")
    torch.set_num_threads(1)
    config = read_json(local_path(CONFIG))
    for variant in args.variants:
        previous = "RG06" if STAGE[variant] == "r07" else "RG07"
        if read_json(local_path(f"docs/gates/{previous}.json"))["status"] != "PASS":
            raise ValueError(f"{variant} requires {previous} PASS")
        for seed in args.seeds or config["seeds"]:
            Trial(variant, seed, args.smoke, args.device, args.device == "cuda" and not args.eager).run()


if __name__ == "__main__":
    main()
