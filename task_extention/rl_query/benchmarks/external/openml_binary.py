"""Build external-data-derived R banks from pinned public binary datasets."""

from fractions import Fraction as F
from hashlib import sha256

import numpy as np

from ..api import BenchmarkSpec, validate_bank
from ...tasks import TaskBank, TaskSpec
from .empirical import correctness_to_task
from .sources import SOURCES, fetch_source, verify_source


BENCHMARK = "external_openml5"
SPLIT = "external-test"
SOURCE_IDS = tuple(SOURCES)
SEEDS = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
ESTIMATORS = ("logistic", "tree", "random_forest", "extra_trees", "svc")
RECIPE = "v1-sklearn-1.9.1-stratified-70-30"


def options(config):
    if set(config) - {"source_ids", "split_seeds", "recipe", "expected_dataset_id"}:
        raise ValueError("Unknown external dataset options")
    if (tuple(config.get("source_ids", SOURCE_IDS)) != SOURCE_IDS
            or tuple(config.get("split_seeds", SEEDS)) != SEEDS
            or config.get("recipe", RECIPE) != RECIPE):
        raise ValueError("External sources, seeds and estimator recipe are frozen")


def binary_data(source, data):
    lines = data.decode("ascii").splitlines()
    if source.source_id == "uci-144":
        rows = [line.split() for line in lines if line.strip()]
        features = [row[:-1] for row in rows]
        labels = [row[-1] for row in rows]
        ids = list(range(1, len(rows) + 1))
        expected_labels = {"1", "2"}
        numeric = (1, 4, 7, 10, 12, 15, 17)
        width = 20
    else:
        rows = [line.split(",") for line in lines if line.strip()]
        ids = [row[0] for row in rows]
        labels = [row[1] for row in rows]
        features = [row[2:] for row in rows]
        expected_labels = {"B", "M"}
        width = 30
        numeric = tuple(range(width))
    if (len(rows) != source.row_count or any(len(row) != width for row in features)
            or set(labels) != expected_labels or len(set(ids)) != len(ids)):
        raise ValueError(f"Unexpected binary schema or repeated row IDs in {source.source_id}")
    if source.source_id == "uci-144" and len(set(map(tuple, features))) != len(features):
        raise ValueError("German Credit has indistinguishable rows without entity IDs")
    return np.array(features, dtype=object), np.array(labels), np.array(ids), numeric


def preprocessing(numeric, width):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categorical = tuple(index for index in range(width) if index not in numeric)
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(numeric)),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), list(categorical)),
    ])


def holdout_correctness(features, labels, ids, numeric, seed):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    train, holdout = train_test_split(np.arange(len(ids)), test_size=0.3, random_state=seed, stratify=labels)
    train, holdout = np.sort(train), np.sort(holdout)
    if np.intersect1d(ids[train], ids[holdout]).size or len(set(labels[holdout])) != 2:
        raise ValueError("Holdout does not isolate the original rows and both target labels")
    estimators = (
        LogisticRegression(max_iter=2000, random_state=seed),
        DecisionTreeClassifier(random_state=seed),
        RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        ExtraTreesClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        SVC(random_state=seed),
    )
    columns = []
    for estimator in estimators:
        pipeline = make_pipeline(preprocessing(numeric, features.shape[1]), estimator)
        pipeline.fit(features[train], labels[train])
        columns.append(pipeline.predict(features[holdout]) == labels[holdout])
    return np.column_stack(columns), ids[train].tolist(), ids[holdout].tolist()


def source_records(*, fetch=False):
    acquire = fetch_source if fetch else verify_source
    return [(source, acquire(source)) for source in SOURCES.values()]


class ExternalOpenMLFive:
    def spec(self):
        return BenchmarkSpec(BENCHMARK, "1", 5, F(1, 100), F(1), "general")

    def build_bank(self, split, *, seed, config):
        if split != SPLIT:
            raise ValueError("External data is available only for the external-test split")
        options(config)
        import sklearn

        if sklearn.__version__ != "1.9.1":
            raise ValueError("The frozen classifier recipe requires scikit-learn 1.9.1")
        groups = {}
        for source, data in source_records():
            features, labels, ids, numeric = binary_data(source, data)
            for split_seed in SEEDS:
                matrix, train_ids, holdout_ids = holdout_correctness(features, labels, ids, numeric, split_seed)
                identity = f"{source.source_id}-{split_seed}"
                metadata = {
                    "source": source.source_id, "source_sha256": source.sha256,
                    "split_seed": split_seed, "holdout_rows": len(holdout_ids),
                    "train_row_ids": train_ids, "holdout_row_ids": holdout_ids,
                    "recipe": RECIPE, "estimator_order": ESTIMATORS,
                    "correctness_sha256": sha256(matrix.tobytes()).hexdigest(),
                }
                task = correctness_to_task(matrix, task_id=identity, family=BENCHMARK, metadata=metadata)
                groups.setdefault((source.source_id, task.equivalence_key), []).append(task)
        tasks = [
            TaskSpec.from_law(group[0].law, 5, BENCHMARK, task_id=group[0].task_id,
                              metadata={**group[0].metadata, "multiplicity": len(group),
                                        "split_ids": tuple(task.task_id for task in group)})
            for group in groups.values()
        ]
        bank = TaskBank.create(split, tasks, [F(len(group), len(SOURCES) * len(SEEDS)) for group in groups.values()])
        expected = config.get("expected_dataset_id")
        if expected is not None and bank.dataset_id != expected:
            raise ValueError("Rebuilt external dataset differs from its frozen ID")
        return bank

    def validate(self, bank):
        if bank.split != SPLIT or any(task.family != BENCHMARK for task in bank.tasks):
            raise ValueError("Bank is outside the external empirical benchmark scope")
        return validate_bank(self.spec(), bank)
