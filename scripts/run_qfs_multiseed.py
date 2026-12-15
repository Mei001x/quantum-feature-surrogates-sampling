"""Exploratory multi-seed runner for the AI4I QFS paper.

Runs 5-fold stratified CV over several split seeds, evaluates four sampling
strategies for QFS-Aug Ridge, paired stratified Classical-Raw Ridge and
QFS-Aug Full, plus one full-data Random Forest reference. Writes per-run
metrics, grouped mean/std summaries, and paired statistical tests.

This is a reproducibility aid based on the paper description, not a verified
copy of the original project implementation. In particular, confirm the
active-learning and circuit details against the original notebook before
using generated values in the manuscript.
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import RidgeClassifier


DATA_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
SAMPLE_SIZES = (50, 100, 200, 300, 500)
PAPER_POSITIVE_FRACTION = 339 / 2000  # The paper's constructed N=2000 subset.
STRATEGIES = ("Random", "Stratified", "Representative", "Active")
METRICS = ("precision", "recall", "f1", "pr_auc", "roc_auc")


def load_ai4i(n_instances: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Download the official UCI ZIP and take a reproducible stratified subset."""
    import urllib.request

    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        csv_name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(csv_name) as csv_file:
            frame = pd.read_csv(csv_file)

    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Unexpected AI4I columns; missing: {sorted(missing)}")
    if n_instances > len(frame):
        raise ValueError(f"Requested {n_instances} rows; dataset has {len(frame)}")

    rng = np.random.default_rng(seed)
    y_all = frame[TARGET].astype(int).to_numpy()
    positive_count = int(round(n_instances * PAPER_POSITIVE_FRACTION))
    selected: list[int] = []
    for label in (1, 0):
        members = np.flatnonzero(y_all == label)
        count = positive_count if label == 1 else n_instances - positive_count
        if count > len(members):
            raise ValueError(
                f"Need {count} rows of class {label}, but UCI data has {len(members)}"
            )
        selected.extend(rng.choice(members, size=count, replace=False).tolist())
    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    x = frame.iloc[selected][FEATURES].to_numpy(dtype=float)
    y = y_all[selected]
    return x, y


def make_qnode():
    """Paper's two-layer, 5-qubit feature map with circular CNOT entanglers."""
    dev = qml.device("default.qubit", wires=5, shots=None)

    @qml.qnode(dev)
    def circuit(x):
        # Rightmost layer in |psi> = Uent RY(2x) Uent [RZ(x^2) RY(x)] |0>.
        for wire in range(5):
            qml.RY(x[wire], wires=wire)
            qml.RZ(x[wire] ** 2, wires=wire)
        for wire in range(5):
            qml.CNOT(wires=[wire, (wire + 1) % 5])
        for wire in range(5):
            qml.RY(2.0 * x[wire], wires=wire)
        for wire in range(5):
            qml.CNOT(wires=[wire, (wire + 1) % 5])
        return [qml.expval(qml.PauliZ(wire)) for wire in range(5)]

    return circuit


def quantum_features(x: np.ndarray, circuit) -> np.ndarray:
    return np.asarray([circuit(row) for row in x], dtype=float)


def ridge() -> RidgeClassifier:
    return RidgeClassifier(alpha=1.0, class_weight="balanced")


def draw_stratified(y: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    chosen: list[int] = []
    labels, counts = np.unique(y, return_counts=True)
    for label, count in zip(labels, counts):
        n = int(round(m * count / len(y)))
        n = min(n, int(count))
        chosen.extend(rng.choice(np.flatnonzero(y == label), n, replace=False).tolist())
    if len(chosen) < m:
        rest = np.setdiff1d(np.arange(len(y)), chosen)
        chosen.extend(rng.choice(rest, m - len(chosen), replace=False).tolist())
    elif len(chosen) > m:
        chosen = rng.choice(chosen, m, replace=False).tolist()
    return np.asarray(chosen, dtype=int)


def sample_random(y: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(len(y), size=m, replace=False)


def sample_representative(x: np.ndarray, m: int, seed: int) -> np.ndarray:
    centers = KMeans(n_clusters=m, n_init=10, random_state=seed).fit(x).cluster_centers_
    distances = ((centers[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    order = np.argsort(distances, axis=1)
    selected: list[int] = []
    used: set[int] = set()
    for row in order:
        idx = next((int(i) for i in row if int(i) not in used), None)
        if idx is not None:
            selected.append(idx)
            used.add(idx)
    return np.asarray(selected, dtype=int)


def sample_active(
    x: np.ndarray, y: np.ndarray, m: int, rng: np.random.Generator
) -> np.ndarray:
    """Margin sampling; random 20-row seed (stratified fallback if one class)."""
    initial = min(20, m)
    selected = rng.choice(len(y), size=initial, replace=False).tolist()
    if len(np.unique(y[selected])) < 2:
        selected = draw_stratified(y, initial, rng).tolist()
    selected_set = set(selected)
    while len(selected) < m:
        model = ridge().fit(x[selected], y[selected])
        pool = np.asarray([i for i in range(len(y)) if i not in selected_set], dtype=int)
        margins = np.abs(model.decision_function(x[pool]))
        batch = min(10, m - len(selected))
        added = pool[np.argsort(margins)[:batch]]
        selected.extend(added.tolist())
        selected_set.update(added.tolist())
    return np.asarray(selected, dtype=int)


def score_record(
    y_true: np.ndarray,
    prediction: np.ndarray,
    score: np.ndarray,
    y_selected: np.ndarray,
) -> dict[str, float]:
    return {
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
        "selected_positive_pct": 100.0 * float(np.mean(y_selected)),
    }


def evaluate(
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_selected: np.ndarray,
) -> dict[str, float]:
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    if hasattr(model, "decision_function"):
        score = model.decision_function(x_test)
    else:
        score = model.predict_proba(x_test)[:, 1]
    return score_record(y_test, prediction, score, y_selected)


def run(args) -> None:
    x, y = load_ai4i(args.instances, args.data_seed)
    circuit = make_qnode()
    rows: list[dict] = []
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent / output
    output.mkdir(parents=True, exist_ok=True)
    detail_path = output / "qfs_multiseed_detail.csv"

    for split_seed in range(args.seed_start, args.seed_start + args.seeds):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed)
        for fold, (train_idx, test_idx) in enumerate(cv.split(x, y), start=1):
            x_train_raw, x_test_raw = x[train_idx], x[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = MinMaxScaler(feature_range=(0.0, np.pi))
            x_train = scaler.fit_transform(x_train_raw)
            x_test = scaler.transform(x_test_raw)

            # The paper extracts q(x) before subset selection. This evaluates
            # quantum features for every training-fold row, so smaller m does
            # not reduce quantum evaluations under the reported protocol.
            q_train = quantum_features(x_train, circuit)
            q_test = quantum_features(x_test, circuit)
            xq_train = np.concatenate([x_train, q_train], axis=1)
            xq_test = np.concatenate([x_test, q_test], axis=1)

            for m in SAMPLE_SIZES:
                if m > len(train_idx):
                    continue
                rng = np.random.default_rng(split_seed * 1000 + fold * 10 + m)
                selectors = {
                    "Random": lambda: sample_random(y_train, m, rng),
                    "Stratified": lambda: draw_stratified(y_train, m, rng),
                    "Representative": lambda: sample_representative(x_train, m, split_seed + fold),
                    "Active": lambda: sample_active(x_train, y_train, m, rng),
                }
                selected_by_strategy = {}
                for strategy, select in selectors.items():
                    t0 = time.perf_counter()
                    chosen = select()
                    selection_ms = (time.perf_counter() - t0) * 1000.0
                    selected_by_strategy[strategy] = chosen
                    values = evaluate(
                        ridge(), xq_train[chosen], y_train[chosen], xq_test, y_test, y_train[chosen]
                    )
                    rows.append({
                        "seed": split_seed, "fold": fold, "strategy": strategy,
                        "model": "QFS-Aug Ridge", "m": m,
                        "selection_ms": selection_ms, **values,
                    })

                # Paired, like-for-like quantum/classical comparison.
                chosen = selected_by_strategy["Stratified"]
                values = evaluate(
                    ridge(), x_train[chosen], y_train[chosen], x_test, y_test, y_train[chosen]
                )
                rows.append({
                    "seed": split_seed, "fold": fold, "strategy": "Stratified",
                    "model": "Classical-Raw Ridge", "m": m,
                    "selection_ms": np.nan, **values,
                })

            # Full-data references, one record per seed/fold.
            full_values = evaluate(
                ridge(), xq_train, y_train, xq_test, y_test, y_train
            )
            rows.append({
                "seed": split_seed, "fold": fold, "strategy": "Full",
                "model": "QFS-Aug Full Ridge", "m": len(train_idx),
                "selection_ms": np.nan, **full_values,
            })
            rf_values = evaluate(
                RandomForestClassifier(
                    n_estimators=300, class_weight="balanced", random_state=split_seed + fold,
                    n_jobs=-1,
                ),
                x_train, y_train, x_test, y_test, y_train,
            )
            rows.append({
                "seed": split_seed, "fold": fold, "strategy": "Full",
                "model": "Classical-Raw RandomForest", "m": len(train_idx),
                "selection_ms": np.nan, **rf_values,
            })
            # Checkpoint after every fold so an interrupted run keeps completed work.
            pd.DataFrame(rows).to_csv(detail_path, index=False)
            print(f"seed={split_seed} fold={fold}/5 complete", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(detail_path, index=False)

    summary = (
        detail.groupby(["model", "strategy", "m"], as_index=False)
        .agg(**{f"{metric}_mean": (metric, "mean") for metric in METRICS},
             **{f"{metric}_std": (metric, "std") for metric in METRICS},
             selected_positive_pct_mean=("selected_positive_pct", "mean"),
             selected_positive_pct_std=("selected_positive_pct", "std"),
             selection_ms_mean=("selection_ms", "mean"),
             selection_ms_std=("selection_ms", "std"))
    )
    summary.to_csv(output / "qfs_multiseed_summary.csv", index=False)
    write_tests(detail, output / "qfs_paired_tests.csv")
    print(f"Saved results under: {output.resolve()}", flush=True)


def write_tests(detail: pd.DataFrame, destination: Path) -> None:
    """Tests use each seed's mean over its five folds as one paired observation."""
    tests: list[dict] = []
    qfs = detail[detail.model == "QFS-Aug Ridge"]
    for m in SAMPLE_SIZES:
        slab = qfs[qfs.m == m]
        for metric in METRICS:
            seed_means = slab.groupby(["seed", "strategy"])[metric].mean()
            pivot = seed_means.unstack("strategy")
            if all(name in pivot for name in STRATEGIES) and len(pivot) >= 3:
                stat, p = friedmanchisquare(*(pivot[name].to_numpy() for name in STRATEGIES))
                tests.append({"test": "Friedman", "comparison": "four QFS strategies",
                              "m": m, "metric": metric, "statistic": stat,
                              "p_value": p, "pairs": len(pivot), "unit": "seed mean across 5 folds"})
                for other in ("Stratified", "Representative", "Active"):
                    stat, p = safe_wilcoxon(pivot[other], pivot["Random"])
                    tests.append({"test": "Wilcoxon paired", "comparison": f"{other} vs Random",
                                  "m": m, "metric": metric, "statistic": stat,
                                  "p_value": p, "pairs": len(pivot), "unit": "seed mean across 5 folds"})

        paired = detail[(detail.m == m) & (detail.strategy == "Stratified")]
        seed_means = paired.groupby(["seed", "model"])["f1"].mean()
        wide = seed_means.unstack("model")
        a, b = "QFS-Aug Ridge", "Classical-Raw Ridge"
        if a in wide and b in wide and len(wide.dropna(subset=[a, b])) >= 3:
            pair = wide.dropna(subset=[a, b])
            stat, p = safe_wilcoxon(pair[a], pair[b])
            tests.append({"test": "Wilcoxon paired", "comparison": "QFS-Aug Stratified vs Classical-Raw Stratified",
                          "m": m, "metric": "f1", "statistic": stat,
                          "p_value": p, "pairs": len(pair), "unit": "seed mean across 5 folds"})
    result = pd.DataFrame(tests)
    # Holm correction within each metric, sample size, and test family.
    result["p_holm"] = np.nan
    for _, indices in result.groupby(["m", "metric", "test"]).groups.items():
        pvals = result.loc[indices, "p_value"].to_numpy(dtype=float)
        order = np.argsort(pvals)
        adjusted = np.empty(len(pvals), dtype=float)
        running = 0.0
        for rank, position in enumerate(order):
            running = max(running, min(1.0, (len(pvals) - rank) * pvals[position]))
            adjusted[position] = running
        result.loc[indices, "p_holm"] = adjusted
    result.to_csv(destination, index=False)


def safe_wilcoxon(left, right) -> tuple[float, float]:
    differences = np.asarray(left) - np.asarray(right)
    if np.allclose(differences, 0):
        return 0.0, 1.0
    result = wilcoxon(left, right, zero_method="wilcox", method="auto")
    return float(result.statistic), float(result.pvalue)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10,
                        help="number of independent 5-fold CV seeds (default: 10)")
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--data-seed", type=int, default=2026,
                        help="seed for the N-row stratified AI4I subset")
    parser.add_argument("--instances", type=int, default=2000)
    parser.add_argument("--output", default="qfs_results")
    args = parser.parse_args()
    if args.seeds < 1 or args.instances < 1000:
        parser.error("--seeds must be positive and --instances must be at least 1000")
    run(args)


if __name__ == "__main__":
    main()
