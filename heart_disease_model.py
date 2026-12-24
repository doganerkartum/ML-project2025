"""Reproduce the random forest experiment on the bundled heart.csv."""

import argparse
import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
TARGET = "HeartDisease"
GRID = {
    "randomforestclassifier__n_estimators": [100, 200],
    "randomforestclassifier__max_depth": [4, 8, None],
    "randomforestclassifier__min_samples_split": [2, 5],
}


def split_data(path, seed):
    data = pd.read_csv(path)
    if TARGET not in data or set(data[TARGET]) != {0, 1}:
        raise ValueError(f"Expected a binary {TARGET} column with labels 0 and 1.")
    if data.isna().any().any():
        raise ValueError("Missing values found. Check the input CSV before training.")
    y = data.pop(TARGET)
    return train_test_split(data, y, test_size=0.2, stratify=y, random_state=seed)


def tune(x, y, seed, grid=GRID):
    encoder = ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                make_column_selector(dtype_include="object"),
            )
        ],
        remainder="passthrough",
    )
    model = make_pipeline(encoder, RandomForestClassifier(random_state=seed))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(
        model, grid, cv=folds, scoring="roc_auc", n_jobs=2, error_score="raise"
    )
    return search.fit(x, y)


def evaluate(search, x, y):
    predictions = search.predict(x)
    scores = search.predict_proba(x)[:, 1]
    metrics = {
        "parameters": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        "selection_cv_auc": round(float(search.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y, predictions)), 4),
        "test_auc": round(float(roc_auc_score(y, scores)), 4),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }
    return metrics, scores


def plot_results(model, x, y, scores, metrics, seed, output):
    # Shuffle original columns so each category group stays together.
    changes = permutation_importance(
        model, x, y, scoring="roc_auc", n_repeats=10, random_state=seed
    )
    ranking = pd.Series(changes.importances_mean, index=x.columns).sort_values()
    fig = Figure(figsize=(12, 4.8), layout="constrained")
    roc, bars = fig.subplots(1, 2)
    fpr, tpr, _ = roc_curve(y, scores)
    roc.plot([0, 1], [0, 1], "--", color="#a8adba")
    roc.plot(fpr, tpr, color="#106f72", lw=2.5)
    roc.fill_between(fpr, tpr, alpha=0.09, color="#106f72")
    roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    roc.set_title(
        f"Holdout ROC  /  AUC {metrics['test_auc']:.3f}",
        loc="left",
        weight="bold",
        pad=14,
    )
    bars.barh(ranking.index, ranking.values, color="#106f72")
    bars.axvline(0, color="#667085", linewidth=0.8)
    bars.set_title("Permutation importance", loc="left", weight="bold", pad=14)
    bars.set_xlabel("Mean drop in ROC AUC after shuffling a column")
    for ax in (roc, bars):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e6eb")
    fig.savefig(output, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/heart.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train, test, y_train, y_test = split_data(args.data, args.seed)
    search = tune(train, y_train, args.seed)
    metrics, scores = evaluate(search, test, y_test)
    metrics.update(
        seed=args.seed,
        train_rows=len(train),
        test_rows=len(test),
        majority_accuracy=round(float((y_test == y_train.mode()[0]).mean()), 4),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    plot_results(
        search.best_estimator_,
        test,
        y_test,
        scores,
        metrics,
        args.seed,
        args.output / "evaluation.png",
    )
    report = json.dumps(metrics, indent=2)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
