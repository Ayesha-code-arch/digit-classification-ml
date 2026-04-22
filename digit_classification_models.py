"""
Digit Classification Models
==========================

This script implements a suite of classical machine‑learning models to classify
handwritten digits from the scikit‑learn `digits` dataset.  It mirrors the
analysis described in the accompanying coursework report by training and
optimising a variety of classifiers, including logistic regression, support
vector machines, decision trees, random forests, k‑nearest neighbours,
Naïve Bayes, gradient boosting and multi‑layer perceptrons.  Each model
undergoes hyper‑parameter tuning using cross‑validated grid searches and is
evaluated using balanced accuracy and macro‑averaged ROC AUC.

The script is intended to be run from the command line.  It prints a
summary of performance for each classifier and saves ROC curves and
confusion matrices as PNG files in a `figures/` directory.  The script
requires Python 3.8 or later and depends on common scientific Python
packages such as NumPy, scikit‑learn and matplotlib.  See the
requirements.txt in the repository root for installation details.

Usage
-----

Run the script directly from the command line.  There is no need to
pre‑download the dataset, as it ships with scikit‑learn::

    python digit_classification_models.py

Results will be printed to the console and figures saved to disk.

"""

from __future__ import annotations

import os
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def evaluate_model(name: str, model, X_train, X_test, y_train, y_test, *, param_grid: dict | None = None, is_svm: bool = False) -> dict:
    """Train and evaluate a classifier with optional hyper‑parameter tuning.

    Parameters
    ----------
    name : str
        Human‑readable name of the model for reporting.
    model
        An uninitialised scikit‑learn estimator.
    X_train, X_test, y_train, y_test : arraylike
        Training and test splits of the feature matrix and target vector.
    param_grid : dict or None
        Dictionary of hyper‑parameters to search via `GridSearchCV`.  If
        `None` then the model is trained with its default configuration.
    is_svm : bool, default=False
        Whether the estimator is an SVM.  SVMs expose decision scores via
        `decision_function` rather than `predict_proba`.

    Returns
    -------
    dict
        Dictionary containing the trained estimator, balanced accuracy and
        macro‑averaged ROC AUC.
    """
    # Perform grid search if a parameter grid is supplied
    if param_grid:
        search = GridSearchCV(
            model,
            param_grid,
            cv=5,
            scoring="balanced_accuracy",
            n_jobs=-1,
            verbose=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)
        estimator = search.best_estimator_
    else:
        estimator = model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X_train, y_train)

    # Predictions and scores
    y_pred = estimator.predict(X_test)
    # Use decision_function for SVMs and predict_proba for others
    if is_svm:
        scores = estimator.decision_function(X_test)
    else:
        # Some estimators (e.g. DecisionTree) may not implement predict_proba
        try:
            scores = estimator.predict_proba(X_test)
        except AttributeError:
            scores = None

    bal_acc = balanced_accuracy_score(y_test, y_pred)
    # Compute macro‑averaged ROC AUC if scores are available
    if scores is not None:
        # Binarise labels for multi‑class AUC
        n_classes = len(np.unique(y_train))
        y_test_bin = np.zeros((y_test.size, n_classes))
        y_test_bin[np.arange(y_test.size), y_test] = 1
        # For decision_function we need to supply scores of shape (n_samples, n_classes)
        if scores.ndim == 1:
            # Binary case fallback
            scores = np.column_stack([1 - scores, scores])
        auc = roc_auc_score(y_test_bin, scores, average="macro", multi_class="ovr")
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), scores.ravel())
    else:
        auc = np.nan
        fpr, tpr = np.array([0, 1]), np.array([0, 1])

    return {
        "name": name,
        "estimator": estimator,
        "balanced_accuracy": bal_acc,
        "roc_auc_macro": auc,
        "fpr": fpr,
        "tpr": tpr,
    }


def plot_roc_curve(result: dict, directory: pathlib.Path) -> None:
    """Save an ROC curve figure for the given model results."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(result["fpr"], result["tpr"], label=f"{result['name']} (AUC = {result['roc_auc_macro']:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve – {result['name']}")
    ax.legend(loc="lower right")
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"roc_{result['name'].replace(' ', '_').lower()}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(result: dict, X_test, y_test, directory: pathlib.Path) -> None:
    """Save a confusion matrix figure for the given model results."""
    cm = confusion_matrix(y_test, result["estimator"].predict(X_test))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix – {result['name']}")
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"confusion_{result['name'].replace(' ', '_').lower()}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # Load the digits dataset
    digits = load_digits()
    X = digits.data
    y = digits.target

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define the models and their hyper‑parameter grids
    models = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=10000, multi_class="ovr"),
            {"C": [0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
            {
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 5],
                "criterion": ["gini", "entropy"],
            },
            False,
        ),
        (
            "Support Vector Machine",
            SVC(decision_function_shape="ovr", probability=True, random_state=42),
            {
                "C": [0.1, 1, 10],
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"],
            },
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [50, 100],
                "max_depth": [None, 10],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "criterion": ["gini", "entropy"],
            },
            False,
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=42),
            {
                "n_estimators": [50, 100],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
            },
            False,
        ),
        (
            "k‑Nearest Neighbours",
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]},
            False,
        ),
        (
            "Naïve Bayes",
            GaussianNB(),
            None,
            False,
        ),
        (
            "Multi‑layer Perceptron",
            MLPClassifier(max_iter=200, random_state=42),
            {
                "hidden_layer_sizes": [(100,), (50, 50)],
                "activation": ["relu", "tanh"],
                "alpha": [0.0001, 0.001],
            },
            False,
        ),
    ]

    results = []
    for name, model, params, is_svm in models:
        print(f"Training {name}…")
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test, param_grid=params, is_svm=is_svm)
        results.append(res)
        print(f"  Balanced accuracy: {res['balanced_accuracy']:.4f}")
        if not np.isnan(res['roc_auc_macro']):
            print(f"  Macro ROC AUC: {res['roc_auc_macro']:.4f}")
        else:
            print("  Macro ROC AUC: N/A (no probability estimates available)")

    # Create figures directory
    fig_dir = pathlib.Path("figures")
    for result in results:
        plot_roc_curve(result, fig_dir)
        plot_confusion_matrix(result, X_test, y_test, fig_dir)

    # Print summary table
    print("\nSummary of model performance:")
    for result in results:
        auc_str = f"{result['roc_auc_macro']:.4f}" if not np.isnan(result['roc_auc_macro']) else "N/A"
        print(f"{result['name']:<25} Balanced Acc = {result['balanced_accuracy']:.4f}, Macro AUC = {auc_str}")


if __name__ == "__main__":
    main()