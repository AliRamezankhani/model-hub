"""Step 3a: the 10 scikit-learn algorithms we compare.

Each entry is an unfitted classifier. compare.py wraps every one of them in
the same Pipeline (preprocessing + classifier), so the only thing that differs
between runs is the algorithm itself.

Settings are deliberately close to the defaults. This is a first comparison,
not a tuning exercise. random_state is fixed wherever the algorithm uses one.
"""
from __future__ import annotations

from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def get_algorithms() -> dict:
    """Return {name: unfitted classifier} in a fixed order."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNeighbors": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=SEED),
        "GaussianNB": GaussianNB(),
        # SVC is the slowest on 24,000 rows. No probability=True: that would run an
        # extra internal cross-validation. ROC AUC uses decision_function instead.
        "SVC": SVC(kernel="rbf", random_state=SEED),
    }
