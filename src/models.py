"""
Model definitions (Part 2) and hyperparameter search spaces (Part 3).

Five algorithms from four families. The SVM of Task 03 is not used here: it took minutes to train and
two minutes to score the test set, which is too slow for an interactive app.
"""
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Short keys are used for file names and in the app.
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Gradient Boosting (HistGB)",
    "xgboost": "XGBoost",
}


def make_model(key, n_jobs=-1):
    """Default (untuned) model for each key."""
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=n_jobs, random_state=RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, eval_metric="logloss",
                                 n_jobs=n_jobs, random_state=RANDOM_STATE),
    }[key]


# (search type, parameter grid / distributions, n_iter for RandomizedSearchCV)
SEARCH_SPACES = {
    "logistic_regression": ("grid", {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"]}, None),
    "decision_tree": ("grid", {
        "model__max_depth": [6, 9, 12, 15, None],
        "model__min_samples_leaf": [1, 10, 30, 60],
        "model__criterion": ["gini", "entropy"]}, None),
    "random_forest": ("random", {
        "model__n_estimators": [150, 250],
        "model__max_depth": [16, 24, 32],
        "model__min_samples_leaf": [2, 4, 8],
        "model__max_features": ["sqrt", 0.3],
        "model__class_weight": [None, "balanced_subsample"]}, 10),
    "hist_gradient_boosting": ("random", {
        "model__learning_rate": loguniform(0.03, 0.3),
        "model__max_iter": randint(200, 600),
        "model__max_leaf_nodes": randint(20, 120),
        "model__min_samples_leaf": randint(10, 80),
        "model__l2_regularization": loguniform(1e-3, 10),
        "model__class_weight": [None, "balanced"]}, 20),
    "xgboost": ("random", {
        "model__n_estimators": randint(200, 600),
        "model__max_depth": randint(4, 11),
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.4, 0.6),
        "model__min_child_weight": randint(1, 8),
        "model__gamma": uniform(0, 1),
        "model__scale_pos_weight": [1, 1.5, 2, 2.6]}, 25),
}
