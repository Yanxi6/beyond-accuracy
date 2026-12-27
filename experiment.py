"""One fixed protocol. The outer labels are used for scoring after decisions are frozen."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from dataset import check_features
from metrics import decide, evaluate, matrix, paired_intervals, select_cutoff

SEED = 42
CANDIDATES = ("Majority", "Logistic", "Random forest", "XGB", "XGB weighted", "XGB SMOTENC")
PLAIN = "Selected / argmax"
TUNED = "Selected / rule"


def pipeline(X, name):
    """Use the same XGBoost settings in the three balancing experiments."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    scale = ColumnTransformer([("number", StandardScaler(), numeric)],
                              remainder="passthrough").set_output(transform="pandas")
    encode = ColumnTransformer([
        ("numeric", "passthrough", list(range(len(numeric)))),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(range(len(numeric), X.shape[1]))),
    ])
    if name == "Majority":
        estimator = DummyClassifier(strategy="most_frequent")
    elif name == "Logistic":
        estimator = LogisticRegression(max_iter=1500)
    elif name == "Random forest":
        estimator = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    elif name in CANDIDATES:
        estimator = XGBClassifier(n_estimators=100, learning_rate=.05, max_depth=3,
                                  subsample=.9, colsample_bytree=.9, reg_lambda=1,
                                  objective="multi:softprob", eval_metric="mlogloss",
                                  n_jobs=1, random_state=SEED)
    else:
        raise ValueError(f"Unknown model: {name}")
    sampler = "passthrough"
    if name == "XGB SMOTENC":
        sampler = SMOTENC(categorical_features=list(range(len(numeric), X.shape[1])),
                          random_state=SEED, k_neighbors=3)
    return Pipeline([("scale", scale), ("resample", sampler),
                     ("encode", encode), ("model", estimator)])


def fit_predict(X, y, train, valid, name):
    if np.intersect1d(train, valid).size:
        raise ValueError("Training and evaluation overlap")
    training_y = y[train]
    if set(training_y) != {0, 1, 2}:
        raise ValueError("Training fold is missing a class")
    model = pipeline(X, name)
    options = {}
    if name == "XGB weighted":
        options["model__sample_weight"] = compute_sample_weight("balanced", training_y)
    model.fit(X.iloc[train], training_y, **options)
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("Probability columns are out of order")
    return model.predict_proba(X.iloc[valid])


def choose_on_development(X, y, fold):
    """No outer evaluation rows enter this function."""
    splits = list(StratifiedKFold(3, shuffle=True, random_state=SEED + fold).split(X, y))
    candidates = {}
    for name in CANDIDATES:
        p = np.full((len(y), 3), np.nan)
        for train, valid in splits:
            p[valid] = fit_predict(X, y, train, valid, name)
        candidates[name] = (evaluate(y, p), p)

    def rank(name):
        r = candidates[name][0]
        return r["macro_f1"], r["recall_2"], -r["log_loss"]

    winner = max(CANDIDATES, key=rank)
    cutoff, curve = select_cutoff(y, candidates[winner][1])
    return winner, cutoff, curve


def run(X, y, exclude=None, draws=2000):
    """Each included group receives one prediction from an outer held-out fold."""
    check_features(X)
    y = np.asarray(y)
    if y.shape != (len(X),) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Pass one valid label per group")
    y = y.astype(int)
    keep = np.ones(len(y), dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    if keep.shape != y.shape or np.min(np.bincount(y[keep], minlength=3)) < 10:
        raise ValueError("Check the exclusion mask or minority class size")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probabilities = {k: np.full((len(y), 3), np.nan) for k in (*CANDIDATES, PLAIN)}
    policies = np.full(len(y), -1, dtype=int)
    seen = np.zeros(len(y), dtype=int)
    folds, curves = [], []
    for fold, (train, test) in enumerate(cv.split(X, y), 1):
        # Exclude after defining outer folds to keep other groups in their original fold.
        train, test = train[keep[train]], test[keep[test]]
        winner, threshold, curve = choose_on_development(X.iloc[train], y[train], fold)
        curves.extend(dict(fold=fold, model=winner, **r) for r in curve)
        for name in CANDIDATES:
            probabilities[name][test] = fit_predict(X, y, train, test, name)
        selected = probabilities[winner][test]
        probabilities[PLAIN][test] = selected
        policies[test] = decide(selected, threshold)
        seen[test] += 1
        folds.append(dict(fold=fold, n=len(test), selected=winner,
                          cutoff="argmax" if threshold is None else f"{threshold:.2f}",
                          f1_before=evaluate(y[test], selected)["macro_f1"],
                          f1_after=evaluate(y[test], selected, policies[test])["macro_f1"]))
    if not np.array_equal(seen, keep.astype(int)):
        raise ValueError("Outer folds failed the coverage check")

    y = y[keep]
    probabilities = {k: v[keep] for k, v in probabilities.items()}
    predictions = {k: decide(v) for k, v in probabilities.items()}
    probabilities[TUNED] = probabilities[PLAIN]
    predictions[TUNED] = policies[keep]
    results = [dict(model=k, **evaluate(y, p, predictions[k])) for k, p in probabilities.items()]
    matrices = {k: matrix(y, pred).tolist() for k, pred in predictions.items()}
    intervals = paired_intervals(y, predictions[PLAIN], predictions[TUNED], draws=draws)
    return dict(results=pd.DataFrame(results).set_index("model"), folds=pd.DataFrame(folds),
                validation=pd.DataFrame(curves), intervals=pd.DataFrame(intervals),
                matrices=matrices)
