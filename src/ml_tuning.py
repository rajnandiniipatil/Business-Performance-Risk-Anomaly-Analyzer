"""Optuna-tuned RandomForest + stability analysis across multiple seeds."""
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from .config import ML_FEATURES

optuna.logging.set_verbosity(optuna.logging.WARNING)


def prepare_ml_data(df):
    d = df.dropna(subset=ML_FEATURES + ["high_risk"]).sort_values("date")
    cutoff = d["date"].quantile(0.8)                 # time-based split: no look-ahead
    train, test = d[d.date <= cutoff], d[d.date > cutoff]
    return (train[ML_FEATURES], train["high_risk"], test[ML_FEATURES], test["high_risk"])


def run_tuning(df, n_trials=15, seeds=(0, 1, 2, 3, 4), progress_cb=None) -> dict:
    Xtr, ytr, Xte, yte = prepare_ml_data(df)
    rows, importances, best_params = [], None, None

    for i, seed in enumerate(seeds):
        def objective(trial):
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 200),
                max_depth=trial.suggest_int("max_depth", 3, 12),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
                random_state=seed, n_jobs=1, class_weight="balanced",
            )
            return cross_val_score(model, Xtr, ytr, cv=TimeSeriesSplit(3),
                                   scoring="roc_auc").mean()

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials)
        model = RandomForestClassifier(**study.best_params, random_state=seed, n_jobs=1,
                                       class_weight="balanced")
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({"seed": seed, "cv_auc": round(study.best_value, 4),
                     "test_accuracy": accuracy_score(yte, pred),
                     "test_f1": f1_score(yte, pred, zero_division=0),
                     "test_auc": roc_auc_score(yte, proba)})
        if i == 0:
            best_params = study.best_params
            importances = pd.DataFrame({"feature": ML_FEATURES,
                                        "importance": model.feature_importances_}
                                       ).sort_values("importance", ascending=False)
        if progress_cb:
            progress_cb((i + 1) / len(seeds))

    runs = pd.DataFrame(rows).round(4)
    summary = runs[["test_accuracy", "test_f1", "test_auc"]].agg(["mean", "std"]).T.round(4)
    baseline = float(1 - yte.mean())       # always predict 'not high risk'
    return {"runs": runs, "summary": summary, "importances": importances,
            "best_params": best_params, "baseline_accuracy": round(baseline, 4),
            "n_train": len(Xtr), "n_test": len(Xte)}
