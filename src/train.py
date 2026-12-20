"""Step 3 - Model building with experimentation tracking.

For each candidate algorithm:
  * tune hyperparameters with randomized search (stratified K-fold, ROC-AUC),
  * log every tuning trial (params + CV score) to MLflow as a nested run,
  * log the tuned model's test metrics to its parent run.

The best algorithm (by cross-validated ROC-AUC) then gets a business-cost
decision threshold chosen on out-of-fold training predictions, is evaluated on
the held-out test set, and is saved to models/ for the pipeline to commit.
"""
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
import evaluate

warnings.filterwarnings("ignore", category=FutureWarning)


def candidates(pos_weight: float) -> dict:
    """Algorithms allowed by the rubric, with their search spaces."""
    s = config.SEED
    return {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=s),
            {"max_depth": randint(2, 15), "min_samples_leaf": randint(5, 200),
             "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"]},
        ),
        "Bagging": (
            BaggingClassifier(DecisionTreeClassifier(random_state=s), random_state=s, n_jobs=-1),
            {"n_estimators": randint(50, 150), "max_samples": uniform(0.3, 0.5),
             "max_features": uniform(0.5, 0.5),
             "estimator__min_samples_leaf": randint(5, 100)},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=s, n_jobs=-1),
            {"n_estimators": randint(100, 300), "max_depth": [None, 4, 6, 8, 12],
             "min_samples_leaf": randint(5, 100), "max_features": ["sqrt", "log2", 0.6],
             "class_weight": [None, "balanced"]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=s),
            {"n_estimators": randint(50, 250), "learning_rate": loguniform(0.01, 1.0)},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=s),
            {"n_estimators": randint(50, 250), "learning_rate": loguniform(0.02, 0.3),
             "max_depth": randint(2, 5), "subsample": uniform(0.6, 0.4),
             "min_samples_leaf": randint(10, 200)},
        ),
        "XGBoost": (
            XGBClassifier(random_state=s, n_jobs=-1, eval_metric="logloss", verbosity=0,
                          tree_method="hist"),
            {"n_estimators": randint(100, 500), "learning_rate": loguniform(0.01, 0.3),
             "max_depth": randint(2, 7), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 20),
             "scale_pos_weight": [1.0, pos_weight]},
        ),
    }


def to_py(v):
    """Make numpy scalars JSON/MLflow friendly."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def setup_mlflow():
    config.MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(config.MLFLOW_EXPERIMENT,
                                 artifact_location=config.MLFLOW_ARTIFACT_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)


def main() -> int:
    train = pd.read_csv(config.TRAIN_FILE)
    test = pd.read_csv(config.TEST_FILE)
    X_train, y_train = train[config.FEATURES], train[config.TARGET]
    X_test, y_test = test[config.FEATURES], test[config.TARGET]
    print(f"Loaded train {X_train.shape} and test {X_test.shape} from "
          f"{config.PROCESSED_DIR.relative_to(config.ROOT)}")

    setup_mlflow()
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # ---- baseline: always predict the majority class (faulty)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_metrics = evaluate.classification_metrics(y_test, dummy.predict_proba(X_test)[:, 1])
    with mlflow.start_run(run_name="Baseline-AlwaysFaulty"):
        mlflow.log_param("strategy", "most_frequent")
        mlflow.log_metrics({f"test_{k}": v for k, v in dummy_metrics.items()})
    print(f"\nBaseline (always faulty): accuracy {dummy_metrics['accuracy']:.4f}, "
          f"F1 {dummy_metrics['f1']:.4f}, ROC-AUC 0.5")

    results, tuning_rows, fitted, test_probas = [], [], {}, {}
    for name, (estimator, space) in candidates(pos_weight).items():
        print(f"\nTuning {name} ({config.N_ITER} trials x {config.CV_FOLDS} folds)...")
        search = RandomizedSearchCV(
            estimator, space, n_iter=config.N_ITER, scoring=config.PRIMARY_METRIC,
            cv=cv, random_state=config.SEED, n_jobs=-1, refit=True,
        )
        with mlflow.start_run(run_name=name):
            t0 = time.perf_counter()
            search.fit(X_train, y_train)
            tune_seconds = time.perf_counter() - t0
            mlflow.log_metric("tuning_time_s", tune_seconds)
            cvr = pd.DataFrame(search.cv_results_)

            # one nested run per trial: every tuned parameter set is logged
            for i, row in cvr.iterrows():
                params = {k.replace("param_", ""): to_py(row[k])
                          for k in cvr.columns if k.startswith("param_")}
                with mlflow.start_run(run_name=f"{name}-trial-{i:02d}", nested=True):
                    mlflow.log_params(params)
                    mlflow.log_metrics({"cv_roc_auc_mean": row["mean_test_score"],
                                        "cv_roc_auc_std": row["std_test_score"],
                                        "fit_time_s": row["mean_fit_time"]})
                tuning_rows.append({"model": name, "trial": i,
                                    "cv_roc_auc_mean": row["mean_test_score"],
                                    "cv_roc_auc_std": row["std_test_score"],
                                    "rank": int(row["rank_test_score"]),
                                    "params": json.dumps(params)})

            best = search.best_estimator_
            proba = best.predict_proba(X_test)[:, 1]
            m = evaluate.classification_metrics(y_test, proba)
            mlflow.log_params({f"best_{k}": to_py(v) for k, v in search.best_params_.items()})
            mlflow.log_metric("cv_roc_auc", search.best_score_)
            mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})

        fitted[name], test_probas[name] = best, proba
        results.append({"model": name, "cv_roc_auc": search.best_score_,
                        "test_roc_auc": m["roc_auc"], "test_accuracy": m["accuracy"],
                        "test_precision": m["precision"], "test_recall": m["recall"],
                        "test_f1": m["f1"], "tuning_time_s": round(tune_seconds, 1),
                        "best_params": json.dumps(
                            {k: to_py(v) for k, v in search.best_params_.items()})})
        print(f"  best CV ROC-AUC {search.best_score_:.4f} | test ROC-AUC {m['roc_auc']:.4f} "
              f"| test accuracy {m['accuracy']:.4f} | {tune_seconds:.0f}s")

    comparison = pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.round(4).to_csv(config.MODEL_COMPARISON, index=False)
    pd.DataFrame(tuning_rows).round(4).to_csv(config.TUNING_LOG, index=False)
    print("\nModel comparison (sorted by CV ROC-AUC):")
    print(comparison.drop(columns="best_params").round(4).to_string(index=False))

    # ---- select best by cross-validated ROC-AUC (never by test score)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    print(f"\nSelected model: {best_name}")

    # ---- decision threshold on out-of-fold TRAIN predictions (recall-target policy)
    oof = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, sweep = evaluate.tune_threshold(y_train.values, oof)
    test_proba = test_probas[best_name]
    at_default = evaluate.classification_metrics(y_test, test_proba, 0.5)
    at_tuned = evaluate.classification_metrics(y_test, test_proba, threshold)
    print(f"Decision threshold (max precision with OOF recall >= {config.TARGET_RECALL:.0%}): "
          f"{threshold:.2f}")
    sweep.round(4).to_csv(config.REPORTS_DIR / "threshold_sweep.csv", index=False)

    # ---- cost analysis: when does the model beat "inspect every engine"?
    # Model cost FN*Cfn + FP*Cfp  <  inspect-all cost N0*Cfp  <=>  Cfn/Cfp < TN/FN
    cost_analysis = {
        "cost_false_negative": config.COST_FALSE_NEGATIVE,
        "cost_false_positive": config.COST_FALSE_POSITIVE,
        "break_even_ratio_at_0.5": at_default["tn"] / max(at_default["fn"], 1),
        "break_even_ratio_at_tuned": at_tuned["tn"] / max(at_tuned["fn"], 1),
        "cost_per_engine_inspect_all": dummy_metrics["cost_per_engine"],
        "cost_per_engine_model_at_0.5": at_default["cost_per_engine"],
        "cost_per_engine_model_at_tuned": at_tuned["cost_per_engine"],
    }
    print("Cost analysis: model beats 'inspect every engine' only while FN cost / FP cost < "
          f"{cost_analysis['break_even_ratio_at_tuned']:.2f} (at chosen threshold)")

    # ---- interpretability + plots
    perm = permutation_importance(best_model, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=config.SEED, n_jobs=-1)
    importance = pd.Series(perm.importances_mean, index=config.FEATURES)
    figs = [
        evaluate.plot_model_comparison(comparison),
        evaluate.plot_roc_pr(y_test, {n: test_probas[n] for n in comparison["model"]}),
        evaluate.plot_confusion(y_test, test_proba, threshold, best_name),
        evaluate.plot_threshold_sweep(sweep, threshold),
        evaluate.plot_feature_importance(importance, best_name),
    ]

    with mlflow.start_run(run_name=f"BEST-{best_name}"):
        mlflow.set_tag("selected_model", best_name)
        mlflow.log_params({k: to_py(v) for k, v in json.loads(
            comparison.iloc[0]["best_params"]).items()})
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_param("target_recall", config.TARGET_RECALL)
        mlflow.log_metrics({k: v for k, v in cost_analysis.items() if isinstance(v, float)})
        mlflow.log_metrics({f"test_default_{k}": v for k, v in at_default.items()})
        mlflow.log_metrics({f"test_tuned_{k}": v for k, v in at_tuned.items()})
        for f in figs:
            mlflow.log_artifact(str(f), artifact_path="figures")
        mlflow.log_artifact(str(config.MODEL_COMPARISON))
        mlflow.log_artifact(str(config.TUNING_LOG))

    # ---- save model + metadata for the pipeline to commit
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.MODEL_FILE)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "cv_roc_auc",
        "cv_roc_auc": float(comparison.iloc[0]["cv_roc_auc"]),
        "baseline_always_faulty": dummy_metrics,
        "test_at_threshold_0.5": at_default,
        "test_at_tuned_threshold": at_tuned,
        "decision_threshold_policy": f"max precision with OOF recall >= {config.TARGET_RECALL}",
        "cost_analysis": cost_analysis,
        "permutation_importance": importance.round(4).to_dict(),
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2, default=to_py))
    metadata = {
        "model_name": best_name,
        "model_file": config.MODEL_FILE.name,
        "features": config.FEATURES,
        "feature_labels": config.FEATURE_LABELS,
        "target": config.TARGET,
        "positive_class": "1 = faulty / needs maintenance",
        "decision_threshold": threshold,
        "target_recall": config.TARGET_RECALL,
        "cost_false_negative": config.COST_FALSE_NEGATIVE,
        "cost_false_positive": config.COST_FALSE_POSITIVE,
        "best_params": json.loads(comparison.iloc[0]["best_params"]),
        "feature_stats": {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                              "median": float(X_train[c].median()),
                              "p05": float(X_train[c].quantile(0.05)),
                              "p95": float(X_train[c].quantile(0.95))}
                          for c in config.FEATURES},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
    }
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=2, default=to_py))

    print(f"\nTest metrics for {best_name}:")
    print(pd.DataFrame({"baseline (always faulty)": dummy_metrics,
                        "model @ 0.50": at_default,
                        f"model @ {threshold:.2f}": at_tuned}).round(4).to_string())
    print(f"\nSaved {config.MODEL_FILE.relative_to(config.ROOT)}, "
          f"{config.METADATA_FILE.name}, {config.METRICS_FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
