import copy
import json
import logging
import os
import pickle
from datetime import date, datetime

import numpy as np
import pandas as pd
import pyspark
import pyspark.sql.functions as F
import sklearn
import xgboost as xgb
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.logger import setup_logging
from utils.ml_data_split import timesplit, month_cv_folds
from utils.model_config import (config, oot_keys, lr_C_grid, xgb_param_dist, xgb_n_iter, min_gini_uplift)
from utils.woe import fit_woe, apply_woe

logger = logging.getLogger(__name__)


MODEL_BANK_DIR = "model_bank"
FEATURE_STORE_DIR = "datamart/gold/feature_store"
LABEL_STORE_DIR = "datamart/gold/label_store"


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def get_spark():
    spark = pyspark.sql.SparkSession.builder \
        .appName("model_train") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_data(spark) -> dict:
    """Join gold features and labels from the train start onwards, then split into train / oot1..3."""
    start = config["split_period"]["train"][0]
    load_cols = (["Customer_ID", "snapshot_date"] + config["fe_cols"] + config["numeric_cols"]
                 + config["one_hot_cols"] + config["has_flags"])

    labels = spark.read.parquet(f"{LABEL_STORE_DIR}/*.parquet") \
        .filter(F.col("snapshot_date") >= start).select("Customer_ID", "snapshot_date", "label")
    features = spark.read.parquet(f"{FEATURE_STORE_DIR}/*.parquet") \
        .filter(F.col("snapshot_date") >= start).select(*load_cols)

    full_data = features.join(labels, ["Customer_ID", "snapshot_date"], "left").toPandas()
    full_data["snapshot_date"] = pd.to_datetime(full_data["snapshot_date"])
    logger.info(f"loaded {len(full_data)} rows, {full_data.shape[1]} columns from the gold stores")

    splits = timesplit(full_data, config["split_period"], "snapshot_date")
    for name, df in splits.items():
        logger.info(f"  {name}: {len(df)} rows, default rate {df['label'].mean():.3f}")
    return splits


def data_stats(y_train, y_oot) -> dict:
    return {
        "train": {"rows": len(y_train), "default_rate": round(y_train.mean(), 4)},
        **{k: {"rows": len(y_oot[k]), "default_rate": round(y_oot[k].mean(), 4)} for k in oot_keys},
    }


def holdout_results(model, X_train, y_train, X_oot, y_oot) -> dict:
    """Gini on train and on each holdout month, plus the holdout mean used for model selection."""
    results = {"gini_train": gini(y_train, model.predict_proba(X_train)[:, 1])}
    for k in oot_keys:
        results[f"gini_{k}"] = gini(y_oot[k], model.predict_proba(X_oot[k])[:, 1])
    results["gini_oot_mean"] = float(np.mean([results[f"gini_{k}"] for k in oot_keys]))
    return results


def baseline(model, X_train) -> dict:
    """Training score distribution: monitoring computes PSI against these decile edges."""
    scores = model.predict_proba(X_train)[:, 1]
    return {"score_bins": np.quantile(scores, np.linspace(0, 1, 11)).tolist(), "score_mean": float(scores.mean())}


def save_artefact(artefact: dict) -> str:
    os.makedirs(MODEL_BANK_DIR, exist_ok=True)
    path = os.path.join(MODEL_BANK_DIR, artefact["model_version"] + ".pkl")
    with open(path, "wb") as f:
        pickle.dump(artefact, f)
    logger.info(f"saved: {path}")
    return path


def train_logreg(splits: dict) -> tuple:
    """WoE (fitted on train) -> impute -> scale -> L1-logistic; C chosen by the one-standard-error rule."""
    woe_maps, iv_table = fit_woe(splits["train"], config["woe_vars"])
    logger.info(f"WoE fitted on train for {len(woe_maps)} variables")
    splits_woe = {name: apply_woe(df, woe_maps) for name, df in splits.items()}

    lr_features = config["fe_cols"] + config["numeric_cols"] + [v + "_woe" for v in config["woe_vars"]]
    X_train, y_train = splits_woe["train"][lr_features], splits_woe["train"]["label"]
    X_oot = {k: splits_woe[k][lr_features] for k in oot_keys}
    y_oot = {k: splits_woe[k]["label"] for k in oot_keys}

    lr_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(penalty="l1", solver="liblinear", C=1.0,
                                          class_weight=config["class_weight"],
                                          random_state=config["random_state"])),
    ])

    # tune C on expanding-window monthly folds cut from the TRAIN window only
    folds = month_cv_folds(splits_woe["train"], n_splits=config["cv"]["n_splits"])
    cv_rows = []
    for C in lr_C_grid:
        fold_ginis, fold_kept = [], []
        for tr, va in folds:
            pipe = clone(lr_pipeline).set_params(classifier__C=C)
            pipe.fit(tr[lr_features], tr["label"])
            fold_ginis.append(gini(va["label"], pipe.predict_proba(va[lr_features])[:, 1]))
            fold_kept.append((pipe.named_steps["classifier"].coef_[0] != 0).sum())
        cv_rows.append({"C": C, "cv_gini_mean": np.mean(fold_ginis), "cv_gini_std": np.std(fold_ginis),
                        "features_kept": np.mean(fold_kept)})
    cv_table = pd.DataFrame(cv_rows)

    # one-standard-error rule: the most regularised C within 1 SE of the best mean Gini
    cv_table["cv_gini_se"] = cv_table["cv_gini_std"] / np.sqrt(config["cv"]["n_splits"])
    best_row = cv_table.loc[cv_table["cv_gini_mean"].idxmax()]
    threshold = best_row["cv_gini_mean"] - best_row["cv_gini_se"]
    best_C = cv_table.loc[cv_table["cv_gini_mean"] >= threshold, "C"].min()
    logger.info(f"logreg CV:\n{cv_table.round(3).to_string(index=False)}")
    logger.info(f"highest mean at C={best_row['C']}, 1-SE threshold={threshold:.3f} -> chosen C={best_C}")

    # refit on the full train window, evaluate on the holdout months
    lr_pipeline.set_params(classifier__C=best_C)
    lr_pipeline.fit(X_train, y_train)
    results = holdout_results(lr_pipeline, X_train, y_train, X_oot, y_oot)
    coefs = pd.Series(lr_pipeline.named_steps["classifier"].coef_[0], index=lr_features)
    logger.info(f"logreg: L1 kept {(coefs != 0).sum()} of {len(coefs)} features | "
                f"train Gini {results['gini_train']:.3f} | holdout Gini {results['gini_oot_mean']:.3f}")

    lr_config = copy.deepcopy(config)
    lr_config["lr_features"] = lr_features
    artefact = {
        "model": lr_pipeline,                       # imputer + scaler + L1-logistic in ONE object
        "model_type": "logistic_l1",
        "model_version": "credit_model_logreg_" + date.today().strftime("%Y%m%d"),
        "woe_maps": woe_maps,                       # train-fitted, applied unchanged at inference
        "features": lr_features,
        "config": lr_config,
        "tuning": {"cv_method": config["cv"], "cv_table": cv_table.to_dict("records"),
                   "selection_rule": "one-standard-error", "best_C": best_C},
        "selected_features": coefs[coefs != 0].to_dict(),
        "iv_table": iv_table.to_dict("records"),
        "data_stats": data_stats(y_train, y_oot),
        "results": results,
        "baseline": baseline(lr_pipeline, X_train),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "library_versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    return save_artefact(artefact), results


def train_xgboost(splits: dict) -> tuple:
    """Raw features (no WoE, no scaling); random search on the same monthly folds as logistic."""
    xgb_features = config["fe_cols"] + config["numeric_cols"] + config["one_hot_cols"] + config["has_flags"]
    xgb_train = splits["train"].reset_index(drop=True)          # positional index, needed for cv_splits
    X_train, y_train = xgb_train[xgb_features], xgb_train["label"]
    X_oot = {k: splits[k][xgb_features] for k in oot_keys}
    y_oot = {k: splits[k]["label"] for k in oot_keys}

    # the same month folds as logistic, converted to row positions for sklearn's cv=
    cv_splits = [
        (xgb_train.index[xgb_train["snapshot_date"].isin(tr["snapshot_date"].unique())].to_numpy(),
         xgb_train.index[xgb_train["snapshot_date"].isin(va["snapshot_date"].unique())].to_numpy())
        for tr, va in month_cv_folds(xgb_train, n_splits=config["cv"]["n_splits"])
    ]

    search = RandomizedSearchCV(
        xgb.XGBClassifier(eval_metric="logloss", random_state=config["random_state"], n_jobs=-1),
        param_distributions=xgb_param_dist,
        n_iter=xgb_n_iter,
        scoring="roc_auc",
        cv=cv_splits,
        random_state=config["random_state"],
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    best = search.best_index_
    cv_gini = 2 * search.cv_results_["mean_test_score"][best] - 1
    train_fold_gini = 2 * search.cv_results_["mean_train_score"][best] - 1
    logger.info(f"xgboost best params: {search.best_params_}")
    logger.info(f"xgboost CV Gini {cv_gini:.3f} | train-fold Gini {train_fold_gini:.3f} (gap = memorisation)")

    xgb_model = search.best_estimator_                           # refit on the full train window by the search
    results = holdout_results(xgb_model, X_train, y_train, X_oot, y_oot)
    logger.info(f"xgboost: train Gini {results['gini_train']:.3f} | holdout Gini {results['gini_oot_mean']:.3f}")

    artefact = {
        "model": xgb_model,
        "model_type": "xgboost",
        "model_version": "credit_model_xgb_" + date.today().strftime("%Y%m%d"),
        "features": xgb_features,                                # raw columns, no WoE at inference
        "config": copy.deepcopy(config),
        "tuning": {"cv_method": config["cv"], "search": "RandomizedSearchCV", "n_iter": xgb_n_iter,
                   "param_dist": xgb_param_dist, "best_params": xgb_model.get_params(),
                   "cv_gini": cv_gini, "train_fold_gini": train_fold_gini},
        "feature_importance": pd.Series(xgb_model.feature_importances_, index=xgb_features)
                                .sort_values(ascending=False).to_dict(),
        "data_stats": data_stats(y_train, y_oot),
        "results": results,
        "baseline": baseline(xgb_model, X_train),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "library_versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
    }
    return save_artefact(artefact), results


def select_champion(lr_path, lr_results, xgb_path, xgb_results) -> dict:
    """Promote XGBoost only if it beats logistic on the holdout by a clear margin; write registry.json."""
    lr_gini, xgb_gini = lr_results["gini_oot_mean"], xgb_results["gini_oot_mean"]
    uplift = xgb_gini - lr_gini
    if uplift >= min_gini_uplift:
        champion, challenger = xgb_path, lr_path
        reason = f"XGBoost holdout Gini beats logistic by {uplift:.3f} (>= {min_gini_uplift})"
    else:
        champion, challenger = lr_path, xgb_path
        reason = f"XGBoost uplift {uplift:.3f} < {min_gini_uplift}: keep the more explainable logistic model"

    registry = {
        "production_model": os.path.basename(champion),      # what inference loads
        "challenger_model": os.path.basename(challenger),    # kept for rollback / business override
        "train_period": config["split_period"]["train"],
        "holdout_months": [config["split_period"][k] for k in oot_keys],
        "selection_rule": f"promote XGBoost only if holdout Gini beats logistic by >= {min_gini_uplift}",
        "selection_reason": reason,
        "holdout_gini": {"logreg": round(lr_gini, 4), "xgb": round(xgb_gini, 4)},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = os.path.join(MODEL_BANK_DIR, "registry.json")
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)
    logger.info(f"registry saved: {path} -> production model {registry['production_model']} ({reason})")
    return registry


def main():
    logger.info("=== training start ===")
    spark = None
    try:
        spark = get_spark()
        splits = load_data(spark)
        lr_path, lr_results = train_logreg(splits)
        xgb_path, xgb_results = train_xgboost(splits)
        select_champion(lr_path, lr_results, xgb_path, xgb_results)
        logger.info("=== training done ===")
    except Exception:
        logger.exception("training failed")
        raise
    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    setup_logging()
    main()
