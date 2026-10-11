import argparse
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model_inference import load_production_model, PREDICTIONS_DIR
from utils.logger import setup_logging

logger = logging.getLogger(__name__)


LABEL_STORE_DIR = "datamart/gold/label_store"
MONITORING_DIR = "datamart/gold/model_monitoring"

# --- monitoring thresholds: the refresh SOP written as numbers ---
GINI_ALERT = 0.50          # performance: below this, the model no longer ranks risk well enough
PSI_WATCH = 0.10           # stability: 0.10-0.25 = moderate shift, investigate
PSI_ALERT = 0.25           # stability: above this = significant shift, consider retraining


def load_predictions(snapshot_date: str, artefact: dict) -> pd.DataFrame:
    """The production model's scores for one month (written by model_inference.py)."""
    version = artefact["model_version"]
    path = os.path.join(PREDICTIONS_DIR, version, f"{version}_predictions_{snapshot_date.replace('-', '_')}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no predictions for {snapshot_date}: {path} -- run model_inference.py first")

    preds = pd.read_parquet(path)
    logger.info(f"predictions loaded: {path} -> {len(preds)} rows")
    return preds


def load_labels(snapshot_date: str) -> pd.DataFrame:
    """Actual outcomes (30 dpd at mob 6) for the same month, from the gold label store."""
    path = os.path.join(LABEL_STORE_DIR, f"gold_label_store_{snapshot_date.replace('-', '_')}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no labels for {snapshot_date}: {path}")

    labels = pd.read_parquet(path, columns=["Customer_ID", "snapshot_date", "label"])
    logger.info(f"labels loaded: {path} -> {len(labels)} rows")
    return labels


def psi(train_bins: list, scores: np.ndarray, eps: float = 1e-6) -> float:
    """
    Population Stability Index of this month's scores against the TRAINING score distribution.
    train_bins are the 11 decile edges saved in the artefact, so each training bin holds 10%.
    """
    edges = np.array(train_bins, dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf                    # scores outside the training range still count
    actual = np.histogram(scores, bins=edges)[0] / len(scores)
    expected = np.full(len(edges) - 1, 1 / (len(edges) - 1))
    actual = np.clip(actual, eps, None)                      # avoid log(0) for an empty bin
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def capture_top(y: pd.Series, scores: np.ndarray, top_pct: float = 0.20) -> float:
    """Business view: % of all defaults found among the riskiest top_pct of applicants."""
    n_top = int(np.ceil(len(scores) * top_pct))
    riskiest = np.argsort(-scores)[:n_top]
    return float(100 * y.to_numpy()[riskiest].sum() / y.sum())


def compute_metrics(df: pd.DataFrame, snapshot_date: str, artefact: dict) -> pd.DataFrame:
    """One monitoring row for the month: performance, calibration, stability and alert flags."""
    y, p = df["label"], df["default_proba"].to_numpy()

    gini = 2 * roc_auc_score(y, p) - 1
    psi_value = psi(artefact["baseline"]["score_bins"], p)

    row = {
        "snapshot_date": snapshot_date,
        "model_version": artefact["model_version"],
        "model_type": artefact["model_type"],
        "n_loans": len(df),
        "actual_default_rate": float(y.mean()),
        "mean_predicted_proba": float(p.mean()),             # vs actual_default_rate = calibration
        "gini": gini,
        "capture_top20_pct": capture_top(y, p, 0.20),
        "psi": psi_value,
        "gini_alert": gini < GINI_ALERT,
        "psi_status": "alert" if psi_value >= PSI_ALERT else "watch" if psi_value >= PSI_WATCH else "stable",
        "monitored_at": datetime.now().isoformat(timespec="seconds"),
    }
    return pd.DataFrame([row])


def save_monitoring(result: pd.DataFrame, snapshot_date: str, artefact: dict) -> str:
    """One row per model version per month; re-running a month overwrites it."""
    version = artefact["model_version"]
    out_dir = os.path.join(MONITORING_DIR, version)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{version}_monitoring_{snapshot_date.replace('-', '_')}.parquet")
    result.to_parquet(path, index=False)
    logger.info(f"monitoring saved: {path}")
    return path


def main(snapshot_date: str):
    logger.info(f"=== monitoring start: {snapshot_date} ===")
    try:
        artefact = load_production_model()
        preds = load_predictions(snapshot_date, artefact)
        labels = load_labels(snapshot_date)

        # inner join: only loans that were scored AND have a known outcome can be evaluated
        preds["snapshot_date"] = pd.to_datetime(preds["snapshot_date"])
        labels["snapshot_date"] = pd.to_datetime(labels["snapshot_date"])
        df = preds.merge(labels, on=["Customer_ID", "snapshot_date"], how="inner")
        if df.empty:
            raise ValueError(f"no scored loans with labels for {snapshot_date}")
        if len(df) < len(preds):
            logger.warning(f"{len(preds) - len(df)} scored loans have no label yet and are excluded")

        result = compute_metrics(df, snapshot_date, artefact)
        r = result.iloc[0]
        logger.info(f"gini={r['gini']:.3f} | psi={r['psi']:.3f} ({r['psi_status']}) | "
                    f"default rate actual={r['actual_default_rate']:.3f} vs predicted={r['mean_predicted_proba']:.3f} | "
                    f"top-20% capture={r['capture_top20_pct']:.1f}%")
        if r["gini_alert"]:
            logger.warning(f"PERFORMANCE ALERT: gini {r['gini']:.3f} < {GINI_ALERT}")
        if r["psi_status"] == "alert":
            logger.warning(f"STABILITY ALERT: psi {r['psi']:.3f} >= {PSI_ALERT}")

        save_monitoring(result, snapshot_date, artefact)
        logger.info(f"=== monitoring done: {snapshot_date} ===")
    except Exception:
        logger.exception(f"monitoring failed for {snapshot_date}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor the production model for one month")
    parser.add_argument("--snapshotdate", required=True, help="YYYY-MM-DD, first day of the month to monitor")
    args = parser.parse_args()

    setup_logging()
    main(args.snapshotdate)
