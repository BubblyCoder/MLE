import argparse
import json
import os
import pickle
from datetime import datetime

import pandas as pd
import pyspark
import pyspark.sql.functions as F

import logging

from utils.logger import setup_logging
from utils.woe import apply_woe

logger = logging.getLogger(__name__)


MODEL_BANK_DIR = "model_bank"
FEATURE_STORE_DIR = "datamart/gold/feature_store"
PREDICTIONS_DIR = "datamart/gold/model_predictions"

#set spark session

def get_spark():
    spark = pyspark.sql.SparkSession.builder \
                    .appName("mode_inference")\
                    .master("local[*]")\
                    .config("spark.driver.memory","4g")\
                    .getOrCreate()
    spark.sparkContext.setLogLevel("Error")
    return spark

def load_features(spark, snapshot_date:str, artefact: dict) -> pd.DataFrame:
    '''
    Read one month's partition from the gold feature store, keeping the raw columns the model needs.
    parameters here
    spark: spark (default)
    snapshot_date: str
    artefact: dict
    '''
    partition = os.path.join(FEATURE_STORE_DIR, f"gold_feature_store_{snapshot_date.replace('-','_')}.parquet")
    if not os.path.exists(partition):
        raise FileNotFoundError(f"No feature store partition for {snapshot_date}: {partition}")

    #config file
    cfg = artefact['config']
    raw_cols = cfg["fe_cols"] + cfg['numeric_cols'] +cfg['one_hot_cols'] +cfg["has_flags"]
    cols = ['Customer_ID','snapshot_date'] + raw_cols

    df =  spark.read.parquet(partition).select(*cols).toPandas()
    logger.info(f"features loaded: {partition} -> {len(df)} rows, {len(raw_cols)} raw columns")

    if df.empty:
        raise ValueError(f"Feature store partition for {snapshot_date} has no rows")
    return df

# Load Model from registry
def load_production_model():
    """Read registry.json to find the production model, then load its artefact."""
    registry_path = os.path.join(MODEL_BANK_DIR, "registry.json")
    if not os.path.exists(registry_path):
        raise FileNotFoundError(f"{registry_path} not found -- run model training first")

    with open(registry_path) as f:
        registry = json.load(f)
    logger.info(f"registry loaded: {registry_path}")

    model_file = registry["production_model"]
    with open(os.path.join(MODEL_BANK_DIR, model_file), "rb") as f:
        artefact = pickle.load(f)

    logger.info(f"production model: {model_file} ({artefact['model_type']}, {len(artefact['features'])} features)")
    return artefact

def predict(features: pd.DataFrame,artefact: dict) -> pd.DataFrame:
    """Rebuild models input exactly in training and score"""
    df = features
    if "woe_maps" in artefact:
        df = apply_woe(df, artefact["woe_maps"])
        logger.info(f"Apply WoE for {len(artefact['woe_maps'])} variables")

    missing = [col for col in artefact['features'] if col not in df.columns]
    if missing:
        raise ValueError(f"column the model expects are missing {missing}")

    # to ensure the feature are in the right order
    X =  df[artefact['features']]
    scores = artefact["model"].predict_proba(X)[:,1]

    return pd.DataFrame({
        "Customer_ID": df["Customer_ID"].values,
        "snapshot_date": df["snapshot_date"].values,
        "model_version": artefact["model_version"],
        "model_type": artefact["model_type"],
        "default_proba": scores,
        "scored_at": datetime.now().isoformat(timespec="seconds"),
    })


def save_predictions(preds: pd.DataFrame, snapshot_date: str, artefact: dict) -> str:
    """One parquet file per model version per month; re-running a month overwrites it."""
    out_dir = os.path.join(PREDICTIONS_DIR, artefact["model_version"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{artefact['model_version']}_predictions_{snapshot_date.replace('-', '_')}.parquet")
    preds.to_parquet(path, index=False)
    logger.info(f"predictions saved: {path} ({len(preds)} rows)")
    return path

#main

def main(snapshot_date: str):
    logger.info(f"=== inference start: {snapshot_date} ===")
    spark = None
    try:
        artefact = load_production_model()
        spark = get_spark()
        features = load_features(spark, snapshot_date,artefact)
        preds = predict(features,artefact)
        logger.info(f"scores: mean={preds['default_proba'].mean():.3f}, "
                    f"min={preds['default_proba'].min():.3f}, max={preds['default_proba'].max():.3f}")

        save_predictions(preds,snapshot_date,artefact)
        logger.info(f"===inference done: {snapshot_date} ===")
    except Exception:
        logger.exception(f"inference failed for {snapshot_date}")
        raise
    finally:
        if spark is not None:
            spark.stop()        


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score one month with the production model")
    parser.add_argument("--snapshotdate", required=True, help="YYYY-MM-DD, first day of the month to score")
    args = parser.parse_args()

    setup_logging()
    main(args.snapshotdate)

