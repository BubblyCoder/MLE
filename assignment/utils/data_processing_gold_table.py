import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pprint
import pyspark
import pyspark.sql.functions as F
from pyspark.sql import Window
import argparse
import logging

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, NumericType

logger = logging.getLogger(__name__)


def sanitize(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


OCCUPATION_SEGMENTS = {
    "Developer": "stem", "Engineer": "stem", "Scientist": "stem", "Architect": "stem",
    "Doctor": "healthcare",
    "Accountant": "business_finance", "Manager": "business_finance", "Entrepreneur": "business_finance",
    "Lawyer": "legal",
    "Teacher": "education",
    "Journalist": "creative_media", "Writer": "creative_media",
    "Media_Manager": "creative_media", "Musician": "creative_media",
    "Mechanic": "trades",
}

LOAN_SEGMENTS = {
    "Mortgage Loan": "secured", "Auto Loan": "secured", "Home Equity Loan": "secured",
    "Personal Loan": "unsecured_consumer", "Debt Consolidation Loan": "unsecured_consumer",
    "Payday Loan": "subprime_signal", "Credit-Builder Loan": "subprime_signal",
    "Student Loan": "education",
    "Not Specified": "unknown",
}

# fixed, hardcoded per column -- NOT derived per-run from .distinct(). If category discovery
# ran fresh every month, a rare value missing from one month's ~500-loan cohort would silently
# add or drop a one-hot column, giving different months' gold_feature_store files different
# schemas. Values below are the full universe confirmed against the raw source data.
STATIC_CATEGORICAL_VALUES = {
    "Credit_Mix": ["Bad", "Good", "Standard"],
    "Payment_of_Min_Amount": ["NM", "No", "Yes"],
    "Payment_Behaviour": [
        "High_spent_Large_value_payments",
        "High_spent_Medium_value_payments",
        "High_spent_Small_value_payments",
        "Low_spent_Large_value_payments",
        "Low_spent_Medium_value_payments",
        "Low_spent_Small_value_payments",
    ],
}


def process_labels_gold_table(snapshot_date_str, silver_loan_daily_directory, gold_label_store_directory, spark, dpd, mob):

    # prepare arguments
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    # connect to silver table
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = silver_loan_daily_directory + partition_name
    df = spark.read.parquet(filepath)
    logger.info(f"loaded from: {filepath} row count: {df.count()}")

    # get customer at mob
    df = df.filter(col("mob") == mob)

    # get label
    df = df.withColumn("label", F.when(col("dpd") >= dpd, 1).otherwise(0).cast(IntegerType()))
    df = df.withColumn("label_def", F.lit(str(dpd)+'dpd_'+str(mob)+'mob').cast(StringType()))

    # select columns to save
    df = df.select("loan_id", "Customer_ID", "label", "label_def", "snapshot_date")

    # save gold table - IRL connect to database to write
    partition_name = "gold_label_store_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = gold_label_store_directory + partition_name
    df.write.mode("overwrite").parquet(filepath)
    # df.toPandas().to_parquet(filepath,
    #           compression='gzip')
    logger.info(f"saved to: {filepath}")

    return df


def process_features_gold_table(
    snapshot_date_str,
    silver_loan_daily_directory,
    financials_all,
    clickstream_all,
    attributes_all,
    gold_feature_store_directory,
    gold_label_store_directory,
    spark,
    dpd=30,
    mob=6,
    occupation_segments=OCCUPATION_SEGMENTS,
    loan_segments=LOAN_SEGMENTS,
):
    """
    financials and attributes are NOT monthly time series -- each Customer_ID has exactly
    ONE row across the entire dataset (confirmed: 12,500 rows == 12,500 unique customers in
    each source). snapshot_date there is just a random partition bucket, not a recurring
    refresh. So they're joined in as static, single-value-per-customer features -- no
    rolling window, no avg/std.

    clickstream IS a genuine monthly time series (24 rows per customer, one per month), so
    it's the only source that gets the rolling-5-month (months 1..5 relative to loan_start_date)
    avg/std treatment.
    """
    # reuse the existing label logic unchanged -- also writes gold_label_store as before
    labels_df = process_labels_gold_table(
        snapshot_date_str, silver_loan_daily_directory, gold_label_store_directory, spark, dpd, mob
    )

    # pull loan_start_date for the same mob-cohort loans, to build the relative month window
    loan_partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-', '_') + '.parquet'
    loan_filepath = silver_loan_daily_directory + loan_partition_name
    loan_df = (
        spark.read.parquet(loan_filepath)
        .filter(col("mob") == mob)
        .select("loan_id", "Customer_ID", "loan_start_date")
    )

    months_lookback = mob - 1  # months 1..5 when mob=6

    # =====================================================================
    # 1. clickstream -- genuine monthly history -> rolling 5-month avg/std
    # =====================================================================
    spine_df = (
        loan_df
        .withColumn("month_index", F.explode(F.sequence(F.lit(1), F.lit(months_lookback))))
        .withColumn("snapshot_date", F.add_months(col("loan_start_date"), col("month_index")).cast(DateType()))
    )

    clickstream_long_df = spine_df.join(clickstream_all, on=["Customer_ID", "snapshot_date"], how="left")

    clickstream_id_cols = {"loan_id", "Customer_ID", "snapshot_date", "month_index", "loan_start_date"}
    clickstream_numeric_cols = [
        f.name for f in clickstream_long_df.schema.fields
        if isinstance(f.dataType, NumericType) and f.name not in clickstream_id_cols
    ]

    # "_rolling5m" marks the intended lookback window (loan_start_date + 1..5 months);
    # rolling_window_start/end record the *actual* calendar span covered, for sanity-checking
    # that the window lines up with loan_start_date on inspection.
    # NOTE: months_available was removed -- it counted month_index from the spine, which is
    # always 1..5 regardless of whether clickstream actually matched, so it was a constant
    # (always 5) and never measured real data coverage as intended.
    agg_exprs = [
        F.min("snapshot_date").alias("rolling_window_start"),
        F.max("snapshot_date").alias("rolling_window_end"),
    ]
    for c in clickstream_numeric_cols:
        agg_exprs.append(F.avg(c).alias(f"{c}_avg_rolling5m"))
        agg_exprs.append(F.stddev(c).alias(f"{c}_std_rolling5m"))

    clickstream_gold_df = clickstream_long_df.groupBy("loan_id", "Customer_ID").agg(*agg_exprs)

    # NOTE: values are left as null here, not imputed -- -999 would distort a distance/gradient
    # based model (e.g. logistic regression). Impute at training time instead, once you know
    # which model you're fitting.
    rolling_cols = [c for c in clickstream_gold_df.columns if c.endswith("_rolling5m")]
    for c in rolling_cols:
        clickstream_gold_df = clickstream_gold_df.withColumn(f"{c}_was_null", col(c).isNull().cast(IntegerType()))

    # =====================================================================
    # 2. financials + attributes -- static, one row per customer, no window
    # Note: realise that the customer Id doesnt repeat itself it appears in e
    #  file once...
    # =====================================================================
    static_df = (
        loan_df.select("loan_id", "Customer_ID")
        .join(financials_all, on="Customer_ID", how="left")
        .join(attributes_all, on="Customer_ID", how="left")
    )

    static_id_cols = {"loan_id", "Customer_ID"}

    static_numeric_cols = [
        f.name for f in static_df.schema.fields
        if isinstance(f.dataType, NumericType) and f.name not in static_id_cols
    ]

    # preserve missingness as a signal, same as the rolling block above -- these are raw
    # single values (e.g. Amount_invested_monthly, Monthly_Balance) that your silver layer
    # already nulls out for known garbage placeholders. Left as null, not imputed -- see NOTE
    # above the clickstream block.
    for c in static_numeric_cols:
        static_df = static_df.withColumn(f"{c}_was_null", col(c).isNull().cast(IntegerType()))

    # ---- plain categoricals -> one-hot, fixed category list (see STATIC_CATEGORICAL_VALUES) ----
    for c, values in STATIC_CATEGORICAL_VALUES.items():
        for v in values:
            static_df = static_df.withColumn(f"{c}_{sanitize(v)}", (col(c) == v).cast(IntegerType()))
        static_df = static_df.drop(c)

    # ---- Occupation -> segment binaries, with an explicit "unknown" bucket ----
    # coalesce catches both a true-null Occupation (silver already nulls the "_______" marker)
    # and, defensively, any occupation string not covered by occupation_segments.
    occ_map_expr = F.create_map([F.lit(x) for pair in occupation_segments.items() for x in pair])
    static_df = static_df.withColumn(
        "occupation_segment",
        F.coalesce(occ_map_expr[col("Occupation")], F.lit("unknown"))
    )
    occupation_segment_values = sorted(set(occupation_segments.values())) + ["unknown"]
    for seg in occupation_segment_values:
        static_df = static_df.withColumn(f"occupation_{seg}", (col("occupation_segment") == seg).cast(IntegerType()))
    static_df = static_df.drop("Occupation", "occupation_segment")

    # ---- Type_of_Loan_list -> risk-informed segment binaries ----
    for seg in sorted(set(loan_segments.values())):
        types_in_seg = [t for t, s in loan_segments.items() if s == seg]
        static_df = static_df.withColumn(
            f"has_{seg}_loan",
            F.when(
                F.size(F.array_intersect(col("Type_of_Loan_list"), F.array(*[F.lit(t) for t in types_in_seg]))) > 0, 1
            ).otherwise(0)
        )
    static_df = static_df.drop("Type_of_Loan_list")

    # =====================================================================
    # 3. combine -- start from loan_df's full mob-cohort so no loan is dropped
    #    even if its customer has zero clickstream history
    # =====================================================================
    gold_df = (
        loan_df.select("loan_id", "Customer_ID")
        .join(clickstream_gold_df, on=["loan_id", "Customer_ID"], how="left")
        .join(static_df, on=["loan_id", "Customer_ID"], how="left")
        .withColumn("snapshot_date", F.lit(snapshot_date_str).cast(DateType()))
    )

    # NOTE: label is intentionally NOT joined in here -- gold_feature_store stays label-free
    # and reusable. process_labels_gold_table (called above) already wrote gold_label_store
    # separately; join the two at training-set construction time instead. snapshot_date IS
    # included though -- it's the same mob=6 observation date gold_label_store carries, needed
    # for an out-of-time train/test split without requiring a join to labels first.

    # ---- save gold feature table ----
    partition_name = "gold_feature_store_" + snapshot_date_str.replace('-', '_') + '.parquet'
    filepath = gold_feature_store_directory + partition_name
    gold_df.write.mode("overwrite").parquet(filepath)
    logger.info(f"saved to: {filepath}")

    return gold_df
