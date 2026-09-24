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

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, NumericType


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

# columns that are metadata/artifacts, never real features, even though their dtype
# would otherwise route them into the numeric or categorical branches below
NON_FEATURE_COLS = {"from_file"}


def process_labels_gold_table(snapshot_date_str, silver_loan_daily_directory, gold_label_store_directory, spark, dpd, mob):

    # prepare arguments
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    # connect to silver table
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = silver_loan_daily_directory + partition_name
    df = spark.read.parquet(filepath)
    print('loaded from:', filepath, 'row count:', df.count())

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
    df.write.mode("overwrite").parquet(filepath,partitionBy = 'snapshot_date')
    # df.toPandas().to_parquet(filepath,
    #           compression='gzip')
    print('saved to:', filepath)

    return df


def process_features_gold_table(
    snapshot_date_str,
    silver_loan_daily_directory,
    silver_financials_directory,
    silver_clickstream_directory,
    silver_attributes_directory,
    gold_feature_store_directory,
    gold_label_store_directory,
    spark,
    dpd=30,
    mob=6,
):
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

    # ---- spine: one row per (loan_id, month_index, feature snapshot_date) ----
    spine_df = (
        loan_df
        .withColumn("month_index", F.explode(F.sequence(F.lit(1), F.lit(months_lookback))))
        .withColumn("snapshot_date", F.add_months(col("loan_start_date"), col("month_index")).cast(DateType()))
    )

    # ---- read every monthly silver partition at once (wildcard unions them) ----
    financials_all = spark.read.parquet(silver_financials_directory + "*")
    clickstream_all = spark.read.parquet(silver_clickstream_directory + "*")
    attributes_all = spark.read.parquet(silver_attributes_directory + "*")

    monthly_features_df = (
        financials_all
        .join(clickstream_all, on=["Customer_ID", "snapshot_date"], how="outer")
        .join(attributes_all, on=["Customer_ID", "snapshot_date"], how="outer")
    )

    # ---- attach whatever feature data exists for each loan's relative month ----
    silver_long_df = spine_df.join(monthly_features_df, on=["Customer_ID", "snapshot_date"], how="left")

    id_cols = {"loan_id", "Customer_ID", "snapshot_date", "month_index", "loan_start_date"}
    non_binary_strings = {"Type_of_Loan_list", "Occupation"}

    numeric_cols = [f.name for f in silver_long_df.schema.fields
                    if isinstance(f.dataType, NumericType)
                    and f.name not in id_cols and f.name not in NON_FEATURE_COLS]
    string_cols = [f.name for f in silver_long_df.schema.fields
                   if isinstance(f.dataType, StringType)
                   and f.name not in id_cols and f.name not in non_binary_strings
                   and f.name not in NON_FEATURE_COLS]

    # ---- numeric: avg (+ std, except Age) over however many months actually exist ----
    # "_rolling5m" marks the intended lookback window (loan_start_date + 1..5 months);
    # rolling_window_start/end record the *actual* calendar span covered, for sanity-checking
    # that the window lines up with loan_start_date on inspection.
    agg_exprs = [
        F.countDistinct("month_index").alias("months_available"),
        F.min("snapshot_date").alias("rolling_window_start"),
        F.max("snapshot_date").alias("rolling_window_end"),
    ]
    for c in numeric_cols:
        agg_exprs.append(F.avg(c).alias(f"{c}_avg_rolling5m"))
        if c != "Age":
            agg_exprs.append(F.stddev(c).alias(f"{c}_std_rolling5m"))

    gold_df = silver_long_df.groupBy("loan_id", "Customer_ID").agg(*agg_exprs)

    numeric_agg_cols = [c for c in gold_df.columns if c.endswith("_rolling5m")]
    for c in numeric_agg_cols:
        gold_df = gold_df.withColumn(f"{c}_was_null", col(c).isNull().cast(IntegerType()))
    gold_df = gold_df.fillna(-999, subset=numeric_agg_cols)

    # ---- categoricals: most recent available snapshot per loan ----
    w = Window.partitionBy("loan_id").orderBy(col("month_index").desc())
    latest_df = (
        silver_long_df
        .withColumn("rn", F.row_number().over(w))
        .filter(col("rn") == 1)
        .select("loan_id", *string_cols, "Occupation", "Type_of_Loan_list")
    )

    for c in string_cols:
        distinct_vals = [r[0] for r in latest_df.select(c).distinct().collect() if r[0] is not None]
        for v in distinct_vals:
            latest_df = latest_df.withColumn(f"{c}_{sanitize(v)}", (col(c) == v).cast(IntegerType()))
        latest_df = latest_df.drop(c)

    # ---- Occupation -> segment binaries, with an explicit "unknown" bucket ----
    # coalesce catches both a true-null Occupation (silver already nulls the "_______" marker)
    # and, defensively, any occupation string not covered by OCCUPATION_SEGMENTS.
    occ_map_expr = F.create_map([F.lit(x) for pair in OCCUPATION_SEGMENTS.items() for x in pair])
    latest_df = latest_df.withColumn(
        "occupation_segment",
        F.coalesce(occ_map_expr[col("Occupation")], F.lit("unknown"))
    )
    occupation_segment_values = sorted(set(OCCUPATION_SEGMENTS.values())) + ["unknown"]
    for seg in occupation_segment_values:
        latest_df = latest_df.withColumn(f"occupation_{seg}", (col("occupation_segment") == seg).cast(IntegerType()))
    latest_df = latest_df.drop("Occupation", "occupation_segment")

    # ---- Type_of_Loan_list -> risk-informed segment binaries ----
    for seg in sorted(set(LOAN_SEGMENTS.values())):
        types_in_seg = [t for t, s in LOAN_SEGMENTS.items() if s == seg]
        latest_df = latest_df.withColumn(
            f"has_{seg}_loan",
            F.when(
                F.size(F.array_intersect(col("Type_of_Loan_list"), F.array(*[F.lit(t) for t in types_in_seg]))) > 0, 1
            ).otherwise(0)
        )
    latest_df = latest_df.drop("Type_of_Loan_list")

    gold_df = gold_df.join(latest_df, on="loan_id", how="left")

    # ---- attach the label produced above ----
    gold_df = gold_df.join(labels_df.select("loan_id", "label", "label_def"), on="loan_id", how="inner")

    # ---- save gold feature table ----
    partition_name = "gold_feature_store_" + snapshot_date_str.replace('-', '_') + '.parquet'
    filepath = gold_feature_store_directory + partition_name
    gold_df.write.mode("overwrite").parquet(filepath)
    print('saved to:', filepath)

    return gold_df
