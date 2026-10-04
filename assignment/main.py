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

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType

import utils.data_processing_bronze_table
import utils.data_processing_silver_table
import utils.data_processing_gold_table
from utils.logger import setup_logging

import logging

setup_logging()
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------------------
# Initialize SparkSession
# driver.memory bumped from Spark's 1G default to 5G-- the gold layer re-reads every monthly
# -------------------------------------------------------------------------------------

spark = pyspark.sql.SparkSession.builder \
    .appName("dev") \
    .master("local[*]") \
    .config("spark.driver.memory", "5g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# set up config
start_date_str = "2023-01-01"
end_date_str = "2024-12-01"

# generate list of dates to process
def generate_first_of_month_dates(start_date_str, end_date_str):
    # Convert the date strings to datetime objects
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")

    first_of_month_dates = []


    current_date = datetime(start_date.year, start_date.month, 1)

    while current_date <= end_date:

        first_of_month_dates.append(current_date.strftime("%Y-%m-%d"))

        if current_date.month == 12:
            current_date = datetime(current_date.year + 1, 1, 1)
        else:
            current_date = datetime(current_date.year, current_date.month + 1, 1)

    return first_of_month_dates

dates_str_lst = generate_first_of_month_dates(start_date_str, end_date_str)
logger.info(f"dates to process: {dates_str_lst}")

# ------------------------------------------------------------------------------------------
#                       **************  Config Settings  **************
# ---- one source of truth for the 4 file types, driving bronze + silver + the gold join ----
# ------------------------------------------------------------------------------------------
FILE_TYPES = ["loan_daily", "clickstream", "attributes", "financials"]

SOURCE_CSV = {
    "loan_daily": "data/lms_loan_daily.csv",
    "clickstream": "data/feature_clickstream.csv",
    "attributes": "data/features_attributes.csv",
    "financials": "data/features_financials.csv",
}

BRONZE_DIRS = {ft: f"datamart/bronze_{ft}/" for ft in FILE_TYPES}
SILVER_DIRS = {ft: f"datamart/silver/{ft}/" for ft in FILE_TYPES}

for d in list(BRONZE_DIRS.values()) + list(SILVER_DIRS.values()):
    os.makedirs(d, exist_ok=True)

# ----------------------------
#           Bronze layer
# ---------------------------
# run bronze backfill -- every file type, every month
for file_type in FILE_TYPES:
    for date_str in dates_str_lst:
        utils.data_processing_bronze_table.process_bronze_table(
            date_str, SOURCE_CSV[file_type], BRONZE_DIRS[file_type], spark, file_type
        )

# ----------------------------
#           Silver layer
# ---------------------------

# run silver backfill -- every file type, every month
for file_type in FILE_TYPES:
    for date_str in dates_str_lst:
        utils.data_processing_silver_table.process_silver_table(
            date_str, BRONZE_DIRS[file_type], SILVER_DIRS[file_type], spark, file_type
        )

# ----------------------------------------------------------------------------------------------------------------
#         Safeguard to prevent py4j.protocol.Py4JNetworkError: Answer from Java side is empty
# ---------------------------------------------------------------------------------------------------------------
spark.catalog.clearCache()

# ----------------------------
#           Gold layer
# ---------------------------
# create gold datalake
gold_label_store_directory = "datamart/gold/label_store/"
gold_feature_store_directory = "datamart/gold/feature_store/"

os.makedirs(gold_label_store_directory, exist_ok=True)
os.makedirs(gold_feature_store_directory, exist_ok=True)


# ----------------------------
#   Important Note !!!
# ---------------------------
# early snapshot dates won't have any mob=6 loans yet, so some months will save 0 rows --
# that's expected, not a bug, given the mob=6 cohort only exists once loans are old enough.

# ------------------------------------------------------------------------------------
#  Note the code crash once, and i am implementing a cache to persist into memory 
#  to reduce any possibilites of the code crashing.
#  From a sweat free assignment to real life engineering ~~~
# -----------------------------------------------------------------------------------

# read + cache the full history of each source ONCE, instead of re-reading from disk on
# every one of the 24 loop iterations below -- this is what exhausted the driver heap
# and crashed the JVM last run.
financials_all = spark.read.parquet(SILVER_DIRS["financials"] + "*").drop("snapshot_date").cache()
clickstream_all = spark.read.parquet(SILVER_DIRS["clickstream"] + "*").cache()
attributes_all = spark.read.parquet(SILVER_DIRS["attributes"] + "*").drop("snapshot_date").cache()


for date_str in dates_str_lst:
    utils.data_processing_gold_table.process_features_gold_table(
        date_str,
        SILVER_DIRS["loan_daily"],
        financials_all,
        clickstream_all,
        attributes_all,
        gold_feature_store_directory,
        gold_label_store_directory,
        spark,
        dpd=30,
        mob=6,
        lookback_months=3,  # clickstream months strictly before loan_start_date
    )

# -----------------------
# There are columns that are created to identify if they were null columns previously
# Recommended to query in this manner  below without requiring those columns
# abit of overengineering....was done.. perhaps too much
# features_df = spark.read.parquet("datamart/gold/feature_store/*parquet")
# features_df =  features_df.select(features_df.colRegex('`^(?!.*_null$).*$`'))
# -----------------------

# -----------------------------------------
#   Inpersist the memory to free up ram
# again to safeguard any crashes
# ----------------------------------------
financials_all.unpersist()
clickstream_all.unpersist()
attributes_all.unpersist()


label_files = glob.glob(os.path.join(gold_label_store_directory, "*"))
label_df = spark.read.option("header", "true").parquet(*label_files)
logger.info(f"label_store row_count: {label_df.count()}")
# label_df.show()

feature_files = glob.glob(os.path.join(gold_feature_store_directory, "*"))
feature_df = spark.read.option("header", "true").parquet(*feature_files)
logger.info(f"feature_store row_count: {feature_df.count()}")
# feature_df.show()

spark.stop()