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
import argparse
import logging

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType

logger = logging.getLogger(__name__)


def process_bronze_table(snapshot_date_str:str,source_path:str, bronze_lms_directory:str, spark, file_type: str):
    """
    snapshot_date : YYYY-mm-dd
    source_path: path of files
    bronze_lms_directory: pathway to export
    spark: sparkconnect
    file_type: 
    """
    # prepare arguments
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # connect to source back end - IRL connect to back end source system
    csv_file_path = source_path

    # load data - IRL ingest from back end source system
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True).filter(col('snapshot_date') == snapshot_date)
    logger.info(f"{snapshot_date_str} row count: {df.count()}")

    # save bronze table to datamart - IRL connect to database to write
    partition_name = f"bronze_{file_type}_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = bronze_lms_directory + partition_name
    df.toPandas().to_csv(filepath, index=False)
    logger.info(f"saved to: {filepath}")

    return df