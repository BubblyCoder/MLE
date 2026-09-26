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


def process_silver_table(snapshot_date_str, bronze_lms_directory, silver_loan_daily_directory, spark, file_type: str):
    """
    snapshot_date_str: YYYY-mm-dd
    bronze_lms_directory: pathway to bronze csvs (per file_type, mirrors process_bronze_table)
    silver_loan_daily_directory: pathway to export silver parquet
    spark: sparkconnect
    file_type: 'loan_daily' | 'clickstream' | 'attributes' | 'financials'
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    partition_name = f"bronze_{file_type}_" + snapshot_date_str.replace('-', '_') + '.csv'
    filepath = bronze_lms_directory + partition_name
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    logger.info(f"loaded from: {filepath} row count: {df.count()}")

    if file_type == 'loan_daily':
        column_type_map = {
            "loan_id": StringType(),
            "Customer_ID": StringType(),
            "loan_start_date": DateType(),
            "tenure": IntegerType(),
            "installment_num": IntegerType(),
            "loan_amt": FloatType(),
            "due_amt": FloatType(),
            "paid_amt": FloatType(),
            "overdue_amt": FloatType(),
            "balance": FloatType(),
            "snapshot_date": DateType(),
        }
        for column, new_type in column_type_map.items():
            df = df.withColumn(column, col(column).cast(new_type))

        # augment data: add month on book
        df = df.withColumn("mob", col("installment_num").cast(IntegerType()))

        # augment data: add days past due
        df = df.withColumn("installments_missed", F.ceil(col("overdue_amt") / col("due_amt")).cast(IntegerType())).fillna(0)
        df = df.withColumn("first_missed_date", F.when(col("installments_missed") > 0, F.add_months(col("snapshot_date"), -1 * col("installments_missed"))).cast(DateType()))
        df = df.withColumn("dpd", F.when(col("overdue_amt") > 0.0, F.datediff(col("snapshot_date"), col("first_missed_date"))).otherwise(0).cast(IntegerType()))

    elif file_type == 'clickstream':
        column_type_map = {"Customer_ID": StringType(), "snapshot_date": DateType()}
        column_type_map.update({f"fe_{i}": IntegerType() for i in range(1, 21)})
        for column, new_type in column_type_map.items():
            df = df.withColumn(column, col(column).cast(new_type))

    elif file_type == 'attributes':
        column_type_map = {"Customer_ID": StringType(), "Age": IntegerType(), "Occupation": StringType(), "snapshot_date": DateType()}
        for column, new_type in column_type_map.items():
            df = df.withColumn(column, col(column).cast(new_type))

        df = (
            df.withColumn(
                "Age",
                F.when(F.col("Age") < 0, None)  # negative ages e.g. -500
                 .otherwise(F.col("Age"))
            )
            .withColumn(
                "Occupation",
                F.when(F.regexp_replace(F.col("Occupation"), '_', "") == '', F.lit(None))
                 .otherwise(F.col("Occupation"))
            )
            .drop("SSN")  # remove PII
            .drop("Name")
        )

    elif file_type == 'financials':
        column_type_map = {"Customer_ID": StringType(), "snapshot_date": DateType()}
        for column, new_type in column_type_map.items():
            df = df.withColumn(column, col(column).cast(new_type))

        # ---- columns with a stray trailing "_" artifact, e.g. "71617.92_" ----
        trailing_underscore_cols = {
            "Annual_Income": FloatType(),
            "Num_of_Loan": IntegerType(),
            "Num_of_Delayed_Payment": IntegerType(),
            "Outstanding_Debt": FloatType(),
        }
        for column, new_type in trailing_underscore_cols.items():
            df = df.withColumn(column, F.regexp_replace(F.col(column), '_$', '').cast(new_type))

        # Num_of_Loan can't be negative -- treat is as null
        df = df.withColumn("Num_of_Loan", F.when(F.col("Num_of_Loan") < 0, None).otherwise(F.col("Num_of_Loan")))

        # ---- columns where a literal "_" is the missing-value marker ----
        for column in ["Changed_Credit_Limit", "Credit_Mix"]:
            df = df.withColumn(column, F.when(F.col(column) == '_', F.lit(None)).otherwise(F.col(column)))
        # Changed_Credit_Limit is otherwise numeric; negative values are legitimate (credit limit decreased)
        df = df.withColumn("Changed_Credit_Limit", F.col("Changed_Credit_Limit").cast(FloatType()))

        # ---- "__value__" style garbage placeholders, e.g. "__10000__" / "__-333...__" ----
        for column in ["Amount_invested_monthly", "Monthly_Balance"]:
            df = df.withColumn(
                column,
                F.when(F.col(column).rlike(r'^__.*__$'), F.lit(None)).otherwise(F.col(column))
            ).withColumn(column, F.col(column).cast(FloatType()))

        # ---- Num_Bank_Accounts: ----
   
        df = df.withColumn("Num_Bank_Accounts", F.col("Num_Bank_Accounts").cast(IntegerType()))
        df = df.withColumn("Num_Bank_Accounts", F.when(F.col("Num_Bank_Accounts") == -1, None).otherwise(F.col("Num_Bank_Accounts")))

        df = df.withColumn("Num_Credit_Inquiries", F.col("Num_Credit_Inquiries").cast(IntegerType()))

        # ---- Type_of_Loan: "A, B, and C" -> clean, deduped list per row ----
        df = df.withColumn(
            "Type_of_Loan_list",
            F.when(F.col("Type_of_Loan").isNull(), F.array())
             .otherwise(
                 F.array_distinct(
                     F.transform(
                         F.split(F.regexp_replace(F.col("Type_of_Loan"), r'\band\s+', ''), ','),
                         lambda x: F.trim(x)
                     )
                 )
             )
        ).drop('Type_of_Loan')

        # ---- Credit_History_Age: "X Years and Y Months" -> total months ----
        df = df.withColumn(
            "Credit_History_Age_Months",
            F.when(
                F.col("Credit_History_Age").isNotNull(),
                F.regexp_extract(F.col("Credit_History_Age"), r'(\d+)\s+Years', 1).cast(IntegerType()) * 12
                + F.regexp_extract(F.col("Credit_History_Age"), r'(\d+)\s+Months', 1).cast(IntegerType())
            )
        ).drop('Credit_History_Age')

        # ---- Payment_Behaviour: garbage values like "!@9#%8" -> null ----
        df = df.withColumn(
            "Payment_Behaviour",
            F.when(F.col("Payment_Behaviour").rlike(r'[^A-Za-z_ ]'), F.lit(None)).otherwise(F.col("Payment_Behaviour"))
        )

        # ---- remaining numeric columns: straightforward cast ----
        remaining_type_map = {
            "Monthly_Inhand_Salary": FloatType(),
            "Num_Credit_Card": IntegerType(),
            "Interest_Rate": IntegerType(),
            "Delay_from_due_date": IntegerType(),
            "Credit_Utilization_Ratio": FloatType(),
            "Payment_of_Min_Amount": StringType(),
            "Total_EMI_per_month": FloatType(),
        }
        for column, new_type in remaining_type_map.items():
            df = df.withColumn(column, F.col(column).cast(new_type))

    # save silver table - IRL connect to database to write
    partition_name = f"silver_{file_type}_" + snapshot_date_str.replace('-', '_') + '.parquet'
    filepath = silver_loan_daily_directory + partition_name
    df.write.mode("overwrite").parquet(filepath)
    logger.info(f"saved to: {filepath}")

    return df
