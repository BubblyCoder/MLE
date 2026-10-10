import pandas as pd
import numpy as np


"""

Train : snapshots 2023-09-01 to 2024-09-01 (inclusive, 13 monthly snapshots) to take into account all forms of seasonality.
OOT1  : snapshot 2024-10
OOT2  : snapshot 2024-11
OOT3  : snapshot 2024-12


Split on snapshot_date (the mob-6 label observation month); features are taken as of
loan_start_date, 6 months earlier.
"""
date_col = 'snapshot_date'
label_col = 'label'

default_split_period = {
    "train": ["2023-09-01","2024-09-01"],
    "oot1": ["2024-10-01","2024-10-31"],
    "oot2": ["2024-11-01","2024-11-30"],
    "oot3": ["2024-12-01","2024-12-31"]
}


# ---------------------------------
# Create Function to split the data
# ---------------------------------

def timesplit(df: pd.DataFrame, split_period: dict = default_split_period, date_col: str = date_col) -> dict:
    """
    Function to split the data into train and oot sets based on the provided split period.
    
    Parameters:
    df (DataFrame): The input DataFrame to be split.
    split_period (dict): A dictionary containing the start and end dates for each split.
    date_col (str): The name of the column containing the date information.
    
    Returns:
    dict: A dictionary containing the split DataFrames for train and oot sets.
    """
    splits = {}
    
    for key, (start_date, end_date) in split_period.items():
        splits[key] = df[(df[date_col] >= start_date) & (df[date_col] <= end_date)]

    empty = [key for key, part in splits.items() if len(part) == 0]
    if empty:
        raise ValueError(f"Empty splits: {empty}. Check split_period and date_col.")

    return splits

# ------------------------------------------------------------------
# Summary Function to identify the splits and their characteristics
# ------------------------------------------------------------------

def summarise(splits: dict, date_col: str = date_col, label_col: str = label_col) -> pd.DataFrame:
    """One row per split: date range, size, default rate, missing labels.
    This function helps to identify the characteristics of each split, including the date range,
      number of rows, default rate, and missing labels.
    """
    rows = []
    for name, part in splits.items():
        rows.append({
            "split": name,
            "from": part[date_col].min().date(),
            "to": part[date_col].max().date(),
            "months": part[date_col].nunique(),
            "rows": len(part),
            "defaults": int(part[label_col].sum()),
            "default_rate": round(part[label_col].mean(), 4),
            "missing_labels": int(part[label_col].isna().sum()),
        })
    return pd.DataFrame(rows)

# ------------------------------------------------------------------
# Cross Validation function 
# ------------------------------------------------------------------

def month_cv_folds(train_df, n_splits=4, gap=0, test_months=1, date_col=date_col):
    """
    Function to create cross-validation folds based on months.
    
    Parameters:
    train_df (DataFrame): The training DataFrame to be split into folds. this can be obtained from the timesplit function.
    Where splits['train'] is passed as the train_df parameter.

    n_splits (int): Number of splits/folds to create.

    gap (int): Number of months to skip between the training and testing sets. defaulted to 0

    test_months (int): Number of months to include in the testing set. Defaulted to 1 month

    date_col (str): The name of the column containing the date information. Defaulted to 'snapshot_date'.
    
    Returns:
    list: A list of tuples containing the training and testing DataFrames for each fold.
    

    Also note that the function TimeSeriesSplit from sklearn can be used to create time series cross-validation folds. 
    For more information, refer to the documentation:
    https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
    """
    folds = []
    unique_months = sorted(train_df[date_col].dt.to_period('M').unique())
    
    for i in range(n_splits):
        test_start_idx = -1 * (i + 1) * test_months - gap
        test_end_idx = -1 * i * test_months - gap if i > 0 else None
        
        test_months_range = unique_months[test_start_idx:test_end_idx]
        train_months_range = unique_months[:test_start_idx]
        
        train_fold = train_df[train_df[date_col].dt.to_period('M').isin(train_months_range)]
        test_fold = train_df[train_df[date_col].dt.to_period('M').isin(test_months_range)]
        
        folds.append((train_fold, test_fold))
    
    return folds

