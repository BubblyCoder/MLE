# ---------------------------------------------------------------
# Model training config -- every fact written ONCE.
# Shared by model_train.py; each saved artefact carries a copy, which inference and monitoring use.
# Feature choices: see Feature_Analysis.ipynb (train window only)
# ---------------------------------------------------------------

# --- time windows (the single source of truth for all dates) ---
split_period = {
    "train": ["2023-09-01", "2024-03-31"],   # 7 months: fit, CV, tune
    "oot1":  ["2024-04-01", "2024-04-30"],   # 3 holdout months: final check + model selection
    "oot2":  ["2024-05-01", "2024-05-31"],
    "oot3":  ["2024-06-01", "2024-06-30"],
}
oot_keys = [k for k in split_period if k.startswith("oot")]   # derived: oot1 .. oot3

# monthly inference + monitoring runs (in the DAG, not in training): Apr -> Dec 2024
monitoring_period = ["2024-04-01", "2024-12-31"]

# --- features, grouped by type ---
fe_cols = [f"fe_{i}_avg_rolling3m" for i in [2, 3, 4, 5, 7, 8, 9, 10]]   # clickstream, Spearman-selected

numeric_cols = [
    "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate",
    "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
    "Num_Credit_Inquiries", "Outstanding_Debt", "Credit_Utilization_Ratio", "Total_EMI_per_month",
    "Amount_invested_monthly", "Monthly_Balance", "Credit_History_Age_Months", "Age",
]

# IV >= 0.02 on the train window; occupation dropped (IV 0.004)
one_hot_cols = [
    "Credit_Mix_bad", "Credit_Mix_good", "Credit_Mix_standard",
    "Payment_of_Min_Amount_nm", "Payment_of_Min_Amount_no", "Payment_of_Min_Amount_yes",
    "Payment_Behaviour_high_spent_large_value_payments",
    "Payment_Behaviour_high_spent_medium_value_payments",
    "Payment_Behaviour_high_spent_small_value_payments",
    "Payment_Behaviour_low_spent_large_value_payments",
    "Payment_Behaviour_low_spent_medium_value_payments",
    "Payment_Behaviour_low_spent_small_value_payments",
]

has_flags = ["has_secured_loan", "has_unsecured_consumer_loan", "has_subprime_signal_loan",
             "has_unknown_loan", "has_education_loan"]

# WoE works per VARIABLE: each one-hot group (named by its column prefix) becomes ONE _woe column
woe_groups = ["Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
woe_vars = woe_groups + has_flags          # 3 + 5 = 8 variables

config = {
    "split_period": split_period,
    "monitoring_period": monitoring_period,
    "label_def": {"dpd": 30, "mob": 6},
    "fe_cols": fe_cols,
    "numeric_cols": numeric_cols,
    "one_hot_cols": one_hot_cols,
    "has_flags": has_flags,
    "woe_vars": woe_vars,
    "cv": {"method": "month_cv_folds", "n_splits": 4},
    "selection_metric": "gini",
    "random_state": 88,
    "class_weight": None,          # 28% defaults: weighting didn't improve CV Gini and would inflate probabilities
}

# --- logistic regression: L1 strengths to try (chosen by the one-standard-error rule) ---
lr_C_grid = [0.001, 0.01, 0.1, 1, 10]

# --- XGBoost: random search space (shallow, regularised trees for a small dataset) ---
xgb_param_dist = {
    "n_estimators": [100],
    "max_depth": [2, 3],
    "learning_rate": [0.01, 0.05],
    "subsample": [0.5, 0.6, 0.7],
    "colsample_bytree": [0.5, 0.6, 0.7],
    "min_child_weight": [1, 5, 10],
    "gamma": [1, 5, 10],
    "reg_lambda": [10, 50],
}
xgb_n_iter = 30

# --- champion rule: XGBoost must beat logistic by a clear margin to justify losing explainability ---
min_gini_uplift = 0.03             # roughly one standard error of the CV Gini
