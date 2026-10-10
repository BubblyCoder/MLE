import numpy as np
import pandas as pd


"""
Weight of Evidence (WoE) encoding for the logistic regression baseline.

WoE is fitted on the TRAIN window only (it uses the labels), saved with the model
artefact, and re-applied unchanged to OOT / inference data -- same pattern as a scaler.

Typical use:
    woe_maps, iv_table = fit_woe(train_df, WOE_VARS)
    train_woe = apply_woe(train_df, woe_maps)
    oot_woe   = apply_woe(oot_df, woe_maps)      # same train-fitted maps
"""

# one-hot groups in the gold feature store, by column prefix
ONE_HOT_GROUPS = ["Credit_Mix_", "Payment_of_Min_Amount_", "Payment_Behaviour_"]


def collapse_one_hot(df, prefix):
    """Turn a one-hot group back into one category column. Rows that aren't exactly one-hot -> 'missing'."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        raise KeyError(
            f"No columns start with '{prefix}'. Pass the GROUP name (e.g. 'Credit_Mix'), not a column name, "
            f"and check the one-hot columns were loaded. Columns available: {list(df.columns)}"
        )
    sub = df[cols].astype("float")
    cat = sub.fillna(0).idxmax(axis=1).str.replace(prefix, "", regex=False)
    return cat.where(sub.notna().all(axis=1) & (sub.sum(axis=1) == 1), "missing")


def _to_category(df, name):
    """has_* flags are used as they are; one-hot groups are collapsed back into one column."""
    x = df[name] if name.startswith("has_") else collapse_one_hot(df, name + "_")
    return x.astype("object").where(x.notna(), "missing")


def woe_iv(x, y, eps=0.5):
    """WoE table + IV for one variable. x: Series of categories, y: 0/1 label. Nulls -> 'missing'."""
    x = x.astype("object").where(x.notna(), "missing")
    g = y.groupby(x).agg(n="count", bad="sum")
    g["good"] = g["n"] - g["bad"]
    total_bad, total_good = g["bad"].sum(), g["good"].sum()
    g["pct_of_rows"] = g["n"] / g["n"].sum()
    g["bad_rate"] = g["bad"] / g["n"]
    # eps smoothing keeps tiny categories from getting extreme WoE values
    g["dist_good"] = (g["good"] + eps) / (total_good + eps * len(g))
    g["dist_bad"] = (g["bad"] + eps) / (total_bad + eps * len(g))
    g["woe"] = np.log(g["dist_good"] / g["dist_bad"])
    g["iv_part"] = (g["dist_good"] - g["dist_bad"]) * g["woe"]
    return g, g["iv_part"].sum()


def fit_woe(train_df, variables, label_col="label", eps=0.5):
    """
    Fit WoE on the training data only.

    Parameters:
    train_df (DataFrame): training rows, with the one-hot / has_* columns and the label.
    variables (list): names to encode, e.g. ["Credit_Mix", "Payment_of_Min_Amount", "has_secured_loan"].
        One-hot groups are given WITHOUT the trailing underscore.
    label_col (str): the 0/1 label column.

    Returns:
    woe_maps (dict): {variable: {category: woe}} -- save this in the model artefact.
    iv_table (DataFrame): one row per variable, sorted by IV (strongest first).
    """
    woe_maps, iv_rows = {}, []
    for name in variables:
        g, iv = woe_iv(_to_category(train_df, name), train_df[label_col], eps=eps)
        woe_maps[name] = g["woe"].to_dict()
        iv_rows.append({"variable": name, "iv": iv, "n_levels": len(g),
                        "smallest_level_pct": g["pct_of_rows"].min()})

    iv_table = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    return woe_maps, iv_table


def apply_woe(df, woe_maps):
    """
    Add a <variable>_woe column for every variable in woe_maps, using the TRAIN-fitted values.
    Works on train, OOT and inference data. Categories never seen in training get 0.0 (neutral risk).
    """
    out = df.copy()
    for name, mapping in woe_maps.items():
        out[name + "_woe"] = _to_category(out, name).map(mapping).fillna(0.0).astype(float)
    return out


def woe_source_cols(df, woe_maps):
    """The original one-hot / has_* columns that the _woe columns replace -- drop these before modelling."""
    cols = []
    for name in woe_maps:
        cols += [name] if name.startswith("has_") else [c for c in df.columns if c.startswith(name + "_") and not c.endswith("_woe")]
    return cols
