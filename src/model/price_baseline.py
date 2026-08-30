# -*- coding: utf-8 -*-
"""
Predictive baseline for Outer London listings.
- Target: log(price)
- Time split: train on older months, test on latest N months (no leakage)
- Model: Linear Regression (hedonic). Optional Ridge or GradientBoosting.
- Metrics: MAE and MAPE on price (after exp()) for both train & test.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# ============ CONFIG ============
CSV_PATH = Path("Outer_London_Boroughs.csv")   # <-- change if needed
TEST_LAST_N_MONTHS = 2
TRAIN_LAST_N_MONTHS  = 12# last N distinct months as test
MIN_PRICE = 50_000                             # basic sanity cap(s)
MAX_PRICE = 5_000_000

USE_MODEL = "ridge"  # "linreg" | "ridge" | "gbr"
Ridge_ALPHA = 5.0     # only used if USE_MODEL == "ridge"
GBR_PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=42)
# =================================

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    # clip to avoid div-by-zero if dirty data sneaks in
    y_true = np.clip(y_true, 1e-6, None)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0

# ---------- 1) Load & basic clean ----------
df = pd.read_csv(
    CSV_PATH,
    dtype={"postcode_outward": "string", "borough": "string", "preOwned": "string",
           "propertyType": "string", "propertySubType": "string"},
    low_memory=False
)

# Ensure price numeric & in sensible range
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df[(df["price"].between(MIN_PRICE, MAX_PRICE))]

# Parse date and make time features
df["addedOn"] = pd.to_datetime(df["addedOn"], errors="coerce")
df = df.dropna(subset=["addedOn", "price", "beds", "baths"])  # minimal set

# Month (seasonality, no leakage) and a YYYY-MM stamp for splitting
df["month"] = df["addedOn"].dt.month.astype("int16")
df["year_month"] = df["addedOn"].values.astype("datetime64[M]")

# Sort by time (helps clarity; model doesn’t need it)
df = df.sort_values("addedOn").reset_index(drop=True)

# ---------- 2) Time split ----------

months = np.sort(df["year_month"].unique())

need = TRAIN_LAST_N_MONTHS + TEST_LAST_N_MONTHS
if len(months) < need:
    raise ValueError(f"Not enough distinct months ({len(months)}) to use "
                     f"{TRAIN_LAST_N_MONTHS} train + {TEST_LAST_N_MONTHS} test.")

train_months = months[-(TRAIN_LAST_N_MONTHS + TEST_LAST_N_MONTHS):-TEST_LAST_N_MONTHS]
test_months  = months[-TEST_LAST_N_MONTHS:]

df_train = df[df["year_month"].isin(train_months)].copy()
df_test  = df[df["year_month"].isin(test_months)].copy()

print(f"Train months: {train_months[0]} → {train_months[-1]} ({len(df_train):,} rows)")
print(f"Test  months: {test_months[0]}  → {test_months[-1]}  ({len(df_test):,} rows)")



# ---------- 3) Features & target ----------
# Target: log(price)
y_train = np.log(df_train["price"].values)
y_test  = np.log(df_test["price"].values)

# Hedonic features:
num_feats = ["beds", "baths", "latitude", "longitude"]  # lat/lon can help
cat_feats = [
    "preOwned",            # 'Resale' vs 'New Home'
    "propertyType",        # 'Houses', 'Flats / Apartments', ...
    "propertySubType",     # 'Semi-Detached', 'Flat', ...
    "postcode_outward",    # location granularity
    "month"                # seasonality (1..12)
    # You can swap postcode_outward for 'borough' if you prefer fewer dummies.
]

X_train = df_train[num_feats + cat_feats]
X_test  = df_test[num_feats + cat_feats]

# ---------- 4) Preprocess + model ----------
pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_feats),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
    ],
    remainder="drop"
)

if USE_MODEL == "linreg":
    reg = LinearRegression()
elif USE_MODEL == "ridge":
    reg = Ridge(alpha=Ridge_ALPHA, random_state=42)
elif USE_MODEL == "gbr":
    reg = GradientBoostingRegressor(**GBR_PARAMS)
else:
    raise ValueError("Unknown USE_MODEL")

pipe = Pipeline(steps=[("prep", pre), ("model", reg)])

if USE_MODEL == "ridge":
    # time-aware CV inside the TRAIN period
    tscv = TimeSeriesSplit(n_splits=4)

    # search over alpha on a log scale
    alpha_grid = np.logspace(-3, 2, 12)   # 0.001 ... 100

    search = GridSearchCV(
        estimator=pipe,
        param_grid={"model__alpha": alpha_grid},
        scoring="neg_mean_absolute_error",   # minimise MAE
        cv=tscv,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)
    print("Best alpha:", search.best_params_["model__alpha"],
          "| CV MAE:", -search.best_score_)
    pipe = search.best_estimator_        # use tuned pipeline for next steps
else:
    pipe.fit(X_train, y_train)

# ========= VALUE SIGNAL (Residual %) =========
# We compute residual % for the most recent month(s), then aggregate by area.

import numpy as np
import pandas as pd

# 1) Pick the month(s) to score (use your already-created df["year_month"])
latest_ym = df["year_month"].max()
# You can evaluate one month, or a small window:
scoring_months = [latest_ym]       # or df["year_month"].sort_values().unique()[-2:]

# 2) Subset to those months and make predictions
recent = df[df["year_month"].isin(scoring_months)].copy()

X_recent = recent[num_feats + cat_feats]       # same columns you used for training
y_log_pred = pipe.predict(X_recent)            # model predicts log(price)
recent["pred_price"] = np.exp(y_log_pred)      # back to £

# 3) Residual % on the PRICE scale
#    Negative = cheaper than model's fair value (good for "value" buyers)
recent["resid_pct"] = (recent["price"] - recent["pred_price"]) / recent["pred_price"] * 100.0

# 4) Aggregate to postcode_outward (you can also do borough by swapping the groupby key)
MIN_N = 25  # filter out tiny samples (adjust to taste)
value_by_pc = (
    recent.groupby(["year_month", "postcode_outward"])
          .agg(n=("price", "size"),
               value_med_resid_pct=("resid_pct", "median"),
               med_price=("price", "median"))
          .reset_index()
)
value_by_pc = value_by_pc[value_by_pc["n"] >= MIN_N]

# 5) Show the most undervalued areas (more negative = better value)
print("\nValue signal — Top undervalued postcodes (median residual %):")
print(
    value_by_pc.sort_values(["year_month", "value_med_resid_pct"], ascending=[True, True])
               .head(15)
               .to_string(index=False)
)

# OPTIONAL: also compute by borough for your report
value_by_borough = (
    recent.groupby(["year_month", "borough"])
          .agg(n=("price", "size"),
               value_med_resid_pct=("resid_pct", "median"),
               med_price=("price", "median"))
          .reset_index()
)
value_by_borough = value_by_borough[value_by_borough["n"] >= MIN_N]

print("\nValue signal — Top undervalued boroughs (median residual %):")
print(
    value_by_borough.sort_values(["year_month", "value_med_resid_pct"], ascending=[True, True])
                    .head(10)
                    .to_string(index=False)
)


# ---------- 5) Evaluate (on PRICE, not log) ----------
def evaluate(split_name, X, y_log):
    y_log_pred = pipe.predict(X)
    y_pred = np.exp(y_log_pred)
    y_true = np.exp(y_log)
    mae = mean_absolute_error(y_true, y_pred)
    mp = mape(y_true, y_pred)
    print(f"{split_name:>5} MAE: £{mae:,.0f} | MAPE: {mp:.2f}% | "
          f"Median true £{np.median(y_true):,.0f}")
    return mae, mp

print("\nPerformance (price scale):")
train_mae, train_mape = evaluate("Train", X_train, y_train)
test_mae,  test_mape  = evaluate("Test",  X_test,  y_test)

# ---------- 6) Inspect top categorical effects (linear models only) ----------
def show_top_linear_effects(pipeline, top_k=15):
    if not isinstance(pipeline.named_steps["model"], (LinearRegression, Ridge)):
        print("\n(Feature effects shown only for Linear/Ridge.)")
        return

    # get feature names after OHE + scaler
    prep = pipeline.named_steps["prep"]
    num_names = num_feats
    cat_names = list(prep.named_transformers_["cat"]
                     .get_feature_names_out(cat_feats))
    feat_names = np.array(num_names + cat_names)

    coefs = pipeline.named_steps["model"].coef_.ravel()

    # Sorting by coefficient value on the log-price scale
    order_pos = np.argsort(coefs)[-top_k:][::-1]
    order_neg = np.argsort(coefs)[:top_k]

    def pretty_block(title, idxs):
        print(f"\n{title}")
        print("-" * len(title))
        for i in idxs:
            name = feat_names[i]
            b = coefs[i]
            # Convert log-coefficient to “% vs baseline” intuition
            pct = (np.exp(b) - 1.0) * 100.0
            print(f"{name:55s}  β={b:+.3f}  (~{pct:+.1f}%)")

    pretty_block("Top positive effects (vs baseline level):", order_pos)
    pretty_block("Top negative effects (vs baseline level):", order_neg)

show_top_linear_effects(pipe, top_k=12)
