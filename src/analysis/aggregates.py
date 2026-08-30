#Run in Terminal

#python - <<'PY'
import pandas as pd, numpy as np
from pathlib import Path

# === 0) SETTINGS (edit paths if needed) ======================================
SRC = "/Users/ateathion/Desktop/Projects/Capstone Project/Outer_London_Boroughs.csv"
OUTDIR = Path("/Users/ateathion/Desktop/Projects/Capstone Project/aggregates")
MIN_N_PER_MONTH = 20                     # drop months with fewer listings than this
LEVELS = ["borough", "postcode_outward"] # build both; remove one if you like

OUTDIR.mkdir(parents=True, exist_ok=True)

# === 1) LOAD & PREP DATA =====================================================
df = pd.read_csv(SRC, low_memory=False)
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["addedOn"] = pd.to_datetime(df["addedOn"], format="%Y-%m-%d", errors="coerce")
df = df.dropna(subset=["addedOn"])              # drop rows with bad dates
# month bucket (first day of each month → nice, even axis in Tableau)
df["year_month"] = df["addedOn"].values.astype("datetime64[M]")

# === 2) BUILD MONTHLY AGG TABLE FOR A GIVEN GEOGRAPHY =======================
def build_monthly(level: str) -> pd.DataFrame:
    # Aggregate median price and listing count per area-month
    g = (df.groupby([level, "year_month"], as_index=False)
           .agg(median_price=("price", "median"),
                n=("price", "size")))
    # Drop thin months (noisy medians)
    g = g[g["n"] >= MIN_N_PER_MONTH].copy()

    # For each area, compute MoM %, 3-month rolling median, and YTD %
    def add_changes(x: pd.DataFrame) -> pd.DataFrame:
        x = x.sort_values("year_month").copy()
        x["mom_pct"] = x["median_price"].pct_change() * 100
        x["med_roll3"] = x["median_price"].rolling(3, min_periods=2).median()
        x["mom_roll3_pct"] = x["med_roll3"].pct_change() * 100
        # YTD vs the first month in the same calendar year
        first_in_year = x.groupby(x["year_month"].dt.year)["median_price"].transform("first")
        x["ytd_pct"] = (x["median_price"] / first_in_year - 1) * 100
        return x

    g = g.groupby(level, group_keys=False).apply(add_changes)
    return g

# === 3) BUILD & SAVE FOR EACH LEVEL =========================================
for level in LEVELS:
    monthly = build_monthly(level)
    out_csv = OUTDIR / f"monthly_by_{level}.csv"
    monthly.to_csv(out_csv, index=False)
    print(f"Wrote: {out_csv} (rows: {len(monthly):,})  Latest month:",
          monthly["year_month"].max().date() if not monthly.empty else "—")

print("Done. Load the CSVs from the 'aggregates' folder into Tableau.")
#PY
