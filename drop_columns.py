# super_short.py
import pandas as pd, sys
DROP = ["url","description","title","soldPropertyType","furnishedType",
        "primaryPrice","secondaryPrice","pricePerSqFt",
        "isBusinessForSale","isCommercial","isRetirement","hasOnlineViewing", "ownershipd"]
df = pd.read_csv(sys.argv[1], low_memory=False)

# 1) Drop the columns you listed (only if they exist)
to_drop = [c for c in DROP if c in df.columns]
df = df.drop(columns=to_drop, errors="ignore")

# 2) De-duplicate by 'id'
if "id" in df.columns:
    # Normalise 'id' to a clean string of digits (avoids type/whitespace issues)
    df["id"] = (
        df["id"].astype(str)       # make sure it's string
               .str.strip()        # remove spaces
               .str.extract(r"(\d+)", expand=False)  # keep just the digits
    )

    # Counts *before* de-dup
    before = len(df)
    missing_id = df["id"].isna().sum()                        # rows with no id
    dup_rows = df.duplicated(subset="id", keep="first").sum() # rows that are duplicates (beyond the first)
    dup_ids = (df["id"].value_counts().gt(1)).sum()           # number of distinct IDs that appear > 1 time

    # Actually remove rows: drop missing ids (optional) and then drop duplicate ids
    df = df.dropna(subset=["id"])
    df = df.drop_duplicates(subset="id", keep="first")

    # Report results
    after = len(df)
    removed = before - after
    print(f"Rows before: {before:,}")
    print(f"Rows with missing id: {missing_id:,}")
    print(f"Duplicate rows (beyond first) by id: {dup_rows:,}")
    print(f"Unique duplicated IDs: {dup_ids:,}")
    print(f"Rows after de-dup: {after:,} (removed {removed:,})")
else:
    print("WARNING: 'id' column not found — no de-dup done.")

# 2.5) Clean & drop rows with empty baths/beds (treat blanks/non-numeric as missing)
need = [c for c in ["baths", "beds"] if c in df.columns]
if need:
    # Convert to numeric; non-numeric or blanks -> NaN
    for c in need:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    df = df.dropna(subset=need).reset_index(drop=True)
    print(f"Dropped {before - len(df):,} rows with empty baths/beds")

    # Make them proper integers (still fine if later files add NaN)
    for c in need:
        df[c] = df[c].astype("Int64")
else:
    print("WARNING: baths/beds columns not found; no drop performed.")

# 3) Coerce column types ----
# Beds & baths: make them nullable integers (Int64) instead of floats caused by NaNs
for col in ["baths", "beds"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

# addedOn: stored as YYYYMMDD integers -> convert to real datetime
if "addedOn" in df.columns:
    df["addedOn"] = pd.to_datetime(df["addedOn"].astype(str),
                                   format="%Y%m%d", errors="coerce")


# 4) Save the cleaned, de-duplicated file
df.to_csv(sys.argv[2], index=False)

