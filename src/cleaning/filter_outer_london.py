# drop_inner_boroughs.py
import pandas as pd

# Inner London list (ONS-style; excludes Greenwich, Westminster, Camden, Southwark, etc.)
INNER = {
    "CAMDEN","ISLINGTON","LAMBETH","LEWISHAM","SOUTHWARK","TOWER HAMLETS","WESTMINSTER","GREENWICH"
}

df = pd.read_csv("Outer_London_with_borough.csv", low_memory=False)
df["borough"] = df["borough"].astype(str).str.strip().str.upper()

before = len(df)
# keep only rows NOT in inner set
df = df[~df["borough"].isin(INNER)].reset_index(drop=True)

print(f"Dropped {before - len(df):,} inner-borough rows; kept {len(df):,}.")
df.to_csv("Outer_London_Boroughs.csv", index=False)
