# make_boroughs.py

import pandas as pd, geopandas as gpd          # pandas for tables, geopandas for spatial ops
from pathlib import Path                        # (optional) paths utility; not required in the minimal script

df = pd.read_csv("Outer_London_clean.csv", low_memory=False)
# ^ Load your listings. low_memory=False avoids mixed dtypes in large CSVs.

df = df.dropna(subset=["latitude","longitude"]).reset_index(drop=True)
# ^ Remove rows that don’t have coordinates (can’t place them in a borough).
#   reset_index(drop=True) keeps the index tidy after dropping rows.

pts = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs="EPSG:4326"
)
# ^ Turn the DataFrame into a GeoDataFrame:
#   - geometry column is built from (lon, lat) pairs (note: x=longitude, y=latitude).
#   - crs="EPSG:4326" declares coordinates are WGS84 (standard lat/lon).

# read the borough polygons from the unzipped folder
bor = gpd.read_file("london_boundaries/statistical-gis-boundaries-london/ESRI/London_Borough_Excluding_MHW.shp")
# ^ Load the London borough boundary polygons (the shapefile you unzipped).

bor = bor.to_crs("EPSG:4326")
# ^ Ensure polygons use the same CRS as your points (WGS84).
#   Spatial joins require both layers to share a CRS.

# pick the name column (usually 'NAME')
name_col = "NAME" if "NAME" in bor.columns else next(
    c for c in bor.columns if c.lower() in {"name","borough","lad_name"}
)
# ^ Different boundary files label the borough name column differently.
#   This chooses 'NAME' if present; otherwise tries common alternatives.

bor = bor[[name_col,"geometry"]].rename(columns={name_col:"borough"})
# ^ Keep only the name + geometry, and rename the name column to 'borough'
#   so your output has a consistent column name.

joined = gpd.sjoin(pts, bor, how="left", predicate="within")
# ^ Spatial join: for each listing point, find the polygon it falls *within*.
#   - how="left": keep all listings; unmatched ones get borough = NaN.
#   - predicate can be 'within' (strict), or 'intersects' if you want border-inclusive.

out = joined.drop(columns="geometry")
# ^ Drop the geometry column to go back to a regular table (you’re exporting CSV next).

# drop rows with no borough, then save ---
missing = int(joined["borough"].isna().sum())
total = len(joined)

clean = (
    joined
    .dropna(subset=["borough"])                       # drop the 42 (or whatever) without borough
    .drop(columns=["geometry","index_right"], errors="ignore")
    .reset_index(drop=True)
)

clean.to_csv("Outer_London_with_borough.csv", index=False)
print(f"Wrote Outer_London_with_borough.csv  |  dropped {missing}/{total} rows ({missing/total:.2%}) with no borough")

print("Wrote Outer_London_with_borough.csv")
# ^ Friendly confirmation in the console.


