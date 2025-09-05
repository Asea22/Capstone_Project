# Run in Terminal:

#Longitude
# python - <<'PY'
import pandas as pd, numpy as np
f = "/Users/ateathion/Desktop/Projects/Capstone Project/Outer_London_Boroughs.csv"
df = pd.read_csv(f)
df["log_price"] = np.log(df["price"])

r_by_b = (df.groupby("borough")
            .apply(lambda g: g["log_price"].corr(g["longitude"]))
            .dropna())
print("Within-borough corr(log_price, longitude):")
print(r_by_b.sort_values())
print("\nMean Fisher-z average:",
      float(np.tanh(np.arctanh(r_by_b).mean())))
# PY

#Beds And Baths
#python - <<'PY'
import pandas as pd, numpy as np
f = "/Users/ateathion/Desktop/Projects/Capstone Project/Outer_London_Boroughs.csv"
df = pd.read_csv(f, low_memory=False)

# clean + target
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["log_price"] = np.log(df["price"])

for col in ["beds","baths"]:
    if col in df:
        x = pd.to_numeric(df[col], errors="coerce")
        print(f"\n{col} vs log_price")
        print("  Pearson :", df["log_price"].corr(x))

# quick 3x3 correlation matrix (numeric only)
num = [c for c in ["beds","baths","log_price","price"] if c in df]
print("\nCorrelation matrix:")
print(df[num].corr())
#PY

#Categorical Data
# python - <<'PY'
import pandas as pd, numpy as np, re
import statsmodels.formula.api as smf

# ==== settings ====
F = "/Users/ateathion/Desktop/Projects/Capstone Project/Outer_London_Boroughs.csv"
MIN_N = 50   # drop any category level with < MIN_N rows (change if you like)

# ==== load & target ====
df = pd.read_csv(F, low_memory=False)
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["log_price"] = np.log(df["price"])

# ==== choose categoricals ====
cats_req = ["preOwned","pre0wned","propertyType","propertySubType","borough"]
cats = [c for c in cats_req if c in df.columns]

# normalize pre0wned -> preOwned
if "pre0wned" in cats and "preOwned" not in cats:
    df = df.rename(columns={"pre0wned":"preOwned"})
    cats = ["preOwned" if c=="pre0wned" else c for c in cats]

if not cats:
    raise SystemExit("No requested categorical columns found.")

# ==== drop rare levels (< MIN_N) per categorical ====
kept_levels = {}
print("Level counts (before dropping):")
for c in cats:
    vc = df[c].astype("category").value_counts(dropna=False).sort_values(ascending=False)
    print(f"\n{c}:\n{vc.to_string()}")
    kept = set(k for k, n in vc.items() if n >= MIN_N and pd.notna(k))
    kept_levels[c] = kept
    df = df[df[c].isin(kept) ]  # keep only common levels

print(f"\nRows after dropping rare levels (<{MIN_N}): {len(df):,}")

# ==== choose baselines (prefer these if present; else use most frequent) ====
pref = {"propertyType":"Flats / Apartments", "propertySubType":"Flat",
        "preOwned":"Resale", "borough":"BARNET"}
refs = {}
for c in cats:
    if pref.get(c) in kept_levels[c]:
        refs[c] = pref[c]
    else:
        refs[c] = df[c].mode(dropna=True)[0]
print("\nBaselines:", refs)

# ==== build formula & fit OLS (robust SEs) ====
terms = [f'C({c}, Treatment(reference="{refs[c]}"))' for c in cats]
formula = "log_price ~ " + " + ".join(terms)
m = smf.ols(formula, data=df).fit(cov_type="HC1")

# ==== tidy per-level table (compact, % vs baseline) ====
ci = m.conf_int()
to_pct = lambda b: 100*(np.exp(b)-1)

rows=[]
for name, beta in m.params.items():
    if re.match(r'^C\(.+\)\[T\..+\]$', name):
        lo, hi = ci.loc[name]
        rows.append({
            "param": name,
            "pct_vs_baseline": to_pct(beta),
            "lo%": to_pct(lo),
            "hi%": to_pct(hi),
            "pval": m.pvalues[name]
        })

out = pd.DataFrame(rows)
# friendlier columns: split param → variable + level
out["variable"] = out["param"].str.extract(r'^C\(([^,]+)')
out["level"] = out["param"].str.extract(r'\[T\.(.*)\]')
out = out.drop(columns=["param"]).sort_values(["variable","pct_vs_baseline"], ascending=[True,False])

# print a compact view
pd.set_option("display.max_rows", 200)
print("\n=== OLS on log(price) with categorical dummies (rare levels dropped) ===")
print("Formula:", formula)
print("\nTop effects per variable (percent vs baseline):")
for var in out["variable"].unique():
    sub = out[out["variable"]==var].copy()
    # show up to 8 levels per variable
    print(f"\n{var} (baseline = {refs[var]}):")
    print(sub[["level","pct_vs_baseline","lo%","hi%","pval"]].head(8).to_string(
        index=False,
        formatters={"pct_vs_baseline":"{:+.1f}%".format, "lo%":"{:+.1f}%".format, "hi%":"{:+.1f}%".format, "pval":"{:.3g}".format}
    ))

print("\nTip: increase MIN_N to 100 if you still see noisy categories; then rerun.")
#PY
