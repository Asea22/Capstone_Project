# extract_outward.py
import sys
import re
import pandas as pd


# Outward code: 1–2 letters + 1–2 digits + optional letter (e.g., W4, TW7, EC1A)
OUTWARD_RE = re.compile(r"\b([A-Z]{1,2}\d{1,2}[A-Z]?)\b", re.I)

def main():
    if len(sys.argv) != 3:
        print("Usage: python extract_outward.py INPUT_CSV OUTPUT_CSV")
        raise SystemExit(1)

    inp, outp = sys.argv[1], sys.argv[2]
    df = pd.read_csv(inp)

    if "address" not in df.columns:
        print("Error: 'address' column not found")
        raise SystemExit(2)

    # Normalize address → uppercase, strip any HTML (e.g., <br />), then extract outward code
    addr_norm = (
        df["address"].astype(str).str.upper()
        .str.replace(r"<[^>]+>", " ", regex=True)   # remove any HTML tags
    )
    df["postcode_outward"] = addr_norm.str.extract(OUTWARD_RE, expand=False)

    # Quick coverage report (how many we found vs missing)
    present = df["postcode_outward"].notna().sum()
    missing = df["postcode_outward"].isna().sum()
    print(f"Outward codes — present: {present:,} | missing: {missing:,}")

    # If you only want the outward code (and not the full address), drop 'address'
    df = df.drop(columns=["address"])

    # Normalise and drop rows without a usable outward code
    df["postcode_outward"] = (
        df["postcode_outward"]
        .astype("string").str.strip().str.upper()
        .replace({"": pd.NA, "NAN": pd.NA}, regex=False)
    )

    before = len(df)
    df = df.dropna(subset=["postcode_outward"]).reset_index(drop=True)
    print(f"Dropped {before - len(df):,} rows without postcode_outward")

    # Save
    df.to_csv(outp, index=False)
    print(f"Wrote: {outp}")


if __name__ == "__main__":
    main()

