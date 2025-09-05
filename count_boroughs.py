import sys, re
import pandas as pd

if len(sys.argv) < 2:
    print("Usage: python count_boroughs.py /path/to/export.csv")
    sys.exit(1)

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)

# Try to find the address column automatically
addr_candidates = [c for c in df.columns if c.lower() in
                   ("address", "shortaddress", "displayaddress", "fulladdress", "addressline", "address1")]
addr_col = addr_candidates[0] if addr_candidates else None
if not addr_col:
    print("Could not find an address column. Columns are:", list(df.columns))
    sys.exit(1)

# Extract outward code (e.g., RM10, E17, KT2) from the address
OUTWARD_RE_FULL = re.compile(r'\b([A-Z]{1,2}\d{1,2}[A-Z]?)\s*\d[A-Z]{2}\b')  # full postcode -> group(1) is outward
OUTWARD_RE_LOOSE = re.compile(r'\b([A-Z]{1,2}\d{1,2}[A-Z]?)\b')

def extract_outward(s):
    if not isinstance(s, str):
        return None
    s = s.upper()
    m = OUTWARD_RE_FULL.search(s)
    if m:
        return m.group(1)
    m = OUTWARD_RE_LOOSE.search(s)
    return m.group(1) if m else None

df["outward"] = df[addr_col].map(extract_outward)

# Best-effort mapping of outward codes -> Outer London boroughs
OUTWARD_TO_BOROUGH = {
    # Barking & Dagenham
    "IG11":"Barking and Dagenham","RM9":"Barking and Dagenham","RM10":"Barking and Dagenham",
    # Barnet
    "EN4":"Barnet","EN5":"Barnet","N2":"Barnet","N3":"Barnet","N10":"Barnet","N11":"Barnet","N12":"Barnet",
    "N14":"Barnet","N20":"Barnet","NW4":"Barnet","NW7":"Barnet","NW11":"Barnet","HA8":"Barnet",
    # Bexley
    "DA1":"Bexley","DA5":"Bexley","DA6":"Bexley","DA7":"Bexley","DA8":"Bexley","DA14":"Bexley","DA15":"Bexley",
    "DA16":"Bexley","DA17":"Bexley",
    # Brent
    "NW2":"Brent","NW6":"Brent","NW9":"Brent","NW10":"Brent","HA0":"Brent","HA9":"Brent",
    # Bromley
    "BR1":"Bromley","BR2":"Bromley","BR3":"Bromley","BR4":"Bromley","BR5":"Bromley","BR6":"Bromley","BR7":"Bromley",
    "SE20":"Bromley","SE26":"Bromley","SE9":"Bromley",
    # Croydon
    "CR0":"Croydon","CR2":"Croydon","CR7":"Croydon","CR8":"Croydon","CR9":"Croydon","SE19":"Croydon","SE25":"Croydon","SE20":"Croydon",
    # Ealing
    "W3":"Ealing","W5":"Ealing","W7":"Ealing","W13":"Ealing","UB1":"Ealing","UB2":"Ealing","UB5":"Ealing","UB6":"Ealing",
    # Enfield
    "EN1":"Enfield","EN2":"Enfield","EN3":"Enfield","N9":"Enfield","N18":"Enfield","N13":"Enfield","N21":"Enfield",
    # Haringey
    "N4":"Haringey","N6":"Haringey","N8":"Haringey","N15":"Haringey","N17":"Haringey","N22":"Haringey",
    # Harrow
    "HA1":"Harrow","HA2":"Harrow","HA3":"Harrow","HA5":"Harrow","HA7":"Harrow",
    # Havering
    "RM1":"Havering","RM2":"Havering","RM3":"Havering","RM4":"Havering","RM5":"Havering","RM7":"Havering",
    "RM11":"Havering","RM12":"Havering","RM13":"Havering","RM14":"Havering",
    # Hillingdon
    "UB3":"Hillingdon","UB4":"Hillingdon","UB7":"Hillingdon","UB8":"Hillingdon","UB9":"Hillingdon",
    "UB10":"Hillingdon","UB11":"Hillingdon","HA4":"Hillingdon",
    # Hounslow
    "TW3":"Hounslow","TW4":"Hounslow","TW5":"Hounslow","TW7":"Hounslow","TW8":"Hounslow",
    "TW13":"Hounslow","TW14":"Hounslow","TW6":"Hounslow","W4":"Hounslow",
    # Kingston upon Thames
    "KT1":"Kingston upon Thames","KT2":"Kingston upon Thames","KT3":"Kingston upon Thames",
    "KT5":"Kingston upon Thames","KT6":"Kingston upon Thames","KT9":"Kingston upon Thames",
    # Merton
    "SW19":"Merton","SW20":"Merton","CR4":"Merton","SM4":"Merton",
    # Newham
    "E6":"Newham","E7":"Newham","E12":"Newham","E13":"Newham","E15":"Newham","E16":"Newham","E20":"Newham",
    # Redbridge
    "IG1":"Redbridge","IG2":"Redbridge","IG3":"Redbridge","IG4":"Redbridge","IG5":"Redbridge","IG6":"Redbridge",
    "IG7":"Redbridge","IG8":"Redbridge","E11":"Redbridge","RM6":"Redbridge",
    # Richmond upon Thames
    "TW1":"Richmond upon Thames","TW9":"Richmond upon Thames","TW10":"Richmond upon Thames","TW11":"Richmond upon Thames",
    "TW12":"Richmond upon Thames","SW13":"Richmond upon Thames","SW14":"Richmond upon Thames",
    # Sutton
    "SM1":"Sutton","SM2":"Sutton","SM3":"Sutton","SM5":"Sutton","SM6":"Sutton","SM7":"Sutton",
    # Waltham Forest
    "E4":"Waltham Forest","E10":"Waltham Forest","E11":"Waltham Forest","E17":"Waltham Forest",
}

df["borough_guess"] = df["outward"].map(OUTWARD_TO_BOROUGH).fillna("Unknown/Unmapped")

counts = df["borough_guess"].value_counts().sort_index()
print(counts.to_string())
print(
    "\nTotal rows:", len(df),
    "| Mapped:", int((df["borough_guess"] != "Unknown/Unmapped").sum()),
    "| Unmapped:", int((df["borough_guess"] == "Unknown/Unmapped").sum())
)

