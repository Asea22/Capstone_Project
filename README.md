# Property Investment Analysis — Outer London

Which Outer London boroughs and postcodes look attractive for property
investment, and can a simple pricing model find anything the market has
mispriced?

Analysis of **35,883 Rightmove for-sale listings** across Outer London, combining
descriptive analysis, rolling trend series, and a hedonic log-price model to
produce a value-versus-momentum view by borough and outward postcode.

Capstone project for the Professional Certificate in Data Analytics, Imperial
College Business School (September 2025).

---

![Outer London property distributions](images/distribution-dashboard.png)

## Headline findings

- **Momentum (borough level, 7–9 months):** Hillingdon, Redbridge and Richmond
  upon Thames show the clearest sustained gains in median and rolling-median
  price.
- **Momentum (postcode level, 3–4 months):** SW20, CR2 and E17 stand out.

![Borough top movers by weighted average rolling median change](images/borough-top-movers.png)

Ranking by rolling change alone is misleading — several boroughs rank highly on
a single sharp month while being flat over the longer run. Cross-checking
against the full trend series is what separates real momentum from noise:

![Median price trend by borough](images/borough-trends.png)
- **Value:** the model found essentially nothing mispriced. Most boroughs read
  as slightly *overvalued*; SW20 and E15 showed residuals of only −1% to −3%,
  which is well inside the model's error (MAPE ≈ 19%). **These are watchlist
  items, not buy signals** — a point worth stating plainly rather than
  presenting a weak signal as a result.

![Value signal, median residual percentage by postcode](images/value-signal-residuals.png)
- **Market structure:** 1–3 bed / 1–2 bath flats dominate the listings and are
  therefore the deepest, most reliable segment to analyse or transact in.
- **Refurbishment:** bedrooms correlate strongly with price, bathrooms much less
  so — adding a bedroom is the better value-add.
- **Yield hypothesis:** London rents move within a narrower band than purchase
  prices, so lower-median boroughs (Barking & Dagenham, Bexley, Havering,
  Hillingdon) plausibly offer higher gross yields. Not yet tested — no rent data
  in this dataset.

---

## Data

| | |
|---|---|
| Source | Rightmove, via the `epctex` Rightmove scraper on Apify |
| Volume | 35,883 for-sale listings, Outer London |
| Window | Mostly the last 12–14 months, most activity from late 2023 |
| Geography | Borough assigned by point-in-polygon against London DataStore boundary files |

**Cleaning decisions.** Dropped columns that were constant (`ownership`,
`isCommercial`), duplicated another field (`primaryPrice`, `soldPropertyType`),
or were inconsistent (`pricePerSqFt`). Kept only the outward portion of the
postcode, since many inward codes were missing; dropped roughly 13,000 rows with
no usable postcode. Coerced `beds`/`baths` to integers and `addedOn` to
datetime. Removed Inner London listings the scraper had wrongly included. A
£50,000 price floor is applied at modelling time to exclude implausible
listings.

**Why polygons rather than postcodes for borough assignment:** outward postcodes
straddle borough boundaries, so mapping listings by coordinate avoids
misattributing edge cases.

---

## Method

1. **Distribution analysis** (Tableau) — price is right-skewed with outliers, so
   medians and IQRs are the appropriate summaries and `log(price)` the right
   modelling target.
2. **Correlations** — beds, baths, property type, sub-type and borough against
   price. Fisher *z* averaging showed **no consistent east–west or north–south
   price gradient** across Outer London, so raw coordinates were not used as
   predictors.
3. **Trends** — median price, 3-month rolling median, and rolling median
   percentage change, aggregated by borough and by outward postcode.
4. **Model** — log-price linear and ridge regression with dummies for property
   type, sub-type, month and outward postcode. **Split by time, not at random**,
   to avoid leakage from future listings into the training set. Ridge's optimal
   alpha was small, indicating little overfitting. MAPE ≈ 19%.
5. **Value signal** — for each area × month, the median of
   `(actual − predicted) / predicted`. Negative means cheaper than comparable
   listings predict.

---

## Repository structure

```
src/
  cleaning/     select columns, extract postcodes, restrict to Outer London
  geo/          assign boroughs by point-in-polygon
  analysis/     correlations and rolling aggregates
  model/        log-price ridge baseline and residual value signal
tableau/        Tableau workbooks and exported dashboards
report/         full written report
```

Borough boundary shapefiles are not committed — download them from the London
DataStore link below into `london_boundaries/`.

Run in order:

```bash
pip install -r requirements.txt
python -m src.cleaning.select_columns
python -m src.cleaning.extract_postcode
python -m src.geo.assign_boroughs
python -m src.cleaning.filter_outer_london
python -m src.analysis.correlations
python -m src.analysis.aggregates
python -m src.model.price_baseline
```

---

## Limitations

- History is short (mostly post-2023), so seasonality and macro shifts are
  under-captured. The postcode-level trends rest on only 3–4 months.
- The model is deliberately simple, and MAPE ≈ 19% is too wide to call small
  residuals meaningful.
- **Listing prices are not achieved prices.** No sold-price data.
- No rent data, so the yield conclusions are hypotheses, not findings.

## Next steps

- Add two years of history and Land Registry achieved prices.
- Bring in rent data to compute net yields and test the yield hypothesis
  directly.
- Enrich features with schools, transport, travel times and green space.
- Test non-linear models (gradient boosting) against the linear baseline.
- Build a postcode-level value × momentum heat map and an automated screener for
  individual listings.

---

## Sources

- Rightmove data via [epctex Rightmove scraper](https://apify.com/epctex/rightmove-scraper), Apify
- [Statistical GIS boundary files for London](https://data.london.gov.uk/dataset/statistical-gis-boundary-files-london/), London DataStore
