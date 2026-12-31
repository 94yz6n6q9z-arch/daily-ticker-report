# Backtest — Compounder Score v2.1.0 + state machine

_Run 2026-12-31 18:01 UTC · 144 month-ends 2014-12-31 → 2026-11-30 · 1868 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5036 | +0.7% | +1.9% | +4.0% | +8.9% | 53% | +19.3% | +2.1% |
| 2 | 5189 | +0.3% | +0.9% | +1.6% | +3.6% | 52% | +13.9% | -3.2% |
| 3 | 5238 | +0.2% | +0.6% | +1.4% | +3.3% | 51% | +13.6% | -3.5% |
| 4 | 5215 | +0.4% | +1.2% | +2.1% | +5.0% | 52% | +15.4% | -1.8% |
| 5 | 5201 | +0.4% | +1.2% | +2.2% | +4.9% | 53% | +15.3% | -1.9% |
| 6 | 5137 | +0.5% | +1.6% | +3.2% | +7.0% | 56% | +17.4% | +0.2% |
| 7 | 5160 | +0.5% | +1.6% | +3.3% | +7.7% | 56% | +18.0% | +0.9% |
| 8 | 5147 | +0.5% | +2.0% | +4.3% | +7.7% | 53% | +18.0% | +1.0% |
| 9 | 5074 | +0.4% | +1.3% | +3.2% | +7.5% | 55% | +17.8% | +0.7% |
| 10 | 5015 | +1.0% | +2.9% | +5.7% | +12.6% | 58% | +22.8% | +5.8% |

Top decile minus bottom decile, 12M excess return: **+3.7 pp**; rank correlation of decile vs 12M excess: **0.49**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 47875 | 11.2% | 2.6% | 4.6% |
| Score decile 10 | 4656 | 17.9% | 4.4% | 7.6% |
| Score decile 1 | 4696 | 12.9% | 3.7% | 5.1% |
| Score top quintile ∩ buy state | 3808 | 15.6% | 4.1% | 6.5% |
| Score top decile ∩ buy state | 1986 | 18.6% | 5.2% | 7.6% |
| Current gates proxy | 6523 | 14.7% | 4.3% | 8.5% |
| Buy state, any score (all tickers) | 61894 | 12.3% | 3.4% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +13.4% / 63% (n=1921)
- 2020–22: +5.0% / 49% (n=1265)
- 2023–26: +18.0% / 59% (n=1470)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX | 1M beat | 3M xSPX | 3M beat | 12M xSPX | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 82946 | +5.3% | 50% | +5.9% | 50% | +10.6% | 49% | +3.8% | +3.6% |
| Caution | 42451 | +0.3% | 50% | +0.7% | 49% | +3.7% | 48% | -1.5% | -3.1% |
| Ignition | 49 | +2.6% | 53% | +7.7% | 52% | +19.1% | 48% | +2.0% | +13.1% |
| Pullback-buy | 672 | +0.2% | 44% | +2.7% | 50% | +11.2% | 50% | -2.6% | +3.0% |
| Breakout | 8688 | +0.7% | 50% | +1.6% | 50% | +7.8% | 51% | -1.6% | +1.2% |
| Confirmed trend | 56670 | +0.5% | 50% | +1.5% | 50% | +7.5% | 52% | -2.0% | +0.5% |
| Base | 58814 | +0.3% | 50% | +0.6% | 49% | +3.3% | 49% | -2.1% | -3.5% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2660 | +0.6% | +2.4% | +9.5% | 57% |
| Caution | 1586 | +0.7% | +2.0% | +9.8% | 56% |
| Breakout | 499 | +1.2% | +0.3% | +11.6% | 56% |
| Confirmed trend | 3486 | +0.8% | +2.3% | +11.3% | 57% |
| Base | 1861 | +0.5% | +1.9% | +7.9% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2014-12-31 → 2026-10-30 (143 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Score top decile | +19.6% | +20.1% | 1.00 | -34.3% | 66% | 35 |
| Score top quintile ∩ Buy state | +18.0% | +21.0% | 0.90 | -33.1% | 67% | 28 |
| Score top decile ∩ Buy state | +20.8% | +20.9% | 1.01 | -33.4% | 67% | 15 |
| Score top decile ∩ Confirmed trend | +21.7% | +21.4% | 1.03 | -32.3% | 68% | 13 |
| Buy state only (all tickers) | +14.5% | +13.6% | 1.07 | -20.1% | 74% | 459 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.0% | +19.9% | 1.02 | -32.0% | 64% | 50 |
| 12-1 momentum top decile (all) | +19.7% | +19.3% | 1.03 | -27.4% | 71% | 174 |
| Scored universe (equal weight) | +13.5% | +16.3% | 0.87 | -25.4% | 68% | 357 |
| All tickers (equal weight) | +25.0% | +72.3% | 0.46 | -22.6% | 69% | 1737 |
| S&P 500 | +11.3% | +14.9% | 0.79 | -24.8% | 64% |  |
| MSCI ACWI (ETF) | +10.4% | +14.3% | 0.76 | -25.7% | 65% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2173** across 1145 tickers (472 episodes in names with fundamentals). Median gain 187%, median length 495 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2173 | 91% | **76%** | 49% | 49% |
| Technical buy state (any) | with fundamentals | 472 | 92% | **74%** | 42% | 45% |
| Score top quintile | with fundamentals | 472 | 53% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 472 | 45% | **30%** | 17% | 35% |
| Current gates proxy | with fundamentals | 472 | 54% | **36%** | 26% |  |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2080): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 4%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Caught |
|---:|---:|---:|
| 2015 | 7 | 71% |
| 2016 | 27 | 52% |
| 2017 | 21 | 52% |
| 2018 | 12 | 75% |
| 2019 | 32 | 56% |
| 2020 | 154 | 14% |
| 2021 | 7 | 0% |
| 2022 | 56 | 34% |
| 2023 | 46 | 37% |
| 2024 | 36 | 50% |
| 2025 | 63 | 14% |
| 2026 | 11 | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Caught | Captured | Exit drawdown |
|---|---|---|---:|---|---|---:|---:|
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | yes | 24% | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | yes | 52% | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | no | 1% | -48% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | yes | 19% | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | yes | 27% | -34% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-06-30 | yes | 29% | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – | no |  | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | yes | 4% | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | yes | 7% | -32% |
| MRNA | 2019-06-10 | 2021-08-09 | +2992% | 2021-05-31 | yes | 5% | -48% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | yes | 5% | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – | no |  | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | yes | 53% | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | – | no |  | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | no | 1% | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – | no |  | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | yes | 10% | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – | no |  | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | yes | 60% | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | yes | 68% | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2024-02-29 | yes | 49% | -24% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | yes | 66% | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | yes | 15% | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | yes | 15% | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | yes | 14% | -40% |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-12-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2015-01-30 | 2015-01-30 | +6110% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2014-12-31 | 2015-06-30 | +1327% |
| TSLA | 2020 | 2016-11-30 | 2020-10-30 | +279% |
| SMCI | 2023 | 2014-12-31 | 2014-12-31 | +3306% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2022-12-30 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-12-31 | 2017-06-30 | +4067% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2014-12-31 | 2014-12-31 | +3189% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-08-31 | 2015-08-31 | +7886% |
| PWR | 2022 | 2019-03-31 | 2019-04-30 | +1867% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2014-12-31 | 2014-12-31 | +1968% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | 2014-12-31 | 2014-12-31 | +2414% |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-02-29 | 2024-02-29 | +835% |
| CVNA | 2024 | 2018-11-30 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2015-02-27 | 2015-02-27 | +677% |
| MA | 2015 | 2014-12-31 | 2015-02-27 | +717% |
| ADBE | 2016 | 2015-09-30 | 2015-09-30 | +737% |
| ISRG | 2018 | 2016-02-29 | 2016-03-31 | +814% |
| MSFT | 2016 | 2014-12-31 | 2017-08-31 | +717% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 2006-12-31; median earnings rows: 80
- Tickers with usable quarters: 531; median quarters per ticker: 80; earliest usable quarter overall: 1986-12-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
