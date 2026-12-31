# Backtest — Compounder Score v2.1.0 + state machine

_Run 2026-12-31 18:18 UTC · 144 month-ends 2014-12-31 → 2026-11-30 · 1840 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4993 | +0.6% | +1.7% | +3.7% | +7.4% | 53% | +17.7% | +1.1% |
| 2 | 5165 | +0.3% | +0.9% | +1.5% | +3.5% | 52% | +13.8% | -2.8% |
| 3 | 5231 | +0.2% | +0.6% | +1.4% | +3.1% | 51% | +13.4% | -3.2% |
| 4 | 5214 | +0.4% | +1.2% | +2.1% | +4.4% | 52% | +14.8% | -1.8% |
| 5 | 5199 | +0.4% | +1.2% | +2.2% | +4.5% | 53% | +14.9% | -1.8% |
| 6 | 5121 | +0.6% | +1.6% | +3.1% | +6.5% | 56% | +16.8% | +0.2% |
| 7 | 5157 | +0.5% | +1.6% | +3.2% | +7.3% | 56% | +17.7% | +1.1% |
| 8 | 5138 | +0.6% | +2.0% | +4.3% | +7.5% | 54% | +17.8% | +1.3% |
| 9 | 5060 | +0.4% | +1.3% | +3.2% | +7.2% | 55% | +17.5% | +0.9% |
| 10 | 4912 | +1.0% | +2.8% | +5.6% | +11.5% | 58% | +21.8% | +5.4% |

Top decile minus bottom decile, 12M excess return: **+4.2 pp**; rank correlation of decile vs 12M excess: **0.60**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 47671 | 11.1% | 2.6% | 4.5% |
| Score decile 10 | 4562 | 17.6% | 4.3% | 7.4% |
| Score decile 1 | 4660 | 12.5% | 3.4% | 5.0% |
| Score top quintile ∩ buy state | 3762 | 15.3% | 4.0% | 6.4% |
| Score top decile ∩ buy state | 1942 | 18.0% | 5.1% | 7.4% |
| Current gates proxy | 6490 | 14.8% | 4.3% | 8.5% |
| Inflection (buy state + accelerating growth) | 6553 | 13.9% | 3.4% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 7909 | 13.4% | 3.2% | 5.2% |
| Buy state, any score (all tickers) | 61005 | 12.3% | 3.5% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +12.2% / 63% (n=1861)
- 2020–22: +3.9% / 50% (n=1237)
- 2023–26: +17.0% / 60% (n=1464)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 81496 | +0.4% / -0.0% | 50% | +1.2% / +0.0% | 50% | +5.1% / -0.3% | 50% | +0.0% | -0.4% |
| Caution | 41779 | +0.3% / -0.0% | 50% | +0.7% / -0.2% | 49% | +3.4% / -0.9% | 48% | -0.1% | -1.6% |
| Ignition | 42 | +2.9% / +0.5% | 55% | +8.7% / +0.5% | 52% | +16.6% / -0.9% | 50% | +2.4% | +11.4% |
| Pullback-buy | 666 | +0.2% / -1.2% | 44% | +2.7% / -0.2% | 50% | +11.0% / +0.7% | 50% | -0.0% | +5.8% |
| Breakout | 8556 | +0.7% / +0.1% | 50% | +1.6% / +0.1% | 50% | +7.1% / +0.6% | 51% | +0.2% | +2.7% |
| Confirmed trend | 55873 | +0.5% / -0.1% | 50% | +1.5% / -0.1% | 50% | +7.1% / +1.2% | 52% | +0.2% | +2.7% |
| Base | 57932 | +0.3% / -0.0% | 50% | +0.6% / -0.2% | 49% | +3.1% / -0.3% | 49% | -0.1% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2626 | +0.6% | +2.3% | +9.4% | 57% |
| Caution | 1568 | +0.7% | +2.0% | +8.9% | 56% |
| Breakout | 490 | +1.2% | +0.3% | +9.7% | 55% |
| Confirmed trend | 3449 | +0.8% | +2.2% | +10.5% | 57% |
| Base | 1842 | +0.6% | +2.0% | +7.2% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2014-12-31 → 2026-10-30 (143 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Score top decile | +19.1% | +20.2% | 0.97 | -34.4% | 66% | 34 |
| Score top quintile ∩ Buy state | +17.9% | +21.1% | 0.89 | -33.1% | 67% | 28 |
| Score top decile ∩ Buy state | +20.9% | +20.9% | 1.02 | -33.4% | 68% | 14 |
| Score top decile ∩ Confirmed trend | +21.4% | +21.4% | 1.02 | -32.3% | 69% | 12 |
| Buy state only (all tickers) | +14.3% | +13.6% | 1.06 | -20.3% | 74% | 452 |
| Inflection (buy state + accelerating growth) | +17.4% | +18.9% | 0.95 | -31.1% | 66% | 48 |
| Score top quintile ∩ Buy state OR Inflection | +16.9% | +18.5% | 0.94 | -30.8% | 66% | 58 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.2% | +20.0% | 1.03 | -32.0% | 64% | 50 |
| 12-1 momentum top decile (all) | +19.7% | +19.3% | 1.03 | -28.2% | 71% | 171 |
| Scored universe (equal weight) | +13.5% | +16.3% | 0.86 | -25.4% | 67% | 355 |
| All tickers (equal weight) | +12.6% | +13.3% | 0.96 | -22.6% | 69% | 1710 |
| S&P 500 | +11.3% | +14.9% | 0.79 | -24.8% | 64% |  |
| MSCI ACWI (ETF) | +10.4% | +14.3% | 0.76 | -25.7% | 65% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2117** across 1121 tickers (465 episodes in names with fundamentals). Median gain 187%, median length 497 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2117 | 92% | **77%** | 49% | 49% |
| Technical buy state (any) | with fundamentals | 465 | 92% | **74%** | 42% | 44% |
| Score top quintile | with fundamentals | 465 | 53% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 465 | 45% | **30%** | 17% | 34% |
| Current gates proxy | with fundamentals | 465 | 55% | **37%** | 27% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 465 | 81% | **60%** | 32% | 37% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 465 | 84% | **63%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2028): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 4%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2015 | 6 | 67% | 100% | 100% | 100% |
| 2016 | 27 | 52% | 81% | 85% | 85% |
| 2017 | 21 | 52% | 76% | 90% | 90% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 30 | 53% | 80% | 87% | 93% |
| 2020 | 154 | 14% | 56% | 57% | 71% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 55 | 35% | 51% | 55% | 62% |
| 2023 | 44 | 39% | 75% | 75% | 84% |
| 2024 | 36 | 50% | 58% | 64% | 75% |
| 2025 | 62 | 15% | 48% | 52% | 77% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2020-12-31 | 50% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-06-30 | 29% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | – |  | 2023-01-31 | 51% | yes | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2024-02-29 | 49% | 2023-07-31 | 64% | yes | -24% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |
| NBIS | 2024-10-21 | 2026-06-18 | +1333% | 2026-05-31 | 2% | 2025-10-31 | 9% | yes | -34% |
| COHR | 2023-05-10 | 2026-06-02 | +1308% | – |  | 2023-07-31 | 61% | yes | -38% |
| ECHO | 2023-11-09 | 2026-05-20 | +1305% | – |  | 2025-02-28 | 27% | yes | -28% |
| MU | 2024-12-19 | 2026-06-25 | +1300% | 2025-08-31 | 71% | 2025-08-31 | 71% | yes | -32% |
| FTAI | 2022-06-13 | 2024-11-21 | +1214% | 2023-07-31 | 38% | 2023-01-31 | 60% | yes | -43% |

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
