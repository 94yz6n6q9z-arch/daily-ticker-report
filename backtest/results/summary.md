# Backtest — Compounder Score v2.0.0 + state machine

_Run 2026-12-31 17:40 UTC · 144 month-ends 2014-12-31 → 2026-11-30 · 59 tickers with prices · 32 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 288 | +0.3% | +3.7% | +8.6% | +21.1% | 56% | +33.7% |
| 2 | 432 | +1.3% | +2.6% | +3.5% | +6.6% | 57% | +19.2% |
| 3 | 432 | +1.1% | +3.4% | +6.6% | +16.7% | 56% | +29.3% |
| 4 | 432 | +1.1% | +1.8% | +4.2% | +12.1% | 55% | +24.8% |
| 5 | 432 | +1.1% | +2.0% | +6.5% | +19.0% | 61% | +31.7% |
| 6 | 370 | +1.5% | +5.7% | +11.4% | +24.3% | 71% | +37.3% |
| 7 | 424 | +0.7% | +4.5% | +11.6% | +31.6% | 72% | +44.3% |
| 8 | 419 | +1.1% | +3.8% | +9.3% | +17.9% | 66% | +30.2% |
| 9 | 432 | +1.9% | +5.4% | +9.9% | +21.5% | 70% | +34.1% |
| 10 | 436 | +1.2% | +2.6% | +5.6% | +14.9% | 60% | +27.4% |

Top decile minus bottom decile, 12M excess return: **-6.2 pp**; rank correlation of decile vs 12M excess: **0.27**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 3778 | 18.8% | 5.8% | 3.1% |
| Score decile 10 | 403 | 16.6% | 5.7% | 8.7% |
| Score decile 1 | 266 | 22.2% | 7.9% | 3.8% |
| Score top quintile ∩ buy state | 364 | 20.6% | 7.1% | 5.5% |
| Score top decile ∩ buy state | 187 | 19.3% | 8.6% | 8.6% |
| Current gates proxy | 582 | 16.5% | 5.2% | 7.0% |
| Buy state, any score (all tickers) | 2232 | 18.1% | 5.7% | 2.7% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +9.4% / 68% (n=183)
- 2020–22: +1.8% / 48% (n=110)
- 2023–26: +37.0% / 60% (n=110)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX | 1M beat | 3M xSPX | 3M beat | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exit | 2196 | +0.6% | 51% | +2.2% | 54% | +13.1% | 59% |
| Caution | 1463 | +0.8% | 53% | +2.2% | 56% | +6.9% | 55% |
| Pullback-buy | 3 | +3.3% | 67% | +6.8% | 67% | +3.9% | 33% |
| Breakout | 85 | +1.7% | 54% | +2.8% | 55% | +15.4% | 63% |
| Confirmed trend | 2401 | +1.0% | 53% | +3.0% | 56% | +17.0% | 63% |
| Base | 2246 | +0.6% | 52% | +2.1% | 53% | +7.4% | 54% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 160 | +1.3% | +3.2% | +18.1% | 66% |
| Caution | 138 | +0.8% | +3.6% | +19.9% | 68% |
| Confirmed trend | 373 | +2.0% | +4.4% | +21.2% | 65% |
| Base | 184 | +1.7% | +4.9% | +11.8% | 62% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2014-12-31 → 2026-10-30 (143 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Score top decile | +24.5% | +32.1% | 0.84 | -44.7% | 62% | 3 |
| Score top quintile ∩ Buy state | +36.4% | +29.1% | 1.22 | -29.2% | 58% | 3 |
| Score top decile ∩ Buy state | +20.4% | +38.8% | 0.66 | -45.5% | 46% | 2 |
| Score top decile ∩ Confirmed trend | +21.0% | +39.3% | 0.66 | -45.5% | 46% | 2 |
| Buy state only (all tickers) | +28.6% | +16.6% | 1.61 | -21.3% | 72% | 17 |
| Current gates proxy (beat≥2Q, rev≥20%) | +34.6% | +28.6% | 1.18 | -24.8% | 64% | 5 |
| 12-1 momentum top decile (all) | +40.5% | +28.4% | 1.35 | -28.0% | 67% | 6 |
| Scored universe (equal weight) | +28.3% | +16.2% | 1.63 | -20.3% | 70% | 28 |
| All tickers (equal weight) | +23.1% | +14.4% | 1.53 | -15.9% | 74% | 58 |
| S&P 500 | +11.3% | +14.9% | 0.79 | -24.8% | 64% |  |
| MSCI ACWI (ETF) | +10.4% | +14.3% | 0.76 | -25.7% | 65% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **63** across 36 tickers (39 episodes in names with fundamentals). Median gain 201%, median length 664 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 63 | 97% | **89%** | 62% | 54% |
| Technical buy state (any) | with fundamentals | 39 | 97% | **92%** | 69% | 60% |
| Score top quintile | with fundamentals | 39 | 59% | **51%** | 44% |  |
| Score top quintile ∩ buy state | with fundamentals | 39 | 46% | **38%** | 26% | 37% |
| Current gates proxy | with fundamentals | 39 | 72% | **46%** | 33% |  |

**Exit after the peak** (all episodes with a later Caution/Exit, n=57): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -37%; episodes with no Caution/Exit within the sample: 10%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Caught |
|---:|---:|---:|
| 2015 | 2 | 50% |
| 2016 | 2 | 50% |
| 2017 | 2 | 50% |
| 2019 | 4 | 75% |
| 2020 | 10 | 30% |
| 2022 | 8 | 50% |
| 2023 | 3 | 0% |
| 2024 | 3 | 33% |
| 2025 | 5 | 20% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Caught | Captured | Exit drawdown |
|---|---|---|---:|---|---|---:|---:|
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | yes | 62% | -29% |
| TSLA | 2019-02-11 | 2021-11-04 | +1866% | 2020-10-30 | yes | 12% | -24% |
| NVDA | 2015-06-02 | 2018-10-01 | +1250% | 2016-11-30 | yes | 17% | -27% |
| AMD | 2017-09-07 | 2021-11-29 | +1182% | 2018-07-31 | yes | 66% | -29% |
| NVDA | 2022-06-07 | 2026-10-06 | +1169% | 2023-08-31 | yes | 33% | -14% |
| MU | 2024-10-31 | 2026-06-25 | +1124% | 2025-12-31 | yes | 29% | -32% |
| AVGO | 2022-09-23 | 2026-06-02 | +986% | 2023-02-28 | yes | 76% | -19% |
| GE | 2022-06-16 | 2026-08-05 | +857% | – | no |  | -18% |
| NVDA | 2019-03-01 | 2021-11-29 | +758% | 2020-04-30 | yes | 47% | -27% |
| LLY | 2020-10-27 | 2024-08-30 | +664% | 2024-02-29 | no | 4% | -14% |
| PANW | 2022-12-21 | 2026-12-30 | +609% | 2023-05-31 | yes | 64% |  |
| AMD | 2015-06-09 | 2017-02-27 | +564% | – | no |  | -26% |
| MU | 2016-01-15 | 2018-05-29 | +465% | 2017-06-30 | yes | 24% | -16% |
| AAPL | 2019-01-03 | 2022-01-03 | +427% | 2020-07-31 | yes | 17% | -13% |
| AMD | 2024-12-09 | 2026-10-06 | +396% | – | no |  | -34% |
| META | 2022-08-23 | 2025-08-12 | +393% | 2024-02-29 | no | 16% | -18% |
| 6501.T | 2023-03-16 | 2026-12-21 | +370% | – | no |  |  |
| AMD | 2022-09-29 | 2024-03-07 | +230% | – | no |  | -25% |
| PANW | 2020-02-25 | 2022-04-13 | +219% | – | no |  | -20% |
| 6501.T | 2020-03-19 | 2021-11-16 | +201% | – | no |  | -15% |
| AVGO | 2020-03-09 | 2021-12-27 | +193% | – | no |  | -17% |
| GOOG | 2020-03-23 | 2021-11-18 | +185% | 2020-06-30 | yes | 61% | -10% |
| GOOGL | 2020-03-23 | 2021-11-18 | +184% | 2020-06-30 | yes | 60% | -10% |
| MU | 2023-04-05 | 2024-06-18 | +171% | – | no |  | -28% |
| META | 2020-03-16 | 2021-07-28 | +156% | 2020-06-30 | yes | 41% | -13% |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2015-01-30 | 2016-11-30 | +10461% |
| AMD | 2018 | 2018-06-29 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2015-01-30 | 2015-01-30 | +6110% |
| ANET | 2017 | not in universe/prices | | |
| NFLX | 2015 | not in universe/prices | | |
| TSLA | 2020 | 2016-11-30 | 2020-10-30 | +279% |
| SMCI | 2023 | not in universe/prices | | |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | not in universe/prices | | |
| ALAB | 2025 | not in universe/prices | | |
| MU | 2025 | 2014-12-31 | 2017-06-30 | +4067% |
| SNDK | 2026 | not in universe/prices | | |
| NOW | 2016 | not in universe/prices | | |
| CRWD | 2020 | not in universe/prices | | |
| DDOG | 2020 | not in universe/prices | | |
| AXON | 2021 | not in universe/prices | | |
| FICO | 2021 | not in universe/prices | | |
| APP | 2024 | not in universe/prices | | |
| VRT | 2023 | not in universe/prices | | |
| FIX | 2023 | not in universe/prices | | |
| PWR | 2022 | not in universe/prices | | |
| CLS.TO | 2024 | not in universe/prices | | |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | not in universe/prices | | |
| LLY | 2023 | 2024-02-29 | 2024-02-29 | +95% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | not in universe/prices | | |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | not in universe/prices | | |
| CVNA | 2024 | not in universe/prices | | |
| RDDT | 2025 | not in universe/prices | | |
| NET | 2020 | not in universe/prices | | |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | not in universe/prices | | |
| MA | 2015 | 2014-12-31 | 2015-02-27 | +717% |
| ADBE | 2016 | not in universe/prices | | |
| ISRG | 2018 | not in universe/prices | | |
| MSFT | 2016 | 2014-12-31 | 2017-08-31 | +717% |

## 6. Data coverage

- FMP symbols requested: 33; with income statements: 32; with ≥ 40 quarters (10y): 31; median first quarter: 2006-12-31; median earnings rows: 80
- Tickers with usable quarters: 32; median quarters per ticker: 80; earliest usable quarter overall: 2006-12-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
