# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:20 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1830 tickers with prices · 547 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6189 | +0.6% | +2.2% | +5.0% | +10.8% | 55% | +24.1% | +2.6% |
| 2 | 6346 | +0.4% | +1.1% | +2.2% | +5.1% | 54% | +18.3% | -3.2% |
| 3 | 6420 | +0.3% | +0.8% | +1.8% | +4.4% | 53% | +17.8% | -3.8% |
| 4 | 6442 | +0.4% | +1.3% | +2.5% | +5.9% | 55% | +19.2% | -2.4% |
| 5 | 6408 | +0.6% | +1.6% | +3.0% | +6.4% | 56% | +19.8% | -1.8% |
| 6 | 6332 | +0.7% | +2.0% | +4.2% | +9.0% | 58% | +22.4% | +0.8% |
| 7 | 6368 | +0.6% | +2.0% | +4.1% | +8.7% | 57% | +22.0% | +0.5% |
| 8 | 6332 | +0.8% | +2.6% | +5.0% | +9.2% | 56% | +22.5% | +1.0% |
| 9 | 6245 | +0.7% | +1.8% | +4.4% | +9.7% | 57% | +23.0% | +1.4% |
| 10 | 6078 | +1.0% | +3.2% | +6.5% | +13.4% | 59% | +26.7% | +5.3% |

Top decile minus bottom decile, 12M excess return: **+2.6 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 58445 | 14.7% | 3.4% | 4.0% |
| Score decile 10 | 5608 | 21.9% | 5.5% | 6.5% |
| Score decile 1 | 5741 | 17.1% | 4.9% | 4.7% |
| Score top quintile ∩ buy state | 4672 | 19.0% | 4.8% | 5.8% |
| Score top decile ∩ buy state | 2400 | 20.6% | 5.6% | 6.9% |
| Financials lane top decile ∩ buy state | 291 | 11.3% | 1.4% | 4.1% |
| Current gates proxy | 7210 | 18.2% | 5.4% | 8.3% |
| Inflection (buy state + accelerating growth) | 8137 | 16.7% | 4.4% | 4.9% |
| Score top quintile ∩ buy state OR Inflection | 10128 | 16.5% | 4.1% | 4.8% |
| Buy state, any score (all tickers) | 75283 | 15.9% | 4.5% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.0% / 64% (n=2941)
- 2020–22: +4.0% / 50% (n=1268)
- 2023–26: +16.6% / 56% (n=1399)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 95295 | +0.5% / +0.0% | 50% | +1.2% / +0.0% | 50% | +7.0% / +0.3% | 50% | +0.0% | -0.0% |
| Caution | 50222 | +0.4% / +0.0% | 50% | +1.1% / +0.0% | 50% | +5.3% / +0.2% | 50% | -0.1% | -1.3% |
| Ignition | 56 | +3.1% / +1.1% | 59% | +8.3% / +1.5% | 55% | +21.6% / +2.7% | 53% | +2.4% | +15.0% |
| Pullback-buy | 801 | +0.5% / -1.2% | 45% | +3.1% / +0.1% | 50% | +13.6% / +1.9% | 53% | +0.1% | +6.8% |
| Breakout | 10899 | +0.7% / +0.0% | 50% | +2.0% / +0.3% | 51% | +9.2% / +2.1% | 53% | +0.1% | +3.2% |
| Confirmed trend | 69823 | +0.7% / +0.1% | 51% | +2.1% / +0.4% | 51% | +8.7% / +2.1% | 53% | +0.2% | +2.4% |
| Base | 73866 | +0.3% / -0.0% | 50% | +1.0% / +0.1% | 50% | +4.3% / +0.5% | 51% | -0.2% | -1.8% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3046 | +1.1% | +3.1% | +13.9% | 60% |
| Caution | 1927 | +0.8% | +2.7% | +11.6% | 59% |
| Breakout | 629 | +0.6% | +0.7% | +10.2% | 54% |
| Confirmed trend | 4284 | +0.7% | +2.5% | +11.5% | 57% |
| Base | 2447 | +0.9% | +2.1% | +8.9% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.7% | +28.9% | 0.72 | -32.4% | 46% | 2 |
| Financials lane: top quintile ∩ Buy state | +15.4% | +22.4% | 0.75 | -30.6% | 55% | 3 |
| Score top decile | +25.5% | +19.5% | 1.27 | -31.4% | 68% | 34 |
| Score top quintile ∩ Buy state | +22.4% | +19.4% | 1.15 | -30.1% | 63% | 27 |
| Score top decile ∩ Buy state | +23.4% | +20.7% | 1.13 | -27.6% | 66% | 14 |
| Score top decile ∩ Confirmed trend | +25.1% | +21.8% | 1.14 | -26.2% | 67% | 12 |
| Buy state only (all tickers) | +21.2% | +12.5% | 1.61 | -20.4% | 76% | 451 |
| Inflection (buy state + accelerating growth) | +22.9% | +17.3% | 1.29 | -25.9% | 62% | 48 |
| Score top quintile ∩ Buy state OR Inflection | +22.0% | +16.8% | 1.27 | -25.4% | 62% | 60 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.8% | +19.5% | 1.40 | -22.2% | 68% | 45 |
| 12-1 momentum top decile (all) | +30.5% | +17.8% | 1.60 | -24.2% | 73% | 166 |
| Scored universe (equal weight) | +20.8% | +15.3% | 1.32 | -24.4% | 67% | 349 |
| All tickers (equal weight) | +18.8% | +12.4% | 1.46 | -23.6% | 74% | 1662 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.3% | +20.5% | 1.09 | -26.3% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.6% | +21.5% | 1.10 | -29.1% | 62% | 12 |
| Score top decile + NDX storm-warning regime | +24.5% | +18.2% | 1.30 | -19.6% | 63% | 34 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.4% | +16.7% | 1.30 | -21.7% | 60% | 48 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.1% | +13.9% | 1.39 | -18.5% | 64% | 349 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.8% | +20.5% | 1.11 | -26.2% | 63% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.1% | +21.5% | 1.12 | -26.2% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.1% | +18.3% | 1.33 | -19.4% | 64% | 34 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.4% | +16.8% | 1.29 | -21.6% | 60% | 48 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.2% | +14.2% | 1.37 | -22.9% | 64% | 349 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2511** across 1178 tickers (542 episodes in names with fundamentals). Median gain 184%, median length 496 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2511 | 92% | **78%** | 50% | 50% |
| Technical buy state (any) | with fundamentals | 542 | 93% | **76%** | 44% | 45% |
| Score top quintile | with fundamentals | 542 | 53% | **42%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 542 | 46% | **31%** | 18% | 35% |
| Current gates proxy | with fundamentals | 542 | 51% | **34%** | 25% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 542 | 80% | **58%** | 31% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 542 | 83% | **61%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2444): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 28 | 32% | 64% | 64% | 86% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 10 | 50% | 60% | 80% | 100% |
| 2015 | 7 | 71% | 100% | 100% | 100% |
| 2016 | 29 | 45% | 79% | 83% | 86% |
| 2017 | 22 | 59% | 77% | 91% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 30 | 50% | 77% | 83% | 93% |
| 2020 | 169 | 14% | 49% | 51% | 71% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 58 | 38% | 52% | 55% | 62% |
| 2023 | 45 | 38% | 71% | 73% | 82% |
| 2024 | 38 | 47% | 50% | 61% | 74% |
| 2025 | 65 | 17% | 48% | 51% | 78% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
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
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2014-02-28 | 36% | 2013-02-28 | 51% | yes | -19% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |
| NBIS | 2024-10-21 | 2026-06-18 | +1333% | 2026-05-31 | 2% | 2025-10-31 | 9% | yes | -34% |
| COHR | 2023-05-10 | 2026-06-02 | +1308% | – |  | 2023-07-31 | 61% | yes | -38% |
| ECHO | 2023-11-09 | 2026-05-20 | +1305% | – |  | – |  | no | -28% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.0% | -42.3% | 2026-11-23 | 1.10 | 916 | 38% | +8.2% | -2.5% | 8% | 0% | 57 / 98 | 16.3 | 27 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.1% | -41.3% | 2026-11-23 | 1.10 | 916 | 38% | +8.2% | -2.5% | 8% | 0% | 57 / 98 | 16.3 | 27 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -36.7% | 2025-04-10 | 1.12 | 810 | 40% | +9.1% | -2.0% | 8% | 0% | 75 / 106 | 15.7 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.7% | -35.2% | 2026-11-20 | 1.15 | 555 | 44% | +13.1% | -2.2% | 11% | 1% | 101 / 147 | 14.9 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -34.1% | 2025-04-21 | 1.16 | 555 | 44% | +13.1% | -2.2% | 11% | 1% | 101 / 147 | 14.9 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -38.0% | 2025-04-21 | 1.14 | 503 | 45% | +11.7% | -2.2% | 11% | 0% | 103 / 147 | 13.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -32.1% | 2025-04-07 | 1.16 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -30.7% | 2025-04-07 | 1.17 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -32.9% | 2025-04-08 | 1.12 | 426 | 48% | +14.1% | -0.9% | 13% | 0% | 126 / 170 | 13.3 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.2% | -29.9% | 2025-04-07 | 1.18 | 542 | 48% | +16.2% | -1.2% | 13% | 2% | 136 / 182 | 18.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.7% | -29.9% | 2025-04-07 | 1.17 | 552 | 49% | +16.1% | -0.5% | 13% | 2% | 138 / 182 | 18.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.7% | -30.6% | 2026-11-20 | 1.07 | 446 | 52% | +27.0% | +1.3% | 17% | 4% | 196 / 323 | 26.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.8% | -29.4% | 2023-02-21 | 1.11 | 419 | 50% | +24.4% | -0.1% | 18% | 4% | 168 / 285 | 21.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.1% | -31.9% | 2026-11-20 | 1.11 | 446 | 50% | +19.6% | -0.1% | 15% | 3% | 152 / 218 | 17.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.0% | -30.3% | 2026-11-20 | 1.12 | 452 | 50% | +19.1% | -0.2% | 15% | 3% | 148 / 211 | 17.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.5% | -31.2% | 2025-04-07 | 1.11 | 479 | 49% | +17.8% | -0.2% | 13% | 3% | 152 / 205 | 18.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.2% | -28.2% | 2025-04-07 | 1.14 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -31.7% | 2019-10-02 | 1.03 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.9% | -28.5% | 2025-04-07 | 1.17 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.6% | -34.1% | 2020-03-20 | 1.18 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.7% | -31.1% | 2026-03-31 | 1.04 | 466 | 51% | +10.9% | +0.3% | 10% | 2% | 94 / 148 | 12.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +26.8% | -28.9% | 2026-11-20 | 1.15 | 457 | 48% | +13.8% | -0.4% | 13% | 2% | 121 / 168 | 14.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +26.8% | -32.0% | 2020-03-12 | 1.12 | 376 | 45% | +15.4% | -2.0% | 13% | 2% | 116 / 169 | 11.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.5% | -28.9% | 2026-03-30 | 1.16 | 430 | 49% | +15.9% | -0.3% | 13% | 2% | 132 / 180 | 14.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.5% | -31.3% | 2025-04-07 | 1.17 | 404 | 48% | +16.8% | -0.7% | 13% | 2% | 134 / 179 | 13.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.6% | -31.4% | 2025-04-07 | 1.11 | 364 | 47% | +16.3% | -1.4% | 12% | 2% | 128 / 177 | 11.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +27.9% | -32.4% | 2026-12-14 | 1.14 | 358 | 48% | +17.4% | -1.0% | 13% | 1% | 134 / 179 | 11.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +26.0% | -30.7% | 2025-04-07 | 1.09 | 406 | 49% | +17.0% | -0.3% | 13% | 2% | 133 / 181 | 13.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +29.9% | -34.0% | 2026-11-20 | 1.22 | 498 | 49% | +17.1% | -0.3% | 13% | 2% | 136 / 182 | 16.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +30.4% | -34.7% | 2026-11-20 | 1.24 | 610 | 48% | +17.3% | -0.8% | 13% | 2% | 132 / 178 | 19.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +29.8% | -33.1% | 2026-11-20 | 1.22 | 593 | 48% | +16.9% | -1.2% | 13% | 2% | 132 / 176 | 19.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +27.6% | -30.7% | 2025-04-07 | 1.14 | 441 | 49% | +16.2% | -0.2% | 13% | 2% | 127 / 175 | 14.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +27.8% | -30.7% | 2025-04-07 | 1.17 | 448 | 48% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +28.5% | -30.7% | 2025-04-07 | 1.18 | 448 | 49% | +17.0% | -0.4% | 13% | 2% | 132 / 179 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +28.8% | -30.7% | 2025-04-07 | 1.19 | 449 | 49% | +17.2% | -0.3% | 13% | 2% | 131 / 178 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +28.5% | -30.7% | 2025-04-07 | 1.18 | 448 | 49% | +17.1% | -0.4% | 13% | 2% | 132 / 179 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +28.5% | -30.7% | 2025-04-07 | 1.18 | 448 | 48% | +17.0% | -0.5% | 14% | 2% | 132 / 179 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +28.5% | -30.7% | 2025-04-07 | 1.18 | 448 | 48% | +17.0% | -0.5% | 13% | 2% | 132 / 179 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +28.4% | -30.7% | 2025-04-07 | 1.18 | 448 | 49% | +16.9% | -0.4% | 13% | 2% | 132 / 178 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +28.3% | -30.7% | 2025-04-07 | 1.18 | 449 | 49% | +17.0% | -0.4% | 13% | 2% | 129 / 177 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +27.7% | -28.2% | 2026-11-20 | 1.17 | 455 | 48% | +14.5% | -0.4% | 14% | 2% | 123 / 170 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +27.4% | -27.5% | 2025-04-07 | 1.17 | 455 | 48% | +14.3% | -0.6% | 14% | 2% | 123 / 170 | 14.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +30.5% | -32.3% | 2026-11-20 | 1.26 | 614 | 48% | +17.1% | -0.7% | 14% | 2% | 128 / 175 | 19.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +30.6% | -31.8% | 2026-11-20 | 1.26 | 614 | 48% | +17.0% | -0.7% | 14% | 2% | 128 / 174 | 19.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +30.4% | -34.1% | 2026-11-20 | 1.25 | 614 | 48% | +16.9% | -0.9% | 14% | 2% | 128 / 175 | 19.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +29.9% | -30.7% | 2025-04-07 | 1.24 | 596 | 48% | +16.7% | -1.1% | 13% | 2% | 128 / 174 | 18.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +30.0% | -30.7% | 2025-04-07 | 1.24 | 596 | 48% | +16.7% | -1.1% | 13% | 2% | 128 / 174 | 18.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +29.8% | -31.2% | 2026-11-20 | 1.23 | 500 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 16.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +30.4% | -30.7% | 2025-04-07 | 1.26 | 612 | 49% | +15.9% | -0.3% | 12% | 1% | 119 / 164 | 18.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +29.9% | -31.4% | 2026-11-20 | 1.25 | 621 | 48% | +15.1% | -1.0% | 14% | 1% | 122 / 168 | 19.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +30.1% | -32.2% | 2026-11-20 | 1.25 | 621 | 48% | +15.2% | -0.8% | 14% | 1% | 123 / 168 | 19.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +30.3% | -30.7% | 2025-04-07 | 1.26 | 612 | 49% | +15.9% | -0.3% | 12% | 1% | 119 / 164 | 18.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +29.6% | -29.9% | 2026-11-20 | 1.25 | 619 | 49% | +14.0% | -0.4% | 13% | 1% | 112 / 158 | 17.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +31.4% | -30.5% | 2026-11-20 | 1.30 | 543 | 48% | +17.6% | -1.3% | 14% | 2% | 128 / 174 | 17.3 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +30.7% | -31.1% | 2025-04-07 | 1.25 | 504 | 47% | +17.0% | -1.8% | 13% | 1% | 126 / 171 | 15.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +31.0% | -30.0% | 2025-04-07 | 1.28 | 559 | 48% | +16.0% | -1.2% | 12% | 1% | 114 / 161 | 16.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +30.4% | -34.4% | 2026-11-20 | 1.25 | 614 | 48% | +17.1% | -0.8% | 14% | 2% | 128 / 175 | 19.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +28.8% | -31.8% | 2026-11-20 | 1.22 | 622 | 48% | +15.2% | -0.6% | 13% | 1% | 120 / 166 | 18.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +29.8% | -30.7% | 2025-04-07 | 1.23 | 500 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 179 | 16.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +30.7% | -30.1% | 2026-11-20 | 1.28 | 553 | 48% | +15.5% | -1.3% | 14% | 1% | 122 / 168 | 17.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +31.0% | -33.3% | 2026-11-20 | 1.27 | 571 | 48% | +17.3% | -1.2% | 14% | 2% | 126 / 174 | 18.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +30.5% | -32.3% | 2026-11-20 | 1.26 | 586 | 48% | +17.1% | -1.2% | 14% | 2% | 128 / 174 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +30.5% | -33.3% | 2026-11-20 | 1.25 | 596 | 48% | +17.1% | -0.9% | 14% | 2% | 128 / 174 | 19.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +30.7% | -30.6% | 2025-04-07 | 1.28 | 559 | 49% | +17.8% | -0.4% | 14% | 2% | 132 / 178 | 18.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +31.0% | -31.3% | 2026-11-20 | 1.28 | 583 | 49% | +17.3% | -0.6% | 14% | 2% | 131 / 176 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +30.6% | -31.7% | 2026-11-20 | 1.27 | 591 | 48% | +17.0% | -1.0% | 13% | 2% | 128 / 176 | 19.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +28.8% | -30.1% | 2025-04-07 | 1.20 | 426 | 48% | +17.3% | -0.7% | 14% | 2% | 134 / 181 | 14.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +28.7% | -30.5% | 2025-04-07 | 1.19 | 430 | 48% | +17.1% | -0.5% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +31.4% | -30.7% | 2025-04-07 | 1.29 | 575 | 50% | +18.0% | -0.2% | 14% | 2% | 132 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +30.7% | -31.1% | 2026-11-20 | 1.27 | 574 | 49% | +17.4% | -0.3% | 14% | 2% | 134 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +30.7% | -31.1% | 2026-11-20 | 1.27 | 574 | 49% | +17.4% | -0.3% | 14% | 2% | 134 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +30.9% | -30.7% | 2026-11-20 | 1.26 | 570 | 50% | +17.6% | -0.1% | 14% | 1% | 138 / 180 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +30.9% | -30.9% | 2026-11-20 | 1.28 | 574 | 49% | +17.7% | -0.3% | 14% | 2% | 133 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +31.4% | -30.9% | 2026-11-20 | 1.29 | 574 | 49% | +17.9% | -0.3% | 14% | 2% | 133 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +31.6% | -30.7% | 2025-04-07 | 1.30 | 575 | 50% | +18.0% | -0.2% | 14% | 2% | 132 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +32.1% | -30.7% | 2025-04-07 | 1.31 | 578 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 177 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +28.7% | -31.9% | 2026-11-20 | 1.23 | 586 | 49% | +15.8% | -0.4% | 13% | 1% | 124 / 170 | 18.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.8% | -30.7% | 2025-04-07 | 1.22 | 594 | 49% | +15.6% | -0.7% | 13% | 1% | 124 / 168 | 18.3 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.9% | -30.9% | 2026-11-20 | 1.26 | 582 | 49% | +16.8% | -0.4% | 13% | 2% | 130 / 174 | 18.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.9% | -30.7% | 2025-04-07 | 1.27 | 577 | 50% | +17.6% | -0.2% | 14% | 2% | 134 / 178 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.6% | -32.1% | 2026-11-20 | 1.26 | 575 | 49% | +17.4% | -0.4% | 14% | 2% | 135 / 178 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.6% | -30.7% | 2025-04-07 | 1.22 | 592 | 49% | +15.5% | -0.7% | 12% | 2% | 128 / 169 | 18.3 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.6% | -30.7% | 2025-04-07 | 1.24 | 590 | 50% | +15.6% | -0.1% | 12% | 1% | 121 / 167 | 18.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +32.1% | -30.7% | 2025-04-07 | 1.31 | 578 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 177 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -30.7% | 2025-04-07 | 1.32 | 577 | 50% | +18.1% | -0.2% | 14% | 2% | 132 / 177 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.4% | -30.7% | 2025-04-07 | 1.29 | 606 | 49% | +18.0% | -0.6% | 14% | 1% | 132 / 176 | 19.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.4% | -30.7% | 2025-04-07 | 1.29 | 606 | 49% | +18.0% | -0.6% | 14% | 1% | 130 / 176 | 19.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.4% | -31.6% | 2025-04-07 | 1.29 | 618 | 48% | +17.9% | -1.2% | 14% | 1% | 128 / 174 | 19.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.6% | -30.7% | 2025-04-07 | 1.30 | 605 | 49% | +18.0% | -0.6% | 14% | 1% | 132 / 176 | 19.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +30.2% | -31.1% | 2026-11-20 | 1.26 | 602 | 49% | +17.5% | -0.6% | 14% | 1% | 132 / 177 | 19.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.9% | -30.7% | 2025-04-07 | 1.30 | 587 | 49% | +17.6% | -0.6% | 14% | 2% | 132 / 175 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.1% | -30.7% | 2025-04-07 | 1.28 | 614 | 49% | +17.8% | -0.7% | 14% | 1% | 130 / 176 | 19.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -31.6% | 2025-04-07 | 1.30 | 629 | 48% | +17.9% | -1.2% | 14% | 2% | 127 / 174 | 20.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.3% | -30.7% | 2025-04-07 | 1.28 | 617 | 49% | +17.8% | -0.6% | 14% | 2% | 128 / 175 | 19.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +32.0% | -31.6% | 2026-11-20 | 1.30 | 618 | 49% | +18.1% | -0.7% | 15% | 2% | 128 / 175 | 19.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -30.7% | 2026-11-20 | 1.29 | 615 | 48% | +17.9% | -0.8% | 14% | 1% | 129 / 175 | 19.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +30.6% | -32.8% | 2026-11-20 | 1.26 | 571 | 50% | +17.5% | -0.1% | 13% | 2% | 137 / 180 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +31.4% | -33.9% | 2026-11-20 | 1.26 | 610 | 48% | +19.7% | -0.9% | 14% | 2% | 137 / 179 | 20.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +30.3% | -32.2% | 2026-11-20 | 1.25 | 571 | 50% | +17.3% | -0.1% | 13% | 2% | 135 / 179 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +30.3% | -34.6% | 2026-11-20 | 1.25 | 571 | 50% | +17.3% | -0.1% | 13% | 2% | 137 / 179 | 18.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +30.6% | -32.4% | 2026-11-20 | 1.25 | 573 | 50% | +17.4% | -0.2% | 13% | 2% | 137 / 179 | 18.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +31.1% | -32.4% | 2026-11-20 | 1.26 | 608 | 49% | +19.1% | -0.7% | 14% | 2% | 134 / 178 | 19.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.3% | -26.5% | 2026-11-05 | 1.05 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.6% | -27.8% | 2026-11-20 | 1.10 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.5% | -27.6% | 2022-08-26 | 1.05 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.2% | -24.5% | 2026-11-05 | 1.10 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.9% | -30.7% | 2025-04-07 | 1.26 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.8% | -30.7% | 2025-04-07 | 1.17 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.3% | -30.7% | 2025-04-07 | 1.17 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.1% | -30.7% | 2025-04-07 | 1.13 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.0% | -30.7% | 2025-04-07 | 1.15 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.2% | -34.8% | 2020-04-03 | 1.20 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.0% | -30.8% | 2025-04-21 | 1.17 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.2% | -35.0% | 2020-04-03 | 1.21 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.0% | -35.7% | 2020-04-03 | 1.21 | 514 | 48% | +15.6% | -1.0% | 13% | 2% | 125 / 168 | 15.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.4% | -30.7% | 2025-04-07 | 1.16 | 519 | 49% | +15.7% | -0.3% | 12% | 2% | 112 / 161 | 15.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +31.7% | -31.8% | 2020-04-03 | 1.22 | 519 | 49% | +15.7% | -0.3% | 12% | 2% | 112 / 161 | 15.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.2% | -32.2% | 2025-04-21 | 1.22 | 519 | 49% | +15.7% | -0.3% | 12% | 2% | 112 / 161 | 15.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.5% | -32.8% | 2020-04-03 | 1.23 | 519 | 49% | +15.7% | -0.3% | 12% | 2% | 112 / 161 | 15.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.8% | -30.7% | 2025-04-07 | 1.16 | 455 | 48% | +16.7% | -0.8% | 13% | 2% | 139 / 181 | 14.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.7% | -30.7% | 2025-04-07 | 1.29 | 455 | 48% | +16.7% | -0.8% | 13% | 2% | 139 / 181 | 14.9 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.3% | -30.7% | 2025-04-07 | 1.30 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +28.9% | -30.7% | 2025-04-07 | 1.13 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +30.9% | -31.1% | 2023-10-26 | 1.18 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.4% | -30.7% | 2025-04-07 | 1.16 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +28.9% | -30.7% | 2025-04-07 | 1.13 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.7% | -30.7% | 2025-04-07 | 1.17 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.2% | -30.7% | 2025-04-07 | 1.15 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.2% | -30.7% | 2025-04-07 | 1.28 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.3% | -31.1% | 2023-10-26 | 1.32 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.5% | -30.7% | 2025-04-07 | 1.30 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.2% | -30.7% | 2025-04-07 | 1.28 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.1% | -30.7% | 2025-04-07 | 1.32 | 447 | 49% | +16.8% | -0.4% | 13% | 2% | 134 / 180 | 14.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -33.1% | 2026-11-20 | 1.14 | 518 | 48% | +16.3% | -0.8% | 13% | 3% | 137 / 181 | 17.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.7% | -31.3% | 2025-04-07 | 1.15 | 518 | 48% | +16.3% | -0.8% | 13% | 3% | 137 / 181 | 17.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -34.1% | 2025-04-08 | 1.14 | 525 | 48% | +14.7% | -0.6% | 12% | 1% | 126 / 168 | 16.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +30.7% | -33.6% | 2022-06-13 | 1.15 | 518 | 48% | +16.3% | -0.8% | 13% | 3% | 137 / 181 | 17.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.3% | -31.3% | 2025-04-07 | 1.28 | 518 | 48% | +16.3% | -0.8% | 13% | 3% | 137 / 181 | 17.1 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -35.5% | 2026-11-23 | 1.04 | 430 | 47% | +13.5% | -1.5% | 11% | 1% | 120 / 164 | 13.0 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -33.4% | 2025-04-11 | 1.04 | 430 | 47% | +13.5% | -1.5% | 11% | 1% | 120 / 164 | 13.0 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -35.0% | 2025-04-11 | 1.06 | 409 | 49% | +13.6% | -0.2% | 11% | 0% | 120 / 163 | 12.2 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.7% | -32.4% | 2025-04-07 | 1.11 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -30.7% | 2025-04-07 | 1.11 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -31.3% | 2025-04-07 | 1.11 | 467 | 51% | +17.7% | +0.7% | 13% | 1% | 151 / 187 | 16.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -28.2% | 2018-12-24 | 1.07 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -34.2% | 2019-10-02 | 0.95 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.0% | -29.4% | 2018-12-24 | 1.09 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +29.8% | -33.3% | 2020-03-18 | 1.12 | 460 | 52% | +19.2% | +0.7% | 13% | 2% | 153 / 202 | 17.0 | 27 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +4.7% | +13.4% |
| 2013 | +53.2% | +29.6% |
| 2014 | +20.9% | +11.4% |
| 2015 | +13.6% | -0.7% |
| 2016 | +12.6% | +9.5% |
| 2017 | +62.8% | +19.4% |
| 2018 | +19.2% | -6.2% |
| 2019 | +39.2% | +28.9% |
| 2020 | +85.0% | +16.3% |
| 2021 | +40.1% | +26.9% |
| 2022 | -15.0% | -19.4% |
| 2023 | +39.1% | +24.2% |
| 2024 | +41.0% | +23.3% |
| 2025 | +25.3% | +16.4% |
| 2026 | +17.9% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | -0.5% | +13.4% |
| 2013 | +52.2% | +29.6% |
| 2014 | +22.4% | +11.4% |
| 2015 | +10.8% | -0.7% |
| 2016 | +5.4% | +9.5% |
| 2017 | +54.8% | +19.4% |
| 2018 | +17.5% | -6.2% |
| 2019 | +44.6% | +28.9% |
| 2020 | +77.4% | +16.3% |
| 2021 | +34.8% | +26.9% |
| 2022 | -15.1% | -19.4% |
| 2023 | +42.6% | +24.2% |
| 2024 | +52.5% | +23.3% |
| 2025 | +21.9% | +16.4% |
| 2026 | +17.2% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +5.0% | +13.4% |
| 2013 | +53.9% | +29.6% |
| 2014 | +29.3% | +11.4% |
| 2015 | +12.6% | -0.7% |
| 2016 | +11.9% | +9.5% |
| 2017 | +65.3% | +19.4% |
| 2018 | +19.1% | -6.2% |
| 2019 | +38.0% | +28.9% |
| 2020 | +93.4% | +16.3% |
| 2021 | +40.7% | +26.9% |
| 2022 | -15.6% | -19.4% |
| 2023 | +38.3% | +24.2% |
| 2024 | +40.3% | +23.3% |
| 2025 | +23.7% | +16.4% |
| 2026 | +19.1% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +48.7% | +114.1% | +39.8% | +72.0% |  | +68.6% |
| G15.Q75.G67 | daily | monthly EW | storm | +50.5% | +110.8% | +41.4% | +68.2% |  | +67.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +51.1% | +126.3% | +42.6% | +63.1% |  | +70.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +52.6% | +119.7% | +42.3% | +57.6% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +49.0% | +130.0% | +39.5% | +65.7% |  | +71.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +50.3% | +121.9% | +40.2% | +60.7% |  | +68.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +58.7% | +120.6% | +38.3% | +58.9% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +57.8% | +120.3% | +38.3% | +56.3% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +54.9% | +113.4% | +38.8% | +43.2% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +48.3% | +123.5% | +41.3% | +51.8% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +49.3% | +128.4% | +41.3% | +56.4% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +50.6% | +119.3% | +41.3% | +56.5% |  | +66.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +48.1% | +117.3% | +37.6% | +59.0% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.9% | +94.2% | +35.5% | +43.2% |  | +51.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.3% | +69.2% | +30.7% | +26.8% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.0% | +106.2% | +38.9% | +47.6% |  | +57.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +59.6% | +149.3% | +53.5% | +70.2% |  | +83.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +21.3% | +73.3% | +33.6% | +33.4% |  | +40.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +28.2% | +92.2% | +41.7% | +29.7% |  | +47.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +21.3% | +66.3% | +33.7% | +33.4% |  | +38.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +24.1% | +94.7% | +29.8% | +20.2% |  | +42.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +86.0% | +195.1% | +48.8% | +113.7% |  | +110.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +60.5% | +130.0% | +35.0% | +77.5% |  | +75.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +62.2% | +130.0% | +39.4% | +60.7% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +45.0% | +106.9% | +40.2% | +52.3% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +45.0% | +121.8% | +40.2% | +59.4% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +59.6% | +146.2% | +40.2% | +88.4% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +45.0% | +137.3% | +40.2% | +66.5% |  | +72.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +59.6% | +162.9% | +40.2% | +96.4% |  | +89.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +63.5% | +150.3% | +40.2% | +98.0% |  | +88.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +64.7% | +120.1% | +40.2% | +47.7% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +94.4% | +144.0% | +40.2% | +65.6% |  | +86.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +94.4% | +157.1% | +40.2% | +66.7% |  | +89.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +98.4% | +148.3% | +40.2% | +74.8% |  | +90.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +50.3% | +121.9% | +45.3% | +60.7% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +86.0% | +195.1% | +45.3% | +113.7% |  | +110.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +86.0% | +195.1% | +40.2% | +113.7% |  | +108.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +50.3% | +121.9% | +48.8% | +60.7% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +50.3% | +121.9% | +86.8% | +60.7% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +50.3% | +121.9% | +39.0% | +60.7% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +50.3% | +121.9% | +48.8% | +60.7% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +50.3% | +121.9% | +83.1% | +60.7% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +50.3% | +121.9% | +54.1% | +60.7% |  | +71.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +86.0% | +195.1% | +54.1% | +113.7% |  | +112.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +86.0% | +195.1% | +93.4% | +113.7% |  | +122.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +86.0% | +195.1% | +43.7% | +113.7% |  | +109.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +86.0% | +195.1% | +54.1% | +113.7% |  | +112.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +86.0% | +195.1% | +89.6% | +113.7% |  | +121.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +45.6% | +126.2% | +42.6% | +73.3% |  | +72.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +46.6% | +119.5% | +44.9% | +70.0% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +55.7% | +147.0% | +57.6% | +80.1% |  | +85.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +78.7% | +190.4% | +79.9% | +126.1% |  | +118.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.9% | +123.5% | +37.4% | +55.1% |  | +65.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +47.0% | +119.0% | +38.0% | +50.5% |  | +63.6% |
| G15.Q75.G67 | month-end | drift | storm | +54.6% | +123.2% | +41.9% | +69.2% |  | +72.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +55.0% | +115.5% | +43.7% | +65.0% |  | +69.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +34.0% | +88.1% | +37.6% | +45.7% |  | +51.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +15.4% | +63.5% | +31.6% | +27.6% |  | +34.5% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +37.8% | +100.0% | +46.1% | +50.4% |  | +58.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +63.4% | +142.6% | +58.4% | +75.6% |  | +85.0% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.3% | -24.2% | -22.1% | -27.9% | -25.5% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.3% | -24.2% | -22.1% | -27.9% | -25.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.0% | -24.2% | -26.1% | -27.9% | -30.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.6% | -24.3% | -27.0% | -27.3% | -29.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.8% | -24.3% | -25.8% | -28.2% | -31.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.6% | -24.3% | -24.7% | -27.3% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.8% | -24.9% | -24.7% | -29.1% | -29.2% |
| G15.Q75.G67 | storm + trend half | -26.3% | -20.4% | -22.9% | -26.3% | -25.4% |
| G15.Q75.G67 | storm + trend out | -28.4% | -16.1% | -22.9% | -23.9% | -24.5% |
| G15.Q75.G67 | trend half | -28.2% | -25.2% | -28.2% | -26.7% | -25.4% |
| G15.Q75.G67 | none | -28.8% | -34.1% | -33.2% | -29.5% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.3% | -15.9% | -21.7% | -22.8% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.1% | -18.1% | -22.9% | -25.5% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.3% | -15.9% | -27.6% | -22.8% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.6% | -20.5% | -18.3% | -18.2% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.6% | -22.9% | -28.9% | -28.1% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 33; median capture 32%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +25.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -48% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 35% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 33% | +1982% | +46% | 13% | -59% | -18% | +45% | +21% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 36% | +844% | +31% | 12% | -42% | -14% | +38% | +26% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 46% | +687% | +97% | 33% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 47% | +668% | +92% | 32% | -31% | -15% | +74% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 41% | +667% | +126% | 40% | -44% | -19% | +132% | +31% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 24% | +645% | +78% | 29% | -57% | +10% | +44% | +133% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 36; median capture 34%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +21.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 3 | 22% | +2089% | +143% | 29% | -44% | -0% | +89% | +359% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 35% | +1982% | +80% | 19% | -59% | -18% | +45% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 10 | 45% | +1591% | +174% | 36% | -48% | -16% | +105% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| URI | 2013-05-10 → 2024-06-17 | 11.1 | 5 | 19% | +983% | +55% | 18% | -64% | -16% | +55% | +16% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 12 | 47% | +844% | +42% | 16% | -42% | -14% | +57% | +21% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-10-09 → 2022-01-05 | 7.2 | 6 | 40% | +761% | +101% | 32% | -44% | -19% | +132% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 40%, median share of time held 57%, median round trips 4, median re-buy price vs the previous exit +37.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 57% | +3634% | +9% | 2% | -66% | -24% | +54% | +563% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 4 | 49% | +3009% | +223% | 34% | -63% | -9% | +227% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 58% | +3002% | +80% | 17% | -60% | -44% | +167% | +55% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +816% | 80% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 69% | +1443% | +422% | 60% | -48% | -14% | +178% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| URI | 2013-05-10 → 2025-06-30 | 12.1 | 4 | 33% | +1229% | +41% | 13% | -64% | -16% | +50% | +28% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 30% | +1218% | +92% | 25% | -58% | -9% | +71% | +173% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 5 | 76% | +1196% | +469% | 68% | -47% | +1% | +122% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 70% | +931% | +232% | 51% | -68% | -26% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 45% | +844% | +50% | 18% | -42% | -14% | +49% | +23% |
| APO | 2013-08-09 → 2025-10-06 | 12.2 | 3 | 35% | +830% | +103% | 32% | -57% | +1% | +80% | +149% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 23% | +775% | -5% | -2% | -50% | -17% | +23% | +154% |
| BKNG | 2012-02-24 → 2025-10-31 | 13.7 | 5 | 30% | +772% | +114% | 35% | -48% | -13% | +50% | +21% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 33%, median share of time held 54%, median round trips 5, median re-buy price vs the previous exit +28.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 3 | 37% | +3009% | +197% | 32% | -63% | -12% | +227% | +396% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 7 | 54% | +2082% | +26% | 8% | -60% | -44% | +167% | +55% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 66% | +1497% | +617% | 71% | -51% | -14% | +609% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 58% | +1443% | +398% | 59% | -48% | -14% | +130% | +23% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| URI | 2013-05-10 → 2025-01-31 | 11.7 | 5 | 19% | +1231% | +27% | 9% | -64% | -16% | +55% | +45% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 63% | +986% | +330% | 61% | -51% | -14% | +196% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| APO | 2013-08-09 → 2025-03-06 | 11.6 | 3 | 32% | +882% | +115% | 33% | -57% | +1% | +90% | +149% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 45% | +844% | +50% | 18% | -42% | -14% | +49% | +23% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 5 | 30% | +832% | +128% | 37% | -48% | -13% | +61% | +21% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 15% | +775% | -29% | -16% | -50% | -17% | +6% | +210% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 34%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 39% | +3634% | -5% | -1% | -66% | -17% | +18% | +161% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 40% | +2783% | +60% | 14% | -59% | -22% | +101% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 43% | +2351% | +240% | 38% | -69% | -23% | +133% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 62% | +1303% | +479% | 66% | -58% | -16% | +140% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 18% | +1177% | +22% | 8% | -64% | -16% | +55% | +45% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 54% | +986% | +206% | 47% | -51% | -14% | +104% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 43% | +844% | +46% | 17% | -42% | -14% | +45% | +25% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 46% | +687% | +97% | 33% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 47% | +668% | +92% | 32% | -31% | -15% | +74% | +19% |
| NFLX | 2014-07-03 → 2021-04-27 | 6.8 | 5 | 67% | +649% | +139% | 43% | -44% | -21% | +151% | +25% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 34%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +29.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 40% | +2783% | +60% | 14% | -59% | -22% | +101% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 43% | +2351% | +240% | 38% | -69% | -23% | +133% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +233% | 46% | -58% | -30% | +140% | +23% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 18% | +1177% | +22% | 8% | -64% | -16% | +55% | +45% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 54% | +986% | +206% | 47% | -51% | -14% | +104% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 43% | +844% | +46% | 17% | -42% | -14% | +45% | +25% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 46% | +687% | +97% | 33% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 47% | +668% | +92% | 32% | -31% | -15% | +74% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 31%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 37% | +3999% | -15% | -4% | -59% | -27% | +45% | +34% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -1% | -0% | -66% | -16% | +23% | +163% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 53% | +1578% | +214% | 41% | -51% | -14% | +104% | +20% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 23% | +1218% | +94% | 26% | -58% | -9% | +41% | +51% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 55% | +1178% | +146% | 35% | -48% | -14% | +54% | +32% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| URI | 2013-05-10 → 2024-06-17 | 11.1 | 4 | 19% | +983% | +50% | 17% | -64% | -16% | +61% | +28% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| RMS.PA | 2012-02-17 → 2025-04-10 | 13.1 | 9 | 43% | +844% | +46% | 17% | -42% | -14% | +45% | +25% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 46% | +687% | +97% | 33% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 47% | +668% | +92% | 32% | -31% | -15% | +74% | +19% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 27, 2014: 31, 2015: 40, 2016: 31, 2017: 30, 2018: 30, 2019: 35, 2020: 31, 2021: 44, 2022: 42, 2023: 27, 2024: 41, 2025: 48, 2026: 40. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 77 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-05-31 | 72 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2015-02-27 | 2026-12-31 | 65 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| MPWR | 2014-11-30 | 2022-10-31 | 64 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TDG | 2012-11-30 | 2025-09-30 | 59 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| CPRT | 2017-01-31 | 2024-08-30 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-11-30 | 2023-10-31 | 48 | 2012, 2013, 2014, 2015, 2016, 2023 |
| ADBE | 2016-12-30 | 2021-08-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| PWR | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-06-30 | 2019-10-31 | 37 | 2014, 2016, 2017, 2018, 2019 |
| ISRG | 2012-11-30 | 2025-08-31 | 36 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-01-31 | 2018-11-30 | 36 | 2014, 2015, 2017, 2018 |
| RMS.PA | 2012-11-30 | 2024-07-31 | 35 | 2012, 2013, 2022, 2023, 2024 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| KLAC | 2020-05-31 | 2023-03-31 | 35 | 2020, 2021, 2022, 2023 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| ODFL | 2012-11-30 | 2023-12-31 | 34 | 2012, 2013, 2014, 2015, 2022, 2023 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ILMN | 2014-01-31 | 2019-08-30 | 31 | 2014, 2015, 2019 |
| MDB | 2020-01-31 | 2022-07-31 | 31 | 2020, 2021, 2022 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| MA | 2012-11-30 | 2020-11-30 | 31 | 2012, 2013, 2019, 2020 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 17, 2014: 23, 2015: 32, 2016: 22, 2017: 18, 2018: 25, 2019: 25, 2020: 21, 2021: 31, 2022: 28, 2023: 13, 2024: 26, 2025: 35, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| AMZN | 2016-10-31 | 2021-08-31 | 39 | 2016, 2017, 2018, 2019, 2021 |
| NFLX | 2014-06-30 | 2019-10-31 | 37 | 2014, 2016, 2017, 2018, 2019 |
| TDG | 2012-11-30 | 2025-09-30 | 37 | 2012, 2013, 2015, 2016, 2020, 2025 |
| MPWR | 2016-05-31 | 2022-10-31 | 37 | 2016, 2017, 2021, 2022 |
| PWR | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2025-05-30 | 33 | 2015, 2016, 2022, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 31 | 2018, 2019, 2020, 2021 |
| ODFL | 2012-11-30 | 2023-05-31 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| ILMN | 2014-01-31 | 2019-06-30 | 25 | 2014, 2015, 2019 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| ISRG | 2012-11-30 | 2025-08-31 | 24 | 2012, 2013, 2018, 2019, 2024, 2025 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| 0700.HK | 2015-02-27 | 2018-11-30 | 23 | 2015, 2017, 2018 |
| URI | 2013-12-31 | 2024-12-31 | 23 | 2013, 2014, 2015, 2024 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| RMS.PA | 2012-11-30 | 2024-07-31 | 23 | 2012, 2013, 2023, 2024 |
| BKNG | 2012-11-30 | 2025-04-30 | 23 | 2012, 2013, 2014, 2015, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 14, 2014: 21, 2015: 19, 2016: 17, 2017: 17, 2018: 20, 2019: 15, 2020: 17, 2021: 15, 2022: 17, 2023: 13, 2024: 21, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 54 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-07-31 | 40 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| NFLX | 2014-06-30 | 2019-04-30 | 29 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 26 | 2017, 2018, 2020, 2021 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| MPWR | 2016-05-31 | 2022-10-31 | 23 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 23 | 2017, 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2017-06-30 | 22 | 2012, 2013, 2016, 2017 |
| ODFL | 2012-11-30 | 2023-05-31 | 21 | 2012, 2013, 2014, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| CNC | 2012-11-30 | 2016-09-30 | 21 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| AMZN | 2016-10-31 | 2018-11-30 | 15 | 2016, 2017, 2018 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-03-31 | 2026-04-30 | 14 | 2023, 2024, 2026 |
| RMS.PA | 2012-11-30 | 2024-02-29 | 14 | 2012, 2023, 2024 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 14, 2014: 21, 2015: 19, 2016: 17, 2017: 17, 2018: 20, 2019: 15, 2020: 17, 2021: 15, 2022: 17, 2023: 13, 2024: 21, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 54 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-07-31 | 40 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| NFLX | 2014-06-30 | 2019-04-30 | 29 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 26 | 2017, 2018, 2020, 2021 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| MPWR | 2016-05-31 | 2022-10-31 | 23 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 23 | 2017, 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2017-06-30 | 22 | 2012, 2013, 2016, 2017 |
| ODFL | 2012-11-30 | 2023-05-31 | 21 | 2012, 2013, 2014, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| CNC | 2012-11-30 | 2016-09-30 | 21 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| AMZN | 2016-10-31 | 2018-11-30 | 15 | 2016, 2017, 2018 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-03-31 | 2026-04-30 | 14 | 2023, 2024, 2026 |
| RMS.PA | 2012-11-30 | 2024-02-29 | 14 | 2012, 2023, 2024 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 20, 2015: 18, 2016: 19, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 19, 2022: 23, 2023: 21, 2024: 21, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 48 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 47 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 38 | 2017, 2018, 2022, 2023, 2024, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 30 | 2015, 2016, 2022, 2023, 2024 |
| AVGO | 2015-02-27 | 2025-11-30 | 27 | 2015, 2016, 2017, 2024, 2025 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-01-31 | 25 | 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 22 | 2019, 2020, 2021 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 21 | 2014, 2015, 2016 |
| REGN | 2012-11-30 | 2023-10-31 | 20 | 2012, 2013, 2014, 2015, 2023 |
| RMS.PA | 2012-11-30 | 2023-12-31 | 20 | 2012, 2022, 2023 |
| NFLX | 2014-06-30 | 2019-02-28 | 19 | 2014, 2016, 2018, 2019 |
| ULTA | 2012-11-30 | 2023-02-28 | 19 | 2012, 2016, 2017, 2022, 2023 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ZS | 2020-06-30 | 2022-02-28 | 18 | 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| TDG | 2012-11-30 | 2024-02-29 | 18 | 2012, 2013, 2019, 2020, 2024 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| FTNT | 2015-08-31 | 2022-10-31 | 17 | 2015, 2019, 2022 |
| VRT | 2024-04-30 | 2026-10-30 | 17 | 2024, 2025, 2026 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| META | 2014-09-30 | 2024-10-31 | 16 | 2014, 2015, 2016, 2024 |
| BX | 2013-12-31 | 2022-10-31 | 16 | 2013, 2014, 2022 |
| HEI | 2017-09-29 | 2023-09-29 | 15 | 2017, 2018, 2019, 2023 |
| AMZN | 2016-05-31 | 2018-09-30 | 15 | 2016, 2017, 2018 |
| URI | 2013-07-31 | 2024-04-30 | 15 | 2013, 2014, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 14 | 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| MPWR | 2016-05-31 | 2022-06-30 | 13 | 2016, 2017, 2020, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 14 | 8 / 6 | 42% | 7.1% | 57% | +12.8% | +11.1% | 6 | 7 | 4 | 0 | 85 |
| 2020-02-19 | 22 | 18 / 4 | 37% | 7.1% | 59% | +18.9% | +17.2% | 9 | 13 | 7 | 5 | 20 |
| 2025-02-19 | 24 | 16 / 8 | 42% | 5.3% | 46% | +18.9% | -1.6% | 13 | 11 | 8 | 6 | 38 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 415.27 (2018-01-23) | 221.18 (2018-10-30) | 47% | third | 2019-01-10, 288.54 | 0.9% | 2019-01-14, 282.23 | stop | -2.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | MC.PA | 386.33 (2020-01-17) | 253.37 (2020-03-18) | 34% | third | 2020-03-25, 319.85 | 6.9% | 2020-04-01, 285.67 | stop | -10.7% | yes | 2x |
| 2020-02-19 | AXON | 88.90 (2020-02-19) | 52.61 (2020-03-18) | 41% | third | 2020-03-25, 71.15 | 9.1% | 2020-04-02, 62.64 | stop | -12.0% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | RMS.PA | 685.91 (2020-01-17) | 497.46 (2020-03-18) | 27% | third | 2020-03-25, 621.77 | 9.9% | 2020-05-28, 710.59 | peak | +14.3% |  | 1x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2015-01-30 | 2016-11-30 | +10461% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2013-05-31 | +17384% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-03-31 | 2014-03-31 | +3425% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-08-31 | 2015-08-31 | +7886% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | 2012-09-30 | 2012-09-30 | +4049% |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2012-05-31 | 2012-05-31 | +1588% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 554; with income statements: 547; with ≥ 40 quarters (10y): 485; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 547; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
