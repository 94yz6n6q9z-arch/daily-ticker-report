# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 04:19 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5970 | +0.7% | +2.4% | +5.2% | +11.3% | 56% | +24.6% | +2.8% |
| 2 | 6143 | +0.4% | +1.1% | +2.1% | +5.0% | 54% | +18.3% | -3.5% |
| 3 | 6233 | +0.4% | +0.9% | +1.9% | +4.7% | 53% | +18.0% | -3.8% |
| 4 | 6227 | +0.5% | +1.5% | +3.0% | +6.6% | 56% | +20.0% | -1.9% |
| 5 | 6216 | +0.6% | +1.6% | +3.1% | +6.4% | 55% | +19.8% | -2.1% |
| 6 | 6127 | +0.7% | +2.0% | +4.2% | +9.0% | 58% | +22.2% | +0.4% |
| 7 | 6163 | +0.6% | +2.0% | +4.1% | +9.0% | 58% | +22.3% | +0.5% |
| 8 | 6144 | +0.8% | +2.6% | +5.1% | +9.4% | 55% | +22.7% | +0.9% |
| 9 | 6045 | +0.8% | +1.9% | +4.5% | +9.9% | 58% | +23.3% | +1.4% |
| 10 | 5852 | +1.1% | +3.4% | +6.9% | +14.3% | 59% | +27.6% | +5.8% |

Top decile minus bottom decile, 12M excess return: **+3.0 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 56549 | 14.9% | 3.5% | 4.1% |
| Score decile 10 | 5397 | 23.1% | 5.8% | 6.7% |
| Score decile 1 | 5536 | 17.4% | 5.2% | 4.8% |
| Score top quintile ∩ buy state | 4591 | 19.7% | 4.8% | 5.9% |
| Score top decile ∩ buy state | 2359 | 21.4% | 5.8% | 7.1% |
| Financials lane top decile ∩ buy state | 283 | 10.2% | 1.4% | 3.5% |
| Current gates proxy | 7109 | 18.2% | 5.5% | 8.5% |
| Inflection (buy state + accelerating growth) | 7968 | 16.9% | 4.5% | 4.8% |
| Score top quintile ∩ buy state OR Inflection | 9897 | 16.8% | 4.2% | 4.8% |
| Buy state, any score (all tickers) | 75283 | 15.9% | 4.5% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.9% / 64% (n=2825)
- 2020–22: +3.7% / 50% (n=1220)
- 2023–26: +18.2% / 58% (n=1352)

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
| Exit | 2941 | +1.1% | +3.3% | +14.2% | 60% |
| Caution | 1841 | +0.8% | +2.7% | +12.3% | 59% |
| Breakout | 604 | +0.7% | +0.7% | +10.7% | 54% |
| Confirmed trend | 4225 | +0.8% | +2.6% | +12.0% | 58% |
| Base | 2291 | +0.9% | +2.2% | +9.7% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.0% | +27.6% | 0.72 | -24.4% | 44% | 2 |
| Financials lane: top quintile ∩ Buy state | +14.6% | +22.2% | 0.72 | -37.1% | 56% | 3 |
| Score top decile | +26.4% | +19.7% | 1.30 | -31.6% | 68% | 32 |
| Score top quintile ∩ Buy state | +23.4% | +19.6% | 1.18 | -30.0% | 65% | 27 |
| Score top decile ∩ Buy state | +24.9% | +20.6% | 1.19 | -27.4% | 66% | 14 |
| Score top decile ∩ Confirmed trend | +26.4% | +21.7% | 1.19 | -25.8% | 67% | 12 |
| Buy state only (all tickers) | +21.2% | +12.5% | 1.61 | -20.4% | 76% | 451 |
| Inflection (buy state + accelerating growth) | +23.1% | +17.5% | 1.29 | -26.3% | 64% | 47 |
| Score top quintile ∩ Buy state OR Inflection | +22.4% | +17.0% | 1.28 | -25.7% | 62% | 58 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.9% | +19.6% | 1.40 | -22.6% | 68% | 44 |
| 12-1 momentum top decile (all) | +30.5% | +17.8% | 1.60 | -24.2% | 73% | 166 |
| Scored universe (equal weight) | +21.0% | +15.5% | 1.32 | -24.6% | 67% | 337 |
| All tickers (equal weight) | +18.8% | +12.4% | 1.46 | -23.6% | 74% | 1662 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +20.4% | 1.16 | -24.8% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.9% | +21.5% | 1.15 | -27.7% | 63% | 12 |
| Score top decile + NDX storm-warning regime | +25.3% | +18.5% | 1.32 | -19.8% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.7% | +16.9% | 1.30 | -21.7% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.3% | +14.1% | 1.39 | -18.5% | 64% | 337 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.4% | +20.4% | 1.18 | -23.3% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.4% | +21.4% | 1.17 | -24.3% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +26.0% | +18.5% | 1.35 | -19.4% | 64% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.7% | +17.0% | 1.29 | -21.6% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.4% | +14.4% | 1.38 | -23.0% | 64% | 337 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2511** across 1178 tickers (535 episodes in names with fundamentals). Median gain 184%, median length 496 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2511 | 92% | **78%** | 50% | 50% |
| Technical buy state (any) | with fundamentals | 535 | 93% | **76%** | 44% | 45% |
| Score top quintile | with fundamentals | 535 | 53% | **42%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 535 | 46% | **31%** | 18% | 35% |
| Current gates proxy | with fundamentals | 535 | 52% | **35%** | 25% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 535 | 80% | **58%** | 31% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 535 | 83% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2444): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 28 | 32% | 64% | 64% | 86% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 9 | 44% | 56% | 78% | 100% |
| 2015 | 6 | 67% | 100% | 100% | 100% |
| 2016 | 29 | 48% | 79% | 83% | 86% |
| 2017 | 21 | 57% | 76% | 90% | 90% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 30 | 50% | 77% | 83% | 93% |
| 2020 | 167 | 14% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 45 | 38% | 71% | 73% | 82% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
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
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2024-10-31 | 13% | 2023-01-31 | 51% | yes | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.9% | -42.8% | 2026-11-23 | 1.12 | 900 | 37% | +8.1% | -2.7% | 8% | 0% | 56 / 98 | 16.1 | 27 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -41.8% | 2026-11-23 | 1.11 | 900 | 37% | +8.1% | -2.7% | 8% | 0% | 56 / 98 | 16.1 | 27 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -38.1% | 2025-04-10 | 1.12 | 793 | 39% | +9.0% | -2.3% | 8% | 0% | 75 / 107 | 15.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.5% | -36.1% | 2025-04-21 | 1.16 | 536 | 44% | +13.4% | -2.2% | 12% | 1% | 103 / 148 | 14.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -35.1% | 2025-04-21 | 1.17 | 536 | 44% | +13.4% | -2.2% | 12% | 1% | 103 / 148 | 14.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -39.3% | 2025-04-21 | 1.13 | 481 | 45% | +12.1% | -2.2% | 11% | 0% | 105 / 149 | 13.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -32.6% | 2025-04-08 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -31.1% | 2025-04-07 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -33.5% | 2025-04-08 | 1.13 | 409 | 48% | +14.3% | -0.6% | 13% | 0% | 125 / 170 | 12.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +28.0% | -30.2% | 2025-04-07 | 1.19 | 523 | 49% | +16.8% | -0.4% | 14% | 2% | 138 / 183 | 17.5 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.6% | -30.2% | 2025-04-07 | 1.19 | 530 | 49% | +16.8% | -0.3% | 14% | 2% | 138 / 184 | 17.8 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -30.2% | 2026-11-20 | 1.09 | 428 | 52% | +27.7% | +1.3% | 17% | 5% | 206 / 327 | 25.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.9% | -30.1% | 2023-02-21 | 1.13 | 404 | 51% | +24.8% | +0.4% | 17% | 4% | 170 / 285 | 21.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.7% | -31.9% | 2026-11-20 | 1.11 | 430 | 50% | +19.9% | +0.2% | 15% | 3% | 150 / 218 | 17.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.7% | -30.3% | 2026-11-20 | 1.13 | 436 | 50% | +19.4% | +0.1% | 15% | 3% | 148 / 210 | 16.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.2% | -31.8% | 2025-04-08 | 1.12 | 463 | 50% | +18.1% | -0.2% | 13% | 3% | 152 / 206 | 17.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.0% | -28.8% | 2025-04-07 | 1.14 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.8% | 2019-10-02 | 1.04 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.5% | -29.0% | 2025-04-07 | 1.16 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.4% | -34.2% | 2020-03-20 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.9% | -26.5% | 2026-11-05 | 1.05 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.2% | -28.0% | 2025-04-04 | 1.11 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.9% | -27.0% | 2022-08-26 | 1.04 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.3% | -24.5% | 2026-11-05 | 1.12 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.9% | -31.1% | 2025-04-07 | 1.26 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.3% | -31.1% | 2025-04-07 | 1.19 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.1% | -31.1% | 2025-04-07 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.9% | -31.1% | 2025-04-07 | 1.15 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.3% | -31.1% | 2025-04-07 | 1.18 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +32.3% | -32.1% | 2020-04-03 | 1.22 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +30.7% | -31.2% | 2025-04-21 | 1.21 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.7% | -32.6% | 2025-04-21 | 1.24 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +33.2% | -33.1% | 2020-04-03 | 1.22 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.8% | -31.1% | 2025-04-07 | 1.18 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.9% | -31.8% | 2025-04-21 | 1.23 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +33.8% | -32.6% | 2025-04-21 | 1.24 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.7% | -32.8% | 2025-04-21 | 1.24 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.7% | -31.1% | 2025-04-07 | 1.17 | 439 | 49% | +17.0% | -0.4% | 13% | 2% | 137 / 182 | 14.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.7% | -31.1% | 2025-04-07 | 1.30 | 439 | 49% | +17.0% | -0.4% | 13% | 2% | 137 / 182 | 14.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +36.3% | -31.1% | 2025-04-07 | 1.31 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.0% | -31.1% | 2025-04-07 | 1.13 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.0% | -31.7% | 2023-10-26 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.3% | -31.1% | 2025-04-07 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.0% | -31.1% | 2025-04-07 | 1.13 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.8% | -31.1% | 2025-04-07 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.5% | -31.1% | 2025-04-07 | 1.16 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.5% | -31.1% | 2025-04-07 | 1.28 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.6% | -31.7% | 2023-10-26 | 1.33 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +36.6% | -31.1% | 2025-04-07 | 1.31 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +37.5% | -31.1% | 2025-04-07 | 1.28 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.4% | -31.1% | 2025-04-07 | 1.33 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -35.5% | 2026-11-23 | 1.06 | 420 | 48% | +13.8% | -1.0% | 11% | 1% | 126 / 166 | 12.8 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -34.1% | 2025-04-11 | 1.06 | 420 | 48% | +13.8% | -1.0% | 11% | 1% | 126 / 166 | 12.8 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -35.4% | 2025-04-11 | 1.09 | 398 | 51% | +14.0% | +0.3% | 12% | 1% | 126 / 165 | 12.1 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.7% | -33.1% | 2025-04-08 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.7% | -31.3% | 2025-04-07 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -33.0% | 2025-04-08 | 1.11 | 455 | 51% | +17.3% | +0.4% | 13% | 1% | 151 / 188 | 15.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.2% | -28.5% | 2026-11-20 | 1.07 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -35.0% | 2019-10-02 | 0.96 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.5% | -29.1% | 2018-12-24 | 1.09 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +30.4% | -33.9% | 2020-03-18 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +29.1% | -41.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 | 34 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +28.2% | -40.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 | 34 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -34.8% | 2025-04-08 | 1.16 | 954 | 39% | +9.3% | -2.4% | 8% | 0% | 70 / 105 | 18.4 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.6% | -36.1% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -35.0% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -36.9% | 2025-04-21 | 1.18 | 594 | 45% | +12.1% | -2.2% | 11% | 0% | 104 / 146 | 15.8 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.7% | -31.5% | 2025-04-08 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -30.5% | 2025-04-08 | 1.23 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -31.9% | 2025-04-08 | 1.18 | 507 | 48% | +13.9% | -1.0% | 13% | 1% | 122 / 166 | 15.4 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.4% | -29.3% | 2023-02-21 | 1.19 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.7% | -31.5% | 2019-02-13 | 1.08 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.1% | -29.7% | 2022-06-13 | 1.21 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.1% | -34.8% | 2020-03-20 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.1% | -34.8% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.2% | -33.5% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -34.8% | 2025-04-11 | 1.12 | 482 | 51% | +13.7% | +0.4% | 12% | 0% | 126 / 162 | 14.3 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +29.9% | -31.9% | 2026-11-20 | 1.16 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -30.0% | 2025-04-08 | 1.16 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -30.6% | 2025-04-08 | 1.17 | 540 | 52% | +18.0% | +0.9% | 13% | 1% | 151 / 185 | 18.3 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.7% | -27.9% | 2018-12-24 | 1.13 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -34.1% | 2019-10-02 | 1.02 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +27.0% | -29.1% | 2018-12-24 | 1.14 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +31.6% | -34.0% | 2020-03-18 | 1.15 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | storm | +22.5% | -36.1% | 2026-11-20 | 1.06 | 1186 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 | 34 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | storm | +21.9% | -35.0% | 2026-11-20 | 1.06 | 1186 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 | 34 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -35.5% | 2025-04-08 | 1.05 | 1084 | 40% | +7.2% | -2.2% | 6% | 0% | 75 / 109 | 21.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.8% | -32.7% | 2025-04-21 | 1.16 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -30.8% | 2025-04-21 | 1.17 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -33.4% | 2025-04-21 | 1.11 | 661 | 44% | +9.4% | -2.7% | 8% | 0% | 104 / 150 | 18.3 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.1% | -31.5% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -28.9% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -31.0% | 2025-04-04 | 1.09 | 568 | 46% | +11.3% | -1.8% | 11% | 0% | 122 / 174 | 18.2 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.0% | 2018-12-24 | 1.11 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.0% | -30.0% | 2019-03-07 | 1.02 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.2% | -28.1% | 2018-12-24 | 1.10 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -33.3% | 2022-06-13 | 1.07 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.0% | -34.7% | 2026-11-20 | 1.03 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.6% | -31.6% | 2026-11-20 | 1.05 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -32.2% | 2025-04-21 | 1.04 | 503 | 48% | +11.1% | -1.0% | 10% | 1% | 123 / 169 | 15.6 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | storm | +23.7% | -33.4% | 2026-11-20 | 1.10 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm | +23.1% | -30.5% | 2026-11-20 | 1.12 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -30.3% | 2025-04-08 | 1.10 | 610 | 51% | +15.9% | +0.4% | 13% | 1% | 152 / 199 | 22.2 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.2% | -27.8% | 2026-11-20 | 1.07 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.1% | -27.8% | 2019-02-21 | 0.96 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -27.8% | 2026-11-20 | 1.07 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | none | +24.6% | -30.5% | 2026-11-20 | 1.08 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| G15.Q75.M67 | daily | Caution/Exit | drift | storm | +24.6% | -40.2% | 2026-11-20 | 1.06 | 1116 | 37% | +7.7% | -2.7% | 7% | 0% | 62 / 99 | 20.3 | 26 |
| G15.Q75.M67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -39.6% | 2026-11-20 | 1.05 | 1116 | 37% | +7.7% | -2.7% | 7% | 0% | 62 / 99 | 20.3 | 26 |
| G15.Q75.M67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.0% | 2025-04-08 | 1.05 | 1010 | 39% | +8.2% | -2.3% | 7% | 0% | 70 / 107 | 19.7 | 26 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -34.5% | 2025-04-11 | 1.11 | 639 | 43% | +12.0% | -2.8% | 10% | 1% | 99 / 147 | 17.1 | 26 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.0% | -32.1% | 2025-04-11 | 1.09 | 639 | 43% | +12.0% | -2.8% | 10% | 1% | 99 / 147 | 17.1 | 26 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -32.0% | 2025-04-21 | 1.02 | 597 | 42% | +9.4% | -3.3% | 9% | 0% | 99 / 143 | 15.6 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.5% | -33.3% | 2025-04-07 | 1.10 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -31.0% | 2025-04-07 | 1.09 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -31.4% | 2018-12-24 | 1.02 | 517 | 45% | +11.8% | -2.4% | 10% | 0% | 115 / 163 | 15.4 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -28.8% | 2025-04-07 | 1.06 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.4% | -34.3% | 2019-10-02 | 0.96 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.2% | -29.3% | 2018-12-24 | 1.09 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.6% | -35.7% | 2022-06-13 | 1.11 | 536 | 46% | +14.8% | -2.1% | 12% | 1% | 122 / 173 | 17.0 | 26 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -37.2% | 2026-11-20 | 1.04 | 471 | 48% | +13.2% | -0.9% | 11% | 1% | 132 / 178 | 15.3 | 26 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.8% | -34.8% | 2026-11-20 | 1.05 | 471 | 48% | +13.2% | -0.9% | 11% | 1% | 132 / 178 | 15.3 | 26 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -33.1% | 2026-11-23 | 1.05 | 468 | 49% | +12.1% | -0.4% | 11% | 1% | 125 / 169 | 14.5 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | drift | storm | +25.6% | -33.3% | 2025-04-07 | 1.07 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm | +24.8% | -30.9% | 2025-04-07 | 1.08 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -30.7% | 2025-04-04 | 1.06 | 616 | 49% | +15.9% | -0.2% | 12% | 2% | 123 / 186 | 20.9 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -27.3% | 2025-04-07 | 1.04 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.6% | -28.8% | 2019-10-02 | 0.93 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -30.0% | 2022-09-26 | 1.05 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | none | +27.4% | -36.9% | 2020-03-18 | 1.07 | 596 | 49% | +17.7% | -0.2% | 13% | 3% | 152 / 202 | 22.0 | 26 |
| H15.Q75.H67 | daily | Caution/Exit | drift | storm | +25.5% | -40.2% | 2026-11-20 | 1.08 | 1083 | 38% | +7.5% | -2.8% | 7% | 0% | 63 / 100 | 20.0 | 27 |
| H15.Q75.H67 | daily | Caution/Exit | monthly EW | storm | +24.8% | -39.4% | 2026-11-20 | 1.08 | 1083 | 38% | +7.5% | -2.8% | 7% | 0% | 63 / 100 | 20.0 | 27 |
| H15.Q75.H67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -34.3% | 2025-04-08 | 1.09 | 974 | 40% | +8.0% | -2.4% | 7% | 0% | 76 / 107 | 19.2 | 27 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.4% | -32.4% | 2025-04-21 | 1.15 | 630 | 45% | +11.6% | -2.1% | 10% | 1% | 104 / 145 | 17.1 | 27 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -32.4% | 2025-04-21 | 1.16 | 630 | 45% | +11.6% | -2.1% | 10% | 1% | 104 / 145 | 17.1 | 27 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -33.3% | 2025-04-21 | 1.16 | 565 | 47% | +10.9% | -1.6% | 10% | 0% | 111 / 147 | 15.6 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -35.2% | 2025-04-08 | 1.15 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -33.7% | 2025-04-07 | 1.17 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -30.4% | 2025-04-21 | 1.12 | 483 | 48% | +12.5% | -1.0% | 10% | 0% | 125 / 165 | 15.0 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -30.1% | 2025-04-07 | 1.14 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -29.4% | 2019-02-13 | 1.05 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -45.2% | 2023-04-25 | 1.05 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.9% | -55.1% | 2022-09-21 | 0.99 | 513 | 49% | +14.9% | -0.6% | 12% | 2% | 129 / 172 | 16.5 | 27 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -35.6% | 2026-11-20 | 1.03 | 473 | 48% | +12.2% | -0.9% | 10% | 2% | 133 / 170 | 14.8 | 27 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -33.5% | 2020-04-09 | 1.05 | 473 | 48% | +12.2% | -0.9% | 10% | 2% | 133 / 170 | 14.8 | 27 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -34.4% | 2025-04-21 | 1.06 | 452 | 49% | +11.8% | -0.4% | 10% | 1% | 128 / 164 | 13.7 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | drift | storm | +24.5% | -32.6% | 2025-04-08 | 1.04 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm | +23.9% | -31.3% | 2025-04-08 | 1.05 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -30.9% | 2025-04-08 | 1.02 | 580 | 51% | +15.3% | +0.4% | 12% | 1% | 148 / 184 | 19.5 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.1% | 2025-04-08 | 1.00 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.2% | -32.6% | 2019-10-02 | 0.88 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | trend half | +21.5% | -30.7% | 2022-09-26 | 0.99 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | none | +25.5% | -38.5% | 2022-09-26 | 1.01 | 570 | 52% | +17.3% | +0.7% | 12% | 2% | 152 / 201 | 20.9 | 27 |
| G15.Q75.H67 | daily | Caution/Exit | drift | storm | +26.3% | -38.9% | 2026-11-20 | 1.11 | 1022 | 37% | +7.5% | -2.9% | 7% | 0% | 62 / 99 | 18.5 | 27 |
| G15.Q75.H67 | daily | Caution/Exit | monthly EW | storm | +25.5% | -38.6% | 2026-11-20 | 1.10 | 1022 | 37% | +7.5% | -2.9% | 7% | 0% | 62 / 99 | 18.5 | 27 |
| G15.Q75.H67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -34.0% | 2025-04-08 | 1.13 | 911 | 39% | +8.3% | -2.5% | 7% | 0% | 74 / 107 | 17.9 | 27 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -31.6% | 2025-04-21 | 1.16 | 600 | 46% | +12.4% | -2.0% | 10% | 1% | 102 / 151 | 16.5 | 27 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -31.4% | 2025-04-21 | 1.17 | 600 | 46% | +12.4% | -2.0% | 10% | 1% | 102 / 151 | 16.5 | 27 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -32.4% | 2025-04-21 | 1.17 | 539 | 46% | +11.2% | -2.0% | 10% | 0% | 104 / 152 | 14.9 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.6% | -32.7% | 2025-04-08 | 1.16 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -31.3% | 2025-04-07 | 1.17 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -30.6% | 2025-04-08 | 1.14 | 459 | 49% | +13.5% | -0.9% | 11% | 0% | 125 / 174 | 14.6 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -28.2% | 2018-12-24 | 1.15 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -34.6% | 2019-10-23 | 1.05 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.6% | -30.1% | 2018-12-24 | 1.13 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.2% | -37.5% | 2022-06-13 | 1.12 | 490 | 49% | +15.9% | -0.3% | 12% | 2% | 128 / 181 | 16.2 | 27 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.6% | -35.3% | 2020-04-09 | 1.13 | 446 | 50% | +14.3% | -0.2% | 11% | 1% | 133 / 175 | 14.4 | 27 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.4% | -34.8% | 2020-04-09 | 1.15 | 446 | 50% | +14.3% | -0.2% | 11% | 1% | 133 / 175 | 14.4 | 27 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -33.7% | 2025-04-21 | 1.16 | 426 | 51% | +14.1% | +0.4% | 12% | 1% | 127 / 171 | 13.4 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | drift | storm | +26.4% | -31.5% | 2026-11-20 | 1.08 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm | +25.8% | -30.1% | 2025-04-08 | 1.09 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -31.0% | 2025-04-08 | 1.07 | 531 | 49% | +15.7% | +0.0% | 12% | 2% | 123 / 184 | 17.9 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.3% | -28.6% | 2023-02-21 | 1.04 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.5% | -35.9% | 2019-10-02 | 0.92 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -28.6% | 2022-09-26 | 1.06 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | none | +28.4% | -35.2% | 2020-03-18 | 1.09 | 526 | 50% | +17.5% | +0.0% | 13% | 2% | 151 / 199 | 19.1 | 27 |
| G15.Q75.R67 | daily | Caution/Exit | drift | storm | +25.4% | -39.4% | 2026-11-20 | 1.06 | 937 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 23 |
| G15.Q75.R67 | daily | Caution/Exit | monthly EW | storm | +24.3% | -39.0% | 2026-11-20 | 1.05 | 937 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 23 |
| G15.Q75.R67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.8% | 2025-04-08 | 1.05 | 834 | 38% | +8.4% | -2.8% | 7% | 0% | 70 / 107 | 16.5 | 23 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -32.9% | 2025-04-08 | 1.08 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 23 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -31.1% | 2025-04-08 | 1.07 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 23 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -29.0% | 2025-04-04 | 1.05 | 469 | 44% | +11.2% | -2.8% | 10% | 0% | 101 / 150 | 13.0 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -33.3% | 2025-04-04 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -31.3% | 2025-04-04 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -29.9% | 2025-04-04 | 1.08 | 399 | 47% | +13.5% | -2.0% | 11% | 0% | 121 / 170 | 12.6 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.8% | 2025-04-04 | 1.08 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -37.6% | 2019-11-13 | 0.98 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.7% | -30.6% | 2022-06-13 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.1% | -37.5% | 2022-06-13 | 1.12 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.7% | -38.9% | 2026-11-20 | 1.05 | 381 | 48% | +14.4% | -1.4% | 11% | 1% | 125 / 172 | 12.2 | 23 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.0% | -36.4% | 2026-11-20 | 1.06 | 381 | 48% | +14.4% | -1.4% | 11% | 1% | 125 / 172 | 12.2 | 23 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -34.2% | 2026-11-23 | 1.04 | 366 | 48% | +12.7% | -1.3% | 12% | 1% | 114 / 166 | 11.3 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | drift | storm | +25.2% | -33.2% | 2025-04-04 | 1.04 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm | +23.7% | -31.0% | 2025-04-07 | 1.02 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -30.7% | 2025-04-04 | 1.01 | 502 | 47% | +15.1% | -0.6% | 12% | 1% | 123 / 182 | 16.8 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.6% | -27.3% | 2025-04-07 | 0.97 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.2% | -30.9% | 2020-05-28 | 0.86 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | trend half | +21.6% | -30.6% | 2022-06-13 | 0.98 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | none | +25.8% | -34.9% | 2022-06-13 | 1.01 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | daily | Caution/Exit | drift | storm | +25.4% | -39.8% | 2026-11-20 | 1.06 | 939 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 23 |
| G15.Q75.S67 | daily | Caution/Exit | monthly EW | storm | +24.3% | -39.4% | 2026-11-20 | 1.05 | 939 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 23 |
| G15.Q75.S67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.8% | 2025-04-08 | 1.05 | 835 | 38% | +8.4% | -2.8% | 7% | 0% | 70 / 107 | 16.5 | 23 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -32.9% | 2025-04-08 | 1.08 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 23 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -31.1% | 2025-04-08 | 1.07 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 23 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -29.0% | 2025-04-04 | 1.05 | 469 | 44% | +11.2% | -2.8% | 10% | 0% | 101 / 150 | 13.0 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -33.3% | 2025-04-04 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -31.3% | 2025-04-04 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -29.9% | 2025-04-04 | 1.08 | 399 | 47% | +13.5% | -2.0% | 11% | 0% | 121 / 170 | 12.6 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.8% | 2025-04-04 | 1.08 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -37.6% | 2019-11-13 | 0.98 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.7% | -30.6% | 2022-06-13 | 1.11 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.1% | -37.5% | 2022-06-13 | 1.12 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 23 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -38.9% | 2026-11-20 | 1.05 | 382 | 48% | +14.4% | -1.5% | 11% | 1% | 124 / 172 | 12.2 | 23 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.9% | -36.4% | 2026-11-20 | 1.06 | 382 | 48% | +14.4% | -1.5% | 11% | 1% | 124 / 172 | 12.2 | 23 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -34.2% | 2026-11-23 | 1.04 | 367 | 48% | +12.7% | -1.4% | 12% | 1% | 114 / 166 | 11.3 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | drift | storm | +25.2% | -33.0% | 2025-04-04 | 1.04 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm | +23.7% | -30.7% | 2025-04-08 | 1.02 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -30.9% | 2025-04-04 | 1.01 | 501 | 47% | +15.1% | -0.6% | 12% | 1% | 123 / 182 | 16.8 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.6% | -27.2% | 2025-04-08 | 0.97 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.2% | -30.9% | 2020-05-28 | 0.86 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | trend half | +21.6% | -30.6% | 2022-06-13 | 0.98 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | none | +25.8% | -34.9% | 2022-06-13 | 1.01 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 23 |
| G15.K75.G67 | daily | Caution/Exit | drift | storm | +26.1% | -41.8% | 2026-11-23 | 1.07 | 916 | 36% | +7.0% | -2.8% | 7% | 0% | 56 / 96 | 16.0 | 27 |
| G15.K75.G67 | daily | Caution/Exit | monthly EW | storm | +25.3% | -40.8% | 2026-11-23 | 1.07 | 916 | 36% | +7.0% | -2.8% | 7% | 0% | 56 / 96 | 16.0 | 27 |
| G15.K75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -34.8% | 2026-11-23 | 1.08 | 797 | 38% | +7.9% | -2.3% | 7% | 0% | 71 / 106 | 15.4 | 27 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -33.2% | 2026-11-20 | 1.13 | 542 | 43% | +12.0% | -2.8% | 11% | 1% | 98 / 146 | 14.5 | 27 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -33.0% | 2025-04-21 | 1.13 | 542 | 43% | +12.0% | -2.8% | 11% | 1% | 98 / 146 | 14.5 | 27 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -36.9% | 2025-04-04 | 1.11 | 483 | 44% | +11.1% | -2.9% | 11% | 0% | 99 / 148 | 13.1 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -30.6% | 2025-04-08 | 1.12 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -30.5% | 2025-04-08 | 1.12 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -34.1% | 2025-04-04 | 1.05 | 415 | 46% | +12.4% | -2.2% | 11% | 0% | 119 / 166 | 12.6 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -29.3% | 2023-02-21 | 1.07 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -32.8% | 2019-10-08 | 0.97 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.4% | -29.9% | 2022-06-13 | 1.10 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.1% | -36.8% | 2020-03-20 | 1.12 | 437 | 47% | +14.8% | -1.4% | 12% | 2% | 123 / 176 | 14.0 | 27 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.1% | -34.2% | 2025-04-11 | 0.97 | 414 | 45% | +10.7% | -2.4% | 10% | 1% | 115 / 160 | 12.1 | 27 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.4% | -33.3% | 2025-04-11 | 0.97 | 414 | 45% | +10.7% | -2.4% | 10% | 1% | 115 / 160 | 12.1 | 27 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -34.7% | 2025-04-11 | 1.01 | 390 | 48% | +11.2% | -1.1% | 10% | 1% | 114 / 159 | 11.4 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | drift | storm | +25.2% | -33.3% | 2026-11-20 | 1.02 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.2% | -32.2% | 2026-11-20 | 1.02 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -28.3% | 2025-04-08 | 1.02 | 460 | 50% | +14.9% | +0.1% | 12% | 1% | 123 / 182 | 15.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.9% | -29.6% | 2026-11-20 | 0.96 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.3% | -35.2% | 2019-10-22 | 0.85 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.1% | -29.6% | 2026-11-20 | 0.98 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | none | +26.6% | -32.2% | 2026-11-20 | 1.02 | 455 | 51% | +16.6% | +0.2% | 13% | 1% | 151 / 196 | 16.3 | 27 |
| E15.Q75.E67 | daily | Caution/Exit | drift | storm | +24.7% | -49.1% | 2026-11-20 | 1.01 | 930 | 35% | +7.6% | -3.2% | 7% | 0% | 50 / 92 | 15.9 | 27 |
| E15.Q75.E67 | daily | Caution/Exit | monthly EW | storm | +23.7% | -47.9% | 2026-11-20 | 1.00 | 930 | 35% | +7.6% | -3.2% | 7% | 0% | 50 / 92 | 15.9 | 27 |
| E15.Q75.E67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -41.6% | 2026-11-20 | 0.99 | 816 | 37% | +8.5% | -2.8% | 8% | 0% | 66 / 101 | 15.2 | 27 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -39.2% | 2026-11-20 | 1.04 | 566 | 41% | +11.7% | -3.4% | 11% | 1% | 96 / 137 | 14.4 | 27 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -36.6% | 2026-11-20 | 1.04 | 566 | 41% | +11.7% | -3.4% | 11% | 1% | 96 / 137 | 14.4 | 27 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -39.0% | 2025-04-21 | 0.99 | 505 | 42% | +10.0% | -3.6% | 10% | 0% | 99 / 137 | 12.8 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -37.2% | 2026-11-20 | 1.06 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -35.3% | 2026-11-20 | 1.06 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -33.4% | 2025-04-08 | 0.98 | 433 | 43% | +11.9% | -2.9% | 12% | 1% | 112 / 158 | 12.7 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -33.0% | 2026-11-05 | 1.03 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -35.4% | 2019-10-02 | 0.94 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.8% | -42.3% | 2022-10-12 | 1.01 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.0% | -56.3% | 2022-10-12 | 1.00 | 459 | 44% | +15.0% | -2.9% | 13% | 3% | 121 / 169 | 14.4 | 27 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -39.6% | 2026-11-20 | 1.03 | 420 | 47% | +14.3% | -1.1% | 12% | 0% | 127 / 165 | 13.0 | 27 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -36.5% | 2026-11-20 | 1.03 | 420 | 47% | +14.3% | -1.1% | 12% | 0% | 127 / 165 | 13.0 | 27 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -36.7% | 2026-12-21 | 1.06 | 393 | 50% | +14.6% | +0.2% | 13% | 1% | 127 / 165 | 12.1 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | drift | storm | +27.3% | -36.6% | 2026-11-20 | 1.07 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm | +26.1% | -34.6% | 2026-11-20 | 1.06 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -34.7% | 2025-04-08 | 1.03 | 463 | 49% | +16.4% | -0.4% | 14% | 2% | 123 / 180 | 15.4 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -31.6% | 2026-11-20 | 1.03 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -31.8% | 2019-10-02 | 0.93 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -33.6% | 2022-09-26 | 1.04 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | none | +28.7% | -41.8% | 2022-09-26 | 1.05 | 460 | 49% | +18.6% | -0.3% | 14% | 3% | 152 / 196 | 16.6 | 27 |
| G15.Q75.G67.V75 | daily | Caution/Exit | drift | storm | +27.6% | -42.0% | 2026-11-20 | 1.14 | 712 | 37% | +8.6% | -2.5% | 8% | 0% | 59 / 101 | 13.2 | 20 |
| G15.Q75.G67.V75 | daily | Caution/Exit | monthly EW | storm | +26.4% | -41.0% | 2026-11-20 | 1.13 | 712 | 37% | +8.6% | -2.5% | 8% | 0% | 59 / 101 | 13.2 | 20 |
| G15.Q75.G67.V75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -36.5% | 2019-10-02 | 1.13 | 628 | 39% | +9.5% | -2.2% | 8% | 0% | 78 / 111 | 12.7 | 20 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -38.2% | 2019-09-27 | 1.17 | 420 | 43% | +15.0% | -2.4% | 12% | 0% | 104 / 153 | 11.7 | 20 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -37.7% | 2019-09-27 | 1.17 | 420 | 43% | +15.0% | -2.4% | 12% | 0% | 104 / 153 | 11.7 | 20 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -45.2% | 2019-09-27 | 1.08 | 374 | 45% | +13.5% | -2.4% | 12% | 0% | 108 / 155 | 10.7 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -34.9% | 2019-10-02 | 1.20 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -34.0% | 2019-10-02 | 1.20 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -38.1% | 2019-10-02 | 1.10 | 312 | 50% | +16.5% | -0.1% | 12% | 0% | 126 / 181 | 10.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.6% | -37.8% | 2019-10-02 | 1.19 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.9% | -42.1% | 2019-10-02 | 1.12 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.5% | -38.2% | 2019-10-02 | 1.18 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.0% | -42.5% | 2020-03-20 | 1.16 | 328 | 50% | +19.6% | -0.2% | 14% | 2% | 136 / 190 | 11.4 | 20 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.2% | -37.1% | 2019-10-02 | 1.09 | 326 | 45% | +14.6% | -2.2% | 12% | 1% | 126 / 169 | 10.1 | 20 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.3% | -35.6% | 2019-10-02 | 1.09 | 326 | 45% | +14.6% | -2.2% | 12% | 1% | 126 / 169 | 10.1 | 20 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -48.5% | 2019-10-02 | 1.05 | 307 | 49% | +14.5% | -0.6% | 12% | 1% | 125 / 169 | 9.6 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | drift | storm | +28.0% | -35.9% | 2019-10-02 | 1.13 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -34.9% | 2019-10-02 | 1.12 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -36.5% | 2019-10-02 | 1.09 | 360 | 52% | +18.3% | +0.5% | 13% | 1% | 151 / 193 | 12.7 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -39.2% | 2019-10-02 | 1.10 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.9% | -43.9% | 2019-10-02 | 1.01 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | trend half | +24.9% | -38.3% | 2019-10-02 | 1.10 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | none | +28.6% | -39.6% | 2020-03-18 | 1.09 | 360 | 51% | +19.4% | +0.4% | 13% | 1% | 153 / 204 | 13.4 | 20 |
| G15.Q75.G67.V67 | daily | Caution/Exit | drift | storm | +29.1% | -37.4% | 2026-11-20 | 1.18 | 654 | 37% | +8.9% | -2.5% | 7% | 0% | 60 / 102 | 12.2 | 18 |
| G15.Q75.G67.V67 | daily | Caution/Exit | monthly EW | storm | +27.7% | -36.5% | 2026-11-20 | 1.17 | 654 | 37% | +8.9% | -2.5% | 7% | 0% | 60 / 102 | 12.2 | 18 |
| G15.Q75.G67.V67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -41.6% | 2019-10-02 | 1.16 | 580 | 39% | +9.9% | -2.2% | 8% | 0% | 78 / 111 | 11.8 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -46.8% | 2019-09-27 | 1.14 | 390 | 43% | +15.4% | -2.6% | 12% | 0% | 107 / 154 | 11.0 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -45.9% | 2019-09-27 | 1.14 | 390 | 43% | +15.4% | -2.6% | 12% | 0% | 107 / 154 | 11.0 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -45.7% | 2019-09-27 | 1.09 | 349 | 46% | +13.8% | -2.2% | 12% | 0% | 111 / 156 | 10.1 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.9% | -43.9% | 2019-10-02 | 1.15 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -43.3% | 2019-10-02 | 1.14 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -39.2% | 2019-10-02 | 1.09 | 290 | 49% | +16.7% | -0.3% | 13% | 0% | 126 / 182 | 9.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.9% | -43.4% | 2019-10-02 | 1.17 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.1% | -44.4% | 2019-10-02 | 1.13 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.5% | -47.2% | 2020-03-20 | 1.14 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.7% | -58.4% | 2020-03-20 | 1.08 | 305 | 48% | +19.8% | -0.4% | 13% | 2% | 132 / 191 | 10.7 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -52.3% | 2019-10-02 | 1.05 | 299 | 45% | +15.4% | -2.2% | 12% | 1% | 127 / 172 | 9.5 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -50.7% | 2019-10-02 | 1.05 | 299 | 45% | +15.4% | -2.2% | 12% | 1% | 127 / 172 | 9.5 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -44.6% | 2019-10-02 | 1.09 | 283 | 49% | +15.5% | -0.2% | 12% | 0% | 126 / 171 | 9.0 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | drift | storm | +28.6% | -41.6% | 2019-10-02 | 1.15 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -40.6% | 2019-10-02 | 1.13 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -41.4% | 2019-10-02 | 1.11 | 317 | 52% | +19.6% | +0.5% | 14% | 1% | 151 / 199 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -40.6% | 2019-10-02 | 1.15 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.0% | -41.1% | 2019-10-02 | 1.09 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -40.2% | 2019-10-02 | 1.14 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | none | +29.1% | -46.1% | 2020-03-18 | 1.10 | 320 | 52% | +20.7% | +0.4% | 13% | 1% | 153 / 209 | 12.3 | 18 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | 20/15/15/10/15/10 | G15.Q75.M67 | H15.Q75.H67 | G15.Q75.H67 | G15.Q75.R67 | G15.Q75.S67 | G15.K75.G67 | E15.Q75.E67 | G15.Q75.G67.V75 | G15.Q75.G67.V67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +12.8% | +11.0% | -3.1% | +14.7% | +12.3% | +14.0% | +2.2% | +2.2% | +13.8% | +8.2% | +17.3% | +16.7% | +13.4% |
| 2013 | +56.3% | +57.3% | +57.1% | +51.3% | +53.5% | +51.8% | +50.7% | +50.7% | +58.5% | +53.6% | +59.5% | +58.7% | +29.6% |
| 2014 | +18.0% | +18.2% | +21.5% | +19.5% | +19.0% | +20.8% | +22.7% | +22.7% | +17.5% | +20.7% | +17.2% | +17.8% | +11.4% |
| 2015 | +16.2% | +16.2% | +6.5% | +11.5% | +13.5% | +19.3% | +20.1% | +20.1% | +16.3% | +6.1% | +16.4% | +16.8% | -0.7% |
| 2016 | +12.2% | +10.7% | +15.9% | +14.1% | +13.4% | +11.9% | +10.4% | +10.4% | +10.7% | +5.0% | +17.9% | +18.2% | +9.5% |
| 2017 | +65.0% | +61.8% | +54.1% | +55.2% | +64.4% | +63.9% | +54.5% | +54.5% | +62.2% | +66.0% | +61.9% | +60.5% | +19.4% |
| 2018 | +21.2% | +21.9% | +4.3% | +3.2% | +8.2% | +10.9% | +15.0% | +15.0% | +17.0% | +12.8% | +12.3% | +5.7% | -6.2% |
| 2019 | +44.4% | +56.9% | +40.4% | +28.3% | +42.0% | +34.0% | +20.1% | +20.1% | +29.8% | +35.7% | +14.6% | +4.5% | +28.9% |
| 2020 | +93.0% | +91.9% | +37.8% | +72.5% | +87.4% | +78.7% | +84.7% | +84.7% | +80.9% | +87.3% | +83.4% | +67.0% | +16.3% |
| 2021 | +26.4% | +27.9% | +38.1% | +24.5% | +29.9% | +37.2% | +40.4% | +40.4% | +36.5% | +21.3% | +27.8% | +29.9% | +26.9% |
| 2022 | -15.4% | -16.1% | -14.4% | -14.9% | -14.6% | -14.3% | -15.1% | -15.1% | -17.1% | -15.6% | -13.5% | -12.8% | -19.4% |
| 2023 | +41.7% | +38.2% | +32.4% | +37.1% | +34.7% | +38.4% | +22.9% | +22.9% | +39.7% | +33.8% | +53.1% | +52.3% | +24.2% |
| 2024 | +41.2% | +49.5% | +50.2% | +62.1% | +63.3% | +43.9% | +49.8% | +49.8% | +33.9% | +48.6% | +54.5% | +44.8% | +23.3% |
| 2025 | +25.0% | +21.3% | +17.6% | +9.9% | +5.6% | +10.5% | +18.4% | +18.4% | +15.5% | +30.4% | +18.7% | +22.8% | +16.4% |
| 2026 | +17.9% | +34.2% | +15.5% | +21.9% | +26.7% | +32.4% | +38.0% | +38.0% | +21.1% | +18.3% | +28.3% | +36.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | 20/15/15/10/15/10 | G15.Q75.M67 | H15.Q75.H67 | G15.Q75.H67 | G15.Q75.R67 | G15.Q75.S67 | G15.K75.G67 | E15.Q75.E67 | G15.Q75.G67.V75 | G15.Q75.G67.V67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +5.3% | +4.6% | +7.0% | +7.6% | +7.7% | +7.8% | +0.3% | +0.3% | +3.0% | +5.5% | +7.2% | +10.1% | +13.4% |
| 2013 | +56.0% | +65.1% | +50.0% | +48.8% | +51.0% | +52.7% | +48.4% | +48.4% | +55.8% | +53.5% | +54.2% | +54.0% | +29.6% |
| 2014 | +22.7% | +22.6% | +24.3% | +23.5% | +23.4% | +22.7% | +18.1% | +18.1% | +20.9% | +23.4% | +24.0% | +24.3% | +11.4% |
| 2015 | +13.8% | +11.7% | +5.1% | +10.4% | +11.4% | +11.6% | +16.3% | +16.3% | +14.2% | +7.4% | +12.2% | +12.2% | -0.7% |
| 2016 | +6.1% | +2.4% | +6.5% | -2.5% | -0.8% | +3.6% | -1.5% | -1.5% | +6.0% | -6.6% | +9.4% | +13.2% | +9.5% |
| 2017 | +56.3% | +56.4% | +49.1% | +55.2% | +55.6% | +57.7% | +48.0% | +48.0% | +58.4% | +63.5% | +54.1% | +55.2% | +19.4% |
| 2018 | +18.8% | +19.1% | +5.5% | +15.7% | +15.8% | +20.5% | +19.6% | +19.6% | +9.4% | +16.3% | +7.9% | +5.7% | -6.2% |
| 2019 | +41.9% | +49.2% | +40.5% | +38.1% | +37.6% | +33.7% | +32.7% | +32.7% | +32.2% | +43.1% | +17.3% | +9.0% | +28.9% |
| 2020 | +83.4% | +83.9% | +42.5% | +69.1% | +76.3% | +75.9% | +71.9% | +71.9% | +87.0% | +81.3% | +75.7% | +64.6% | +16.3% |
| 2021 | +24.6% | +26.8% | +32.9% | +29.3% | +17.2% | +30.9% | +34.6% | +34.6% | +21.2% | +23.1% | +23.9% | +25.3% | +26.9% |
| 2022 | -15.3% | -16.0% | -14.0% | -15.4% | -15.9% | -15.5% | -15.6% | -15.6% | -16.2% | -15.2% | -13.6% | -13.1% | -19.4% |
| 2023 | +46.3% | +52.9% | +34.4% | +30.8% | +29.7% | +38.5% | +21.6% | +21.6% | +45.0% | +38.8% | +56.8% | +51.3% | +24.2% |
| 2024 | +52.1% | +48.8% | +41.5% | +57.2% | +54.4% | +48.9% | +56.6% | +56.7% | +34.5% | +53.2% | +56.9% | +49.0% | +23.3% |
| 2025 | +23.9% | +19.8% | +21.8% | +8.9% | +6.9% | +9.7% | +16.2% | +16.0% | +18.0% | +22.1% | +15.8% | +21.4% | +16.4% |
| 2026 | +14.6% | +29.1% | +21.6% | +27.5% | +21.6% | +20.4% | +19.5% | +19.5% | +10.3% | +21.1% | +31.8% | +54.1% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | 20/15/15/10/15/10 | G15.Q75.M67 | H15.Q75.H67 | G15.Q75.H67 | G15.Q75.R67 | G15.Q75.S67 | G15.K75.G67 | E15.Q75.E67 | G15.Q75.G67.V75 | G15.Q75.G67.V67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +12.8% | +11.3% | -3.2% | +13.8% | +11.6% | +13.4% | +1.9% | +1.9% | +13.6% | +7.5% | +17.3% | +16.9% | +13.4% |
| 2013 | +56.5% | +57.0% | +57.4% | +52.8% | +54.1% | +52.1% | +51.5% | +51.5% | +58.8% | +54.3% | +60.1% | +59.5% | +29.6% |
| 2014 | +26.1% | +25.3% | +25.8% | +25.1% | +22.7% | +25.5% | +29.3% | +29.3% | +25.5% | +26.8% | +26.3% | +27.1% | +11.4% |
| 2015 | +15.1% | +15.1% | +5.8% | +11.1% | +12.8% | +18.7% | +20.1% | +20.1% | +15.6% | +5.6% | +15.5% | +15.8% | -0.7% |
| 2016 | +11.6% | +10.0% | +14.9% | +13.5% | +12.5% | +11.0% | +10.0% | +10.0% | +10.2% | +4.8% | +17.3% | +17.5% | +9.5% |
| 2017 | +67.1% | +64.2% | +55.3% | +58.2% | +66.7% | +66.9% | +57.4% | +57.4% | +64.9% | +67.5% | +64.8% | +63.9% | +19.4% |
| 2018 | +21.1% | +23.4% | +2.6% | +3.3% | +8.6% | +11.0% | +13.1% | +13.1% | +17.2% | +12.7% | +11.9% | +5.4% | -6.2% |
| 2019 | +43.0% | +56.3% | +41.5% | +27.4% | +42.7% | +34.5% | +19.2% | +19.2% | +28.7% | +34.3% | +14.3% | +4.4% | +28.9% |
| 2020 | +100.6% | +100.0% | +42.4% | +82.0% | +93.8% | +86.2% | +93.0% | +93.0% | +87.1% | +91.8% | +91.6% | +76.0% | +16.3% |
| 2021 | +30.0% | +31.0% | +38.2% | +23.9% | +29.8% | +38.8% | +40.8% | +40.8% | +40.6% | +21.7% | +31.4% | +34.0% | +26.9% |
| 2022 | -15.8% | -16.6% | -14.7% | -15.1% | -14.7% | -14.8% | -15.6% | -15.6% | -17.2% | -15.9% | -13.9% | -13.2% | -19.4% |
| 2023 | +41.2% | +38.9% | +31.8% | +36.2% | +35.0% | +38.2% | +20.9% | +20.9% | +39.5% | +32.1% | +53.2% | +53.4% | +24.2% |
| 2024 | +40.5% | +48.3% | +59.5% | +67.3% | +64.5% | +42.4% | +52.1% | +52.1% | +32.2% | +49.9% | +53.6% | +42.6% | +23.3% |
| 2025 | +23.3% | +22.0% | +18.5% | +11.3% | +3.6% | +8.8% | +20.3% | +20.3% | +16.3% | +31.0% | +16.7% | +22.5% | +16.4% |
| 2026 | +19.1% | +29.5% | +16.1% | +22.2% | +24.9% | +30.7% | +44.0% | +44.0% | +22.3% | +23.7% | +31.2% | +40.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +51.7% | +115.5% | +43.8% | +72.0% |  | +70.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.5% | +112.3% | +44.7% | +68.2% |  | +69.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +52.6% | +127.2% | +46.0% | +63.1% |  | +72.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +53.9% | +120.0% | +45.4% | +57.6% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +54.5% | +129.8% | +42.4% | +66.4% |  | +73.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +55.9% | +122.0% | +42.9% | +61.4% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +61.1% | +121.1% | +40.7% | +52.4% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +60.1% | +121.0% | +40.7% | +50.7% |  | +68.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +55.6% | +113.9% | +42.6% | +46.6% |  | +64.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +50.0% | +125.8% | +44.9% | +53.6% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +50.0% | +128.0% | +44.9% | +56.8% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +51.4% | +119.0% | +44.9% | +56.9% |  | +68.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +48.8% | +116.7% | +39.7% | +62.4% |  | +66.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.0% | +94.3% | +38.3% | +43.6% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.8% | +69.3% | +33.7% | +26.8% |  | +37.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.3% | +106.3% | +36.4% | +48.2% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +65.6% | +149.4% | +51.2% | +71.5% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.5% | +73.0% | +34.3% | +33.4% |  | +41.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.0% | +92.4% | +42.5% | +29.7% |  | +49.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +25.5% | +66.1% | +31.2% | +33.4% |  | +39.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +28.9% | +89.4% | +33.8% | +20.2% |  | +43.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +93.0% | +195.2% | +52.8% | +114.6% |  | +113.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +66.5% | +139.7% | +35.0% | +85.5% |  | +81.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.4% | +130.1% | +38.5% | +62.1% |  | +74.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +47.5% | +105.4% | +42.9% | +53.6% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +50.4% | +127.9% | +42.9% | +59.7% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +62.5% | +148.2% | +42.9% | +90.9% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +53.6% | +152.1% | +42.9% | +65.7% |  | +78.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +65.8% | +174.0% | +42.9% | +97.7% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +66.5% | +151.5% | +42.9% | +101.8% |  | +90.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +74.5% | +126.7% | +42.9% | +48.0% |  | +73.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +101.7% | +146.5% | +42.9% | +67.8% |  | +89.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +106.0% | +167.1% | +42.9% | +67.8% |  | +95.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +105.9% | +149.9% | +42.9% | +78.2% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +55.9% | +122.0% | +48.2% | +61.4% |  | +71.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +93.0% | +195.2% | +48.2% | +114.6% |  | +112.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +93.0% | +195.2% | +42.9% | +114.6% |  | +111.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +55.9% | +122.0% | +52.8% | +61.4% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +55.9% | +122.0% | +92.8% | +61.4% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +55.9% | +122.0% | +42.3% | +61.4% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +55.9% | +122.0% | +52.8% | +61.4% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +55.9% | +122.0% | +89.3% | +61.4% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +55.9% | +122.0% | +62.2% | +61.4% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +93.0% | +195.2% | +62.2% | +114.6% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +93.0% | +195.2% | +104.6% | +114.6% |  | +126.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +93.0% | +195.2% | +47.1% | +114.6% |  | +112.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +93.0% | +195.2% | +62.2% | +114.6% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +93.0% | +195.2% | +100.8% | +114.6% |  | +125.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.4% | +124.7% | +38.5% | +55.1% |  | +66.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +48.5% | +120.3% | +38.3% | +50.5% |  | +64.4% |
| G15.Q75.G67 | month-end | drift | storm | +51.6% | +121.7% | +46.1% | +73.5% |  | +73.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +52.1% | +112.7% | +47.4% | +69.7% |  | +70.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +31.6% | +85.7% | +41.2% | +48.9% |  | +51.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +13.4% | +61.5% | +35.2% | +29.4% |  | +34.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +35.3% | +97.7% | +46.8% | +54.3% |  | +58.5% |
| G15.Q75.G67 | month-end | monthly EW | none | +60.4% | +140.0% | +58.4% | +81.6% |  | +85.1% |
| 50/50/0/0/0/0 | daily | drift | storm | +62.9% | +111.9% | +40.6% | +75.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +64.5% | +110.5% | +40.6% | +73.3% |  | +72.2% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +66.1% | +126.1% | +42.2% | +63.7% |  | +74.5% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +67.3% | +120.5% | +40.5% | +62.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +68.8% | +129.0% | +40.4% | +66.6% |  | +76.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +69.2% | +123.0% | +39.7% | +65.2% |  | +74.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +48.7% | +96.0% | +33.4% | +50.4% |  | +57.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.1% | +71.6% | +27.2% | +35.8% |  | +41.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +53.3% | +108.1% | +31.6% | +55.0% |  | +62.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +79.4% | +150.5% | +47.8% | +75.0% |  | +88.2% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.7% | +124.8% | +36.1% | +42.7% |  | +67.1% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +64.8% | +122.4% | +35.6% | +40.2% |  | +65.8% |
| 50/50/0/0/0/0 | month-end | drift | storm | +59.6% | +123.0% | +53.4% | +68.2% |  | +76.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +60.1% | +115.9% | +54.5% | +65.5% |  | +74.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +39.9% | +90.1% | +47.1% | +48.9% |  | +56.5% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +21.7% | +66.7% | +39.9% | +33.0% |  | +40.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +43.7% | +102.4% | +51.8% | +53.7% |  | +62.9% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +68.6% | +143.6% | +64.1% | +76.0% |  | +88.0% |
| 20/15/15/10/15/10 | daily | drift | storm | +56.3% | +54.0% | +26.5% | +80.7% |  | +54.4% |
| 20/15/15/10/15/10 | daily | monthly EW | storm | +56.5% | +52.7% | +27.5% | +78.1% |  | +53.7% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | storm | +54.6% | +62.9% | +30.6% | +66.0% |  | +53.5% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | storm | +54.2% | +58.7% | +31.0% | +63.7% |  | +51.9% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | storm | +50.9% | +65.7% | +32.4% | +63.0% |  | +53.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm | +49.5% | +60.6% | +33.0% | +61.1% |  | +51.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.3% | +47.0% | +29.3% | +44.9% |  | +38.4% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.6% | +34.1% | +25.7% | +29.9% |  | +26.6% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | trend half | +36.2% | +57.5% | +34.2% | +48.4% |  | +44.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | none | +58.2% | +83.3% | +44.8% | +68.4% |  | +63.7% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.3% | +59.9% | +31.5% | +87.6% |  | +56.1% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.9% | +54.9% | +32.3% | +86.6% |  | +54.9% |
| 20/15/15/10/15/10 | month-end | drift | storm | +48.8% | +69.4% | +34.1% | +79.4% |  | +57.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm | +47.8% | +67.5% | +35.0% | +76.2% |  | +56.6% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend half | +30.4% | +51.6% | +30.6% | +57.5% |  | +42.5% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend out | +14.7% | +36.9% | +26.3% | +40.2% |  | +29.5% |
| 20/15/15/10/15/10 | month-end | monthly EW | trend half | +33.3% | +62.0% | +38.0% | +62.2% |  | +48.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | none | +54.3% | +90.2% | +46.7% | +86.1% |  | +69.3% |
| G15.Q75.M67 | daily | drift | storm | +48.4% | +97.1% | +32.0% | +57.6% |  | +58.8% |
| G15.Q75.M67 | daily | monthly EW | storm | +49.1% | +92.6% | +32.5% | +55.5% |  | +57.4% |
| G15.Q75.M67 | daily, 3-day confirmation | drift | storm | +36.9% | +103.9% | +38.1% | +48.8% |  | +56.9% |
| G15.Q75.M67 | daily, 3-day confirmation | monthly EW | storm | +37.1% | +94.8% | +38.0% | +45.7% |  | +53.9% |
| G15.Q75.M67 | daily, 5-day confirmation | drift | storm | +36.7% | +108.0% | +37.0% | +42.5% |  | +56.1% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm | +37.6% | +98.7% | +37.9% | +38.3% |  | +53.1% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.5% | +73.5% | +34.9% | +25.6% |  | +38.6% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm + trend out | +5.2% | +50.9% | +31.7% | +13.3% |  | +25.3% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | trend half | +24.3% | +84.4% | +40.3% | +29.6% |  | +44.7% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | none | +46.1% | +123.5% | +51.0% | +46.8% |  | +66.9% |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.4% | +100.6% | +32.3% | +61.0% |  | +58.8% |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +42.6% | +96.0% | +32.6% | +58.1% |  | +57.3% |
| G15.Q75.M67 | month-end | drift | storm | +46.3% | +112.3% | +31.7% | +50.9% |  | +60.3% |
| G15.Q75.M67 | month-end | monthly EW | storm | +46.8% | +105.6% | +31.5% | +47.2% |  | +57.8% |
| G15.Q75.M67 | month-end | monthly EW | storm + trend half | +28.8% | +79.1% | +27.2% | +31.5% |  | +41.6% |
| G15.Q75.M67 | month-end | monthly EW | storm + trend out | +12.6% | +55.3% | +22.9% | +16.7% |  | +26.9% |
| G15.Q75.M67 | month-end | monthly EW | trend half | +31.7% | +91.0% | +35.1% | +36.0% |  | +48.4% |
| G15.Q75.M67 | month-end | monthly EW | none | +53.2% | +132.8% | +44.8% | +57.0% |  | +72.0% |
| H15.Q75.H67 | daily | drift | storm | +44.4% | +98.9% | +31.6% | +72.2% |  | +61.8% |
| H15.Q75.H67 | daily | monthly EW | storm | +43.1% | +98.1% | +32.0% | +72.8% |  | +61.5% |
| H15.Q75.H67 | daily, 3-day confirmation | drift | storm | +53.0% | +114.5% | +31.9% | +68.3% |  | +66.9% |
| H15.Q75.H67 | daily, 3-day confirmation | monthly EW | storm | +51.4% | +109.2% | +31.5% | +68.4% |  | +65.1% |
| H15.Q75.H67 | daily, 5-day confirmation | drift | storm | +52.7% | +124.8% | +35.8% | +58.1% |  | +67.8% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm | +51.8% | +117.7% | +35.5% | +57.6% |  | +65.7% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.7% | +91.0% | +30.7% | +40.0% |  | +49.3% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.9% | +66.9% | +26.0% | +23.2% |  | +34.2% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | trend half | +39.2% | +100.3% | +29.2% | +44.1% |  | +53.2% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | none | +59.4% | +138.6% | +43.7% | +66.5% |  | +77.1% |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.3% | +127.1% | +26.9% | +86.8% |  | +67.5% |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.0% | +121.4% | +27.1% | +87.5% |  | +66.0% |
| H15.Q75.H67 | month-end | drift | storm | +46.9% | +106.1% | +31.0% | +56.0% |  | +60.0% |
| H15.Q75.H67 | month-end | monthly EW | storm | +46.1% | +100.6% | +30.4% | +55.6% |  | +58.2% |
| H15.Q75.H67 | month-end | monthly EW | storm + trend half | +29.2% | +76.2% | +25.7% | +37.0% |  | +42.1% |
| H15.Q75.H67 | month-end | monthly EW | storm + trend out | +14.0% | +54.2% | +21.1% | +19.8% |  | +27.3% |
| H15.Q75.H67 | month-end | monthly EW | trend half | +32.1% | +87.8% | +31.3% | +41.7% |  | +48.2% |
| H15.Q75.H67 | month-end | monthly EW | none | +52.4% | +127.0% | +38.6% | +65.8% |  | +70.9% |
| G15.Q75.H67 | daily | drift | storm | +42.2% | +109.6% | +34.9% | +75.0% |  | +65.4% |
| G15.Q75.H67 | daily | monthly EW | storm | +42.8% | +106.4% | +35.9% | +73.3% |  | +64.6% |
| G15.Q75.H67 | daily, 3-day confirmation | drift | storm | +45.3% | +118.2% | +36.6% | +65.0% |  | +66.3% |
| G15.Q75.H67 | daily, 3-day confirmation | monthly EW | storm | +44.5% | +111.1% | +36.8% | +64.2% |  | +64.2% |
| G15.Q75.H67 | daily, 5-day confirmation | drift | storm | +45.0% | +124.7% | +39.2% | +58.1% |  | +66.8% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm | +44.4% | +116.9% | +39.3% | +56.7% |  | +64.3% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.6% | +89.4% | +34.9% | +41.2% |  | +48.0% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.6% | +64.6% | +30.4% | +26.4% |  | +33.0% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | trend half | +30.7% | +101.1% | +37.2% | +45.1% |  | +53.5% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | none | +53.3% | +143.7% | +51.6% | +65.0% |  | +78.4% |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.5% | +132.6% | +35.5% | +88.6% |  | +71.8% |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.2% | +126.9% | +36.0% | +84.9% |  | +69.5% |
| G15.Q75.H67 | month-end | drift | storm | +42.4% | +118.8% | +39.9% | +56.5% |  | +64.4% |
| G15.Q75.H67 | month-end | monthly EW | storm | +42.7% | +111.4% | +39.3% | +54.1% |  | +61.9% |
| G15.Q75.H67 | month-end | monthly EW | storm + trend half | +24.2% | +84.6% | +33.9% | +35.9% |  | +44.6% |
| G15.Q75.H67 | month-end | monthly EW | storm + trend out | +7.5% | +60.6% | +28.6% | +19.0% |  | +28.9% |
| G15.Q75.H67 | month-end | monthly EW | trend half | +27.4% | +96.8% | +42.3% | +40.1% |  | +51.6% |
| G15.Q75.H67 | month-end | monthly EW | none | +50.0% | +139.0% | +52.8% | +63.4% |  | +76.3% |
| G15.Q75.R67 | daily | drift | storm | +42.7% | +112.2% | +24.8% | +72.3% |  | +63.0% |
| G15.Q75.R67 | daily | monthly EW | storm | +42.6% | +109.2% | +25.6% | +69.0% |  | +61.6% |
| G15.Q75.R67 | daily, 3-day confirmation | drift | storm | +34.0% | +123.3% | +26.9% | +74.4% |  | +64.6% |
| G15.Q75.R67 | daily, 3-day confirmation | monthly EW | storm | +34.5% | +115.0% | +28.3% | +71.2% |  | +62.3% |
| G15.Q75.R67 | daily, 5-day confirmation | drift | storm | +29.5% | +124.7% | +21.7% | +72.4% |  | +62.1% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm | +30.4% | +116.4% | +23.6% | +66.0% |  | +59.1% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.9% | +87.8% | +20.9% | +50.0% |  | +43.4% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.8% | +62.2% | +18.0% | +34.6% |  | +28.9% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | trend half | +18.8% | +99.8% | +28.6% | +54.9% |  | +50.5% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | none | +39.0% | +144.0% | +39.4% | +76.4% |  | +74.7% |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.7% | +114.5% | +34.1% | +99.7% |  | +70.3% |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.4% | +108.9% | +34.2% | +93.2% |  | +67.2% |
| G15.Q75.R67 | month-end | drift | storm | +41.2% | +112.2% | +21.4% | +68.8% |  | +60.9% |
| G15.Q75.R67 | month-end | monthly EW | storm | +41.3% | +104.0% | +22.3% | +58.5% |  | +56.5% |
| G15.Q75.R67 | month-end | monthly EW | storm + trend half | +24.0% | +77.5% | +17.8% | +40.3% |  | +39.9% |
| G15.Q75.R67 | month-end | monthly EW | storm + trend out | +8.6% | +53.8% | +13.3% | +23.4% |  | +24.8% |
| G15.Q75.R67 | month-end | monthly EW | trend half | +26.7% | +89.0% | +25.9% | +44.7% |  | +46.6% |
| G15.Q75.R67 | month-end | monthly EW | none | +47.2% | +130.2% | +36.6% | +68.1% |  | +70.5% |
| G15.Q75.S67 | daily | drift | storm | +42.7% | +112.2% | +24.8% | +72.3% |  | +63.0% |
| G15.Q75.S67 | daily | monthly EW | storm | +42.6% | +109.2% | +25.6% | +69.0% |  | +61.6% |
| G15.Q75.S67 | daily, 3-day confirmation | drift | storm | +34.0% | +123.3% | +26.9% | +74.4% |  | +64.6% |
| G15.Q75.S67 | daily, 3-day confirmation | monthly EW | storm | +34.5% | +115.0% | +28.3% | +71.2% |  | +62.3% |
| G15.Q75.S67 | daily, 5-day confirmation | drift | storm | +29.5% | +124.7% | +21.7% | +72.4% |  | +62.1% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm | +30.4% | +116.4% | +23.6% | +66.0% |  | +59.1% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.9% | +87.8% | +20.9% | +50.0% |  | +43.4% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.8% | +62.2% | +18.0% | +34.6% |  | +28.9% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | trend half | +18.8% | +99.8% | +28.6% | +54.9% |  | +50.5% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | none | +39.0% | +144.0% | +39.4% | +76.4% |  | +74.7% |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.7% | +114.5% | +34.1% | +99.7% |  | +70.2% |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.4% | +108.9% | +34.2% | +93.2% |  | +67.2% |
| G15.Q75.S67 | month-end | drift | storm | +41.2% | +112.2% | +21.4% | +67.7% |  | +60.7% |
| G15.Q75.S67 | month-end | monthly EW | storm | +41.3% | +104.0% | +22.3% | +57.5% |  | +56.3% |
| G15.Q75.S67 | month-end | monthly EW | storm + trend half | +24.0% | +77.5% | +17.8% | +39.8% |  | +39.8% |
| G15.Q75.S67 | month-end | monthly EW | storm + trend out | +8.6% | +53.8% | +13.3% | +23.4% |  | +24.8% |
| G15.Q75.S67 | month-end | monthly EW | trend half | +26.7% | +89.0% | +25.9% | +44.0% |  | +46.4% |
| G15.Q75.S67 | month-end | monthly EW | none | +47.2% | +130.2% | +36.6% | +66.6% |  | +70.1% |
| G15.K75.G67 | daily | drift | storm | +48.1% | +107.6% | +39.0% | +69.3% |  | +66.0% |
| G15.K75.G67 | daily | monthly EW | storm | +49.4% | +102.7% | +40.2% | +66.9% |  | +64.8% |
| G15.K75.G67 | daily, 3-day confirmation | drift | storm | +39.6% | +109.6% | +43.9% | +60.6% |  | +63.4% |
| G15.K75.G67 | daily, 3-day confirmation | monthly EW | storm | +40.3% | +103.5% | +43.2% | +56.2% |  | +60.8% |
| G15.K75.G67 | daily, 5-day confirmation | drift | storm | +38.0% | +109.2% | +40.6% | +57.6% |  | +61.4% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm | +39.2% | +103.2% | +40.9% | +51.5% |  | +58.7% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.3% | +78.4% | +36.4% | +36.3% |  | +43.3% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +7.0% | +55.9% | +31.9% | +21.9% |  | +29.2% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | trend half | +26.1% | +90.1% | +34.5% | +41.1% |  | +48.0% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | none | +47.8% | +129.7% | +49.1% | +61.8% |  | +72.1% |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.8% | +116.5% | +34.4% | +43.2% |  | +56.2% |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.0% | +112.2% | +34.2% | +39.5% |  | +54.5% |
| G15.K75.G67 | month-end | drift | storm | +40.8% | +120.6% | +44.7% | +60.7% |  | +66.7% |
| G15.K75.G67 | month-end | monthly EW | storm | +41.1% | +112.6% | +46.0% | +58.4% |  | +64.5% |
| G15.K75.G67 | month-end | monthly EW | storm + trend half | +22.2% | +85.0% | +40.3% | +41.7% |  | +47.3% |
| G15.K75.G67 | month-end | monthly EW | storm + trend out | +5.4% | +60.3% | +34.6% | +26.0% |  | +31.6% |
| G15.K75.G67 | month-end | monthly EW | trend half | +25.6% | +95.5% | +44.8% | +46.5% |  | +53.1% |
| G15.K75.G67 | month-end | monthly EW | none | +48.7% | +136.4% | +55.1% | +68.8% |  | +77.3% |
| E15.Q75.E67 | daily | drift | storm | +41.6% | +112.7% | +32.6% | +71.9% |  | +64.7% |
| E15.Q75.E67 | daily | monthly EW | storm | +43.1% | +109.8% | +33.3% | +64.6% |  | +62.7% |
| E15.Q75.E67 | daily, 3-day confirmation | drift | storm | +44.4% | +117.1% | +36.6% | +67.6% |  | +66.4% |
| E15.Q75.E67 | daily, 3-day confirmation | monthly EW | storm | +45.5% | +113.0% | +36.1% | +59.4% |  | +63.5% |
| E15.Q75.E67 | daily, 5-day confirmation | drift | storm | +44.4% | +120.5% | +33.1% | +80.4% |  | +69.6% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm | +45.8% | +116.6% | +34.8% | +70.7% |  | +67.0% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.1% | +89.2% | +30.8% | +55.8% |  | +51.0% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.2% | +64.5% | +26.7% | +40.9% |  | +36.1% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | trend half | +32.2% | +101.5% | +32.8% | +60.8% |  | +56.8% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | none | +54.8% | +144.9% | +43.2% | +81.4% |  | +81.1% |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +46.6% | +116.5% | +28.6% | +60.8% |  | +63.1% |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +47.7% | +114.1% | +29.4% | +52.0% |  | +60.8% |
| E15.Q75.E67 | month-end | drift | storm | +51.0% | +113.4% | +39.7% | +76.1% |  | +70.0% |
| E15.Q75.E67 | month-end | monthly EW | storm | +52.0% | +106.6% | +39.7% | +66.4% |  | +66.2% |
| E15.Q75.E67 | month-end | monthly EW | storm + trend half | +33.2% | +79.8% | +34.9% | +48.4% |  | +49.1% |
| E15.Q75.E67 | month-end | monthly EW | storm + trend out | +16.3% | +55.8% | +30.2% | +31.3% |  | +33.4% |
| E15.Q75.E67 | month-end | monthly EW | trend half | +36.4% | +91.0% | +41.7% | +53.8% |  | +55.7% |
| E15.Q75.E67 | month-end | monthly EW | none | +59.2% | +132.0% | +50.9% | +78.0% |  | +80.0% |
| G15.Q75.G67.V75 | daily | drift | storm | +21.9% | +110.1% | +55.4% | +82.9% |  | +67.6% |
| G15.Q75.G67.V75 | daily | monthly EW | storm | +23.0% | +104.3% | +56.5% | +78.8% |  | +65.7% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | drift | storm | +13.0% | +124.1% | +55.3% | +70.5% |  | +65.7% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | monthly EW | storm | +13.3% | +115.7% | +54.5% | +65.1% |  | +62.1% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | drift | storm | +21.6% | +127.3% | +53.9% | +71.8% |  | +68.7% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm | +21.8% | +118.8% | +53.9% | +65.3% |  | +64.9% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.1% | +91.5% | +48.7% | +46.6% |  | +49.7% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend out | +3.0% | +67.0% | +43.5% | +29.2% |  | +35.7% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | trend half | +15.7% | +104.0% | +44.1% | +51.0% |  | +53.7% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | none | +29.6% | +147.4% | +64.2% | +74.8% |  | +79.0% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.8% | +131.2% | +49.0% | +63.5% |  | +65.9% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.7% | +123.6% | +49.2% | +60.0% |  | +63.4% |
| G15.Q75.G67.V75 | month-end | drift | storm | +23.9% | +118.5% | +57.4% | +83.1% |  | +70.7% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm | +24.1% | +106.9% | +57.7% | +78.2% |  | +66.7% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend half | +12.0% | +80.4% | +51.2% | +55.0% |  | +49.6% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend out | +0.7% | +56.6% | +44.8% | +33.8% |  | +34.0% |
| G15.Q75.G67.V75 | month-end | monthly EW | trend half | +15.1% | +93.2% | +59.2% | +60.3% |  | +57.0% |
| G15.Q75.G67.V75 | month-end | monthly EW | none | +31.0% | +136.0% | +72.5% | +90.1% |  | +82.4% |
| G15.Q75.G67.V67 | daily | drift | storm | +21.3% | +102.1% | +57.3% | +79.4% |  | +65.0% |
| G15.Q75.G67.V67 | daily | monthly EW | storm | +22.4% | +95.0% | +58.2% | +74.7% |  | +62.6% |
| G15.Q75.G67.V67 | daily, 3-day confirmation | drift | storm | +2.0% | +115.1% | +57.1% | +73.6% |  | +62.0% |
| G15.Q75.G67.V67 | daily, 3-day confirmation | monthly EW | storm | +2.4% | +105.2% | +55.4% | +68.4% |  | +57.9% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | drift | storm | +10.5% | +117.1% | +54.1% | +74.2% |  | +63.9% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm | +10.6% | +106.9% | +52.9% | +68.1% |  | +59.6% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm + trend half | +4.7% | +88.6% | +48.5% | +49.1% |  | +47.7% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm + trend out | -1.1% | +71.2% | +44.0% | +31.4% |  | +36.4% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | trend half | +7.1% | +109.7% | +43.9% | +53.6% |  | +53.6% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | none | +15.7% | +154.4% | +63.1% | +77.8% |  | +77.8% |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | drift | storm | -4.8% | +137.7% | +50.1% | +65.4% |  | +62.1% |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | -3.5% | +127.8% | +50.3% | +62.2% |  | +59.2% |
| G15.Q75.G67.V67 | month-end | drift | storm | +14.5% | +110.3% | +52.5% | +84.0% |  | +65.3% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm | +14.8% | +97.6% | +52.0% | +79.1% |  | +60.9% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm + trend half | +10.5% | +77.6% | +45.3% | +57.9% |  | +47.8% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm + trend out | +6.3% | +59.0% | +38.7% | +38.2% |  | +35.6% |
| G15.Q75.G67.V67 | month-end | monthly EW | trend half | +12.7% | +93.2% | +48.0% | +63.3% |  | +54.3% |
| G15.Q75.G67.V67 | month-end | monthly EW | none | +19.3% | +132.3% | +61.6% | +91.0% |  | +76.0% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.4% | -24.2% | -23.4% | -28.2% | -26.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.4% | -24.2% | -23.4% | -28.2% | -25.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.9% | -24.2% | -25.3% | -28.2% | -30.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.9% | -24.3% | -26.5% | -27.7% | -29.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.9% | -24.3% | -25.5% | -28.8% | -31.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.7% | -24.3% | -24.2% | -27.8% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.9% | -25.0% | -24.1% | -29.6% | -29.2% |
| G15.Q75.G67 | storm + trend half | -26.3% | -20.6% | -22.0% | -26.9% | -25.4% |
| G15.Q75.G67 | storm + trend out | -28.4% | -16.6% | -22.0% | -24.8% | -24.5% |
| G15.Q75.G67 | trend half | -28.2% | -25.5% | -27.4% | -27.1% | -25.4% |
| G15.Q75.G67 | none | -28.8% | -34.2% | -32.5% | -29.6% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.3% | -16.1% | -20.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.1% | -18.3% | -22.0% | -26.2% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.3% | -16.1% | -26.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.5% | -20.6% | -18.7% | -16.7% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| 50/50/0/0/0/0 | storm | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | -26.8% | -20.9% | -24.2% | -26.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | -30.3% | -17.0% | -24.2% | -24.1% | -24.1% |
| 50/50/0/0/0/0 | trend half | -28.6% | -25.9% | -29.4% | -26.6% | -25.4% |
| 50/50/0/0/0/0 | none | -27.7% | -34.8% | -34.4% | -29.2% | -27.9% |
| 20/15/15/10/15/10 | storm | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm + trend half | -27.0% | -19.7% | -15.1% | -23.8% | -19.5% |
| 20/15/15/10/15/10 | storm + trend out | -28.2% | -17.3% | -15.1% | -19.3% | -18.3% |
| 20/15/15/10/15/10 | trend half | -28.1% | -24.5% | -24.9% | -24.0% | -19.5% |
| 20/15/15/10/15/10 | none | -28.4% | -31.9% | -33.3% | -28.7% | -22.3% |
| G15.Q75.M67 | storm | -27.9% | -24.9% | -19.2% | -29.5% | -27.6% |
| G15.Q75.M67 | storm + trend half | -27.4% | -20.9% | -19.2% | -27.2% | -25.1% |
| G15.Q75.M67 | storm + trend out | -27.4% | -16.9% | -19.2% | -25.0% | -24.4% |
| G15.Q75.M67 | trend half | -29.3% | -25.0% | -28.7% | -27.2% | -25.1% |
| G15.Q75.M67 | none | -31.9% | -33.1% | -35.7% | -29.6% | -27.6% |
| H15.Q75.H67 | storm | -25.8% | -22.5% | -19.4% | -31.5% | -29.5% |
| H15.Q75.H67 | storm + trend half | -27.0% | -18.8% | -19.4% | -27.7% | -27.1% |
| H15.Q75.H67 | storm + trend out | -28.8% | -15.1% | -19.4% | -24.0% | -27.1% |
| H15.Q75.H67 | trend half | -28.6% | -23.6% | -41.7% | -28.0% | -27.1% |
| H15.Q75.H67 | none | -29.1% | -31.9% | -55.0% | -32.0% | -29.5% |
| G15.Q75.H67 | storm | -27.2% | -25.0% | -19.0% | -29.1% | -28.2% |
| G15.Q75.H67 | storm + trend half | -28.2% | -20.8% | -19.0% | -25.8% | -25.6% |
| G15.Q75.H67 | storm + trend out | -30.0% | -16.7% | -19.0% | -22.5% | -25.4% |
| G15.Q75.H67 | trend half | -30.1% | -26.5% | -29.8% | -26.0% | -25.6% |
| G15.Q75.H67 | none | -31.0% | -35.8% | -37.3% | -29.6% | -28.2% |
| G15.Q75.R67 | storm | -25.9% | -23.2% | -20.3% | -30.0% | -28.2% |
| G15.Q75.R67 | storm + trend half | -27.3% | -19.8% | -20.3% | -26.5% | -25.6% |
| G15.Q75.R67 | storm + trend out | -29.4% | -16.5% | -20.3% | -23.2% | -25.4% |
| G15.Q75.R67 | trend half | -28.6% | -23.8% | -30.6% | -26.5% | -25.6% |
| G15.Q75.R67 | none | -28.5% | -31.1% | -37.5% | -30.0% | -28.2% |
| G15.Q75.S67 | storm | -25.9% | -23.2% | -20.3% | -30.0% | -28.2% |
| G15.Q75.S67 | storm + trend half | -27.3% | -19.8% | -20.3% | -26.5% | -25.6% |
| G15.Q75.S67 | storm + trend out | -29.4% | -16.5% | -20.3% | -23.2% | -25.4% |
| G15.Q75.S67 | trend half | -28.6% | -23.8% | -30.6% | -26.5% | -25.6% |
| G15.Q75.S67 | none | -28.5% | -31.1% | -37.5% | -30.0% | -28.2% |
| G15.K75.G67 | storm | -24.0% | -24.7% | -25.2% | -29.3% | -26.4% |
| G15.K75.G67 | storm + trend half | -25.4% | -20.9% | -25.2% | -27.2% | -23.6% |
| G15.K75.G67 | storm + trend out | -27.4% | -17.2% | -25.2% | -25.3% | -22.7% |
| G15.K75.G67 | trend half | -27.3% | -27.2% | -29.6% | -27.3% | -23.6% |
| G15.K75.G67 | none | -27.9% | -36.8% | -35.0% | -29.4% | -26.4% |
| E15.Q75.E67 | storm | -26.8% | -25.5% | -22.5% | -29.5% | -28.6% |
| E15.Q75.E67 | storm + trend half | -27.8% | -21.4% | -22.5% | -27.2% | -26.1% |
| E15.Q75.E67 | storm + trend out | -29.6% | -17.4% | -22.5% | -25.2% | -26.1% |
| E15.Q75.E67 | trend half | -29.7% | -27.4% | -42.2% | -27.4% | -26.1% |
| E15.Q75.E67 | none | -30.6% | -37.0% | -56.2% | -29.8% | -28.6% |
| G15.Q75.G67.V75 | storm | -30.0% | -25.9% | -19.6% | -28.5% | -26.3% |
| G15.Q75.G67.V75 | storm + trend half | -28.4% | -21.6% | -19.6% | -25.8% | -22.9% |
| G15.Q75.G67.V75 | storm + trend out | -27.4% | -17.4% | -19.6% | -23.3% | -21.6% |
| G15.Q75.G67.V75 | trend half | -31.0% | -27.6% | -25.2% | -26.1% | -22.9% |
| G15.Q75.G67.V75 | none | -35.3% | -37.5% | -30.4% | -29.0% | -26.3% |
| G15.Q75.G67.V67 | storm | -33.8% | -26.6% | -18.7% | -27.6% | -24.6% |
| G15.Q75.G67.V67 | storm + trend half | -30.3% | -22.0% | -18.7% | -24.9% | -21.1% |
| G15.Q75.G67.V67 | storm + trend out | -27.4% | -17.4% | -18.7% | -22.4% | -19.7% |
| G15.Q75.G67.V67 | trend half | -34.4% | -30.7% | -24.3% | -25.1% | -21.1% |
| G15.Q75.G67.V67 | none | -42.1% | -42.7% | -29.5% | -28.1% | -24.6% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 32; median capture 31%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +24.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -48% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 32% | +2351% | +20% | 6% | -69% | -27% | +37% | +13% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 29% | +1982% | +17% | 5% | -59% | -18% | +45% | +18% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 39% | +1275% | +278% | 51% | -58% | -16% | +88% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 41% | +667% | +126% | 40% | -44% | -19% | +132% | +31% |
| MPWR | 2015-11-03 → 2022-01-11 | 6.2 | 3 | 46% | +663% | +77% | 28% | -31% | -1% | +78% | +139% |
| URI | 2013-04-11 → 2023-10-25 | 10.5 | 4 | 15% | +631% | +22% | 10% | -64% | -12% | +55% | +15% |
| UTHR | 2012-07-25 → 2025-02-10 | 12.5 | 5 | 23% | +586% | +121% | 41% | -60% | -8% | +59% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 36; median capture 39%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +22.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -48% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| AXON | 2015-01-05 → 2025-05-02 | 10.3 | 9 | 30% | +2345% | +57% | 14% | -59% | -18% | +45% | +11% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 3 | 22% | +2089% | +143% | 29% | -44% | -0% | +89% | +359% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 6 | 22% | +1248% | +67% | 20% | -64% | -12% | +55% | +16% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-10-09 → 2022-01-05 | 7.2 | 6 | 40% | +761% | +101% | 32% | -44% | -19% | +132% | +26% |
| VRTX | 2012-07-02 → 2024-10-28 | 12.3 | 8 | 34% | +757% | +79% | 27% | -49% | -13% | +37% | +20% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 41%, median share of time held 55%, median round trips 3, median re-buy price vs the previous exit +59.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 48% | +3031% | +216% | 33% | -63% | -9% | +217% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 54% | +3002% | +44% | 11% | -60% | -44% | +167% | +72% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 69% | +1443% | +422% | 60% | -48% | -14% | +178% | +25% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-06-30 | 12.2 | 4 | 33% | +1303% | +49% | 15% | -64% | -12% | +50% | +28% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 30% | +1218% | +92% | 25% | -58% | -9% | +71% | +173% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 5 | 76% | +1196% | +469% | 68% | -47% | +1% | +122% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| APO | 2013-08-09 → 2025-07-31 | 12.0 | 3 | 26% | +963% | +43% | 15% | -57% | +1% | +27% | +187% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 72% | +931% | +259% | 55% | -68% | -20% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 47% | +914% | +364% | 66% | -83% | -7% | +157% | +25% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| VEEV | 2015-02-10 → 2021-11-30 | 6.8 | 3 | 82% | +840% | +529% | 82% | -37% | -19% | +468% | +23% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 23% | +775% | -5% | -2% | -50% | -17% | +23% | +154% |
| BKNG | 2012-02-24 → 2025-10-31 | 13.7 | 5 | 27% | +772% | +105% | 33% | -48% | -13% | +50% | +21% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 32%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 3 | 35% | +3031% | +190% | 31% | -63% | -12% | +217% | +397% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 50% | +2082% | +1% | 0% | -60% | -44% | +167% | +72% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 47% | +1443% | +243% | 45% | -48% | -14% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-01-31 | 11.8 | 5 | 19% | +1305% | +34% | 11% | -64% | -12% | +55% | +45% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| NOW | 2015-07-29 → 2025-09-30 | 10.2 | 5 | 74% | +1080% | +652% | 82% | -51% | -14% | +609% | +15% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 63% | +986% | +330% | 61% | -51% | -14% | +196% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 47% | +914% | +364% | 66% | -83% | -7% | +157% | +25% |
| APO | 2013-08-09 → 2025-03-06 | 11.6 | 3 | 23% | +882% | +32% | 12% | -57% | +1% | +17% | +187% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| VEEV | 2015-02-10 → 2021-11-30 | 6.8 | 3 | 82% | +840% | +529% | 82% | -37% | -19% | +468% | +23% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 15% | +775% | -29% | -16% | -50% | -17% | +6% | +210% |
| BKNG | 2012-02-24 → 2025-04-30 | 13.2 | 5 | 24% | +773% | +105% | 33% | -48% | -13% | +51% | +21% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 34%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +32.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 36% | +2783% | +29% | 7% | -59% | -22% | +101% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 66% | +1275% | +659% | 77% | -58% | -16% | +140% | +23% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 8 | 64% | +1140% | +415% | 65% | -51% | -14% | +243% | +12% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 54% | +986% | +206% | 47% | -51% | -14% | +104% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 65% | +667% | +145% | 44% | -44% | -19% | +151% | +25% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 19% | +645% | +0% | 0% | -57% | -11% | +12% | +187% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 34%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 36% | +2783% | +29% | 7% | -59% | -22% | +101% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 59% | +1275% | +337% | 56% | -58% | -16% | +140% | +25% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 8 | 64% | +1140% | +415% | 65% | -51% | -14% | +243% | +12% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 54% | +986% | +206% | 47% | -51% | -14% | +104% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 56% | +667% | +90% | 31% | -44% | -19% | +95% | +45% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 31%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +31.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 33% | +3999% | -32% | -10% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 58% | +1275% | +422% | 63% | -58% | -16% | +140% | +27% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 23% | +1218% | +94% | 26% | -58% | -9% | +41% | +51% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 55% | +1178% | +146% | 35% | -48% | -14% | +54% | +32% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 9 | 59% | +1140% | +229% | 47% | -51% | -14% | +104% | +19% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| URI | 2013-04-11 → 2024-06-17 | 11.2 | 4 | 19% | +1043% | +58% | 19% | -64% | -12% | +61% | +28% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 56% | +667% | +93% | 32% | -44% | -19% | +98% | +44% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 25, 2014: 30, 2015: 40, 2016: 31, 2017: 29, 2018: 30, 2019: 34, 2020: 32, 2021: 43, 2022: 40, 2023: 25, 2024: 40, 2025: 48, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2026-04-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 63 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2017-01-31 | 2024-08-30 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| VEEV | 2017-03-31 | 2021-10-31 | 56 | 2017, 2018, 2019, 2020, 2021 |
| TDG | 2012-11-30 | 2025-08-31 | 56 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| PANW | 2015-05-31 | 2025-05-30 | 53 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2016-12-30 | 2021-08-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2023-10-31 | 46 | 2012, 2013, 2014, 2015, 2016, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-01-31 | 2018-11-30 | 36 | 2014, 2015, 2017, 2018 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| ODFL | 2012-11-30 | 2023-12-31 | 34 | 2012, 2013, 2014, 2015, 2022, 2023 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| ISRG | 2012-11-30 | 2025-07-31 | 34 | 2012, 2013, 2018, 2019, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-04-30 | 32 | 2012, 2013, 2016, 2017, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ILMN | 2014-02-28 | 2019-09-30 | 31 | 2014, 2015, 2019 |
| CRWD | 2021-09-30 | 2026-12-31 | 31 | 2021, 2022, 2024, 2025, 2026 |
| MDB | 2020-01-31 | 2022-07-31 | 31 | 2020, 2021, 2022 |
| MA | 2012-11-30 | 2020-11-30 | 31 | 2012, 2013, 2019, 2020 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 15, 2014: 22, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 25, 2020: 20, 2021: 30, 2022: 26, 2023: 11, 2024: 25, 2025: 36, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-08-31 | 2026-04-30 | 55 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-10-31 | 54 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| MPWR | 2016-06-30 | 2022-10-31 | 35 | 2016, 2017, 2021, 2022 |
| TDG | 2012-11-30 | 2025-08-31 | 34 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 31 | 2018, 2019, 2020, 2021 |
| ODFL | 2012-11-30 | 2023-05-31 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ILMN | 2014-02-28 | 2019-09-30 | 28 | 2014, 2015, 2019 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| 0700.HK | 2015-02-27 | 2018-11-30 | 23 | 2015, 2017, 2018 |
| ISRG | 2012-11-30 | 2025-07-31 | 23 | 2012, 2013, 2018, 2019, 2024, 2025 |
| VRTX | 2018-07-31 | 2024-02-29 | 22 | 2018, 2019, 2023, 2024 |
| KKR | 2021-06-30 | 2025-01-31 | 22 | 2021, 2022, 2024, 2025 |
| ZS | 2020-11-30 | 2022-07-31 | 21 | 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-04-30 | 13 | 2023, 2024, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 13 | 2013, 2014, 2024 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-04-30 | 13 | 2023, 2024, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 13 | 2013, 2014, 2024 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 20, 2014: 17, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 24, 2023: 21, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 48 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| PANW | 2015-05-31 | 2024-01-31 | 30 | 2015, 2016, 2022, 2023, 2024 |
| AVGO | 2015-02-27 | 2025-11-30 | 30 | 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2020-06-30 | 25 | 2018, 2019, 2020 |
| MELI | 2017-07-31 | 2021-01-31 | 25 | 2017, 2018, 2019, 2020, 2021 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-04-30 | 23 | 2012, 2016, 2017, 2022, 2023 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| REGN | 2012-11-30 | 2023-10-31 | 21 | 2012, 2013, 2014, 2015, 2023 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| TDG | 2012-11-30 | 2024-02-29 | 18 | 2012, 2013, 2019, 2020, 2024 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2022-10-31 | 17 | 2015, 2019, 2022 |
| BX | 2013-12-31 | 2022-10-31 | 17 | 2013, 2014, 2022 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| VRT | 2024-04-30 | 2026-10-30 | 17 | 2024, 2025, 2026 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| AMZN | 2016-05-31 | 2018-09-30 | 16 | 2016, 2017, 2018 |
| HEI | 2017-08-31 | 2023-09-29 | 16 | 2017, 2018, 2019, 2023 |
| ZS | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| URI | 2013-07-31 | 2024-04-30 | 15 | 2013, 2014, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 14 | 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| NET | 2021-12-31 | 2026-12-31 | 13 | 2021, 2022, 2025, 2026 |
| V | 2012-11-30 | 2013-11-29 | 13 | 2012, 2013 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 14 | 8 / 6 | 42% | 7.1% | 57% | +12.8% | +11.1% | 6 | 7 | 4 | 1 | 85 |
| 2020-02-19 | 22 | 16 / 6 | 37% | 7.4% | 64% | +21.4% | +23.4% | 8 | 14 | 9 | 6 | 21 |
| 2025-02-19 | 23 | 15 / 8 | 41% | 5.3% | 48% | +20.1% | -1.4% | 12 | 11 | 8 | 7 | 42 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% | yes | 2x |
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
| 2020-02-19 | AXON | 88.90 (2020-02-19) | 52.61 (2020-03-18) | 41% | third | 2020-03-25, 71.15 | 9.1% | 2020-04-02, 62.64 | stop | -12.0% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% | yes | 2x |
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
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-12-31 | 2014-12-31 | +49745% |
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
| ORLY | 2015 | 2012-02-29 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 2006-12-31; median earnings rows: 80
- Tickers with usable quarters: 531; median quarters per ticker: 80; earliest usable quarter overall: 1986-12-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
