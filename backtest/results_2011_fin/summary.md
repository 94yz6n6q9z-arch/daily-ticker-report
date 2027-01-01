# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 06:08 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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


**Universe: core + financials lane in one pool** (exclusions kept; a bank enters the list only if its revenue growth makes the cut).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.9% | -41.7% | 2026-11-23 | 1.10 | 986 | 38% | +8.4% | -2.7% | 8% | 0% | 58 / 99 | 17.8 | 30 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.2% | -40.1% | 2026-11-23 | 1.10 | 986 | 38% | +8.4% | -2.7% | 8% | 0% | 58 / 99 | 17.8 | 30 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -36.3% | 2026-12-16 | 1.10 | 870 | 40% | +9.2% | -2.2% | 8% | 0% | 74 / 108 | 17.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -34.4% | 2026-11-20 | 1.17 | 593 | 44% | +13.4% | -2.3% | 12% | 1% | 101 / 148 | 16.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -31.7% | 2025-04-21 | 1.18 | 593 | 44% | +13.4% | -2.3% | 12% | 1% | 101 / 148 | 16.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -34.7% | 2025-04-21 | 1.15 | 536 | 45% | +11.9% | -2.2% | 12% | 0% | 104 / 150 | 14.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.1% | -31.8% | 2023-02-21 | 1.15 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.7% | -30.8% | 2023-02-21 | 1.17 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -31.6% | 2025-04-08 | 1.14 | 463 | 47% | +14.3% | -1.7% | 13% | 1% | 122 / 170 | 14.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.2% | -29.5% | 2025-04-07 | 1.18 | 593 | 47% | +15.6% | -1.4% | 13% | 2% | 129 / 180 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.7% | -29.5% | 2025-04-07 | 1.18 | 607 | 48% | +15.8% | -1.2% | 13% | 2% | 132 / 180 | 20.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +25.0% | -30.2% | 2026-11-20 | 1.10 | 473 | 50% | +26.4% | -0.0% | 17% | 4% | 181 / 311 | 26.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.9% | -33.4% | 2023-02-21 | 1.14 | 452 | 49% | +23.7% | -0.3% | 17% | 4% | 163 / 272 | 22.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.8% | -31.9% | 2026-11-20 | 1.13 | 477 | 49% | +19.5% | -0.4% | 16% | 3% | 147 / 213 | 18.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.7% | -30.7% | 2023-02-21 | 1.14 | 483 | 49% | +19.0% | -0.4% | 16% | 3% | 145 / 206 | 18.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.3% | -30.9% | 2026-11-20 | 1.13 | 511 | 48% | +17.7% | -1.3% | 14% | 3% | 148 / 202 | 18.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -30.8% | 2023-02-21 | 1.14 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.0% | -33.8% | 2019-10-02 | 1.04 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.2% | -30.7% | 2022-06-13 | 1.16 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.0% | -37.7% | 2022-06-13 | 1.18 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.3% | -29.7% | 2023-05-02 | 1.04 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.6% | -29.7% | 2023-05-02 | 1.10 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.3% | -28.5% | 2022-08-26 | 1.04 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.0% | -27.1% | 2023-02-21 | 1.13 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.9% | -38.2% | 2023-02-21 | 1.25 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.8% | -32.7% | 2023-02-21 | 1.19 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.7% | -32.1% | 2023-02-21 | 1.17 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.3% | -31.7% | 2020-04-03 | 1.14 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.5% | -33.1% | 2020-04-03 | 1.17 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.8% | -38.8% | 2020-04-03 | 1.21 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.7% | -34.4% | 2020-04-03 | 1.19 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.9% | -40.1% | 2020-04-03 | 1.22 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.9% | -39.6% | 2020-04-03 | 1.22 | 557 | 46% | +15.8% | -1.7% | 13% | 2% | 119 / 167 | 16.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.2% | -31.0% | 2020-04-03 | 1.18 | 568 | 48% | +15.6% | -1.3% | 13% | 2% | 104 / 159 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.3% | -34.1% | 2020-04-03 | 1.23 | 568 | 48% | +15.6% | -1.3% | 13% | 2% | 104 / 159 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +33.3% | -35.5% | 2020-04-03 | 1.24 | 568 | 48% | +15.6% | -1.3% | 13% | 2% | 104 / 159 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.3% | -35.0% | 2020-04-03 | 1.24 | 568 | 48% | +15.6% | -1.3% | 13% | 2% | 104 / 159 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.4% | -30.0% | 2025-04-07 | 1.17 | 495 | 47% | +16.5% | -1.3% | 14% | 2% | 132 / 180 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.3% | -30.0% | 2025-04-07 | 1.30 | 495 | 47% | +16.5% | -1.3% | 14% | 2% | 132 / 180 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.5% | -30.8% | 2023-02-21 | 1.30 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.0% | -38.2% | 2023-02-21 | 1.12 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +30.8% | -38.2% | 2023-02-21 | 1.17 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.2% | -38.2% | 2023-02-21 | 1.14 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.0% | -38.2% | 2023-02-21 | 1.12 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.6% | -38.2% | 2023-02-21 | 1.16 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.0% | -31.2% | 2023-02-21 | 1.16 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -31.2% | 2023-02-21 | 1.29 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.9% | -31.2% | 2023-02-21 | 1.33 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.8% | -31.2% | 2023-02-21 | 1.31 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.9% | -31.2% | 2023-02-21 | 1.29 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.6% | -31.2% | 2023-02-21 | 1.33 | 485 | 47% | +16.7% | -1.3% | 14% | 2% | 128 / 179 | 15.9 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.0% | -34.5% | 2026-11-20 | 1.07 | 463 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 167 | 14.1 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.4% | -32.2% | 2025-04-21 | 1.08 | 463 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 167 | 14.1 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -33.1% | 2025-04-21 | 1.11 | 438 | 49% | +14.3% | -0.2% | 13% | 1% | 126 / 165 | 13.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.8% | -32.4% | 2026-11-20 | 1.07 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.0% | -31.1% | 2026-11-20 | 1.07 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.3% | 2023-02-21 | 1.06 | 504 | 50% | +17.8% | +0.1% | 14% | 1% | 124 / 186 | 17.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.6% | -29.8% | 2023-02-21 | 1.03 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.0% | -33.9% | 2019-10-02 | 0.92 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.1% | -30.1% | 2018-12-24 | 1.05 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +28.9% | -34.1% | 2020-03-18 | 1.08 | 500 | 51% | +19.1% | +0.2% | 14% | 2% | 152 / 200 | 18.3 | 30 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +28.1% | -40.8% | 2026-11-23 | 1.14 | 1206 | 37% | +8.4% | -3.0% | 7% | 0% | 54 / 97 | 21.4 | 39 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +27.4% | -39.3% | 2026-11-23 | 1.14 | 1206 | 37% | +8.4% | -3.0% | 7% | 0% | 54 / 97 | 21.4 | 39 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -34.5% | 2026-12-16 | 1.14 | 1054 | 39% | +9.2% | -2.5% | 8% | 0% | 70 / 106 | 20.4 | 39 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.3% | -34.0% | 2026-11-20 | 1.20 | 727 | 44% | +13.2% | -2.3% | 12% | 1% | 102 / 147 | 19.5 | 39 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -32.6% | 2025-04-21 | 1.21 | 727 | 44% | +13.2% | -2.3% | 12% | 1% | 102 / 147 | 19.5 | 39 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -34.1% | 2025-04-21 | 1.17 | 658 | 44% | +11.5% | -2.5% | 11% | 0% | 102 / 147 | 17.6 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.4% | -31.2% | 2025-04-08 | 1.19 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.9% | -30.1% | 2025-04-08 | 1.21 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -31.4% | 2025-04-08 | 1.17 | 565 | 47% | +13.8% | -1.6% | 13% | 1% | 122 / 168 | 17.3 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.6% | -29.0% | 2023-05-02 | 1.18 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.1% | -31.9% | 2019-10-02 | 1.08 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.9% | -31.5% | 2022-06-13 | 1.19 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.4% | -38.4% | 2022-06-13 | 1.19 | 592 | 48% | +16.3% | -1.1% | 14% | 2% | 128 / 177 | 19.2 | 39 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.6% | -33.8% | 2025-04-21 | 1.13 | 557 | 48% | +14.5% | -0.9% | 12% | 1% | 126 / 165 | 16.8 | 39 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.6% | -32.4% | 2025-04-21 | 1.13 | 557 | 48% | +14.5% | -0.9% | 12% | 1% | 126 / 165 | 16.8 | 39 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -33.1% | 2025-04-21 | 1.15 | 520 | 50% | +14.4% | +0.1% | 12% | 0% | 126 / 164 | 15.6 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +28.7% | -31.5% | 2026-11-20 | 1.14 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -29.2% | 2025-04-08 | 1.15 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -29.9% | 2025-04-08 | 1.16 | 597 | 52% | +18.5% | +0.9% | 14% | 1% | 150 / 187 | 20.4 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -28.8% | 2018-12-24 | 1.12 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.2% | -33.9% | 2019-10-02 | 1.01 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +25.8% | -29.9% | 2018-12-24 | 1.12 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +30.0% | -35.2% | 2020-03-18 | 1.12 | 589 | 52% | +20.0% | +0.9% | 15% | 1% | 153 / 203 | 21.9 | 39 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2011 | +0.0% | +0.0% | -0.4% |
| 2012 | +15.2% | +11.7% | +13.4% |
| 2013 | +55.3% | +55.5% | +29.6% |
| 2014 | +20.1% | +16.8% | +11.4% |
| 2015 | +12.4% | +14.0% | -0.7% |
| 2016 | +11.9% | +11.6% | +9.5% |
| 2017 | +60.9% | +57.1% | +19.4% |
| 2018 | +16.7% | +19.7% | -6.2% |
| 2019 | +35.7% | +50.2% | +28.9% |
| 2020 | +84.4% | +89.1% | +16.3% |
| 2021 | +39.2% | +29.7% | +26.9% |
| 2022 | -15.2% | -15.9% | -19.4% |
| 2023 | +34.4% | +40.8% | +24.2% |
| 2024 | +43.3% | +47.6% | +23.3% |
| 2025 | +30.4% | +21.4% | +16.4% |
| 2026 | +16.4% | +33.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2011 | +0.0% | +0.0% | -0.4% |
| 2012 | +6.2% | +6.4% | +13.4% |
| 2013 | +52.5% | +62.7% | +29.6% |
| 2014 | +21.7% | +21.1% | +11.4% |
| 2015 | +12.1% | +11.5% | -0.7% |
| 2016 | -0.3% | -2.1% | +9.5% |
| 2017 | +58.5% | +58.9% | +19.4% |
| 2018 | +9.9% | +13.3% | -6.2% |
| 2019 | +38.5% | +50.4% | +28.9% |
| 2020 | +80.5% | +82.8% | +16.3% |
| 2021 | +31.9% | +24.7% | +26.9% |
| 2022 | -15.3% | -16.0% | -19.4% |
| 2023 | +36.5% | +47.9% | +24.2% |
| 2024 | +51.8% | +49.3% | +23.3% |
| 2025 | +30.0% | +23.0% | +16.4% |
| 2026 | +10.7% | +25.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2011 | +0.0% | +0.0% | -0.4% |
| 2012 | +15.1% | +12.0% | +13.4% |
| 2013 | +55.6% | +55.4% | +29.6% |
| 2014 | +26.1% | +22.3% | +11.4% |
| 2015 | +11.9% | +13.3% | -0.7% |
| 2016 | +11.4% | +10.9% | +9.5% |
| 2017 | +63.5% | +59.6% | +19.4% |
| 2018 | +17.0% | +20.8% | -6.2% |
| 2019 | +34.3% | +50.0% | +28.9% |
| 2020 | +91.2% | +96.4% | +16.3% |
| 2021 | +38.6% | +31.3% | +26.9% |
| 2022 | -15.8% | -16.3% | -19.4% |
| 2023 | +34.0% | +40.8% | +24.2% |
| 2024 | +42.0% | +46.1% | +23.3% |
| 2025 | +29.2% | +22.0% | +16.4% |
| 2026 | +17.0% | +28.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +50.0% | +128.8% | +37.1% | +72.2% |  | +72.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +51.7% | +125.5% | +38.8% | +68.0% |  | +71.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +44.7% | +138.5% | +39.6% | +68.3% |  | +72.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +46.0% | +132.5% | +39.5% | +62.9% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +45.1% | +143.2% | +35.1% | +68.7% |  | +73.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +46.4% | +136.1% | +35.6% | +64.0% |  | +70.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +55.2% | +127.6% | +33.9% | +61.2% |  | +69.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +53.7% | +129.2% | +33.9% | +61.2% |  | +69.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +54.2% | +125.0% | +38.1% | +47.7% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +47.2% | +138.4% | +38.6% | +54.5% |  | +69.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +45.5% | +142.2% | +38.6% | +58.4% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +46.7% | +132.7% | +38.6% | +59.1% |  | +69.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +45.6% | +129.4% | +34.9% | +63.7% |  | +68.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.6% | +106.4% | +31.5% | +47.0% |  | +53.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.5% | +79.6% | +27.4% | +30.9% |  | +37.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +32.7% | +119.1% | +31.6% | +51.4% |  | +58.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +55.5% | +165.2% | +45.5% | +73.4% |  | +84.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +17.8% | +84.5% | +27.7% | +37.1% |  | +41.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +24.9% | +104.5% | +34.7% | +33.4% |  | +49.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +17.8% | +77.0% | +25.3% | +37.1% |  | +39.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +21.7% | +99.2% | +26.6% | +27.5% |  | +43.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +82.7% | +213.5% | +41.2% | +116.1% |  | +113.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +57.4% | +153.6% | +28.7% | +92.8% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +58.8% | +145.0% | +31.5% | +69.8% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +40.2% | +118.1% | +35.6% | +59.1% |  | +63.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +42.9% | +125.9% | +35.6% | +73.4% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +54.0% | +161.5% | +35.6% | +100.4% |  | +87.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +45.9% | +133.3% | +35.6% | +89.2% |  | +76.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +57.1% | +169.5% | +35.6% | +118.1% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +57.6% | +170.9% | +35.6% | +114.6% |  | +94.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +61.3% | +129.0% | +35.6% | +63.4% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +86.0% | +159.5% | +35.6% | +79.4% |  | +90.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +90.0% | +168.0% | +35.6% | +88.9% |  | +95.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +89.6% | +167.4% | +35.6% | +89.8% |  | +95.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +46.4% | +136.1% | +48.0% | +64.0% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +82.7% | +213.5% | +48.0% | +116.1% |  | +115.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +82.7% | +213.5% | +35.6% | +116.1% |  | +112.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +46.4% | +136.1% | +41.2% | +64.0% |  | +71.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +46.4% | +136.1% | +74.4% | +64.0% |  | +80.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +46.4% | +136.1% | +27.9% | +64.0% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +46.4% | +136.1% | +41.2% | +64.0% |  | +71.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +46.4% | +136.1% | +70.6% | +64.0% |  | +79.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +46.4% | +136.1% | +57.9% | +64.0% |  | +76.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +82.7% | +213.5% | +57.9% | +116.1% |  | +117.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +82.7% | +213.5% | +95.1% | +116.1% |  | +126.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +82.7% | +213.5% | +39.6% | +116.1% |  | +113.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +82.7% | +213.5% | +57.9% | +116.1% |  | +117.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +82.7% | +213.5% | +90.7% | +116.1% |  | +125.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +42.8% | +146.5% | +35.7% | +65.3% |  | +72.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +43.6% | +143.6% | +36.4% | +61.3% |  | +71.2% |
| G15.Q75.G67 | month-end | drift | storm | +48.2% | +143.2% | +36.1% | +74.2% |  | +75.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +48.0% | +133.9% | +37.6% | +68.7% |  | +72.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.3% | +104.1% | +32.5% | +48.3% |  | +53.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +10.8% | +77.4% | +27.6% | +29.3% |  | +36.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +31.7% | +117.4% | +38.6% | +53.0% |  | +60.2% |
| G15.Q75.G67 | month-end | monthly EW | none | +55.7% | +164.1% | +48.5% | +79.1% |  | +86.8% |
| 50/50/0/0/0/0 | daily | drift | storm | +63.0% | +122.2% | +39.2% | +71.3% |  | +73.9% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +64.3% | +120.2% | +39.4% | +69.4% |  | +73.3% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +60.9% | +136.5% | +43.6% | +65.6% |  | +76.7% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +61.7% | +129.7% | +42.3% | +63.7% |  | +74.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +62.0% | +137.2% | +42.3% | +64.7% |  | +76.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +62.0% | +131.1% | +42.3% | +63.8% |  | +74.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.3% | +102.8% | +36.3% | +49.7% |  | +57.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.5% | +77.3% | +30.4% | +35.8% |  | +42.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +46.7% | +115.6% | +34.4% | +53.7% |  | +62.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +71.7% | +160.0% | +50.5% | +72.3% |  | +88.6% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +60.6% | +130.7% | +38.6% | +51.7% |  | +70.4% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +60.2% | +128.6% | +39.1% | +49.3% |  | +69.3% |
| 50/50/0/0/0/0 | month-end | drift | storm | +60.2% | +137.7% | +48.2% | +67.7% |  | +78.5% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +60.9% | +128.4% | +49.4% | +64.4% |  | +75.8% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +40.7% | +101.0% | +43.0% | +47.4% |  | +58.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +22.6% | +76.2% | +36.8% | +31.3% |  | +41.7% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +44.4% | +113.8% | +47.6% | +51.5% |  | +64.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +69.1% | +157.1% | +58.7% | +73.5% |  | +89.6% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.5% | -25.0% | -21.6% | -27.6% | -25.9% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.5% | -25.0% | -21.7% | -27.6% | -25.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.0% | -24.6% | -25.9% | -27.4% | -30.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.0% | -24.8% | -26.6% | -26.6% | -29.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.0% | -24.8% | -25.7% | -27.0% | -31.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.8% | -24.8% | -24.5% | -27.0% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.0% | -25.4% | -24.4% | -28.6% | -29.2% |
| G15.Q75.G67 | storm + trend half | -26.3% | -21.1% | -22.6% | -25.6% | -25.4% |
| G15.Q75.G67 | storm + trend out | -28.4% | -17.1% | -22.6% | -22.9% | -24.5% |
| G15.Q75.G67 | trend half | -28.2% | -26.3% | -30.4% | -25.7% | -25.4% |
| G15.Q75.G67 | none | -28.8% | -35.3% | -37.4% | -28.7% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.3% | -16.7% | -21.4% | -21.7% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.1% | -18.8% | -22.6% | -24.8% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.3% | -16.7% | -28.1% | -21.7% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.5% | -21.2% | -18.1% | -17.4% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| 50/50/0/0/0/0 | storm | -23.8% | -24.1% | -23.6% | -28.7% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | -26.3% | -20.3% | -23.6% | -25.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | -29.5% | -16.5% | -23.6% | -22.2% | -24.1% |
| 50/50/0/0/0/0 | trend half | -28.0% | -25.3% | -31.3% | -25.7% | -25.4% |
| 50/50/0/0/0/0 | none | -27.3% | -34.0% | -38.2% | -29.2% | -27.9% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 28%, median share of time held 39%, median round trips 5, median re-buy price vs the previous exit +29.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 35% | +1982% | +80% | 19% | -59% | -18% | +45% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 5 | 23% | +891% | -54% | -33% | -62% | -41% | +58% | +50% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 5 | 29% | +819% | +85% | 28% | -57% | -11% | +44% | +43% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 5 | 20% | +797% | +35% | 14% | -64% | -10% | +55% | +41% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 40% | +784% | +99% | 32% | -44% | -19% | +132% | +31% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 25% | +732% | +182% | 49% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 31%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +23.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +97% | 20% | -59% | -18% | +45% | +16% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 3 | 22% | +2089% | +143% | 29% | -44% | -0% | +89% | +359% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 7 | 26% | +1555% | +84% | 22% | -64% | -10% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 7 | 43% | +892% | +73% | 24% | -44% | -21% | +132% | +30% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 5 | 23% | +891% | -54% | -33% | -62% | -41% | +58% | +50% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 6 | 33% | +819% | +98% | 31% | -57% | -11% | +44% | +25% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 41%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +58.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 48% | +3031% | +216% | 33% | -63% | -9% | +217% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 59% | +3002% | +121% | 23% | -60% | -44% | +167% | +39% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 5 | 37% | +1622% | +65% | 18% | -64% | -10% | +50% | +73% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 50% | +1610% | +320% | 51% | -61% | -9% | +322% | +105% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +816% | 80% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 32% | +1370% | +96% | 25% | -58% | -9% | +71% | +96% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| APO | 2013-06-21 → 2025-07-31 | 12.1 | 5 | 39% | +1212% | +141% | 34% | -57% | -11% | +105% | +50% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 5 | 76% | +1196% | +469% | 68% | -47% | +1% | +122% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 71% | +986% | +408% | 68% | -51% | -14% | +243% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 72% | +931% | +259% | 55% | -68% | -20% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| VEEV | 2015-02-10 → 2021-11-30 | 6.8 | 3 | 82% | +840% | +529% | 82% | -37% | -19% | +468% | +23% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 66% | +784% | +114% | 35% | -44% | -19% | +149% | +31% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 23% | +775% | -5% | -2% | -50% | -17% | +23% | +154% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 37%, median share of time held 51%, median round trips 5, median re-buy price vs the previous exit +33.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 3 | 35% | +3031% | +190% | 31% | -63% | -12% | +217% | +397% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 7 | 56% | +2082% | +56% | 14% | -60% | -44% | +167% | +39% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 24% | +1625% | +48% | 14% | -64% | -10% | +55% | +67% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 50% | +1610% | +320% | 51% | -61% | -9% | +322% | +105% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +778% | 78% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 49% | +1443% | +163% | 35% | -48% | -23% | +105% | +28% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 5 | 37% | +1112% | +123% | 32% | -57% | -11% | +90% | +50% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 8 | 67% | +986% | +277% | 56% | -51% | -14% | +196% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| VEEV | 2015-02-10 → 2021-11-30 | 6.8 | 3 | 82% | +840% | +529% | 82% | -37% | -19% | +468% | +23% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 66% | +784% | +114% | 35% | -44% | -19% | +149% | +31% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 15% | +775% | -29% | -16% | -50% | -17% | +6% | +210% |
| BKNG | 2012-02-24 → 2025-04-30 | 13.2 | 6 | 32% | +773% | +166% | 45% | -48% | -13% | +51% | +20% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 35%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 42% | +2783% | +97% | 20% | -59% | -22% | +101% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 41% | +1971% | +373% | 51% | -61% | -9% | +411% | +112% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 62% | +1578% | +501% | 64% | -51% | -14% | +243% | +14% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 23% | +1555% | +42% | 13% | -64% | -10% | +55% | +67% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 62% | +1303% | +591% | 73% | -58% | -16% | +140% | +17% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 59% | +986% | +169% | 41% | -51% | -14% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 5 | 33% | +819% | +69% | 24% | -57% | -11% | +44% | +50% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 62% | +784% | +116% | 35% | -44% | -19% | +151% | +31% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 25% | +732% | +182% | 49% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +27% | 11% | -46% | -19% | +78% | +45% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 36%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +35.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 42% | +2783% | +97% | 20% | -59% | -22% | +101% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 62% | +1578% | +501% | 64% | -51% | -14% | +243% | +14% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 23% | +1555% | +42% | 13% | -64% | -10% | +55% | +67% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 59% | +986% | +169% | 41% | -51% | -14% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 3 | 26% | +891% | -44% | -25% | -62% | -41% | +27% | +441% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 5 | 33% | +819% | +69% | 24% | -57% | -11% | +44% | +50% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 53% | +784% | +67% | 24% | -44% | -19% | +95% | +31% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 25% | +732% | +182% | 49% | -87% | -27% | +133% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 27%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +33.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +45% | +34% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 57% | +1578% | +284% | 48% | -51% | -14% | +104% | +19% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 5 | 24% | +1370% | +98% | 25% | -58% | -9% | +41% | +67% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 24% | +1303% | +75% | 21% | -64% | -10% | +61% | +48% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 54% | +986% | +28% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 3 | 26% | +891% | -44% | -25% | -62% | -41% | +27% | +441% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 5 | 30% | +819% | +72% | 25% | -57% | -11% | +44% | +48% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 53% | +784% | +70% | 24% | -44% | -19% | +98% | +31% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 25% | +732% | +182% | 49% | -87% | -27% | +133% | +36% |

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
| 2018-08-29 | 15 | 9 / 6 | 41% | 6.3% | 53% | +11.7% | +6.4% | 7 | 7 | 4 | 1 | 77 |
| 2020-02-19 | 26 | 19 / 7 | 39% | 7.4% | 58% | +18.8% | +20.6% | 11 | 15 | 10 | 7 | 20 |
| 2025-02-19 | 27 | 20 / 7 | 41% | 4.2% | 52% | +20.9% | +20.6% | 13 | 14 | 10 | 9 | 35 |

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
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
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
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | MKL | 1336.68 (2020-02-19) | 742.21 (2020-03-23) | 44% | third | 2020-04-08, 980.38 | 4.1% | 2020-04-15, 938.50 | stop | -4.3% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% | yes | 2x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | NU | 15.89 (2024-11-11) | 9.60 (2025-04-04) | 40% | third | 2025-04-25, 12.01 | 2.6% | 2025-09-15, 15.91 | peak | +32.5% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | IBKR | 58.29 (2025-02-18) | 35.75 (2025-04-07) | 39% | third | 2025-05-05, 44.49 | 2.7% | 2025-07-10, 58.49 | peak | +31.5% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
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
