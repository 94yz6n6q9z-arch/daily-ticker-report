# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 20:16 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1713 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7126 | +0.8% | +2.6% | +5.5% | +11.1% | 55% | +23.1% | +2.4% |
| 2 | 7344 | +0.5% | +1.4% | +2.7% | +5.8% | 55% | +17.6% | -3.0% |
| 3 | 7482 | +0.5% | +1.2% | +2.7% | +5.6% | 55% | +17.4% | -3.2% |
| 4 | 7453 | +0.5% | +1.7% | +3.3% | +7.1% | 57% | +19.1% | -1.6% |
| 5 | 7486 | +0.7% | +1.8% | +3.3% | +6.8% | 57% | +18.7% | -2.0% |
| 6 | 7381 | +0.7% | +2.1% | +4.2% | +8.5% | 59% | +20.3% | -0.3% |
| 7 | 7360 | +0.7% | +2.0% | +4.2% | +8.9% | 58% | +20.8% | +0.1% |
| 8 | 7374 | +0.8% | +2.6% | +5.2% | +9.5% | 56% | +21.4% | +0.7% |
| 9 | 7274 | +0.8% | +2.0% | +4.8% | +9.9% | 58% | +21.7% | +1.2% |
| 10 | 7035 | +1.1% | +3.5% | +7.1% | +15.1% | 59% | +26.8% | +6.3% |

Top decile minus bottom decile, 12M excess return: **+3.9 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 68780 | 14.8% | 3.4% | 5.1% |
| Score decile 10 | 6592 | 23.4% | 6.5% | 7.6% |
| Score decile 1 | 6695 | 17.1% | 5.1% | 6.1% |
| Score top quintile ∩ buy state | 5388 | 19.9% | 5.0% | 6.6% |
| Score top decile ∩ buy state | 2796 | 22.3% | 6.5% | 7.9% |
| Financials lane top decile ∩ buy state | 331 | 8.8% | 1.2% | 4.8% |
| Current gates proxy | 8408 | 16.7% | 4.9% | 9.8% |
| Inflection (buy state + accelerating growth) | 9419 | 16.4% | 4.2% | 5.5% |
| Score top quintile ∩ buy state OR Inflection | 11672 | 16.5% | 4.0% | 5.3% |
| Buy state, any score (all tickers) | 81080 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.7% / 63% (n=4057)
- 2020–22: +3.1% / 48% (n=1201)
- 2023–26: +17.7% / 57% (n=1334)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 123773 | +0.6% / +0.1% | 51% | +2.0% / +0.5% | 51% | +8.2% / +0.9% | 51% | +0.1% | +0.1% |
| Caution | 55340 | +0.2% / -0.1% | 50% | +0.6% / -0.3% | 49% | +2.7% / -1.5% | 48% | -0.1% | -1.7% |
| Ignition | 47 | +1.4% / +0.3% | 53% | +3.0% / -2.8% | 49% | +13.3% / -1.0% | 48% | +0.9% | +8.9% |
| Pullback-buy | 817 | +0.3% / -0.8% | 46% | +2.5% / +0.0% | 50% | +9.8% / -0.4% | 50% | +0.2% | +5.5% |
| Breakout | 11059 | +0.3% / -0.2% | 49% | +1.0% / -0.5% | 48% | +5.7% / -0.4% | 49% | -0.0% | +2.1% |
| Confirmed trend | 74637 | +0.4% / -0.0% | 50% | +1.2% / -0.1% | 50% | +5.7% / +0.0% | 50% | +0.2% | +2.0% |
| Base | 76857 | +0.1% / -0.1% | 49% | +0.4% / -0.4% | 49% | +2.4% / -1.0% | 48% | -0.2% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3853 | +1.3% | +3.8% | +15.0% | 60% |
| Caution | 2196 | +0.5% | +2.3% | +11.5% | 58% |
| Pullback-buy | 37 | +3.6% | +4.9% | +9.3% | 72% |
| Breakout | 696 | +0.6% | +0.7% | +9.9% | 54% |
| Confirmed trend | 4905 | +0.9% | +2.7% | +12.7% | 58% |
| Base | 2656 | +0.8% | +2.1% | +9.9% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.3% | +25.6% | 0.63 | -24.4% | 41% | 2 |
| Financials lane: top quintile ∩ Buy state | +12.2% | +21.0% | 0.65 | -37.1% | 51% | 3 |
| Score top decile | +22.2% | +21.5% | 1.05 | -48.6% | 65% | 31 |
| Score top quintile ∩ Buy state | +18.7% | +20.5% | 0.94 | -42.5% | 62% | 25 |
| Score top decile ∩ Buy state | +20.9% | +22.1% | 0.98 | -50.0% | 63% | 13 |
| Score top decile ∩ Confirmed trend | +23.0% | +23.3% | 1.01 | -49.9% | 63% | 11 |
| Buy state only (all tickers) | +13.2% | +16.0% | 0.86 | -47.1% | 65% | 378 |
| Inflection (buy state + accelerating growth) | +17.4% | +18.7% | 0.96 | -43.1% | 63% | 44 |
| Score top quintile ∩ Buy state OR Inflection | +17.0% | +18.3% | 0.96 | -44.0% | 61% | 54 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.3% | +23.0% | 0.99 | -58.0% | 64% | 41 |
| 12-1 momentum top decile (all) | +19.9% | +21.0% | 0.97 | -53.8% | 68% | 149 |
| Scored universe (equal weight) | +17.9% | +17.8% | 1.02 | -43.5% | 66% | 320 |
| All tickers (equal weight) | +13.5% | +18.0% | 0.80 | -49.1% | 63% | 1495 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.8% | +19.9% | 1.18 | -25.6% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.9% | +21.1% | 1.20 | -29.5% | 59% | 11 |
| Score top decile + NDX storm-warning regime | +23.6% | +18.4% | 1.25 | -19.8% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.3% | +16.8% | 1.14 | -21.6% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.4% | +14.5% | 1.25 | -18.4% | 59% | 320 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.2% | +19.9% | 1.20 | -23.3% | 59% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.3% | +21.1% | 1.22 | -26.5% | 59% | 11 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.1% | +18.4% | 1.27 | -19.3% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.3% | +16.9% | 1.14 | -21.3% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.5% | +14.7% | 1.24 | -22.9% | 60% | 320 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3432** across 1348 tickers (729 episodes in names with fundamentals). Median gain 182%, median length 505 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3432 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 729 | 90% | **70%** | 37% | 41% |
| Score top quintile | with fundamentals | 729 | 51% | **40%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 729 | 43% | **29%** | 16% | 33% |
| Current gates proxy | with fundamentals | 729 | 46% | **30%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 729 | 77% | **53%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 729 | 80% | **57%** | 29% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3382): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 110 | 20% | 36% | 41% | 52% |
| 2009 | 61 | 11% | 43% | 46% | 56% |
| 2010 | 16 | 56% | 50% | 62% | 69% |
| 2011 | 18 | 22% | 56% | 61% | 67% |
| 2012 | 26 | 35% | 65% | 65% | 88% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 27 | 48% | 81% | 85% | 89% |
| 2017 | 22 | 59% | 77% | 91% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 29 | 52% | 79% | 86% | 93% |
| 2020 | 165 | 15% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 42 | 36% | 74% | 74% | 81% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
| 2025 | 63 | 17% | 48% | 51% | 78% |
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
| REGN | 2010-06-28 | 2015-08-05 | +2341% | 2012-10-31 | 14% | 2011-02-28 | 66% | yes | -21% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
| MPWR | 2011-09-28 | 2018-09-04 | +1494% | 2014-07-31 | 19% | 2012-03-30 | 50% | yes | -17% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |
| DXCM | 2011-11-17 | 2015-09-17 | +1356% | – |  | 2013-05-31 | 29% | yes | -17% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.8% | -43.1% | 2026-11-23 | 1.10 | 1042 | 36% | +8.1% | -2.7% | 7% | 0% | 51 / 96 | 14.7 | 25 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.1% | -42.4% | 2026-11-23 | 1.09 | 1042 | 36% | +8.1% | -2.7% | 7% | 0% | 51 / 96 | 14.7 | 25 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -38.1% | 2025-04-10 | 1.10 | 923 | 38% | +8.7% | -2.4% | 8% | 0% | 69 / 104 | 14.1 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.1% | -36.4% | 2026-11-20 | 1.13 | 608 | 44% | +14.0% | -2.3% | 12% | 1% | 99 / 147 | 13.2 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -35.1% | 2025-04-21 | 1.13 | 608 | 44% | +14.0% | -2.3% | 12% | 1% | 99 / 147 | 13.2 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -39.3% | 2025-04-21 | 1.10 | 547 | 44% | +12.7% | -2.4% | 12% | 0% | 101 / 147 | 12.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -32.6% | 2025-04-08 | 1.13 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -33.5% | 2025-04-08 | 1.10 | 463 | 49% | +15.2% | -0.8% | 13% | 0% | 123 / 171 | 11.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.2% | -30.2% | 2025-04-07 | 1.17 | 600 | 48% | +17.2% | -1.0% | 14% | 2% | 132 / 183 | 16.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.7% | -30.2% | 2025-04-07 | 1.16 | 603 | 49% | +17.4% | -0.8% | 14% | 2% | 132 / 184 | 16.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.7% | -30.9% | 2026-11-20 | 1.06 | 494 | 52% | +29.7% | +1.3% | 18% | 5% | 210 / 333 | 24.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.0% | -29.4% | 2023-02-21 | 1.11 | 459 | 51% | +26.8% | +0.2% | 17% | 3% | 169 / 289 | 19.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.1% | -32.4% | 2026-11-20 | 1.08 | 487 | 50% | +21.6% | +0.1% | 15% | 2% | 148 / 224 | 16.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.0% | -30.9% | 2026-11-20 | 1.09 | 493 | 50% | +21.1% | -0.1% | 15% | 3% | 147 / 217 | 15.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.9% | -31.8% | 2025-04-08 | 1.09 | 526 | 49% | +19.8% | -0.3% | 14% | 3% | 148 / 211 | 16.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -28.8% | 2025-04-07 | 1.11 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.6% | -34.4% | 2019-10-02 | 0.99 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.0% | -29.0% | 2025-04-07 | 1.08 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.6% | -40.1% | 2009-07-07 | 1.04 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.9% | -51.9% | 2026-11-20 | 0.95 | 512 | 51% | +11.8% | +0.3% | 10% | 2% | 91 / 147 | 11.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +26.2% | -29.6% | 2026-11-20 | 1.10 | 499 | 49% | +14.7% | -0.4% | 13% | 2% | 117 / 170 | 12.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.1% | -36.9% | 2020-03-12 | 1.03 | 420 | 46% | +15.0% | -2.2% | 12% | 2% | 109 / 167 | 10.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.0% | -36.9% | 2026-03-30 | 1.12 | 469 | 49% | +17.0% | -0.4% | 13% | 2% | 128 / 181 | 12.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.1% | -31.7% | 2025-04-07 | 1.16 | 447 | 49% | +18.3% | -0.6% | 13% | 2% | 131 / 182 | 12.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.6% | -31.9% | 2025-04-07 | 1.11 | 406 | 48% | +18.1% | -1.2% | 13% | 1% | 128 / 182 | 10.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +28.3% | -32.4% | 2026-12-14 | 1.15 | 402 | 50% | +19.7% | -0.3% | 14% | 1% | 133 / 185 | 11.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +25.7% | -31.1% | 2025-04-07 | 1.08 | 450 | 49% | +18.4% | -0.3% | 13% | 2% | 132 / 184 | 12.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +28.8% | -33.6% | 2026-11-20 | 1.17 | 555 | 49% | +17.5% | -0.4% | 13% | 2% | 129 / 181 | 14.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +29.1% | -34.0% | 2026-11-20 | 1.18 | 669 | 49% | +17.6% | -0.8% | 13% | 1% | 129 / 177 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +28.3% | -32.4% | 2026-11-20 | 1.17 | 652 | 48% | +17.3% | -1.1% | 13% | 1% | 128 / 176 | 17.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +27.1% | -31.1% | 2025-04-07 | 1.12 | 483 | 49% | +17.8% | -0.3% | 13% | 2% | 126 / 179 | 12.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +27.3% | -31.1% | 2025-04-07 | 1.13 | 490 | 49% | +17.9% | -0.4% | 14% | 2% | 128 / 180 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 490 | 49% | +18.1% | -0.3% | 14% | 2% | 128 / 180 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +28.2% | -31.1% | 2025-04-07 | 1.15 | 491 | 49% | +18.3% | -0.3% | 14% | 2% | 127 / 180 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +28.0% | -31.1% | 2025-04-07 | 1.15 | 490 | 49% | +18.2% | -0.3% | 14% | 2% | 128 / 180 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 490 | 49% | +18.1% | -0.5% | 14% | 2% | 128 / 180 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 490 | 49% | +18.1% | -0.5% | 14% | 2% | 129 / 181 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +27.8% | -31.1% | 2025-04-07 | 1.14 | 490 | 49% | +18.0% | -0.3% | 13% | 2% | 128 / 180 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +27.7% | -31.1% | 2025-04-07 | 1.14 | 491 | 49% | +18.1% | -0.3% | 13% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +27.1% | -28.8% | 2026-11-20 | 1.13 | 497 | 49% | +15.5% | -0.4% | 14% | 2% | 119 / 172 | 12.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +26.9% | -27.9% | 2026-03-30 | 1.12 | 497 | 49% | +15.3% | -0.6% | 14% | 2% | 119 / 172 | 12.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +29.1% | -32.0% | 2026-11-20 | 1.19 | 673 | 49% | +17.4% | -0.6% | 13% | 1% | 127 / 174 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +29.2% | -31.6% | 2025-04-07 | 1.20 | 673 | 49% | +17.3% | -0.6% | 13% | 1% | 126 / 174 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +29.1% | -33.7% | 2026-11-20 | 1.19 | 673 | 48% | +17.2% | -0.8% | 13% | 1% | 127 / 175 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +28.4% | -31.6% | 2025-04-07 | 1.18 | 655 | 48% | +17.0% | -1.0% | 13% | 1% | 127 / 174 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +28.4% | -31.6% | 2025-04-07 | 1.18 | 655 | 48% | +17.1% | -1.0% | 13% | 1% | 127 / 174 | 16.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +28.7% | -31.6% | 2025-04-07 | 1.17 | 557 | 49% | +17.6% | -0.4% | 13% | 2% | 128 / 179 | 14.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +28.9% | -31.6% | 2025-04-07 | 1.20 | 670 | 49% | +16.6% | -0.3% | 13% | 1% | 117 / 166 | 16.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +28.5% | -30.9% | 2026-11-20 | 1.19 | 680 | 48% | +15.4% | -0.9% | 13% | 1% | 120 / 168 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +28.7% | -31.8% | 2026-11-20 | 1.19 | 680 | 49% | +15.5% | -0.8% | 13% | 1% | 120 / 168 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +28.9% | -31.6% | 2025-04-07 | 1.20 | 670 | 49% | +16.6% | -0.3% | 12% | 1% | 117 / 166 | 16.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +28.2% | -29.4% | 2026-11-20 | 1.19 | 677 | 49% | +14.6% | -0.6% | 13% | 1% | 109 / 160 | 16.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +29.3% | -31.4% | 2026-11-20 | 1.21 | 606 | 48% | +17.5% | -1.3% | 13% | 2% | 126 / 174 | 15.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +29.1% | -32.1% | 2025-04-07 | 1.19 | 565 | 48% | +17.6% | -1.6% | 13% | 1% | 125 / 173 | 14.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +29.4% | -30.9% | 2025-04-07 | 1.22 | 617 | 48% | +16.6% | -1.0% | 12% | 1% | 114 / 164 | 15.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +29.1% | -33.6% | 2026-11-20 | 1.19 | 673 | 49% | +17.4% | -0.8% | 13% | 1% | 127 / 175 | 17.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +27.9% | -31.7% | 2025-04-07 | 1.17 | 683 | 49% | +15.8% | -0.6% | 13% | 1% | 117 / 166 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +28.6% | -31.6% | 2025-04-07 | 1.17 | 557 | 49% | +17.5% | -0.4% | 13% | 2% | 127 / 179 | 14.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +28.7% | -31.3% | 2026-11-20 | 1.19 | 616 | 48% | +15.6% | -1.2% | 13% | 1% | 119 / 168 | 15.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +29.3% | -32.0% | 2026-11-20 | 1.20 | 634 | 48% | +17.5% | -1.2% | 13% | 2% | 125 / 174 | 16.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +28.9% | -33.0% | 2026-11-20 | 1.19 | 648 | 48% | +17.4% | -1.1% | 13% | 2% | 126 / 174 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +29.2% | -33.0% | 2026-11-20 | 1.19 | 656 | 49% | +17.5% | -0.8% | 13% | 2% | 126 / 174 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +28.6% | -31.6% | 2026-11-25 | 1.18 | 621 | 49% | +17.5% | -0.9% | 13% | 2% | 128 / 176 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +29.2% | -31.6% | 2025-04-07 | 1.20 | 640 | 49% | +17.5% | -0.8% | 13% | 2% | 127 / 176 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +29.3% | -31.6% | 2025-04-07 | 1.20 | 649 | 49% | +17.4% | -0.9% | 13% | 2% | 127 / 176 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +28.1% | -30.4% | 2025-04-07 | 1.15 | 469 | 48% | +18.0% | -0.9% | 14% | 2% | 129 / 181 | 12.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +27.8% | -31.0% | 2025-04-07 | 1.14 | 471 | 49% | +18.3% | -0.4% | 14% | 2% | 129 / 182 | 12.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +29.8% | -31.6% | 2025-04-07 | 1.22 | 640 | 49% | +18.0% | -0.4% | 13% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +29.1% | -32.2% | 2026-11-20 | 1.19 | 639 | 49% | +17.4% | -0.4% | 13% | 2% | 129 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +29.1% | -32.2% | 2026-11-20 | 1.19 | 639 | 49% | +17.4% | -0.4% | 13% | 2% | 129 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +29.3% | -32.8% | 2026-11-20 | 1.19 | 633 | 49% | +18.4% | -0.4% | 13% | 2% | 134 / 179 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +29.2% | -31.6% | 2025-04-07 | 1.20 | 640 | 49% | +17.6% | -0.5% | 14% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +30.0% | -31.6% | 2025-04-07 | 1.22 | 639 | 49% | +18.1% | -0.4% | 14% | 2% | 129 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +29.9% | -31.6% | 2025-04-07 | 1.22 | 639 | 49% | +18.1% | -0.4% | 13% | 2% | 129 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +29.8% | -32.2% | 2026-11-20 | 1.22 | 642 | 49% | +17.9% | -0.5% | 14% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +27.6% | -34.1% | 2026-11-20 | 1.17 | 654 | 49% | +16.1% | -0.6% | 13% | 1% | 119 / 168 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.9% | -31.6% | 2025-04-07 | 1.17 | 664 | 49% | +15.9% | -0.9% | 13% | 1% | 118 / 166 | 16.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.4% | -31.9% | 2026-11-20 | 1.18 | 650 | 49% | +16.8% | -0.6% | 13% | 2% | 126 / 172 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.2% | -32.2% | 2026-11-20 | 1.20 | 642 | 49% | +17.7% | -0.4% | 13% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.2% | -34.1% | 2026-11-20 | 1.19 | 638 | 49% | +17.7% | -0.5% | 13% | 2% | 132 / 177 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.1% | -31.6% | 2025-04-07 | 1.18 | 662 | 48% | +16.2% | -1.1% | 12% | 1% | 122 / 167 | 16.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.3% | -31.8% | 2026-11-20 | 1.18 | 660 | 50% | +15.7% | -0.1% | 12% | 1% | 116 / 165 | 16.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.8% | -32.2% | 2026-11-20 | 1.22 | 642 | 49% | +17.9% | -0.5% | 14% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +30.0% | -31.9% | 2026-11-20 | 1.22 | 641 | 49% | +18.0% | -0.4% | 14% | 2% | 128 / 176 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.2% | 2026-11-20 | 1.21 | 669 | 49% | +18.1% | -0.4% | 14% | 1% | 128 / 177 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.2% | 2026-11-20 | 1.21 | 669 | 49% | +18.1% | -0.4% | 14% | 1% | 129 / 177 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.6% | 2025-04-07 | 1.21 | 681 | 49% | +18.0% | -0.9% | 14% | 2% | 127 / 175 | 17.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.8% | -31.9% | 2026-11-20 | 1.22 | 668 | 49% | +18.2% | -0.4% | 14% | 1% | 128 / 177 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +29.5% | -32.1% | 2026-11-20 | 1.20 | 665 | 49% | +18.0% | -0.4% | 14% | 2% | 130 / 178 | 17.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.8% | -32.2% | 2026-11-20 | 1.22 | 651 | 49% | +17.7% | -0.6% | 13% | 2% | 128 / 175 | 16.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.6% | -31.9% | 2026-11-20 | 1.21 | 679 | 49% | +18.0% | -0.4% | 14% | 1% | 128 / 177 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.6% | 2025-04-07 | 1.21 | 694 | 49% | +18.0% | -0.7% | 14% | 2% | 127 / 176 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -31.9% | 2026-11-20 | 1.21 | 683 | 49% | +18.1% | -0.4% | 14% | 2% | 128 / 177 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +30.2% | -33.2% | 2026-11-20 | 1.22 | 684 | 49% | +18.3% | -0.4% | 14% | 2% | 128 / 176 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +30.0% | -32.4% | 2026-11-20 | 1.22 | 680 | 49% | +18.1% | -0.5% | 14% | 1% | 128 / 177 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +29.3% | -33.5% | 2026-11-20 | 1.19 | 634 | 49% | +18.5% | -0.4% | 13% | 2% | 133 / 178 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.1% | 2026-11-20 | 1.21 | 673 | 49% | +19.9% | -0.4% | 14% | 2% | 135 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +29.2% | -32.0% | 2026-11-20 | 1.19 | 634 | 50% | +18.4% | -0.3% | 13% | 2% | 132 / 178 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +28.7% | -33.1% | 2026-11-20 | 1.18 | 634 | 50% | +17.6% | -0.3% | 13% | 2% | 132 / 178 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +29.3% | -32.7% | 2026-11-20 | 1.19 | 636 | 49% | +17.8% | -0.4% | 13% | 2% | 132 / 178 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +29.6% | -34.3% | 2026-11-20 | 1.20 | 671 | 50% | +19.4% | -0.2% | 14% | 2% | 134 / 180 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +29.4% | -32.5% | 2026-11-20 | 1.20 | 672 | 49% | +18.8% | -0.4% | 14% | 2% | 134 / 181 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +29.4% | -33.0% | 2026-11-20 | 1.19 | 672 | 49% | +18.8% | -0.4% | 14% | 2% | 134 / 181 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +30.1% | -32.9% | 2026-11-20 | 1.21 | 673 | 49% | +19.8% | -0.4% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +29.8% | -33.6% | 2026-11-20 | 1.21 | 672 | 50% | +18.8% | -0.2% | 14% | 2% | 134 / 180 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +29.7% | -31.9% | 2026-11-20 | 1.21 | 683 | 49% | +18.1% | -0.4% | 14% | 2% | 128 / 177 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.1% | 2026-11-20 | 1.21 | 673 | 49% | +19.9% | -0.4% | 14% | 2% | 135 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock re-entry + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.1% | 2026-11-20 | 1.21 | 673 | 49% | +19.9% | -0.4% | 14% | 2% | 135 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.7% | 2026-11-20 | 1.21 | 674 | 50% | +20.0% | -0.3% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB (USD tape), shock re-entry + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.1% | 2026-11-20 | 1.21 | 673 | 49% | +19.9% | -0.4% | 14% | 2% | 135 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L3 + cap max(4, 25%) | monthly EW | storm | +30.4% | -33.0% | 2026-11-20 | 1.23 | 657 | 51% | +19.1% | +0.3% | 13% | 1% | 134 / 181 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L2 + cap max(4, 25%) | monthly EW | storm | +29.2% | -31.6% | 2025-04-07 | 1.21 | 661 | 50% | +17.7% | +0.2% | 13% | 1% | 130 / 177 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -20% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +28.8% | -32.7% | 2026-11-20 | 1.19 | 717 | 47% | +16.0% | -1.8% | 13% | 1% | 117 / 165 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -25% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +29.3% | -34.3% | 2026-11-20 | 1.19 | 698 | 49% | +17.6% | -1.1% | 13% | 1% | 124 / 173 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3; lane: PCB local, shock re-entry + cap max(4, 25%) | monthly EW | storm | +29.9% | -34.1% | 2026-12-16 | 1.20 | 638 | 50% | +16.6% | -0.1% | 12% | 0% | 128 / 171 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 50% | monthly EW | storm | +28.1% | -34.9% | 2026-11-20 | 1.15 | 677 | 49% | +18.9% | -0.8% | 13% | 1% | 132 / 180 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% | monthly EW | storm | +27.6% | -35.9% | 2026-11-20 | 1.14 | 645 | 49% | +18.3% | -0.6% | 13% | 2% | 132 / 180 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% | monthly EW | storm | +27.3% | -34.4% | 2026-11-20 | 1.12 | 600 | 48% | +17.9% | -1.0% | 14% | 2% | 128 / 179 | 15.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 2x its share | monthly EW | storm | +30.1% | -34.7% | 2026-11-20 | 1.21 | 674 | 50% | +20.0% | -0.3% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 1.5x its share | monthly EW | storm | +30.0% | -34.7% | 2026-11-20 | 1.20 | 674 | 50% | +20.0% | -0.3% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim cyclicals at 2x their share | monthly EW | storm | +30.1% | -34.7% | 2026-11-20 | 1.21 | 674 | 50% | +20.0% | -0.3% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% + trim any name at 2x its share | monthly EW | storm | +27.6% | -35.9% | 2026-11-20 | 1.14 | 645 | 49% | +18.3% | -0.6% | 13% | 2% | 132 / 180 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 481 | 49% | +18.4% | -0.3% | 14% | 2% | 132 / 183 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; trim any name at 2x its share (no lane) | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit [attributed] | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) [attributed] | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 481 | 49% | +18.4% | -0.3% | 14% | 2% | 132 / 183 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%) [attributed] | monthly EW | storm | +30.1% | -34.7% | 2026-11-20 | 1.21 | 674 | 50% | +20.0% | -0.3% | 14% | 2% | 134 / 181 | 18.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% [attributed] | monthly EW | storm | +27.6% | -35.9% | 2026-11-20 | 1.14 | 645 | 49% | +18.3% | -0.6% | 13% | 2% | 132 / 180 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% [attributed] | monthly EW | storm | +27.3% | -34.4% | 2026-11-20 | 1.12 | 600 | 48% | +17.9% | -1.0% | 14% | 2% | 128 / 179 | 15.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 10% under its high | monthly EW | storm | +30.6% | -34.9% | 2026-11-20 | 1.22 | 647 | 51% | +20.6% | +0.3% | 14% | 2% | 141 / 185 | 17.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 15% under its high | monthly EW | storm | +30.3% | -35.1% | 2026-11-20 | 1.22 | 658 | 50% | +20.3% | +0.1% | 14% | 2% | 137 / 183 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 20% under its high | monthly EW | storm | +30.2% | -34.6% | 2026-11-20 | 1.21 | 665 | 50% | +20.2% | -0.1% | 14% | 2% | 137 / 182 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is under its 150-day | monthly EW | storm | +30.6% | -34.6% | 2026-11-20 | 1.22 | 657 | 50% | +20.2% | +0.0% | 14% | 2% | 137 / 183 | 17.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm | +31.4% | -31.6% | 2025-04-07 | 1.25 | 637 | 51% | +21.1% | +1.2% | 14% | 1% | 142 / 187 | 17.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high | monthly EW | storm | +30.7% | -32.1% | 2026-11-20 | 1.23 | 651 | 50% | +20.6% | +0.2% | 14% | 2% | 141 / 184 | 17.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 20% under its high | monthly EW | storm | +30.3% | -34.1% | 2026-11-20 | 1.21 | 663 | 50% | +20.3% | -0.1% | 14% | 2% | 137 / 183 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 25% under its high | monthly EW | storm | +30.3% | -34.6% | 2026-11-20 | 1.21 | 667 | 50% | +20.3% | +0.0% | 14% | 2% | 137 / 182 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is under its 150-day | monthly EW | storm | +30.6% | -34.6% | 2026-11-20 | 1.22 | 655 | 50% | +20.2% | -0.1% | 14% | 2% | 137 / 183 | 17.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high and under its 150-day | monthly EW | storm | +30.3% | -34.6% | 2026-11-20 | 1.22 | 661 | 50% | +20.1% | -0.2% | 14% | 2% | 137 / 182 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 126 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +30.8% | -31.6% | 2025-04-07 | 1.23 | 660 | 51% | +20.8% | +0.3% | 14% | 1% | 138 / 184 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 252 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +30.8% | -31.6% | 2025-04-07 | 1.23 | 660 | 51% | +20.8% | +0.3% | 14% | 1% | 138 / 184 | 17.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 15% under its high (no lane) | monthly EW | storm | +28.2% | -31.1% | 2025-04-07 | 1.15 | 482 | 49% | +18.3% | -0.3% | 14% | 2% | 132 / 183 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is under its 150-day (no lane) | monthly EW | storm | +27.9% | -31.1% | 2025-04-07 | 1.14 | 486 | 49% | +18.0% | -0.5% | 14% | 2% | 132 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 8% under its high | monthly EW | storm | +31.9% | -31.6% | 2025-04-07 | 1.27 | 631 | 51% | +21.2% | +1.1% | 14% | 1% | 142 / 186 | 17.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 12% under its high | monthly EW | storm | +31.2% | -31.6% | 2025-04-07 | 1.24 | 644 | 51% | +20.9% | +0.8% | 14% | 1% | 141 / 186 | 17.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 50% | monthly EW | storm | +29.4% | -32.9% | 2026-11-20 | 1.19 | 641 | 50% | +20.0% | +0.0% | 14% | 1% | 137 / 185 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 40% | monthly EW | storm | +28.8% | -33.8% | 2026-11-20 | 1.18 | 609 | 51% | +19.1% | +0.3% | 14% | 1% | 141 / 186 | 16.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 30% | monthly EW | storm | +29.0% | -31.6% | 2025-04-07 | 1.18 | 566 | 51% | +19.2% | +0.3% | 14% | 2% | 140 / 186 | 15.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 25% | monthly EW | storm | +29.2% | -32.6% | 2026-11-20 | 1.18 | 542 | 51% | +19.0% | +0.3% | 14% | 2% | 138 / 186 | 14.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; PCB lock 126 + complex cap 40% | monthly EW | storm | +27.6% | -35.9% | 2026-11-20 | 1.14 | 645 | 49% | +18.3% | -0.6% | 13% | 2% | 132 / 180 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15% + complex cap 40% | monthly EW | storm | +27.9% | -38.0% | 2026-11-20 | 1.15 | 624 | 50% | +18.6% | -0.2% | 13% | 2% | 137 / 183 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + PCB lock 126 | monthly EW | storm | +31.4% | -31.6% | 2025-04-07 | 1.25 | 637 | 51% | +21.1% | +1.2% | 14% | 1% | 142 / 187 | 17.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10% + complex cap 40% (no lane) | monthly EW | storm | +28.3% | -31.1% | 2025-04-07 | 1.16 | 474 | 50% | +18.8% | -0.2% | 14% | 2% | 133 / 184 | 12.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 10% under its high (no lane) | monthly EW | storm | +28.5% | -31.1% | 2025-04-07 | 1.16 | 479 | 49% | +18.5% | -0.3% | 14% | 2% | 132 / 184 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day | monthly EW | storm | +31.8% | -30.4% | 2026-11-20 | 1.27 | 652 | 51% | +19.6% | +0.7% | 14% | 1% | 132 / 179 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +31.5% | -30.4% | 2025-04-07 | 1.26 | 691 | 49% | +16.4% | -0.6% | 12% | 1% | 108 / 157 | 16.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA | monthly EW | storm | +30.3% | -30.4% | 2025-04-07 | 1.23 | 694 | 49% | +15.7% | -0.4% | 12% | 1% | 104 / 155 | 15.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high | monthly EW | storm | +31.3% | -30.4% | 2025-04-07 | 1.27 | 665 | 50% | +17.1% | -0.1% | 13% | 1% | 121 / 169 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold | monthly EW | storm | +30.0% | -30.4% | 2025-04-07 | 1.22 | 695 | 50% | +15.4% | -0.2% | 12% | 1% | 102 / 154 | 15.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +31.8% | -30.4% | 2025-04-07 | 1.27 | 666 | 49% | +20.3% | -0.5% | 14% | 1% | 128 / 175 | 17.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, all cyclicals sold | monthly EW | storm | +31.9% | -30.4% | 2025-04-07 | 1.27 | 668 | 49% | +20.5% | -0.4% | 14% | 1% | 128 / 174 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 12%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +31.4% | -30.4% | 2025-04-07 | 1.26 | 695 | 49% | +16.4% | -0.4% | 12% | 1% | 115 / 161 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 8%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +31.7% | -30.4% | 2025-04-07 | 1.27 | 698 | 49% | +15.8% | -0.7% | 11% | 1% | 102 / 151 | 15.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane) | monthly EW | storm | +27.8% | -31.8% | 2026-03-30 | 1.14 | 486 | 49% | +18.0% | -0.7% | 13% | 2% | 126 / 177 | 12.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.5% | -29.8% | 2011-10-03 | 0.98 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.2% | -29.6% | 2011-10-03 | 1.05 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.7% | -29.8% | 2011-10-03 | 0.96 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.7% | -29.2% | 2026-11-05 | 1.04 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.1% | -31.8% | 2023-10-26 | 1.25 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.4% | -31.1% | 2025-04-07 | 1.18 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.3% | -31.1% | 2025-04-07 | 1.17 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.8% | -31.1% | 2025-04-07 | 1.11 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.8% | -31.1% | 2025-04-07 | 1.14 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.2% | -32.0% | 2020-04-03 | 1.17 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.9% | -31.2% | 2025-04-21 | 1.16 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.3% | -32.6% | 2025-04-21 | 1.18 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.8% | -33.1% | 2020-04-03 | 1.18 | 549 | 49% | +17.2% | -0.6% | 14% | 2% | 125 / 174 | 13.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.2% | -31.1% | 2025-04-07 | 1.14 | 560 | 50% | +16.8% | +0.1% | 12% | 2% | 108 / 164 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.6% | -31.8% | 2025-04-21 | 1.18 | 560 | 50% | +16.8% | +0.1% | 12% | 2% | 108 / 164 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.3% | -32.6% | 2025-04-21 | 1.19 | 560 | 50% | +16.8% | +0.1% | 12% | 2% | 108 / 164 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.3% | -32.8% | 2025-04-21 | 1.19 | 560 | 50% | +16.8% | +0.1% | 12% | 2% | 108 / 164 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.7% | -31.1% | 2025-04-07 | 1.15 | 505 | 48% | +17.8% | -1.2% | 14% | 2% | 131 / 182 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.2% | -31.1% | 2025-04-07 | 1.25 | 505 | 48% | +17.8% | -1.2% | 14% | 2% | 131 / 182 | 13.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.3% | -31.1% | 2025-04-07 | 1.24 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.6% | -31.8% | 2023-10-26 | 1.15 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +35.4% | -33.1% | 2023-10-26 | 1.20 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.5% | -31.1% | 2025-04-07 | 1.11 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.9% | -31.8% | 2023-10-26 | 1.12 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.3% | -31.8% | 2023-10-26 | 1.17 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +32.0% | -31.8% | 2023-10-26 | 1.17 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.5% | -31.8% | 2023-10-26 | 1.27 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +41.5% | -33.1% | 2023-10-26 | 1.32 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.0% | -31.1% | 2025-04-07 | 1.22 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.8% | -31.8% | 2023-10-26 | 1.24 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.3% | -31.8% | 2023-10-26 | 1.28 | 489 | 49% | +17.9% | -0.4% | 14% | 2% | 131 / 182 | 13.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.1% | -34.4% | 2026-11-20 | 1.13 | 581 | 47% | +17.0% | -1.7% | 13% | 3% | 132 / 181 | 15.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.5% | -32.7% | 2026-11-20 | 1.14 | 581 | 47% | +17.0% | -1.7% | 13% | 3% | 132 / 181 | 15.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -34.8% | 2025-04-08 | 1.12 | 592 | 47% | +14.7% | -1.5% | 12% | 1% | 123 / 167 | 14.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +27.6% | -45.1% | 2009-07-08 | 1.03 | 581 | 47% | +17.0% | -1.7% | 13% | 3% | 132 / 181 | 15.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.5% | -32.7% | 2026-11-20 | 1.26 | 581 | 47% | +17.0% | -1.7% | 13% | 3% | 132 / 181 | 15.5 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -36.2% | 2026-11-23 | 1.03 | 485 | 47% | +14.5% | -0.9% | 11% | 1% | 120 / 165 | 11.8 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -34.1% | 2025-04-11 | 1.03 | 485 | 47% | +14.5% | -0.9% | 11% | 1% | 120 / 165 | 11.8 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -35.4% | 2025-04-11 | 1.05 | 455 | 50% | +14.4% | -0.2% | 12% | 1% | 119 / 163 | 11.0 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.6% | -33.1% | 2026-11-20 | 1.14 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.7% | -31.7% | 2026-11-20 | 1.14 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -33.0% | 2025-04-08 | 1.15 | 529 | 49% | +18.0% | -0.4% | 13% | 1% | 123 / 185 | 14.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.0% | -29.2% | 2026-11-20 | 1.10 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -33.0% | 2019-10-02 | 0.98 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.1% | -29.4% | 2008-10-27 | 1.06 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.3% | -51.9% | 2008-10-27 | 1.02 | 521 | 49% | +20.2% | -0.4% | 14% | 2% | 151 / 201 | 15.5 | 25 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +51.1% | +23.5% |
| 2010 | +53.5% | +12.8% |
| 2011 | +8.9% | -0.0% |
| 2012 | +6.1% | +13.4% |
| 2013 | +55.7% | +29.6% |
| 2014 | +18.0% | +11.4% |
| 2015 | +14.9% | -0.7% |
| 2016 | +12.4% | +9.5% |
| 2017 | +65.0% | +19.4% |
| 2018 | +21.3% | -6.2% |
| 2019 | +44.6% | +28.9% |
| 2020 | +92.8% | +16.3% |
| 2021 | +27.9% | +26.9% |
| 2022 | -15.4% | -19.4% |
| 2023 | +43.0% | +24.2% |
| 2024 | +40.8% | +23.3% |
| 2025 | +22.4% | +16.4% |
| 2026 | +18.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -5.8% | -38.5% |
| 2009 | +39.6% | +23.5% |
| 2010 | +51.5% | +12.8% |
| 2011 | +15.0% | -0.0% |
| 2012 | +12.6% | +13.4% |
| 2013 | +55.8% | +29.6% |
| 2014 | +22.8% | +11.4% |
| 2015 | +14.8% | -0.7% |
| 2016 | +5.8% | +9.5% |
| 2017 | +56.3% | +19.4% |
| 2018 | +20.6% | -6.2% |
| 2019 | +46.5% | +28.9% |
| 2020 | +81.3% | +16.3% |
| 2021 | +28.4% | +26.9% |
| 2022 | -15.3% | -19.4% |
| 2023 | +47.6% | +24.2% |
| 2024 | +53.0% | +23.3% |
| 2025 | +23.9% | +16.4% |
| 2026 | +13.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +50.1% | +23.5% |
| 2010 | +53.5% | +12.8% |
| 2011 | +10.1% | -0.0% |
| 2012 | +6.1% | +13.4% |
| 2013 | +56.0% | +29.6% |
| 2014 | +26.2% | +11.4% |
| 2015 | +13.7% | -0.7% |
| 2016 | +11.8% | +9.5% |
| 2017 | +67.0% | +19.4% |
| 2018 | +21.7% | -6.2% |
| 2019 | +43.1% | +28.9% |
| 2020 | +100.5% | +16.3% |
| 2021 | +30.9% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +42.5% | +24.2% |
| 2024 | +40.1% | +23.3% |
| 2025 | +20.7% | +16.4% |
| 2026 | +20.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +32.1% | +54.2% | +112.5% | +46.6% | +68.5% |  | +62.8% |
| G15.Q75.G67 | daily | monthly EW | storm | +32.9% | +56.2% | +109.5% | +47.7% | +64.4% |  | +62.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +36.1% | +54.2% | +127.2% | +47.7% | +58.5% |  | +64.7% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +36.6% | +55.7% | +119.7% | +47.3% | +52.7% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +38.1% | +55.3% | +128.6% | +43.6% | +60.4% |  | +65.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +38.7% | +56.8% | +120.4% | +44.2% | +55.0% |  | +63.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +38.7% | +63.6% | +120.0% | +41.5% | +48.9% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +38.7% | +62.4% | +119.3% | +41.5% | +46.4% |  | +61.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +27.8% | +55.9% | +112.4% | +43.2% | +42.6% |  | +56.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +32.1% | +49.2% | +122.8% | +48.7% | +50.9% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +32.1% | +53.5% | +123.4% | +48.7% | +51.2% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +32.1% | +55.0% | +118.2% | +48.7% | +51.1% |  | +61.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +31.2% | +49.3% | +115.4% | +40.1% | +56.7% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.8% | +37.4% | +93.0% | +39.0% | +38.4% |  | +48.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +32.9% | +19.9% | +68.4% | +33.9% | +22.3% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.7% | +42.1% | +104.9% | +37.2% | +42.8% |  | +52.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +39.3% | +67.2% | +147.6% | +52.6% | +64.7% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +37.9% | +25.7% | +72.2% | +35.8% | +27.2% |  | +39.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +41.1% | +33.2% | +91.2% | +44.4% | +22.8% |  | +46.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +41.4% | +25.7% | +65.2% | +32.6% | +27.2% |  | +38.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +38.7% | +30.7% | +86.6% | +34.8% | +12.8% |  | +40.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +87.6% | +94.1% | +192.6% | +53.6% | +106.0% |  | +106.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +74.5% | +67.5% | +128.1% | +35.6% | +71.1% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.2% | +69.3% | +128.1% | +40.7% | +55.6% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +38.7% | +48.3% | +104.2% | +44.2% | +47.8% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +38.7% | +51.2% | +126.4% | +44.2% | +53.8% |  | +62.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +38.7% | +63.3% | +146.5% | +44.2% | +83.7% |  | +75.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +38.7% | +54.5% | +150.2% | +44.2% | +59.6% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +38.7% | +66.7% | +171.9% | +44.2% | +90.4% |  | +82.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +38.7% | +67.4% | +149.7% | +44.2% | +94.3% |  | +78.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +38.7% | +75.5% | +125.1% | +44.2% | +42.1% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +38.7% | +102.8% | +144.6% | +44.2% | +61.1% |  | +78.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +38.7% | +107.2% | +164.8% | +44.2% | +61.1% |  | +83.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +38.7% | +107.1% | +148.0% | +44.2% | +71.1% |  | +81.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +60.3% | +56.8% | +120.4% | +48.5% | +55.0% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +60.3% | +94.1% | +192.6% | +48.5% | +106.0% |  | +100.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +38.7% | +94.1% | +192.6% | +44.2% | +106.0% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +87.6% | +56.8% | +120.4% | +53.6% | +55.0% |  | +74.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +87.6% | +56.8% | +120.4% | +95.0% | +55.0% |  | +83.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +31.4% | +56.8% | +120.4% | +43.4% | +55.0% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +87.6% | +56.8% | +120.4% | +53.6% | +55.0% |  | +74.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +87.6% | +56.8% | +120.4% | +91.2% | +55.0% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +85.9% | +56.8% | +120.4% | +63.9% | +55.0% |  | +76.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +85.9% | +94.1% | +192.6% | +63.9% | +106.0% |  | +108.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +85.9% | +94.1% | +192.6% | +108.1% | +106.0% |  | +117.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.2% | +94.1% | +192.6% | +48.7% | +106.0% |  | +94.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +85.9% | +94.1% | +192.6% | +63.9% | +106.0% |  | +108.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +85.9% | +94.1% | +192.6% | +104.0% | +106.0% |  | +116.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +30.7% | +51.4% | +125.7% | +47.7% | +69.4% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +31.1% | +52.5% | +118.4% | +49.3% | +66.4% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +31.7% | +62.6% | +145.7% | +57.1% | +76.8% |  | +74.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +65.7% | +88.8% | +188.6% | +88.4% | +121.3% |  | +110.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.4% | +49.8% | +123.8% | +41.6% | +51.9% |  | +60.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.0% | +51.5% | +119.2% | +42.2% | +47.2% |  | +59.6% |
| G15.Q75.G67 | month-end | drift | storm | +29.7% | +56.2% | +118.6% | +48.8% | +73.6% |  | +65.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.6% | +57.0% | +109.6% | +48.8% | +69.7% |  | +63.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.4% | +35.8% | +83.9% | +42.0% | +48.9% |  | +47.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +27.2% | +17.0% | +60.8% | +35.5% | +29.4% |  | +34.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +32.2% | +39.6% | +96.3% | +47.5% | +54.3% |  | +54.0% |
| G15.Q75.G67 | month-end | monthly EW | none | +37.0% | +65.5% | +137.8% | +59.6% | +81.6% |  | +76.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -26.0% | -24.2% | -23.4% | -28.2% | -26.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -26.0% | -24.2% | -23.4% | -28.2% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.5% | -24.2% | -25.4% | -28.1% | -30.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.7% | -24.3% | -26.6% | -27.7% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -28.0% | -24.4% | -25.5% | -28.8% | -32.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -27.6% | -24.3% | -24.2% | -27.8% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.4% | -25.0% | -24.1% | -29.7% | -30.0% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.5% | -20.6% | -22.0% | -26.9% | -25.7% |
| G15.Q75.G67 | storm + trend out | 0.0% | -30.2% | -16.6% | -22.0% | -24.8% | -25.4% |
| G15.Q75.G67 | trend half | -22.2% | -28.8% | -25.5% | -25.3% | -27.1% | -25.7% |
| G15.Q75.G67 | none | -40.1% | -28.1% | -34.2% | -29.9% | -29.6% | -28.4% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.9% | -16.1% | -20.7% | -23.6% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.5% | -18.3% | -22.0% | -26.2% | -26.8% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.6% | -20.9% | -16.1% | -25.3% | -23.6% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -23.6% | -20.6% | -18.7% | -16.7% | -19.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 36; median capture 38%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +23.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 36% | +7747% | +12% | 3% | -69% | -28% | +37% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 38% | +5612% | +649% | 50% | -82% | -19% | +231% | +47% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 30% | +3268% | +155% | 27% | -64% | -17% | +97% | +19% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 25% | +2740% | -39% | -15% | -54% | -18% | +42% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 30% | +1982% | +44% | 12% | -59% | -18% | +45% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 44% | +1826% | +137% | 29% | -51% | -19% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 10 | 65% | +1682% | +318% | 50% | -39% | -23% | +250% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 39% | +1275% | +278% | 51% | -58% | -16% | +88% | +17% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +7% | 3% | -58% | -9% | +23% | +539% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 38% | +1090% | +21% | 8% | -31% | -15% | +54% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 39% | +1061% | +17% | 6% | -31% | -15% | +57% | +15% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 52% | +856% | +94% | 29% | -37% | -21% | +43% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 41%, median share of time held 47%, median round trips 8, median re-buy price vs the previous exit +19.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 38% | +6313% | +566% | 46% | -82% | -19% | +231% | +37% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 32% | +3268% | +132% | 24% | -64% | -17% | +97% | +18% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 35% | +2740% | -19% | -6% | -54% | -18% | +42% | +15% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 7 | 70% | +2223% | +871% | 72% | -47% | -10% | +255% | +11% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 30% | +1982% | +44% | 12% | -59% | -18% | +45% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 11 | 68% | +1682% | +268% | 45% | -39% | -23% | +250% | +18% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 6 | 22% | +1248% | +67% | 20% | -64% | -12% | +55% | +16% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 10 | 60% | +1090% | +191% | 43% | -31% | -15% | +79% | +14% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 10 | 55% | +1061% | +130% | 34% | -31% | -15% | +74% | +16% |
| UTHR | 2008-06-27 → 2026-07-01 | 18.0 | 8 | 24% | +1035% | +142% | 36% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 42%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 7 | 51% | +7870% | +597% | 44% | -63% | -10% | +239% | +21% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 55% | +5612% | +703% | 51% | -82% | -19% | +231% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 44% | +3729% | +909% | 63% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 53% | +3214% | +351% | 43% | -64% | -17% | +158% | +26% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 5 | 19% | +2816% | -20% | -7% | -48% | -12% | +2% | +170% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 34% | +2380% | +307% | 44% | -44% | -5% | +324% | +163% |
| ULTA | 2010-02-26 → 2023-05-31 | 13.3 | 7 | 58% | +2161% | +395% | 51% | -65% | -23% | +401% | +28% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 34% | +1648% | +169% | 35% | -41% | +10% | +61% | +159% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 29% | +1510% | +81% | 21% | -76% | -13% | +36% | +17% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 10 | 67% | +1479% | +338% | 54% | -70% | -8% | +141% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 69% | +1443% | +422% | 60% | -48% | -14% | +178% | +25% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-06-30 | 12.2 | 4 | 33% | +1303% | +49% | 15% | -64% | -12% | +50% | +28% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 33% | +1244% | +45% | 14% | -58% | -24% | +71% | +96% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 41%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 6 | 41% | +7870% | +541% | 42% | -63% | -12% | +239% | +20% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 65% | +7747% | +811% | 51% | -69% | -16% | +196% | +17% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 55% | +5612% | +703% | 51% | -82% | -19% | +231% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 5 | 42% | +3732% | +910% | 63% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 53% | +3214% | +351% | 43% | -64% | -17% | +158% | +26% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 36% | +2740% | -3% | -1% | -54% | -18% | +84% | +13% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 52% | +2082% | +25% | 7% | -60% | -44% | +167% | +40% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 11 | 61% | +1826% | +220% | 39% | -51% | -19% | +111% | +16% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 75% | +1682% | +443% | 59% | -39% | -23% | +401% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 31% | +1594% | +134% | 30% | -38% | +18% | +98% | +623% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 23% | +1510% | +35% | 11% | -76% | -13% | +36% | +17% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 60% | +1479% | +282% | 49% | -70% | -8% | +142% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 55% | +1443% | +338% | 54% | -48% | -14% | +130% | +27% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-01-31 | 11.8 | 5 | 19% | +1305% | +34% | 11% | -64% | -12% | +55% | +45% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 3 | 13% | +1244% | -15% | -6% | -58% | -24% | +23% | +553% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 7 | 70% | +1209% | +272% | 51% | -47% | -8% | +56% | +23% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 2 | 33% | +1156% | +228% | 47% | -44% | -5% | +247% | +283% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 38% | +1090% | +21% | 8% | -31% | -15% | +54% | +15% |
| NOW | 2015-07-29 → 2025-09-30 | 10.2 | 5 | 74% | +1080% | +652% | 82% | -51% | -14% | +609% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 39% | +1061% | +17% | 6% | -31% | -15% | +57% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 38%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +29.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 52% | +5612% | +711% | 52% | -82% | -19% | +231% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 43% | +3268% | +250% | 36% | -64% | -17% | +115% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +127% | 24% | -59% | -18% | +101% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 32% | +2740% | -36% | -13% | -54% | -34% | +42% | +18% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +349% | 46% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 54% | +1826% | +201% | 37% | -51% | -19% | +104% | +12% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 72% | +1682% | +553% | 65% | -39% | -23% | +384% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 27% | +1594% | +153% | 33% | -38% | +18% | +113% | +571% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 63% | +1275% | +425% | 63% | -58% | -16% | +140% | +25% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +348% | 58% | -47% | -10% | +85% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 28% | +1156% | +162% | 38% | -44% | -5% | +71% | +154% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 7 | 65% | +1140% | +449% | 68% | -51% | -14% | +474% | +16% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 38% | +1090% | +21% | 8% | -31% | -15% | +54% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 39% | +1061% | +17% | 6% | -31% | -15% | +57% | +15% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 38%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +30.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 47% | +5612% | +529% | 45% | -82% | -19% | +231% | +72% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 43% | +3268% | +250% | 36% | -64% | -17% | +115% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +127% | 24% | -59% | -18% | +101% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 32% | +2740% | -36% | -13% | -54% | -34% | +42% | +18% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +349% | 46% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 54% | +1826% | +201% | 37% | -51% | -19% | +104% | +12% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 72% | +1682% | +553% | 65% | -39% | -23% | +384% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 27% | +1594% | +153% | 33% | -38% | +18% | +113% | +571% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 59% | +1275% | +337% | 56% | -58% | -16% | +140% | +25% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +348% | 58% | -47% | -10% | +85% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 4 | 25% | +1156% | +76% | 22% | -44% | -7% | +62% | +49% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 7 | 65% | +1140% | +449% | 68% | -51% | -14% | +474% | +16% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 38% | +1090% | +21% | 8% | -31% | -15% | +54% | +15% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 39% | +1061% | +17% | 6% | -31% | -15% | +57% | +15% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 35%, median share of time held 44%, median round trips 6, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 44% | +7747% | +123% | 18% | -69% | -28% | +74% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 46% | +5612% | +539% | 46% | -82% | -19% | +231% | +72% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 34% | +3999% | -17% | -5% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 42% | +3268% | +289% | 39% | -64% | -17% | +139% | +19% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 39% | +2740% | +85% | 18% | -54% | -29% | +251% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| ULTA | 2010-02-26 → 2023-05-31 | 13.3 | 7 | 53% | +2161% | +478% | 56% | -65% | -23% | +384% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| TDG | 2008-01-03 → 2020-03-16 | 12.2 | 6 | 56% | +1601% | +340% | 52% | -49% | -37% | +227% | +22% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 57% | +1479% | +251% | 45% | -70% | -18% | +144% | +19% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 58% | +1275% | +422% | 63% | -58% | -16% | +140% | +27% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 23% | +1250% | +84% | 23% | -58% | -9% | +41% | +37% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 55% | +1178% | +146% | 35% | -48% | -14% | +54% | +32% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 9 | 59% | +1140% | +229% | 47% | -51% | -14% | +104% | +19% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 38% | +1090% | +21% | 8% | -31% | -15% | +54% | +15% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 39% | +1061% | +17% | 6% | -31% | -15% | +57% | +15% |
| URI | 2013-04-11 → 2024-06-17 | 11.2 | 4 | 19% | +1043% | +58% | 19% | -64% | -12% | +61% | +28% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 18, 2009: 25, 2010: 24, 2011: 28, 2012: 35, 2013: 27, 2014: 29, 2015: 39, 2016: 30, 2017: 27, 2018: 30, 2019: 34, 2020: 32, 2021: 44, 2022: 40, 2023: 27, 2024: 41, 2025: 47, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2008-11-30 | 2025-08-31 | 86 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-30 | 2021-08-31 | 83 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| BKNG | 2008-11-30 | 2025-09-30 | 81 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CPRT | 2008-11-30 | 2024-10-31 | 70 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| FTNT | 2012-02-29 | 2023-03-31 | 69 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-30 | 2026-05-31 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2008-11-30 | 2022-10-31 | 66 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| REGN | 2011-07-31 | 2023-10-31 | 62 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| ULTA | 2010-05-31 | 2023-04-30 | 62 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| AVGO | 2015-06-30 | 2026-12-31 | 60 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| ISRG | 2008-11-30 | 2025-09-30 | 51 | 2008, 2009, 2010, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| HEI | 2011-08-31 | 2023-09-29 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ADBE | 2017-01-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| GILD | 2008-11-30 | 2015-12-31 | 46 | 2008, 2009, 2013, 2014, 2015 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ODFL | 2012-01-31 | 2023-12-31 | 44 | 2012, 2013, 2014, 2015, 2022, 2023 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-08-30 | 43 | 2008, 2009, 2014, 2015, 2019 |
| MA | 2009-04-30 | 2020-11-30 | 42 | 2009, 2012, 2013, 2019, 2020 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 40 | 2014, 2015, 2017, 2018, 2021 |
| MNST | 2011-10-31 | 2026-12-31 | 40 | 2011, 2012, 2013, 2015, 2016, 2026 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| KLAC | 2020-05-31 | 2023-03-31 | 35 | 2020, 2021, 2022, 2023 |
| UTHR | 2008-11-30 | 2016-03-31 | 35 | 2008, 2009, 2010, 2014, 2015, 2016 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| TSCO | 2011-07-31 | 2023-07-31 | 34 | 2011, 2012, 2013, 2021, 2022, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 13, 2009: 17, 2010: 13, 2011: 17, 2012: 20, 2013: 17, 2014: 21, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 24, 2020: 20, 2021: 31, 2022: 26, 2023: 12, 2024: 26, 2025: 36, 2026: 29. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-08-31 | 83 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| MELI | 2010-08-31 | 2024-11-29 | 71 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| BKNG | 2008-11-30 | 2025-03-31 | 71 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ULTA | 2010-05-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| CPRT | 2009-02-27 | 2020-10-30 | 48 | 2009, 2017, 2018, 2019, 2020 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-08-31 | 45 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| MPWR | 2015-11-30 | 2022-10-31 | 42 | 2015, 2016, 2017, 2021, 2022 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| ISRG | 2008-11-30 | 2025-09-30 | 39 | 2008, 2009, 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| ILMN | 2008-11-30 | 2019-06-30 | 37 | 2008, 2009, 2014, 2015, 2019 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| UTHR | 2008-11-30 | 2016-02-29 | 34 | 2008, 2009, 2010, 2014, 2015, 2016 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ODFL | 2012-09-30 | 2023-05-31 | 32 | 2012, 2013, 2014, 2015, 2022, 2023 |
| CMG | 2010-09-30 | 2015-05-31 | 31 | 2010, 2011, 2012, 2014, 2015 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 27 | 2015, 2017, 2018, 2021 |
| ADBE | 2018-07-31 | 2021-07-30 | 27 | 2018, 2019, 2020, 2021 |
| MTZ | 2009-12-31 | 2026-11-30 | 27 | 2009, 2010, 2012, 2013, 2014, 2018, 2026 |
| APO | 2013-11-29 | 2025-01-31 | 25 | 2013, 2014, 2023, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 14, 2010: 13, 2011: 17, 2012: 15, 2013: 14, 2014: 19, 2015: 20, 2016: 16, 2017: 17, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| BKNG | 2008-11-30 | 2024-06-30 | 52 | 2008, 2009, 2010, 2011, 2012, 2014, 2024 |
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| ULTA | 2010-05-31 | 2017-06-30 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-11-30 | 50 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| CPRT | 2009-02-27 | 2020-10-30 | 35 | 2009, 2017, 2018, 2019, 2020 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AAPL | 2008-11-30 | 2015-10-30 | 30 | 2008, 2010, 2011, 2012, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| CMG | 2010-09-30 | 2012-08-31 | 24 | 2010, 2011, 2012 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2015-05-31 | 22 | 2008, 2009, 2010, 2014, 2015 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| WAB | 2008-11-30 | 2013-11-29 | 21 | 2008, 2009, 2012, 2013 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 19 | 2013, 2014, 2023, 2024 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 14, 2010: 13, 2011: 17, 2012: 15, 2013: 14, 2014: 19, 2015: 20, 2016: 16, 2017: 17, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| BKNG | 2008-11-30 | 2024-06-30 | 52 | 2008, 2009, 2010, 2011, 2012, 2014, 2024 |
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| ULTA | 2010-05-31 | 2017-06-30 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-11-30 | 50 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| CPRT | 2009-02-27 | 2020-10-30 | 35 | 2009, 2017, 2018, 2019, 2020 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AAPL | 2008-11-30 | 2015-10-30 | 30 | 2008, 2010, 2011, 2012, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| CMG | 2010-09-30 | 2012-08-31 | 24 | 2010, 2011, 2012 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2015-05-31 | 22 | 2008, 2009, 2010, 2014, 2015 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| WAB | 2008-11-30 | 2013-11-29 | 21 | 2008, 2009, 2012, 2013 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 19 | 2013, 2014, 2023, 2024 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 20, 2010: 19, 2011: 18, 2012: 18, 2013: 20, 2014: 18, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 18, 2021: 19, 2022: 23, 2023: 24, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-05-31 | 2023-04-30 | 53 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2014-05-30 | 44 | 2008, 2009, 2010, 2011, 2012, 2014 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 37 | 2011, 2012, 2013, 2014, 2015, 2023 |
| AMZN | 2009-01-30 | 2018-09-30 | 36 | 2009, 2010, 2011, 2016, 2017, 2018 |
| TDG | 2008-12-31 | 2024-02-29 | 35 | 2008, 2009, 2010, 2012, 2013, 2019, 2020, 2024 |
| MELI | 2010-08-31 | 2021-01-31 | 34 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 31 | 2015, 2016, 2022, 2023, 2024 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| GILD | 2008-11-30 | 2014-10-31 | 28 | 2008, 2009, 2013, 2014 |
| AVGO | 2015-06-30 | 2025-11-30 | 26 | 2015, 2016, 2017, 2024, 2025 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| MNST | 2011-10-31 | 2016-04-29 | 24 | 2011, 2012, 2015, 2016 |
| TEAM | 2018-06-29 | 2020-05-31 | 24 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CMG | 2010-10-31 | 2012-06-29 | 20 | 2010, 2011, 2012 |
| TSCO | 2011-07-31 | 2023-02-28 | 19 | 2011, 2012, 2013, 2023 |
| FTNT | 2012-02-29 | 2022-10-31 | 19 | 2012, 2015, 2019, 2022 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| VRT | 2024-04-30 | 2026-11-30 | 19 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 18 | 2008, 2010, 2011, 2012 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| HEI | 2011-08-31 | 2023-09-29 | 18 | 2011, 2017, 2018, 2019, 2023 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| FFIV | 2010-02-28 | 2011-06-30 | 17 | 2010, 2011 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| BX | 2013-12-31 | 2022-10-31 | 16 | 2013, 2014, 2022 |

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
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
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
| NVDA | 2016 | 2007-12-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-05-31 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-03-31 | 2014-03-31 | +3425% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-08-31 | 2008-08-31 | +2407% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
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
| ORLY | 2015 | 2009-07-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 531; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
