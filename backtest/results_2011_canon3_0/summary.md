# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 02:32 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1768 tickers with prices · 530 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5887 | +0.6% | +2.2% | +4.8% | +10.3% | 55% | +23.6% | +2.2% |
| 2 | 6061 | +0.4% | +1.0% | +1.9% | +4.5% | 54% | +17.7% | -3.7% |
| 3 | 6166 | +0.3% | +0.9% | +1.9% | +4.4% | 52% | +17.7% | -3.8% |
| 4 | 6166 | +0.4% | +1.4% | +2.8% | +6.5% | 56% | +19.8% | -1.7% |
| 5 | 6146 | +0.6% | +1.6% | +2.9% | +6.4% | 56% | +19.7% | -1.8% |
| 6 | 6094 | +0.7% | +1.9% | +4.1% | +8.7% | 58% | +22.1% | +0.5% |
| 7 | 6089 | +0.6% | +2.0% | +4.3% | +9.1% | 58% | +22.5% | +0.9% |
| 8 | 6093 | +0.8% | +2.6% | +4.9% | +9.0% | 55% | +22.4% | +0.8% |
| 9 | 5990 | +0.7% | +1.8% | +4.5% | +9.7% | 57% | +23.0% | +1.5% |
| 10 | 5796 | +1.0% | +3.3% | +6.6% | +13.7% | 58% | +27.0% | +5.6% |

Top decile minus bottom decile, 12M excess return: **+3.4 pp**; rank correlation of decile vs 12M excess: **0.53**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 55965 | 14.8% | 3.4% | 4.1% |
| Score decile 10 | 5355 | 23.0% | 5.7% | 6.9% |
| Score decile 1 | 5457 | 16.8% | 4.8% | 5.1% |
| Score top quintile ∩ buy state | 4533 | 19.5% | 4.9% | 6.0% |
| Score top decile ∩ buy state | 2350 | 21.1% | 5.7% | 7.3% |
| Financials lane top decile ∩ buy state | 281 | 10.7% | 1.4% | 3.9% |
| Current gates proxy | 7023 | 18.2% | 5.4% | 8.6% |
| Inflection (buy state + accelerating growth) | 7847 | 16.8% | 4.5% | 4.9% |
| Score top quintile ∩ buy state OR Inflection | 9753 | 16.8% | 4.2% | 4.8% |
| Buy state, any score (all tickers) | 68564 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.8% / 64% (n=2827)
- 2020–22: +2.6% / 47% (n=1198)
- 2023–26: +17.2% / 57% (n=1330)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 99013 | +0.4% / +0.0% | 50% | +1.2% / +0.1% | 50% | +5.8% / -0.5% | 49% | +0.0% | +0.2% |
| Caution | 48181 | +0.2% / -0.0% | 50% | +0.5% / -0.4% | 49% | +2.8% / -1.9% | 47% | -0.1% | -1.7% |
| Ignition | 43 | +1.7% / +0.3% | 53% | +5.9% / +1.7% | 53% | +15.3% / -0.1% | 50% | +1.3% | +11.2% |
| Pullback-buy | 679 | +0.3% / -1.1% | 46% | +2.9% / +0.1% | 51% | +11.5% / -1.3% | 50% | +0.2% | +6.9% |
| Breakout | 9752 | +0.4% / -0.1% | 49% | +1.1% / -0.5% | 49% | +6.2% / -0.5% | 49% | +0.1% | +2.8% |
| Confirmed trend | 63718 | +0.4% / -0.1% | 50% | +1.2% / -0.2% | 49% | +5.7% / -0.4% | 49% | +0.2% | +2.0% |
| Base | 68635 | +0.1% / -0.2% | 49% | +0.4% / -0.4% | 48% | +2.2% / -1.5% | 47% | -0.2% | -1.4% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2954 | +1.0% | +3.1% | +13.6% | 59% |
| Caution | 1832 | +0.9% | +2.8% | +11.8% | 58% |
| Breakout | 603 | +0.7% | +0.7% | +10.2% | 54% |
| Confirmed trend | 4155 | +0.8% | +2.5% | +11.8% | 58% |
| Base | 2264 | +0.8% | +2.0% | +9.2% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +16.5% | +25.6% | 0.71 | -24.4% | 47% | 2 |
| Financials lane: top quintile ∩ Buy state | +14.6% | +24.7% | 0.66 | -37.0% | 57% | 3 |
| Score top decile | +25.7% | +19.8% | 1.27 | -32.4% | 67% | 32 |
| Score top quintile ∩ Buy state | +22.8% | +19.5% | 1.16 | -29.6% | 62% | 26 |
| Score top decile ∩ Buy state | +24.0% | +21.0% | 1.14 | -26.9% | 65% | 14 |
| Score top decile ∩ Confirmed trend | +25.4% | +22.2% | 1.14 | -28.1% | 66% | 12 |
| Buy state only (all tickers) | +17.7% | +13.9% | 1.25 | -23.3% | 70% | 410 |
| Inflection (buy state + accelerating growth) | +22.6% | +17.5% | 1.26 | -26.6% | 63% | 46 |
| Score top quintile ∩ Buy state OR Inflection | +22.0% | +17.0% | 1.26 | -25.9% | 62% | 57 |
| Current gates proxy (beat≥2Q, rev≥20%) | +29.2% | +19.6% | 1.41 | -22.5% | 67% | 44 |
| 12-1 momentum top decile (all) | +26.5% | +18.3% | 1.39 | -23.5% | 71% | 160 |
| Scored universe (equal weight) | +20.7% | +15.6% | 1.30 | -25.0% | 68% | 334 |
| All tickers (equal weight) | +16.5% | +14.7% | 1.12 | -26.2% | 67% | 1601 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.0% | +20.7% | 1.11 | -27.0% | 61% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.9% | +22.0% | 1.09 | -31.1% | 62% | 12 |
| Score top decile + NDX storm-warning regime | +24.9% | +18.6% | 1.30 | -20.6% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.3% | +16.8% | 1.29 | -21.9% | 61% | 46 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.1% | +14.1% | 1.38 | -18.4% | 64% | 334 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.4% | +20.8% | 1.12 | -24.7% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.4% | +21.9% | 1.11 | -28.1% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.6% | +18.7% | 1.32 | -19.2% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.3% | +16.9% | 1.28 | -20.6% | 61% | 46 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.2% | +14.4% | 1.36 | -22.9% | 65% | 334 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2499** across 1193 tickers (523 episodes in names with fundamentals). Median gain 180%, median length 499 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2499 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 523 | 93% | **75%** | 43% | 45% |
| Score top quintile | with fundamentals | 523 | 54% | **42%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 523 | 47% | **32%** | 18% | 35% |
| Current gates proxy | with fundamentals | 523 | 52% | **35%** | 25% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 523 | 81% | **58%** | 32% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 523 | 84% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2446): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 26 | 35% | 65% | 65% | 88% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 27 | 44% | 81% | 85% | 89% |
| 2017 | 22 | 59% | 77% | 91% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 29 | 55% | 79% | 90% | 93% |
| 2020 | 165 | 14% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 42 | 36% | 74% | 74% | 81% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
| 2025 | 62 | 18% | 48% | 50% | 77% |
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
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-08-30 | 30% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2024-09-30 | 12% | 2023-01-31 | 51% | yes | -37% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.7% | -44.0% | 2026-11-23 | 1.09 | 890 | 37% | +8.2% | -2.8% | 7% | 0% | 55 / 97 | 15.8 | 26 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.7% | -43.6% | 2026-11-23 | 1.08 | 890 | 37% | +8.2% | -2.8% | 7% | 0% | 55 / 97 | 15.8 | 26 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -37.5% | 2026-11-23 | 1.10 | 782 | 39% | +9.0% | -2.4% | 8% | 0% | 72 / 106 | 15.1 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.1% | -36.4% | 2026-11-20 | 1.16 | 528 | 44% | +13.6% | -2.2% | 12% | 1% | 100 / 145 | 14.0 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -34.2% | 2025-04-21 | 1.15 | 528 | 44% | +13.6% | -2.2% | 12% | 1% | 100 / 145 | 14.0 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -38.4% | 2025-04-21 | 1.13 | 475 | 45% | +12.0% | -2.2% | 12% | 0% | 102 / 145 | 12.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.0% | -32.1% | 2026-11-20 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.1% | -30.2% | 2026-11-20 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.2% | -31.2% | 2025-04-07 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -32.6% | 2025-04-08 | 1.12 | 407 | 48% | +14.1% | -1.2% | 13% | 0% | 122 / 166 | 12.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +28.2% | -29.2% | 2025-04-07 | 1.18 | 522 | 48% | +16.5% | -1.0% | 13% | 2% | 133 / 179 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.9% | -29.2% | 2025-04-07 | 1.17 | 530 | 48% | +16.5% | -0.8% | 13% | 2% | 132 / 179 | 17.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -30.9% | 2026-11-20 | 1.08 | 425 | 52% | +27.9% | +1.3% | 17% | 5% | 204 / 324 | 25.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +27.4% | -29.3% | 2026-11-20 | 1.14 | 402 | 50% | +24.9% | +0.0% | 17% | 4% | 170 / 283 | 20.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +28.7% | -32.4% | 2026-11-20 | 1.13 | 422 | 50% | +21.2% | +0.2% | 16% | 3% | 150 / 218 | 16.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +28.9% | -30.9% | 2026-11-20 | 1.14 | 428 | 50% | +20.7% | +0.1% | 15% | 3% | 148 / 210 | 16.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.8% | -31.8% | 2026-11-20 | 1.11 | 458 | 49% | +18.5% | -0.3% | 14% | 3% | 150 / 204 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.9% | -27.7% | 2025-04-07 | 1.14 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.4% | -34.3% | 2019-10-08 | 1.04 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.3% | -28.3% | 2018-12-24 | 1.19 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.9% | -34.8% | 2020-03-20 | 1.22 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.0% | -51.9% | 2026-11-20 | 0.93 | 450 | 51% | +10.7% | +1.3% | 10% | 2% | 91 / 142 | 11.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +28.0% | -29.6% | 2026-11-20 | 1.13 | 439 | 49% | +13.8% | -0.6% | 13% | 2% | 114 / 164 | 13.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +28.1% | -34.4% | 2020-03-12 | 1.10 | 361 | 46% | +15.8% | -2.2% | 12% | 2% | 113 / 166 | 10.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +29.0% | -36.9% | 2026-03-30 | 1.15 | 411 | 49% | +16.4% | -0.3% | 13% | 2% | 127 / 176 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +30.5% | -30.4% | 2025-04-07 | 1.20 | 388 | 49% | +17.9% | -0.5% | 13% | 1% | 130 / 178 | 12.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +28.6% | -30.5% | 2025-04-07 | 1.14 | 350 | 48% | +17.6% | -1.2% | 13% | 1% | 126 / 177 | 11.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +29.8% | -32.4% | 2026-12-14 | 1.17 | 339 | 51% | +19.2% | +0.3% | 13% | 1% | 135 / 180 | 11.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm | +33.2% | -34.8% | 2026-11-20 | 1.27 | 579 | 49% | +20.9% | -0.4% | 15% | 2% | 133 / 178 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day | monthly EW | storm | +34.9% | -32.3% | 2026-11-20 | 1.33 | 563 | 51% | +19.9% | +0.6% | 15% | 1% | 132 / 177 | 18.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +34.9% | -29.2% | 2025-04-07 | 1.33 | 591 | 50% | +16.8% | -0.1% | 13% | 1% | 119 / 162 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA | monthly EW | storm | +33.3% | -29.2% | 2025-04-07 | 1.29 | 595 | 50% | +15.8% | -0.1% | 12% | 1% | 114 / 159 | 17.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high | monthly EW | storm | +34.6% | -29.2% | 2025-04-07 | 1.33 | 575 | 50% | +17.3% | +0.1% | 13% | 1% | 124 / 169 | 17.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold | monthly EW | storm | +33.0% | -29.2% | 2025-04-07 | 1.28 | 596 | 50% | +15.5% | +0.1% | 12% | 1% | 114 / 158 | 17.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane) | monthly EW | storm | +30.3% | -31.7% | 2026-03-30 | 1.18 | 428 | 49% | +17.0% | -0.7% | 13% | 2% | 126 / 172 | 13.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10%: block + leash (50-day), branded exempt | monthly EW | storm | +35.3% | -29.2% | 2025-04-07 | 1.34 | 588 | 50% | +18.0% | -0.2% | 13% | 1% | 121 / 162 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +35.2% | -29.9% | 2025-04-07 | 1.34 | 579 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 172 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse on every market fall | monthly EW | storm | +35.2% | -29.9% | 2025-04-07 | 1.34 | 579 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 172 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB without excuse | monthly EW | storm | +35.1% | -29.9% | 2025-04-07 | 1.33 | 582 | 51% | +20.1% | +0.3% | 15% | 1% | 126 / 171 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 8% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +36.5% | -29.2% | 2025-04-07 | 1.38 | 577 | 52% | +21.3% | +1.4% | 15% | 1% | 126 / 169 | 17.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 12% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +35.3% | -29.9% | 2025-04-07 | 1.34 | 569 | 51% | +21.9% | +0.3% | 15% | 1% | 132 / 176 | 18.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block only | monthly EW | storm | +34.3% | -31.5% | 2026-11-20 | 1.30 | 559 | 51% | +21.7% | +0.5% | 15% | 2% | 138 / 182 | 18.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10%: block + leash after 10 sessions, branded exempt | monthly EW | storm | +35.6% | -29.2% | 2026-11-20 | 1.35 | 559 | 50% | +21.5% | -0.1% | 15% | 1% | 132 / 178 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm | +34.4% | -29.2% | 2025-04-07 | 1.32 | 580 | 51% | +18.4% | +0.2% | 14% | 1% | 125 / 168 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm [executed one close later] | +34.8% | -30.3% | 2025-04-07 | 1.33 | 580 | 50% | +18.2% | +0.1% | 14% | 1% | 125 / 168 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.6% | -29.2% | 2025-04-07 | 1.32 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.1% | -30.3% | 2025-04-07 | 1.34 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 2-session grace before a crash is confirmed | monthly EW | storm | +34.7% | -29.2% | 2025-04-07 | 1.33 | 578 | 51% | +19.6% | +0.2% | 14% | 1% | 126 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 12%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.6% | -29.2% | 2025-04-07 | 1.32 | 586 | 50% | +18.4% | +0.1% | 13% | 1% | 123 / 163 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 15%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.2% | -29.2% | 2025-04-07 | 1.34 | 588 | 50% | +17.8% | -0.2% | 13% | 1% | 120 / 162 | 17.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only | monthly EW | storm | +34.9% | -29.9% | 2025-04-07 | 1.33 | 581 | 51% | +19.9% | +0.3% | 15% | 1% | 126 / 171 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm | +35.1% | -29.9% | 2025-04-07 | 1.34 | 579 | 51% | +21.0% | +0.3% | 15% | 1% | 127 / 171 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm [executed one close later] | +35.7% | -31.1% | 2025-04-07 | 1.35 | 579 | 51% | +21.0% | +0.7% | 14% | 1% | 127 / 171 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 8% only | monthly EW | storm | +35.0% | -29.9% | 2025-04-07 | 1.33 | 580 | 51% | +20.9% | +0.3% | 15% | 1% | 126 / 171 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; PCB excuse on exogenous falls | monthly EW | storm | +34.7% | -29.2% | 2025-04-07 | 1.33 | 578 | 51% | +19.6% | +0.2% | 14% | 1% | 126 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +23.4% | -27.6% | 2026-11-05 | 1.04 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.9% | -29.5% | 2026-03-30 | 1.10 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +23.5% | -27.8% | 2022-08-26 | 1.04 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.2% | -29.2% | 2026-11-05 | 1.07 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.7% | -32.6% | 2023-10-26 | 1.25 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.2% | -30.2% | 2026-11-20 | 1.16 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.8% | -30.2% | 2026-11-20 | 1.16 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +28.6% | -30.2% | 2026-11-20 | 1.14 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.6% | -30.2% | 2026-11-20 | 1.16 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +33.0% | -34.8% | 2020-04-03 | 1.21 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +30.5% | -31.3% | 2025-04-21 | 1.17 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.9% | -34.9% | 2020-04-03 | 1.21 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +33.8% | -35.7% | 2020-04-03 | 1.21 | 494 | 48% | +16.1% | -1.2% | 13% | 2% | 118 / 164 | 14.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +30.2% | -30.2% | 2026-11-20 | 1.17 | 499 | 49% | +16.3% | -0.3% | 12% | 2% | 105 / 157 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +33.8% | -32.2% | 2020-04-03 | 1.23 | 499 | 49% | +16.3% | -0.3% | 12% | 2% | 105 / 157 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +34.3% | -32.4% | 2020-04-03 | 1.23 | 499 | 49% | +16.3% | -0.3% | 12% | 2% | 105 / 157 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +34.7% | -33.2% | 2020-04-03 | 1.24 | 499 | 49% | +16.3% | -0.3% | 12% | 2% | 105 / 157 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +30.3% | -30.2% | 2026-11-20 | 1.15 | 437 | 48% | +17.2% | -1.2% | 13% | 2% | 132 / 177 | 13.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +37.2% | -30.2% | 2026-11-20 | 1.28 | 437 | 48% | +17.2% | -1.2% | 13% | 2% | 132 / 177 | 13.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +37.0% | -30.2% | 2026-11-20 | 1.30 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.8% | -32.6% | 2023-10-26 | 1.12 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.9% | -33.9% | 2023-10-26 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +30.3% | -30.2% | 2026-11-20 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.8% | -32.6% | 2023-10-26 | 1.12 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.7% | -32.6% | 2023-10-26 | 1.17 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.1% | -31.8% | 2023-10-26 | 1.12 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -31.8% | 2023-10-26 | 1.25 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.2% | -32.7% | 2023-10-26 | 1.30 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +37.3% | -30.2% | 2026-11-20 | 1.31 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.9% | -31.8% | 2023-10-26 | 1.25 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.9% | -31.8% | 2023-10-26 | 1.29 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.5% | -30.2% | 2026-11-20 | 1.15 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.0% | -31.8% | 2023-10-26 | 1.19 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.3% | -31.8% | 2023-10-26 | 1.23 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.0% | -31.8% | 2023-10-26 | 1.26 | 428 | 49% | +17.4% | -0.4% | 13% | 2% | 128 / 176 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +41.6% | -29.2% | 2025-04-07 | 1.44 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.7% | -32.5% | 2023-10-26 | 1.45 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +44.2% | -32.6% | 2023-10-26 | 1.44 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +42.3% | -29.9% | 2025-04-07 | 1.45 | 579 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 172 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.3% | -32.2% | 2023-10-26 | 1.46 | 579 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 172 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +41.6% | -31.5% | 2026-11-20 | 1.43 | 556 | 51% | +21.4% | +0.3% | 15% | 2% | 138 / 182 | 18.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.5% | -32.2% | 2023-10-26 | 1.44 | 556 | 51% | +21.4% | +0.3% | 15% | 2% | 138 / 182 | 18.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +40.2% | -34.8% | 2026-11-20 | 1.39 | 579 | 49% | +20.9% | -0.4% | 15% | 2% | 133 / 178 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.0% | -34.8% | 2026-11-20 | 1.39 | 579 | 49% | +20.9% | -0.4% | 15% | 2% | 133 / 178 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +35.5% | -30.4% | 2023-10-26 | 1.31 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +35.7% | -30.5% | 2023-10-26 | 1.31 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +38.8% | -32.5% | 2023-10-26 | 1.36 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +38.8% | -32.6% | 2023-10-26 | 1.36 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +41.6% | -32.5% | 2023-10-26 | 1.41 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +41.4% | -32.6% | 2023-10-26 | 1.40 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.4% | -32.5% | 2023-10-26 | 1.44 | 578 | 51% | +19.5% | +0.2% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.4% | -32.6% | 2023-10-26 | 1.44 | 578 | 50% | +19.1% | +0.1% | 14% | 1% | 125 / 169 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.1% | -32.4% | 2023-10-26 | 1.43 | 580 | 51% | +18.4% | +0.2% | 14% | 1% | 125 / 168 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.9% | -32.5% | 2023-10-26 | 1.45 | 579 | 51% | +21.0% | +0.3% | 15% | 1% | 127 / 171 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -35.4% | 2026-11-20 | 1.13 | 504 | 48% | +16.3% | -1.2% | 12% | 3% | 134 / 178 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.3% | -33.9% | 2026-11-20 | 1.13 | 504 | 48% | +16.3% | -1.2% | 12% | 3% | 134 / 178 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -34.1% | 2025-04-08 | 1.11 | 509 | 47% | +14.4% | -1.2% | 12% | 1% | 125 / 165 | 15.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +32.0% | -33.9% | 2026-11-20 | 1.16 | 504 | 48% | +16.3% | -1.2% | 12% | 3% | 134 / 178 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.0% | -33.9% | 2026-11-20 | 1.26 | 504 | 48% | +16.3% | -1.2% | 12% | 3% | 134 / 178 | 16.4 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.0% | -36.9% | 2026-11-23 | 1.04 | 418 | 47% | +13.6% | -1.6% | 11% | 1% | 119 / 164 | 12.6 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -34.7% | 2026-11-23 | 1.04 | 418 | 47% | +13.6% | -1.6% | 11% | 1% | 119 / 164 | 12.6 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -34.7% | 2026-12-21 | 1.07 | 395 | 49% | +13.8% | -0.4% | 12% | 1% | 119 / 163 | 11.8 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.5% | -34.3% | 2026-11-20 | 1.11 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.5% | -33.2% | 2026-11-20 | 1.10 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -33.0% | 2025-04-08 | 1.09 | 450 | 50% | +17.5% | +0.0% | 12% | 1% | 151 / 185 | 15.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.0% | -30.7% | 2026-11-20 | 1.06 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.2% | -36.2% | 2019-10-02 | 0.94 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.7% | -30.7% | 2026-11-20 | 1.09 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.0% | -34.0% | 2020-03-18 | 1.13 | 444 | 50% | +19.4% | +0.2% | 13% | 2% | 153 / 200 | 16.2 | 26 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +29.1% | -41.6% | 2026-11-23 | 1.13 | 803 | 37% | +8.2% | -2.8% | 7% | 0% | 58 / 97 | 14.2 | 23 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +28.2% | -40.4% | 2026-11-25 | 1.13 | 803 | 37% | +8.2% | -2.8% | 7% | 0% | 58 / 97 | 14.2 | 23 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -40.3% | 2025-04-10 | 1.11 | 707 | 39% | +8.7% | -2.4% | 8% | 0% | 74 / 105 | 13.6 | 23 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.5% | -37.2% | 2026-11-20 | 1.15 | 479 | 43% | +12.6% | -2.5% | 11% | 0% | 100 / 144 | 12.6 | 23 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.1% | -34.8% | 2025-04-21 | 1.17 | 479 | 43% | +12.6% | -2.5% | 11% | 0% | 100 / 144 | 12.6 | 23 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -41.2% | 2025-04-21 | 1.12 | 430 | 44% | +11.7% | -2.5% | 11% | 0% | 100 / 144 | 11.3 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.8% | -33.3% | 2026-11-20 | 1.18 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.4% | -31.1% | 2025-04-08 | 1.20 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.2% | -32.5% | 2025-04-08 | 1.19 | 397 | 49% | +16.4% | -0.3% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -36.8% | 2025-04-08 | 1.15 | 371 | 47% | +13.3% | -1.7% | 12% | 0% | 117 / 163 | 11.1 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.8% | -28.7% | 2025-04-08 | 1.16 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.9% | -37.3% | 2019-10-22 | 1.05 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.3% | -30.9% | 2020-03-20 | 1.18 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.7% | -39.2% | 2020-03-20 | 1.20 | 397 | 49% | +16.5% | -0.5% | 12% | 1% | 123 / 173 | 12.6 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.1% | -31.1% | 2025-04-08 | 1.33 | 546 | 50% | +18.6% | +0.2% | 13% | 1% | 121 / 165 | 16.5 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.1% | -32.5% | 2025-04-08 | 1.33 | 546 | 50% | +18.1% | -0.1% | 13% | 1% | 121 / 165 | 16.5 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.8% | -34.3% | 2023-10-26 | 1.43 | 546 | 50% | +18.6% | +0.2% | 13% | 1% | 121 / 165 | 16.5 | 23 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.6% | -35.6% | 2023-10-26 | 1.40 | 546 | 50% | +18.1% | -0.1% | 13% | 1% | 121 / 165 | 16.5 | 23 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -32.8% | 2025-04-08 | 1.15 | 467 | 49% | +15.5% | -0.8% | 12% | 1% | 133 / 176 | 15.0 | 23 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.5% | -31.2% | 2025-04-08 | 1.17 | 467 | 49% | +15.5% | -0.8% | 12% | 1% | 133 / 176 | 15.0 | 23 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -37.5% | 2025-04-08 | 1.13 | 470 | 48% | +13.3% | -1.2% | 12% | 0% | 122 / 162 | 13.9 | 23 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.8% | -36.4% | 2026-12-14 | 0.97 | 379 | 47% | +11.8% | -2.0% | 11% | 1% | 118 / 160 | 11.1 | 23 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.9% | -34.5% | 2025-04-11 | 0.96 | 379 | 47% | +11.8% | -2.0% | 11% | 1% | 118 / 160 | 11.1 | 23 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -36.9% | 2025-04-11 | 0.98 | 359 | 48% | +11.1% | -0.6% | 11% | 0% | 118 / 156 | 10.3 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +29.2% | -33.7% | 2025-04-08 | 1.12 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -31.8% | 2025-04-08 | 1.13 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -38.9% | 2025-04-11 | 1.08 | 412 | 50% | +15.8% | +0.0% | 12% | 1% | 151 / 183 | 13.8 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -30.1% | 2026-11-05 | 1.09 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -34.0% | 2020-05-28 | 0.99 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.6% | -30.1% | 2026-11-05 | 1.10 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +31.2% | -37.0% | 2020-03-18 | 1.12 | 408 | 50% | +18.7% | +0.3% | 13% | 1% | 153 / 200 | 14.9 | 23 |
| G11.G67 | daily | Caution/Exit | drift | storm | +27.8% | -48.0% | 2026-11-20 | 1.06 | 873 | 36% | +8.2% | -3.2% | 7% | 0% | 49 / 92 | 15.0 | 26 |
| G11.G67 | daily | Caution/Exit | monthly EW | storm | +26.7% | -47.2% | 2026-11-20 | 1.05 | 873 | 36% | +8.2% | -3.2% | 7% | 0% | 49 / 92 | 15.0 | 26 |
| G11.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -43.6% | 2026-11-20 | 1.04 | 750 | 38% | +9.0% | -2.6% | 8% | 0% | 68 / 102 | 14.2 | 26 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.8% | -37.0% | 2026-11-20 | 1.11 | 510 | 43% | +12.8% | -2.6% | 12% | 1% | 96 / 138 | 13.3 | 26 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -35.8% | 2023-02-21 | 1.10 | 510 | 43% | +12.8% | -2.6% | 12% | 1% | 96 / 138 | 13.3 | 26 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -39.2% | 2025-04-21 | 1.02 | 453 | 43% | +11.2% | -2.9% | 11% | 0% | 96 / 138 | 11.9 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.1% | -37.5% | 2026-11-20 | 1.11 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -35.9% | 2026-11-20 | 1.11 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.7% | -36.5% | 2023-05-02 | 1.10 | 417 | 48% | +16.0% | -0.8% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -35.4% | 2023-05-02 | 1.00 | 388 | 45% | +13.1% | -2.6% | 13% | 1% | 118 / 156 | 11.5 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -33.4% | 2023-05-02 | 1.07 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -33.6% | 2019-02-13 | 0.96 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.9% | -37.1% | 2023-05-02 | 1.06 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.7% | -43.1% | 2022-11-23 | 1.08 | 417 | 48% | +16.2% | -1.6% | 13% | 3% | 123 / 166 | 13.2 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.8% | -33.1% | 2025-04-08 | 1.27 | 573 | 50% | +18.6% | -0.4% | 14% | 2% | 120 / 161 | 17.6 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.1% | -34.2% | 2025-04-08 | 1.28 | 573 | 49% | +18.2% | -0.3% | 14% | 2% | 120 / 161 | 17.6 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.5% | -33.4% | 2023-10-26 | 1.38 | 573 | 50% | +18.6% | -0.4% | 14% | 2% | 120 / 161 | 17.6 | 26 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.8% | -34.2% | 2025-04-08 | 1.37 | 573 | 49% | +18.2% | -0.3% | 14% | 2% | 120 / 161 | 17.6 | 26 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -34.4% | 2026-11-20 | 1.13 | 481 | 48% | +16.2% | -1.4% | 13% | 2% | 128 / 173 | 15.4 | 26 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.1% | -32.9% | 2026-11-20 | 1.12 | 481 | 48% | +16.2% | -1.4% | 13% | 2% | 128 / 173 | 15.4 | 26 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -33.7% | 2026-11-20 | 1.09 | 484 | 46% | +14.2% | -2.0% | 12% | 1% | 119 / 159 | 14.3 | 26 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -37.4% | 2026-12-14 | 1.00 | 400 | 48% | +14.2% | -0.9% | 11% | 1% | 118 / 161 | 12.4 | 26 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -34.9% | 2025-04-11 | 0.99 | 400 | 48% | +14.2% | -0.9% | 11% | 1% | 118 / 161 | 12.4 | 26 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -36.1% | 2025-04-11 | 1.01 | 373 | 50% | +14.5% | +0.1% | 12% | 1% | 125 / 160 | 11.5 | 26 |
| G11.G67 | month-end | Caution/Exit | drift | storm | +29.5% | -33.9% | 2026-11-20 | 1.10 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm | +28.5% | -32.6% | 2026-11-20 | 1.10 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| G11.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -31.7% | 2025-04-08 | 1.07 | 421 | 50% | +17.3% | +0.2% | 13% | 1% | 123 / 179 | 13.9 | 26 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -29.8% | 2026-11-05 | 1.06 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.7% | -33.8% | 2019-02-13 | 0.96 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| G11.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.7% | -36.1% | 2022-06-14 | 1.05 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| G11.G67 | month-end | Caution/Exit | monthly EW | none | +29.6% | -41.4% | 2022-06-14 | 1.05 | 414 | 52% | +19.7% | +0.7% | 14% | 2% | 153 / 197 | 15.1 | 26 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +13.0% | +12.9% | +9.4% | +13.4% |
| 2013 | +57.3% | +56.2% | +54.8% | +29.6% |
| 2014 | +17.6% | +14.8% | +17.4% | +11.4% |
| 2015 | +15.1% | +17.7% | +18.8% | -0.7% |
| 2016 | +12.4% | +15.1% | +6.8% | +9.5% |
| 2017 | +65.9% | +62.2% | +74.1% | +19.4% |
| 2018 | +21.3% | +25.8% | +25.3% | -6.2% |
| 2019 | +43.9% | +27.4% | +65.1% | +28.9% |
| 2020 | +89.8% | +45.3% | +99.2% | +16.3% |
| 2021 | +39.4% | +53.0% | +16.7% | +26.9% |
| 2022 | -15.5% | -14.4% | -16.8% | -19.4% |
| 2023 | +44.6% | +60.7% | +45.4% | +24.2% |
| 2024 | +40.7% | +50.1% | +36.5% | +23.3% |
| 2025 | +23.3% | +27.7% | +17.6% | +16.4% |
| 2026 | +18.4% | +43.6% | +10.8% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +9.2% | -0.3% | +6.7% | +13.4% |
| 2013 | +53.8% | +63.1% | +53.3% | +29.6% |
| 2014 | +21.5% | +21.1% | +18.6% | +11.4% |
| 2015 | +14.8% | +13.7% | +14.7% | -0.7% |
| 2016 | +5.8% | +4.0% | +0.9% | +9.5% |
| 2017 | +56.7% | +51.9% | +64.1% | +19.4% |
| 2018 | +16.5% | +22.3% | +20.2% | -6.2% |
| 2019 | +39.2% | +31.8% | +48.5% | +28.9% |
| 2020 | +79.4% | +54.3% | +80.7% | +16.3% |
| 2021 | +29.0% | +35.2% | +29.5% | +26.9% |
| 2022 | -15.7% | -14.5% | -17.2% | -19.4% |
| 2023 | +47.8% | +69.4% | +59.2% | +24.2% |
| 2024 | +52.5% | +51.7% | +46.7% | +23.3% |
| 2025 | +23.9% | +27.1% | +21.3% | +16.4% |
| 2026 | +11.0% | +31.2% | +19.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +13.1% | +13.2% | +9.7% | +13.4% |
| 2013 | +57.4% | +56.9% | +54.8% | +29.6% |
| 2014 | +25.4% | +22.6% | +26.8% | +11.4% |
| 2015 | +13.9% | +16.3% | +18.0% | -0.7% |
| 2016 | +11.8% | +14.4% | +5.9% | +9.5% |
| 2017 | +67.9% | +64.7% | +75.0% | +19.4% |
| 2018 | +21.2% | +25.9% | +26.9% | -6.2% |
| 2019 | +42.4% | +26.6% | +63.9% | +28.9% |
| 2020 | +98.1% | +51.4% | +107.2% | +16.3% |
| 2021 | +41.3% | +55.1% | +17.5% | +26.9% |
| 2022 | -15.7% | -15.0% | -17.1% | -19.4% |
| 2023 | +43.8% | +65.1% | +46.6% | +24.2% |
| 2024 | +39.9% | +46.2% | +36.7% | +23.3% |
| 2025 | +21.6% | +25.4% | +16.9% | +16.4% |
| 2026 | +20.4% | +36.8% | +11.7% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +49.4% | +112.9% | +45.8% | +68.5% |  | +69.1% |
| G15.Q75.G67 | daily | monthly EW | storm | +51.3% | +109.6% | +47.2% | +64.4% |  | +68.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +53.1% | +132.6% | +51.4% | +58.5% |  | +73.9% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +54.3% | +125.2% | +50.1% | +52.7% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +53.9% | +132.1% | +44.9% | +60.5% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +55.4% | +124.0% | +45.8% | +55.0% |  | +70.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.4% | +124.4% | +47.0% | +50.7% |  | +68.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +59.8% | +117.4% | +42.8% | +56.1% |  | +69.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +58.4% | +119.6% | +42.8% | +53.5% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +55.1% | +117.0% | +42.7% | +41.6% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +48.3% | +127.0% | +49.0% | +49.7% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +52.0% | +127.9% | +49.0% | +50.3% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +53.5% | +122.3% | +49.0% | +51.1% |  | +69.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +47.0% | +119.9% | +40.0% | +56.7% |  | +65.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.5% | +97.8% | +40.6% | +38.4% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.4% | +74.0% | +35.4% | +22.3% |  | +37.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +40.8% | +110.0% | +40.8% | +42.8% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +65.0% | +151.7% | +53.5% | +64.7% |  | +83.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.1% | +75.8% | +34.1% | +27.2% |  | +40.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +32.6% | +95.9% | +44.6% | +22.8% |  | +49.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +25.1% | +68.7% | +33.3% | +27.2% |  | +38.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +25.4% | +89.9% | +35.6% | +14.7% |  | +41.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +92.4% | +194.8% | +57.2% | +106.0% |  | +112.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +66.0% | +131.4% | +36.5% | +69.6% |  | +75.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +67.0% | +131.4% | +42.3% | +55.6% |  | +74.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +45.1% | +113.3% | +45.8% | +47.1% |  | +62.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +45.1% | +131.3% | +45.8% | +51.9% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +60.5% | +156.1% | +45.8% | +82.0% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +45.1% | +150.0% | +45.8% | +56.4% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +60.5% | +176.1% | +45.8% | +87.2% |  | +92.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +64.5% | +160.1% | +45.8% | +91.4% |  | +90.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +70.3% | +129.3% | +45.8% | +40.4% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +101.0% | +157.2% | +45.8% | +59.6% |  | +90.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +101.0% | +171.6% | +45.8% | +58.4% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +105.2% | +161.4% | +45.8% | +68.5% |  | +95.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +55.4% | +124.0% | +48.9% | +55.0% |  | +70.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +92.4% | +194.8% | +48.9% | +106.0% |  | +110.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +92.4% | +194.8% | +45.8% | +106.0% |  | +109.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +55.4% | +124.0% | +57.2% | +55.0% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +55.4% | +124.0% | +99.6% | +55.0% |  | +83.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +55.4% | +124.0% | +48.1% | +55.0% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +55.4% | +124.0% | +57.2% | +55.0% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +55.4% | +124.0% | +95.6% | +55.0% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +55.4% | +124.0% | +44.6% | +55.0% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +92.4% | +194.8% | +44.6% | +106.0% |  | +109.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +92.4% | +194.8% | +84.5% | +106.0% |  | +119.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +92.4% | +194.8% | +51.4% | +106.0% |  | +111.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +92.4% | +194.8% | +44.6% | +106.0% |  | +109.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +92.4% | +194.8% | +80.0% | +106.0% |  | +118.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +55.1% | +132.5% | +47.3% | +55.0% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +57.9% | +150.9% | +69.2% | +62.2% |  | +85.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +69.1% | +163.7% | +78.2% | +77.8% |  | +97.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +80.4% | +172.4% | +79.8% | +93.3% |  | +106.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +45.8% | +124.9% | +47.4% | +69.4% |  | +71.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +46.8% | +117.0% | +48.9% | +66.4% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +55.9% | +144.2% | +56.7% | +76.8% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +78.9% | +184.3% | +87.2% | +121.3% |  | +117.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +48.9% | +129.1% | +43.3% | +51.9% |  | +68.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +50.0% | +123.8% | +44.0% | +47.2% |  | +66.2% |
| G15.Q75.G67 | month-end | drift | storm | +48.5% | +119.6% | +49.1% | +73.6% |  | +72.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +49.1% | +109.8% | +48.9% | +69.7% |  | +69.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +29.1% | +84.1% | +42.2% | +48.9% |  | +51.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +11.4% | +61.0% | +35.6% | +29.4% |  | +34.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +32.6% | +96.4% | +47.7% | +54.3% |  | +57.7% |
| G15.Q75.G67 | month-end | monthly EW | none | +56.9% | +137.7% | +59.7% | +81.6% |  | +84.0% |
| G15.U75.G67 | daily | drift | storm | +49.1% | +86.7% | +51.9% | +80.6% |  | +67.1% |
| G15.U75.G67 | daily | monthly EW | storm | +50.6% | +81.0% | +49.2% | +77.4% |  | +64.6% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +34.9% | +79.7% | +65.5% | +83.7% |  | +65.9% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +35.0% | +72.1% | +59.1% | +80.4% |  | +61.7% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +36.4% | +79.9% | +67.0% | +83.5% |  | +66.7% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +37.0% | +73.0% | +62.5% | +82.7% |  | +63.8% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +29.4% | +74.2% | +64.7% | +82.8% |  | +62.8% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.3% | +56.5% | +54.1% | +63.2% |  | +48.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +5.2% | +40.9% | +45.8% | +44.6% |  | +34.1% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +24.0% | +74.0% | +53.8% | +68.6% |  | +55.1% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +45.2% | +112.7% | +70.2% | +94.3% |  | +80.6% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +39.6% | +79.7% | +65.8% | +80.8% |  | +66.5% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +39.8% | +72.3% | +62.5% | +79.0% |  | +63.4% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.2% | +80.3% | +41.0% | +53.0% |  | +53.1% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.8% | +73.6% | +40.2% | +49.6% |  | +50.3% |
| G15.U75.G67 | month-end | drift | storm | +40.3% | +92.4% | +74.7% | +84.5% |  | +73.0% |
| G15.U75.G67 | month-end | monthly EW | storm | +40.6% | +85.1% | +71.2% | +81.1% |  | +69.5% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +22.9% | +65.4% | +62.2% | +61.1% |  | +52.9% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +7.0% | +47.2% | +53.4% | +42.1% |  | +37.4% |
| G15.U75.G67 | month-end | monthly EW | trend half | +26.2% | +77.6% | +69.2% | +67.2% |  | +60.1% |
| G15.U75.G67 | month-end | monthly EW | none | +47.8% | +112.6% | +81.7% | +94.6% |  | +84.2% |
| G11.G67 | daily | drift | storm | +72.3% | +113.5% | +46.0% | +68.8% |  | +75.1% |
| G11.G67 | daily | monthly EW | storm | +74.8% | +112.3% | +46.3% | +65.2% |  | +74.7% |
| G11.G67 | daily, 3-day confirmation | drift | storm | +75.0% | +126.5% | +48.4% | +59.0% |  | +77.2% |
| G11.G67 | daily, 3-day confirmation | monthly EW | storm | +77.0% | +122.4% | +46.0% | +54.9% |  | +75.1% |
| G11.G67 | daily, 5-day confirmation | drift | storm | +77.2% | +129.7% | +48.5% | +61.8% |  | +79.3% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm | +78.4% | +125.5% | +47.2% | +58.1% |  | +77.3% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +73.7% | +124.6% | +45.2% | +55.2% |  | +74.7% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +55.8% | +99.2% | +39.5% | +42.4% |  | +59.2% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +35.5% | +75.3% | +32.0% | +27.0% |  | +42.4% |
| G11.G67 | daily, 5-day confirmation | monthly EW | trend half | +60.9% | +111.6% | +34.2% | +46.8% |  | +63.4% |
| G11.G67 | daily, 5-day confirmation | monthly EW | none | +89.7% | +153.4% | +51.7% | +67.5% |  | +90.6% |
| G11.G67 | daily, 5-day confirmation, list join | drift | storm | +71.9% | +116.8% | +51.2% | +68.6% |  | +77.1% |
| G11.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +72.4% | +112.4% | +52.3% | +65.5% |  | +75.7% |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +75.3% | +121.8% | +35.6% | +43.1% |  | +68.9% |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +77.1% | +119.6% | +34.9% | +39.9% |  | +67.9% |
| G11.G67 | month-end | drift | storm | +58.5% | +114.7% | +59.5% | +67.6% |  | +75.1% |
| G11.G67 | month-end | monthly EW | storm | +59.0% | +107.5% | +61.1% | +63.2% |  | +72.7% |
| G11.G67 | month-end | monthly EW | storm + trend half | +38.6% | +83.8% | +53.5% | +45.8% |  | +55.4% |
| G11.G67 | month-end | monthly EW | storm + trend out | +20.4% | +62.3% | +46.0% | +29.3% |  | +39.5% |
| G11.G67 | month-end | monthly EW | trend half | +42.4% | +96.1% | +56.3% | +50.8% |  | +61.4% |
| G11.G67 | month-end | monthly EW | none | +67.4% | +135.2% | +67.3% | +74.0% |  | +86.0% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm [executed one close later] | -25.8% | -24.2% | -22.8% | -29.4% | -28.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.5% | -25.0% | -22.9% | -27.2% | -25.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.5% | -25.0% | -22.9% | -27.2% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.1% | -24.9% | -26.3% | -27.3% | -30.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.9% | -25.2% | -27.1% | -26.4% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.0% | -25.2% | -26.0% | -26.9% | -32.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.9% | -25.2% | -24.8% | -26.8% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.1% | -25.8% | -24.7% | -28.7% | -30.0% |
| G15.Q75.G67 | storm + trend half | -26.4% | -21.5% | -22.6% | -25.8% | -25.7% |
| G15.Q75.G67 | storm + trend out | -28.6% | -17.3% | -22.6% | -23.6% | -25.4% |
| G15.Q75.G67 | trend half | -28.3% | -26.1% | -27.6% | -26.0% | -25.7% |
| G15.Q75.G67 | none | -28.8% | -34.8% | -31.2% | -28.6% | -28.4% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.4% | -16.9% | -21.4% | -22.4% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.2% | -19.1% | -22.6% | -25.1% | -26.8% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.4% | -16.9% | -27.3% | -22.4% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.6% | -21.5% | -18.0% | -19.5% | -19.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 1x all | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x all | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in V windows | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.U75.G67 | storm | -23.2% | -23.9% | -20.4% | -28.0% | -27.1% |
| G15.U75.G67 | storm [executed one close later] | -24.1% | -22.3% | -20.5% | -29.5% | -26.3% |
| G15.U75.G67 | storm + trend half | -26.1% | -20.6% | -20.4% | -25.5% | -24.4% |
| G15.U75.G67 | storm + trend out | -29.7% | -17.4% | -20.4% | -23.1% | -24.4% |
| G15.U75.G67 | trend half | -27.8% | -26.6% | -27.3% | -25.8% | -24.4% |
| G15.U75.G67 | none | -26.8% | -35.4% | -33.3% | -28.6% | -27.1% |
| G11.G67 | storm | -25.0% | -24.8% | -25.8% | -28.9% | -30.7% |
| G11.G67 | storm [executed one close later] | -26.1% | -23.5% | -27.1% | -30.2% | -30.5% |
| G11.G67 | storm + trend half | -28.3% | -20.6% | -25.8% | -26.5% | -27.5% |
| G11.G67 | storm + trend out | -32.3% | -16.5% | -25.8% | -24.2% | -26.5% |
| G11.G67 | trend half | -29.5% | -25.8% | -34.2% | -26.7% | -27.5% |
| G11.G67 | none | -27.5% | -34.8% | -42.2% | -29.4% | -30.7% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 30; median capture 33%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +24.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1328% | 75% | -72% | +36% | +306% | +59% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 35% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 26% | +1982% | +75% | 18% | -59% | -16% | +45% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 9 | 59% | +1015% | +239% | 51% | -51% | -14% | +104% | +16% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 40% | +784% | +99% | 32% | -44% | -19% | +132% | +31% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| UTHR | 2012-07-25 → 2025-02-10 | 12.5 | 5 | 23% | +586% | +121% | 41% | -60% | -8% | +59% | +31% |
| CRM | 2012-05-10 → 2020-12-02 | 8.6 | 10 | 56% | +552% | +41% | 18% | -36% | -18% | +48% | +19% |
| HTHT | 2013-08-23 → 2018-03-27 | 4.6 | 3 | 59% | +546% | +413% | 88% | -44% | -6% | +343% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 34; median capture 39%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +22.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1328% | 75% | -72% | +36% | +306% | +59% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 26% | +1982% | +75% | 18% | -59% | -16% | +45% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 9 | 59% | +1015% | +239% | 51% | -51% | -14% | +104% | +16% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 7 | 43% | +892% | +73% | 24% | -44% | -21% | +132% | +30% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VRTX | 2012-07-02 → 2024-10-28 | 12.3 | 8 | 34% | +757% | +79% | 27% | -49% | -13% | +37% | +20% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 41%, median share of time held 55%, median round trips 3, median re-buy price vs the previous exit +40.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 34% | +3376% | +1183% | 72% | -72% | +22% | +306% | +70% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 49% | +3031% | +226% | 34% | -63% | -9% | +227% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +83% | 21% | -64% | -9% | +50% | +28% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 30% | +1218% | +92% | 25% | -58% | -9% | +71% | +173% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 76% | +1153% | +444% | 67% | -47% | -2% | +122% | +23% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| APO | 2013-08-09 → 2025-07-31 | 12.0 | 3 | 29% | +963% | +76% | 24% | -57% | +1% | +56% | +168% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 73% | +931% | +224% | 50% | -68% | -28% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 74% | +784% | +193% | 49% | -44% | -10% | +149% | +26% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 23% | +775% | -5% | -2% | -50% | -17% | +23% | +154% |
| BKNG | 2012-02-24 → 2025-10-31 | 13.7 | 5 | 30% | +772% | +114% | 35% | -48% | -13% | +50% | +21% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 37%, median share of time held 54%, median round trips 4, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 34% | +3376% | +1183% | 72% | -72% | +22% | +306% | +70% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 3 | 36% | +3031% | +200% | 32% | -63% | -12% | +227% | +396% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 52% | +2082% | +25% | 7% | -60% | -44% | +167% | +40% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 5 | 21% | +1625% | +65% | 17% | -64% | -9% | +55% | +45% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 58% | +1443% | +236% | 44% | -48% | -23% | +130% | +27% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 7 | 70% | +1153% | +256% | 50% | -47% | -8% | +56% | +23% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 62% | +986% | +166% | 41% | -51% | -19% | +111% | +16% |
| NOW | 2015-11-24 → 2025-09-30 | 9.9 | 4 | 75% | +961% | +763% | 91% | -51% | -14% | +609% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| APO | 2013-08-09 → 2025-03-06 | 11.6 | 3 | 26% | +882% | +63% | 21% | -57% | +1% | +44% | +168% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 74% | +784% | +193% | 49% | -44% | -10% | +149% | +26% |
| ISRG | 2012-01-31 → 2025-09-30 | 13.7 | 4 | 15% | +775% | -29% | -16% | -50% | -17% | +6% | +210% |
| BKNG | 2012-02-24 → 2025-04-30 | 13.2 | 5 | 27% | +773% | +114% | 35% | -48% | -13% | +51% | +21% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 33; median capture 38%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 26% | +3376% | +1272% | 74% | -72% | +31% | +306% | +63% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 35% | +2783% | +176% | 30% | -59% | -13% | +101% | +20% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +58% | 16% | -64% | -9% | +55% | +45% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 59% | +1303% | +378% | 59% | -58% | -16% | +140% | +23% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 6 | 66% | +1015% | +529% | 76% | -51% | -14% | +474% | +12% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +151% | 39% | -51% | -19% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 69% | +784% | +196% | 50% | -44% | -10% | +151% | +25% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +27% | 11% | -46% | -19% | +78% | +45% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 21% | +645% | +33% | 14% | -57% | +9% | +12% | +154% |
| FIX | 2023-06-15 → 2026-12-31 | 3.5 | 2 | 91% | +616% | +465% | 88% | -53% | +131% | +145% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 38%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +31.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 26% | +3376% | +1272% | 74% | -72% | +31% | +306% | +63% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 35% | +2783% | +176% | 30% | -59% | -13% | +101% | +20% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +58% | 16% | -64% | -9% | +55% | +45% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 6 | 66% | +1015% | +529% | 76% | -51% | -14% | +474% | +12% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +151% | 39% | -51% | -19% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 61% | +784% | +129% | 38% | -44% | -10% | +95% | +43% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +27% | 11% | -46% | -19% | +78% | +45% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 21% | +645% | +33% | 14% | -57% | +9% | +12% | +154% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 36; median capture 29%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +31.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 31% | +3999% | +1% | 0% | -59% | -27% | +45% | +37% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1234% | 73% | -72% | +27% | +306% | +66% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 21% | +1303% | +94% | 25% | -64% | -9% | +61% | +28% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 23% | +1218% | +94% | 26% | -58% | -9% | +41% | +51% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 8 | 60% | +1015% | +278% | 55% | -51% | -14% | +104% | +19% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 60% | +784% | +133% | 39% | -44% | -10% | +98% | +43% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 19% | +645% | +33% | 14% | -57% | +9% | +12% | +155% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 26, 2014: 32, 2015: 38, 2016: 29, 2017: 27, 2018: 30, 2019: 34, 2020: 31, 2021: 43, 2022: 39, 2023: 26, 2024: 40, 2025: 47, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2026-05-31 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| AVGO | 2015-04-30 | 2026-12-31 | 62 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| MPWR | 2014-11-30 | 2022-10-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2017-01-31 | 2024-10-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2024 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| TDG | 2012-11-30 | 2025-08-31 | 57 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-01-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2023-10-31 | 46 | 2012, 2013, 2014, 2015, 2016, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| NFLX | 2014-03-31 | 2019-10-31 | 40 | 2014, 2016, 2017, 2018, 2019 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 40 | 2014, 2015, 2017, 2018, 2021 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| ISRG | 2012-11-30 | 2025-08-31 | 36 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| KLAC | 2020-06-30 | 2023-03-31 | 34 | 2020, 2021, 2022, 2023 |
| ODFL | 2012-11-30 | 2023-12-31 | 34 | 2012, 2013, 2014, 2015, 2022, 2023 |
| ULTA | 2012-11-30 | 2023-06-30 | 34 | 2012, 2013, 2016, 2017, 2022, 2023 |
| CRWD | 2021-09-30 | 2026-12-31 | 33 | 2021, 2022, 2024, 2025, 2026 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| BKNG | 2012-11-30 | 2025-09-30 | 33 | 2012, 2013, 2014, 2015, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| MA | 2012-11-30 | 2020-11-30 | 31 | 2012, 2013, 2019, 2020 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 12, 2013: 17, 2014: 21, 2015: 31, 2016: 23, 2017: 19, 2018: 25, 2019: 24, 2020: 20, 2021: 31, 2022: 26, 2023: 12, 2024: 26, 2025: 35, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| MPWR | 2015-11-30 | 2022-10-31 | 42 | 2015, 2016, 2017, 2021, 2022 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| NFLX | 2014-03-31 | 2019-10-31 | 40 | 2014, 2016, 2017, 2018, 2019 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-08-31 | 35 | 2012, 2013, 2015, 2016, 2020, 2025 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ADBE | 2018-07-31 | 2021-07-30 | 27 | 2018, 2019, 2020, 2021 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 25 | 2015, 2017, 2018, 2021 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| ISRG | 2012-11-30 | 2025-08-31 | 24 | 2012, 2013, 2018, 2019, 2024, 2025 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| ILMN | 2014-02-28 | 2019-06-30 | 24 | 2014, 2015, 2019 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| KKR | 2021-06-30 | 2025-01-31 | 23 | 2021, 2022, 2024, 2025 |
| APO | 2014-01-31 | 2025-01-31 | 23 | 2014, 2023, 2024, 2025 |
| URI | 2013-12-31 | 2024-12-31 | 23 | 2013, 2014, 2015, 2024 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 14, 2014: 20, 2015: 20, 2016: 16, 2017: 18, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| NFLX | 2014-03-31 | 2019-04-30 | 33 | 2014, 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2025-11-30 | 33 | 2015, 2016, 2017, 2025 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| CPRT | 2017-05-31 | 2020-10-30 | 29 | 2017, 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 20 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| CNC | 2012-11-30 | 2016-06-30 | 18 | 2012, 2014, 2015, 2016 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |
| APO | 2014-01-31 | 2024-10-31 | 16 | 2014, 2023, 2024 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-09-30 | 14 | 2023, 2024, 2026 |
| KKR | 2021-10-31 | 2025-01-31 | 13 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 14, 2014: 20, 2015: 20, 2016: 16, 2017: 18, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| NFLX | 2014-03-31 | 2019-04-30 | 33 | 2014, 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2025-11-30 | 33 | 2015, 2016, 2017, 2025 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| CPRT | 2017-05-31 | 2020-10-30 | 29 | 2017, 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 20 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| CNC | 2012-11-30 | 2016-06-30 | 18 | 2012, 2014, 2015, 2016 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |
| APO | 2014-01-31 | 2024-10-31 | 16 | 2014, 2023, 2024 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-09-30 | 14 | 2023, 2024, 2026 |
| KKR | 2021-10-31 | 2025-01-31 | 13 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 20, 2014: 19, 2015: 18, 2016: 19, 2017: 18, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 23, 2023: 23, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 49 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 31 | 2015, 2016, 2022, 2023, 2024 |
| VEEV | 2017-03-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2025-11-30 | 28 | 2015, 2016, 2017, 2024, 2025 |
| NFLX | 2014-03-31 | 2019-02-28 | 27 | 2014, 2016, 2018, 2019 |
| MELI | 2017-07-31 | 2021-01-31 | 25 | 2017, 2018, 2019, 2020, 2021 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TEAM | 2018-06-29 | 2020-05-31 | 24 | 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-04-30 | 23 | 2012, 2016, 2017, 2022, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| REGN | 2012-11-30 | 2023-10-31 | 21 | 2012, 2013, 2014, 2015, 2023 |
| INCY | 2014-03-31 | 2016-05-31 | 21 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| VRT | 2024-04-30 | 2026-11-30 | 19 | 2024, 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| META | 2014-09-30 | 2024-10-31 | 18 | 2014, 2015, 2016, 2017, 2024 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| HEI | 2017-08-31 | 2023-09-29 | 17 | 2017, 2018, 2019, 2023 |
| FTNT | 2015-08-31 | 2022-10-31 | 17 | 2015, 2019, 2022 |
| TDG | 2012-11-30 | 2024-02-29 | 17 | 2012, 2013, 2019, 2020, 2024 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| ZS | 2020-06-30 | 2022-02-28 | 17 | 2020, 2021, 2022 |
| AMZN | 2016-05-31 | 2018-09-30 | 16 | 2016, 2017, 2018 |
| BX | 2013-12-31 | 2022-10-31 | 15 | 2013, 2014, 2022 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| CVNA | 2020-08-31 | 2021-11-30 | 14 | 2020, 2021 |
| MPWR | 2016-01-31 | 2022-06-30 | 14 | 2016, 2017, 2020, 2022 |
| NET | 2021-12-31 | 2026-12-31 | 13 | 2021, 2022, 2025, 2026 |
| V | 2012-11-30 | 2013-11-29 | 13 | 2012, 2013 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 14 | 8 / 6 | 42% | 7.1% | 57% | +12.8% | +11.1% | 6 | 7 | 4 | 0 | 85 |
| 2020-02-19 | 22 | 17 / 5 | 37% | 7.7% | 59% | +19.4% | +20.6% | 9 | 13 | 7 | 6 | 20 |
| 2025-02-19 | 24 | 16 / 8 | 42% | 5.3% | 46% | +18.9% | -1.6% | 13 | 11 | 8 | 8 | 38 |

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
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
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
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-12-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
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
| FICO | 2021 | 2016-01-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-07-31 | 2015-07-31 | +7928% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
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
| ORLY | 2015 | 2012-02-29 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 535; with income statements: 530; with ≥ 40 quarters (10y): 471; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 530; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
