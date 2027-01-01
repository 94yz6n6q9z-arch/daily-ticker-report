# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 05:05 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7252 | +0.8% | +2.6% | +5.8% | +12.0% | 56% | +23.9% | +3.0% |
| 2 | 7430 | +0.5% | +1.6% | +3.0% | +6.3% | 55% | +18.1% | -2.7% |
| 3 | 7526 | +0.5% | +1.3% | +2.5% | +5.6% | 55% | +17.5% | -3.4% |
| 4 | 7525 | +0.5% | +1.6% | +3.2% | +7.0% | 57% | +18.9% | -2.0% |
| 5 | 7512 | +0.6% | +1.7% | +3.3% | +6.6% | 57% | +18.6% | -2.4% |
| 6 | 7417 | +0.8% | +2.2% | +4.5% | +9.0% | 59% | +20.8% | -0.0% |
| 7 | 7454 | +0.6% | +2.0% | +4.3% | +9.3% | 59% | +21.1% | +0.3% |
| 8 | 7429 | +0.8% | +2.6% | +5.1% | +9.5% | 56% | +21.4% | +0.5% |
| 9 | 7314 | +0.8% | +2.1% | +4.9% | +10.2% | 59% | +22.1% | +1.2% |
| 10 | 7103 | +1.1% | +3.5% | +7.1% | +14.9% | 60% | +26.7% | +6.0% |

Top decile minus bottom decile, 12M excess return: **+2.9 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 69391 | 14.9% | 3.5% | 5.1% |
| Score decile 10 | 6648 | 23.1% | 6.4% | 7.4% |
| Score decile 1 | 6818 | 17.7% | 5.5% | 6.1% |
| Score top quintile ∩ buy state | 5409 | 19.8% | 5.0% | 6.5% |
| Score top decile ∩ buy state | 2796 | 22.2% | 6.4% | 7.7% |
| Financials lane top decile ∩ buy state | 326 | 8.9% | 1.2% | 4.0% |
| Current gates proxy | 8319 | 17.1% | 5.0% | 8.6% |
| Inflection (buy state + accelerating growth) | 9504 | 16.4% | 4.2% | 5.3% |
| Score top quintile ∩ buy state OR Inflection | 11748 | 16.5% | 4.0% | 5.1% |
| Buy state, any score (all tickers) | 87487 | 15.3% | 4.1% | 5.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.2% / 63% (n=4076)
- 2020–22: +3.7% / 50% (n=1220)
- 2023–26: +18.2% / 58% (n=1352)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 123954 | +0.6% / +0.1% | 50% | +1.8% / +0.4% | 51% | +8.3% / +1.1% | 51% | +0.0% | -0.2% |
| Caution | 58706 | +0.3% / +0.0% | 50% | +1.0% / +0.0% | 50% | +4.8% / +0.0% | 50% | -0.1% | -1.4% |
| Ignition | 67 | +2.0% / +0.6% | 57% | +6.1% / +1.4% | 54% | +18.5% / +2.1% | 53% | +1.2% | +11.5% |
| Pullback-buy | 950 | +0.5% / -0.9% | 45% | +2.6% / -0.1% | 50% | +11.9% / +1.8% | 53% | +0.1% | +5.7% |
| Breakout | 12274 | +0.6% / -0.0% | 50% | +1.8% / +0.2% | 50% | +8.4% / +1.8% | 53% | +0.0% | +2.6% |
| Confirmed trend | 80390 | +0.6% / +0.1% | 51% | +1.9% / +0.4% | 51% | +8.3% / +2.2% | 53% | +0.2% | +2.6% |
| Base | 84296 | +0.3% / -0.0% | 50% | +0.8% / -0.0% | 50% | +4.2% / +0.5% | 51% | -0.2% | -1.6% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3844 | +1.3% | +3.9% | +15.1% | 61% |
| Caution | 2226 | +0.7% | +2.3% | +11.6% | 59% |
| Pullback-buy | 38 | +3.1% | +3.5% | +9.8% | 70% |
| Breakout | 698 | +0.6% | +0.7% | +9.9% | 54% |
| Confirmed trend | 4934 | +0.9% | +2.7% | +12.7% | 58% |
| Base | 2713 | +0.8% | +2.2% | +10.0% | 59% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +12.8% | +25.3% | 0.59 | -24.4% | 39% | 2 |
| Financials lane: top quintile ∩ Buy state | +10.9% | +20.8% | 0.60 | -37.1% | 50% | 3 |
| Score top decile | +22.6% | +21.2% | 1.07 | -45.2% | 65% | 31 |
| Score top quintile ∩ Buy state | +18.1% | +20.7% | 0.91 | -50.7% | 62% | 25 |
| Score top decile ∩ Buy state | +21.1% | +21.7% | 1.00 | -42.4% | 63% | 13 |
| Score top decile ∩ Confirmed trend | +22.9% | +22.6% | 1.03 | -42.4% | 63% | 12 |
| Buy state only (all tickers) | +16.1% | +14.0% | 1.14 | -38.6% | 72% | 409 |
| Inflection (buy state + accelerating growth) | +17.5% | +18.6% | 0.96 | -43.1% | 62% | 44 |
| Score top quintile ∩ Buy state OR Inflection | +17.3% | +18.2% | 0.97 | -44.0% | 61% | 54 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.8% | +22.8% | 1.02 | -57.8% | 64% | 41 |
| 12-1 momentum top decile (all) | +24.1% | +19.6% | 1.21 | -44.7% | 69% | 157 |
| Scored universe (equal weight) | +17.9% | +17.8% | 1.02 | -43.8% | 65% | 323 |
| All tickers (equal weight) | +15.3% | +15.1% | 1.02 | -42.4% | 71% | 1574 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.7% | +19.8% | 1.18 | -24.8% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.5% | +20.7% | 1.21 | -27.7% | 59% | 12 |
| Score top decile + NDX storm-warning regime | +23.7% | +18.3% | 1.26 | -19.8% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.3% | +16.8% | 1.14 | -21.7% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.5% | +14.5% | 1.25 | -18.5% | 59% | 323 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.1% | +19.8% | 1.20 | -23.3% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.9% | +20.7% | 1.23 | -24.3% | 59% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.2% | +18.3% | 1.28 | -19.4% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.3% | +16.9% | 1.14 | -21.6% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.6% | +14.7% | 1.24 | -23.0% | 59% | 323 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3384** across 1345 tickers (741 episodes in names with fundamentals). Median gain 183%, median length 502 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3384 | 89% | **71%** | 43% | 44% |
| Technical buy state (any) | with fundamentals | 741 | 90% | **70%** | 38% | 41% |
| Score top quintile | with fundamentals | 741 | 52% | **41%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 741 | 43% | **29%** | 16% | 32% |
| Current gates proxy | with fundamentals | 741 | 46% | **30%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 741 | 76% | **53%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 741 | 80% | **57%** | 29% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3319): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 111 | 23% | 37% | 41% | 51% |
| 2009 | 61 | 13% | 43% | 46% | 56% |
| 2010 | 16 | 56% | 50% | 56% | 69% |
| 2011 | 18 | 22% | 56% | 61% | 67% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.1% | -42.8% | 2026-11-23 | 1.09 | 1052 | 37% | +8.1% | -2.5% | 8% | 0% | 55 / 98 | 15.2 | 25 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +25.4% | -41.8% | 2026-11-23 | 1.09 | 1052 | 37% | +8.1% | -2.5% | 8% | 0% | 55 / 98 | 15.2 | 25 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -38.1% | 2025-04-10 | 1.08 | 930 | 39% | +8.8% | -2.2% | 8% | 0% | 72 / 106 | 14.6 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.5% | -36.1% | 2025-04-21 | 1.13 | 623 | 43% | +13.6% | -2.6% | 12% | 1% | 99 / 147 | 13.6 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -35.1% | 2025-04-21 | 1.13 | 623 | 43% | +13.6% | -2.6% | 12% | 1% | 99 / 147 | 13.6 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -39.3% | 2025-04-21 | 1.10 | 561 | 43% | +12.2% | -2.9% | 12% | 0% | 100 / 147 | 12.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.0% | -32.6% | 2025-04-08 | 1.14 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -31.1% | 2025-04-07 | 1.14 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -33.5% | 2025-04-08 | 1.10 | 472 | 48% | +14.8% | -1.2% | 13% | 0% | 123 / 171 | 12.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.1% | -30.2% | 2025-04-07 | 1.16 | 616 | 48% | +17.1% | -1.4% | 14% | 2% | 132 / 184 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.5% | -30.2% | 2025-04-07 | 1.15 | 624 | 47% | +17.0% | -1.4% | 14% | 2% | 132 / 184 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.9% | -30.2% | 2026-11-20 | 1.08 | 492 | 51% | +30.0% | +1.0% | 17% | 4% | 204 / 327 | 23.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.0% | -30.1% | 2023-02-21 | 1.09 | 470 | 50% | +24.8% | -0.2% | 17% | 3% | 166 / 277 | 19.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.8% | -31.9% | 2026-11-20 | 1.08 | 496 | 49% | +20.5% | -0.3% | 15% | 2% | 146 / 218 | 16.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.7% | -30.3% | 2026-11-20 | 1.09 | 502 | 49% | +20.0% | -0.4% | 15% | 3% | 141 / 211 | 15.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.9% | -31.8% | 2025-04-08 | 1.11 | 526 | 49% | +20.1% | -0.4% | 14% | 3% | 148 / 212 | 16.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.8% | 2025-04-07 | 1.11 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.8% | 2019-10-02 | 0.99 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.1% | -33.7% | 2009-07-08 | 1.08 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.5% | -50.5% | 2009-07-08 | 1.04 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.7% | -29.2% | 2011-10-03 | 1.01 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.3% | -29.0% | 2011-10-03 | 1.08 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.1% | -29.2% | 2011-10-03 | 1.00 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.7% | -27.7% | 2011-12-19 | 1.06 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.4% | -33.6% | 2009-07-08 | 1.23 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.0% | -31.1% | 2025-04-07 | 1.20 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.1% | -31.1% | 2025-04-07 | 1.16 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.1% | -31.1% | 2025-04-07 | 1.12 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.2% | -31.1% | 2025-04-07 | 1.14 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.5% | -32.1% | 2020-04-03 | 1.17 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.2% | -31.2% | 2025-04-21 | 1.16 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.6% | -32.6% | 2025-04-21 | 1.19 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.1% | -33.1% | 2020-04-03 | 1.18 | 557 | 48% | +17.1% | -1.2% | 14% | 2% | 125 / 174 | 14.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.5% | -31.1% | 2025-04-07 | 1.15 | 568 | 49% | +16.7% | -0.3% | 12% | 2% | 108 / 164 | 13.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.9% | -31.8% | 2025-04-21 | 1.19 | 568 | 49% | +16.7% | -0.3% | 12% | 2% | 108 / 164 | 13.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.6% | -32.6% | 2025-04-21 | 1.19 | 568 | 49% | +16.7% | -0.3% | 12% | 2% | 108 / 164 | 13.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.6% | -32.8% | 2025-04-21 | 1.19 | 568 | 49% | +16.7% | -0.3% | 12% | 2% | 108 / 164 | 13.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.0% | -31.1% | 2025-04-07 | 1.17 | 513 | 48% | +17.8% | -1.2% | 14% | 2% | 132 / 185 | 13.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.4% | -31.1% | 2025-04-07 | 1.27 | 513 | 48% | +17.8% | -1.2% | 14% | 2% | 132 / 185 | 13.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.6% | -31.1% | 2025-04-07 | 1.25 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.9% | -33.6% | 2009-07-08 | 1.13 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.3% | -33.6% | 2009-07-08 | 1.17 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.9% | -33.6% | 2009-07-08 | 1.08 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.2% | -33.6% | 2009-07-08 | 1.09 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.4% | -33.6% | 2009-07-08 | 1.14 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.2% | -33.5% | 2009-07-08 | 1.14 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.7% | -33.5% | 2009-07-08 | 1.25 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.3% | -33.5% | 2009-07-08 | 1.29 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.3% | -33.5% | 2009-07-08 | 1.19 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.0% | -33.5% | 2009-07-08 | 1.21 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.3% | -33.5% | 2009-07-08 | 1.26 | 497 | 48% | +17.8% | -0.8% | 14% | 2% | 131 / 182 | 13.5 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.9% | -35.5% | 2026-11-23 | 1.05 | 493 | 47% | +14.2% | -0.9% | 11% | 1% | 126 / 167 | 12.2 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -34.1% | 2025-04-11 | 1.06 | 493 | 47% | +14.2% | -0.9% | 11% | 1% | 126 / 167 | 12.2 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -35.4% | 2025-04-11 | 1.09 | 465 | 50% | +14.3% | -0.2% | 11% | 1% | 123 / 165 | 11.5 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.4% | -33.1% | 2025-04-08 | 1.11 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.4% | -31.3% | 2025-04-07 | 1.10 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -33.0% | 2025-04-08 | 1.12 | 525 | 50% | +18.0% | +0.1% | 14% | 1% | 151 / 188 | 14.7 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -28.5% | 2026-11-20 | 1.08 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -35.0% | 2019-10-02 | 0.97 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -36.7% | 2009-07-08 | 1.01 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.0% | -58.3% | 2008-10-27 | 0.95 | 521 | 50% | +19.9% | +0.1% | 14% | 2% | 152 / 202 | 15.6 | 25 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +25.5% | -41.7% | 2026-11-25 | 1.07 | 1304 | 36% | +7.9% | -2.9% | 7% | 0% | 50 / 94 | 18.1 | 33 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +24.8% | -40.7% | 2026-11-25 | 1.07 | 1304 | 36% | +7.9% | -2.9% | 7% | 0% | 50 / 94 | 18.1 | 33 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -34.8% | 2025-04-08 | 1.08 | 1143 | 38% | +8.5% | -2.5% | 8% | 0% | 66 / 102 | 17.4 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.7% | -36.1% | 2025-04-21 | 1.14 | 772 | 42% | +13.0% | -2.7% | 11% | 1% | 100 / 144 | 16.5 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -35.0% | 2025-04-21 | 1.15 | 772 | 42% | +13.0% | -2.7% | 11% | 1% | 100 / 144 | 16.5 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -36.9% | 2025-04-21 | 1.10 | 700 | 43% | +11.6% | -2.9% | 11% | 0% | 100 / 143 | 15.1 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.6% | -31.5% | 2025-04-08 | 1.16 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -30.5% | 2025-04-08 | 1.17 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -31.9% | 2025-04-08 | 1.13 | 593 | 47% | +13.7% | -1.7% | 12% | 1% | 121 / 165 | 14.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -29.3% | 2023-02-21 | 1.14 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -31.5% | 2019-02-13 | 1.02 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -33.5% | 2009-07-10 | 1.10 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.2% | -49.8% | 2009-07-08 | 1.05 | 622 | 48% | +16.6% | -1.1% | 13% | 2% | 128 / 176 | 16.3 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.7% | -34.8% | 2025-04-11 | 1.06 | 612 | 46% | +13.2% | -1.5% | 11% | 1% | 119 / 160 | 14.6 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -33.5% | 2025-04-11 | 1.05 | 612 | 46% | +13.2% | -1.5% | 11% | 1% | 119 / 160 | 14.6 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -34.8% | 2025-04-11 | 1.05 | 570 | 49% | +13.3% | -0.2% | 11% | 1% | 120 / 159 | 13.6 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +27.1% | -31.9% | 2026-11-20 | 1.11 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +26.3% | -30.0% | 2025-04-08 | 1.11 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -30.6% | 2025-04-08 | 1.14 | 636 | 50% | +17.6% | +0.1% | 14% | 1% | 124 / 182 | 17.3 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -27.9% | 2018-12-24 | 1.10 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -34.1% | 2019-10-02 | 1.00 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +22.7% | -39.0% | 2009-07-08 | 1.02 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +24.2% | -61.3% | 2008-10-27 | 0.92 | 631 | 50% | +19.3% | +0.0% | 14% | 2% | 151 / 197 | 18.4 | 33 |
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | storm | +21.9% | -36.1% | 2026-11-20 | 1.06 | 1391 | 37% | +6.9% | -2.6% | 6% | 0% | 62 / 102 | 20.8 | 33 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | storm | +21.5% | -35.0% | 2026-11-20 | 1.06 | 1391 | 37% | +6.9% | -2.6% | 6% | 0% | 62 / 102 | 20.8 | 33 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -35.5% | 2025-04-08 | 1.04 | 1273 | 38% | +7.1% | -2.4% | 6% | 0% | 71 / 108 | 20.2 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.3% | -32.7% | 2025-04-21 | 1.16 | 824 | 44% | +11.3% | -2.4% | 9% | 0% | 101 / 152 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.7% | -30.8% | 2025-04-21 | 1.17 | 824 | 44% | +11.3% | -2.4% | 9% | 0% | 101 / 152 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -33.4% | 2025-04-21 | 1.13 | 760 | 44% | +10.5% | -2.7% | 9% | 0% | 104 / 151 | 17.4 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.3% | -31.5% | 2025-04-08 | 1.10 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.6% | -28.9% | 2025-04-08 | 1.11 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -31.0% | 2025-04-04 | 1.09 | 651 | 46% | +12.5% | -1.8% | 11% | 0% | 123 / 176 | 17.2 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.1% | -27.0% | 2018-12-24 | 1.11 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.2% | -30.0% | 2019-03-07 | 1.02 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.4% | -28.1% | 2009-07-07 | 1.03 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.9% | -47.1% | 2009-07-07 | 0.92 | 685 | 47% | +14.4% | -1.5% | 12% | 1% | 127 / 182 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.8% | -34.7% | 2026-11-20 | 1.05 | 599 | 47% | +12.6% | -1.3% | 10% | 1% | 127 / 175 | 15.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.4% | -31.6% | 2026-11-20 | 1.06 | 599 | 47% | +12.6% | -1.3% | 10% | 1% | 127 / 175 | 15.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -32.2% | 2025-04-21 | 1.06 | 580 | 48% | +12.2% | -1.2% | 10% | 1% | 121 / 170 | 14.8 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | storm | +23.7% | -33.4% | 2026-11-20 | 1.11 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm | +23.1% | -30.5% | 2026-11-20 | 1.13 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -30.3% | 2025-04-08 | 1.14 | 713 | 49% | +16.0% | -0.1% | 13% | 1% | 151 / 196 | 20.8 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.0% | -27.8% | 2026-11-20 | 1.10 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.6% | -27.8% | 2019-02-21 | 0.97 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | trend half | +19.2% | -28.4% | 2008-10-27 | 1.01 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | none | +21.3% | -50.1% | 2008-10-27 | 0.94 | 696 | 49% | +18.0% | -0.3% | 14% | 2% | 153 / 212 | 21.9 | 33 |
| G15.Q75.M67 | daily | Caution/Exit | drift | storm | +22.6% | -40.2% | 2026-11-20 | 1.02 | 1330 | 36% | +7.4% | -2.8% | 7% | 0% | 57 / 98 | 19.2 | 25 |
| G15.Q75.M67 | daily | Caution/Exit | monthly EW | storm | +21.8% | -39.6% | 2026-11-20 | 1.01 | 1330 | 36% | +7.4% | -2.8% | 7% | 0% | 57 / 98 | 19.2 | 25 |
| G15.Q75.M67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -35.0% | 2025-04-08 | 0.99 | 1202 | 38% | +7.8% | -2.4% | 7% | 0% | 68 / 105 | 18.7 | 25 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.8% | -34.5% | 2025-04-11 | 1.09 | 752 | 42% | +12.0% | -3.4% | 10% | 1% | 95 / 144 | 16.1 | 25 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.6% | -32.1% | 2025-04-11 | 1.07 | 752 | 42% | +12.0% | -3.4% | 10% | 1% | 95 / 144 | 16.1 | 25 |
| G15.Q75.M67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -32.0% | 2025-04-21 | 1.01 | 701 | 41% | +9.7% | -3.8% | 9% | 0% | 95 / 141 | 14.9 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -33.3% | 2025-04-07 | 1.10 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -31.0% | 2025-04-07 | 1.10 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -31.4% | 2018-12-24 | 1.04 | 598 | 45% | +12.1% | -2.6% | 10% | 0% | 112 / 163 | 14.5 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -28.8% | 2025-04-07 | 1.07 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.9% | -34.3% | 2019-10-02 | 0.95 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.7% | -29.3% | 2018-12-24 | 1.03 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.8% | -43.8% | 2008-10-15 | 0.98 | 621 | 45% | +15.1% | -2.6% | 12% | 1% | 119 / 173 | 16.0 | 25 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -37.2% | 2026-11-20 | 1.02 | 566 | 47% | +13.1% | -1.5% | 11% | 1% | 126 / 175 | 14.7 | 25 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.4% | -34.8% | 2026-11-20 | 1.03 | 566 | 47% | +13.1% | -1.5% | 11% | 1% | 126 / 175 | 14.7 | 25 |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -33.1% | 2026-11-23 | 1.03 | 559 | 48% | +12.1% | -1.3% | 11% | 1% | 120 / 167 | 13.9 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | drift | storm | +24.3% | -33.3% | 2025-04-07 | 1.05 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm | +23.5% | -30.9% | 2025-04-07 | 1.06 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -30.7% | 2025-04-04 | 1.06 | 718 | 48% | +16.1% | -0.5% | 13% | 2% | 123 / 186 | 19.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.3% | 2025-04-07 | 1.04 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.6% | -28.8% | 2019-10-02 | 0.94 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | trend half | +20.3% | -33.5% | 2008-10-27 | 0.97 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| G15.Q75.M67 | month-end | Caution/Exit | monthly EW | none | +22.4% | -57.4% | 2008-10-27 | 0.90 | 698 | 48% | +17.9% | -0.6% | 14% | 3% | 151 / 201 | 20.7 | 25 |
| H15.Q75.H67 | daily | Caution/Exit | drift | storm | +24.2% | -40.2% | 2026-11-20 | 1.06 | 1235 | 38% | +7.5% | -2.6% | 7% | 0% | 62 / 100 | 18.3 | 25 |
| H15.Q75.H67 | daily | Caution/Exit | monthly EW | storm | +23.7% | -39.4% | 2026-11-20 | 1.06 | 1235 | 38% | +7.5% | -2.6% | 7% | 0% | 62 / 100 | 18.3 | 25 |
| H15.Q75.H67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -34.3% | 2025-04-08 | 1.06 | 1111 | 40% | +8.0% | -2.3% | 7% | 0% | 74 / 106 | 17.7 | 25 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.8% | -32.4% | 2025-04-21 | 1.12 | 717 | 44% | +12.0% | -2.3% | 10% | 1% | 101 / 145 | 15.7 | 25 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -32.4% | 2025-04-21 | 1.13 | 717 | 44% | +12.0% | -2.3% | 10% | 1% | 101 / 145 | 15.7 | 25 |
| H15.Q75.H67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -33.3% | 2025-04-21 | 1.12 | 645 | 45% | +11.2% | -2.1% | 10% | 0% | 104 / 145 | 14.5 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.6% | -35.2% | 2025-04-08 | 1.12 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -33.7% | 2025-04-07 | 1.13 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -30.4% | 2025-04-21 | 1.10 | 546 | 47% | +13.1% | -1.5% | 10% | 0% | 123 / 166 | 13.9 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.1% | -30.1% | 2025-04-07 | 1.11 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.6% | -29.4% | 2019-02-13 | 1.01 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.7% | -45.2% | 2023-04-25 | 0.98 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.7% | -55.1% | 2022-09-21 | 0.88 | 580 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 15.3 | 25 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -35.6% | 2026-11-20 | 1.04 | 546 | 47% | +12.8% | -0.9% | 10% | 2% | 131 / 169 | 13.8 | 25 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -33.5% | 2020-04-09 | 1.06 | 546 | 47% | +12.8% | -0.9% | 10% | 2% | 131 / 169 | 13.8 | 25 |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -34.4% | 2025-04-21 | 1.06 | 519 | 48% | +12.3% | -0.5% | 10% | 1% | 125 / 164 | 12.8 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | drift | storm | +24.1% | -32.6% | 2025-04-08 | 1.04 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm | +23.4% | -31.3% | 2025-04-08 | 1.05 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -30.9% | 2025-04-08 | 1.05 | 650 | 51% | +16.1% | +0.2% | 12% | 1% | 148 / 185 | 17.9 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.4% | -27.1% | 2025-04-08 | 1.02 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.0% | -32.6% | 2019-10-02 | 0.91 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | trend half | +19.5% | -36.7% | 2009-07-08 | 0.93 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| H15.Q75.H67 | month-end | Caution/Exit | monthly EW | none | +21.2% | -58.3% | 2008-10-27 | 0.86 | 641 | 51% | +18.2% | +0.4% | 13% | 2% | 151 / 201 | 19.1 | 25 |
| G15.Q75.H67 | daily | Caution/Exit | drift | storm | +24.9% | -38.9% | 2026-11-20 | 1.08 | 1174 | 37% | +7.6% | -2.8% | 7% | 0% | 58 / 99 | 17.1 | 25 |
| G15.Q75.H67 | daily | Caution/Exit | monthly EW | storm | +24.2% | -38.6% | 2026-11-20 | 1.08 | 1174 | 37% | +7.6% | -2.8% | 7% | 0% | 58 / 99 | 17.1 | 25 |
| G15.Q75.H67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.0% | 2025-04-08 | 1.09 | 1048 | 39% | +8.2% | -2.4% | 7% | 0% | 71 / 106 | 16.5 | 25 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -31.6% | 2025-04-21 | 1.13 | 687 | 44% | +12.7% | -2.2% | 10% | 1% | 99 / 149 | 15.2 | 25 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -31.4% | 2025-04-21 | 1.14 | 687 | 44% | +12.7% | -2.2% | 10% | 1% | 99 / 149 | 15.2 | 25 |
| G15.Q75.H67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -32.4% | 2025-04-21 | 1.13 | 619 | 44% | +11.4% | -2.4% | 11% | 0% | 101 / 149 | 14.0 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.7% | -32.7% | 2025-04-08 | 1.12 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -31.3% | 2025-04-07 | 1.14 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -30.6% | 2025-04-08 | 1.12 | 522 | 48% | +14.0% | -1.3% | 11% | 0% | 123 / 174 | 13.6 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.1% | -28.2% | 2018-12-24 | 1.11 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.6% | -34.6% | 2019-10-23 | 1.00 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -33.7% | 2009-07-08 | 1.05 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.1% | -50.5% | 2009-07-08 | 0.98 | 557 | 48% | +16.5% | -1.4% | 13% | 2% | 128 / 182 | 15.1 | 25 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.1% | -35.3% | 2020-04-09 | 1.11 | 519 | 49% | +14.6% | -0.5% | 11% | 1% | 129 / 174 | 13.5 | 25 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.0% | -34.8% | 2020-04-09 | 1.13 | 519 | 49% | +14.6% | -0.5% | 11% | 1% | 129 / 174 | 13.5 | 25 |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -33.7% | 2025-04-21 | 1.15 | 493 | 50% | +14.4% | -0.1% | 12% | 1% | 125 / 170 | 12.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | drift | storm | +25.6% | -31.5% | 2026-11-20 | 1.08 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm | +25.0% | -30.1% | 2025-04-08 | 1.08 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -31.0% | 2025-04-08 | 1.09 | 601 | 49% | +16.5% | -0.1% | 13% | 1% | 123 / 186 | 16.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -28.6% | 2023-02-21 | 1.06 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -35.9% | 2019-10-02 | 0.94 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | trend half | +21.2% | -36.7% | 2009-07-08 | 0.99 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.H67 | month-end | Caution/Exit | monthly EW | none | +23.5% | -58.3% | 2008-10-27 | 0.92 | 597 | 49% | +18.5% | -0.3% | 14% | 2% | 151 / 200 | 17.6 | 25 |
| G15.Q75.R67 | daily | Caution/Exit | drift | storm | +19.6% | -39.4% | 2026-11-20 | 0.94 | 937 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 18 |
| G15.Q75.R67 | daily | Caution/Exit | monthly EW | storm | +18.8% | -39.0% | 2026-11-20 | 0.93 | 937 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 18 |
| G15.Q75.R67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +18.9% | -32.8% | 2025-04-08 | 0.94 | 834 | 38% | +8.4% | -2.8% | 7% | 0% | 70 / 107 | 16.5 | 18 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +20.5% | -32.9% | 2025-04-08 | 0.96 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 18 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +19.4% | -31.1% | 2025-04-08 | 0.95 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 18 |
| G15.Q75.R67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.1% | -29.0% | 2025-04-04 | 0.94 | 469 | 44% | +11.2% | -2.8% | 10% | 0% | 101 / 150 | 13.0 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +21.6% | -33.3% | 2025-04-04 | 0.99 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +20.6% | -31.3% | 2025-04-04 | 0.98 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.9% | -29.9% | 2025-04-04 | 0.96 | 399 | 47% | +13.5% | -2.0% | 11% | 0% | 121 / 170 | 12.6 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +18.4% | -27.8% | 2025-04-04 | 0.96 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +15.9% | -37.6% | 2019-11-13 | 0.87 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.8% | -30.6% | 2022-06-13 | 0.99 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.1% | -37.5% | 2022-06-13 | 1.00 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +20.5% | -38.9% | 2026-11-20 | 0.94 | 381 | 48% | +14.4% | -1.4% | 11% | 1% | 125 / 172 | 12.2 | 18 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.0% | -36.4% | 2026-11-20 | 0.94 | 381 | 48% | +14.4% | -1.4% | 11% | 1% | 125 / 172 | 12.2 | 18 |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +19.5% | -34.2% | 2026-11-23 | 0.92 | 366 | 48% | +12.7% | -1.3% | 12% | 1% | 114 / 166 | 11.3 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | drift | storm | +19.4% | -33.2% | 2025-04-04 | 0.92 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm | +18.3% | -31.0% | 2025-04-07 | 0.91 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +18.2% | -30.7% | 2025-04-04 | 0.90 | 502 | 47% | +15.1% | -0.6% | 12% | 1% | 123 / 182 | 16.8 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm + trend half | +15.9% | -27.3% | 2025-04-07 | 0.86 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | storm + trend out | +13.3% | -30.9% | 2020-05-28 | 0.76 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | trend half | +16.7% | -30.6% | 2022-06-13 | 0.87 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.R67 | month-end | Caution/Exit | monthly EW | none | +19.9% | -34.9% | 2022-06-13 | 0.90 | 495 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | daily | Caution/Exit | drift | storm | +19.5% | -39.8% | 2026-11-20 | 0.94 | 939 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 18 |
| G15.Q75.S67 | daily | Caution/Exit | monthly EW | storm | +18.7% | -39.4% | 2026-11-20 | 0.93 | 939 | 36% | +7.6% | -3.0% | 7% | 0% | 58 / 99 | 17.1 | 18 |
| G15.Q75.S67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +18.9% | -32.8% | 2025-04-08 | 0.94 | 835 | 38% | +8.4% | -2.8% | 7% | 0% | 70 / 107 | 16.5 | 18 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +20.5% | -32.9% | 2025-04-08 | 0.96 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 18 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +19.4% | -31.1% | 2025-04-08 | 0.95 | 530 | 45% | +13.4% | -2.3% | 10% | 1% | 99 / 148 | 14.5 | 18 |
| G15.Q75.S67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.1% | -29.0% | 2025-04-04 | 0.94 | 469 | 44% | +11.2% | -2.8% | 10% | 0% | 101 / 150 | 13.0 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +21.6% | -33.3% | 2025-04-04 | 0.99 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +20.6% | -31.3% | 2025-04-04 | 0.98 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.9% | -29.9% | 2025-04-04 | 0.96 | 399 | 47% | +13.5% | -2.0% | 11% | 0% | 121 / 170 | 12.6 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +18.4% | -27.8% | 2025-04-04 | 0.96 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +15.9% | -37.6% | 2019-11-13 | 0.87 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.8% | -30.6% | 2022-06-13 | 0.99 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.1% | -37.5% | 2022-06-13 | 1.00 | 429 | 48% | +17.2% | -1.1% | 12% | 1% | 123 / 179 | 14.2 | 18 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +20.5% | -38.9% | 2026-11-20 | 0.93 | 382 | 48% | +14.4% | -1.5% | 11% | 1% | 124 / 172 | 12.2 | 18 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.0% | -36.4% | 2026-11-20 | 0.94 | 382 | 48% | +14.4% | -1.5% | 11% | 1% | 124 / 172 | 12.2 | 18 |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +19.5% | -34.2% | 2026-11-23 | 0.92 | 367 | 48% | +12.7% | -1.4% | 12% | 1% | 114 / 166 | 11.3 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | drift | storm | +19.4% | -33.0% | 2025-04-04 | 0.92 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm | +18.3% | -30.7% | 2025-04-08 | 0.91 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +18.1% | -30.9% | 2025-04-04 | 0.90 | 501 | 47% | +15.1% | -0.6% | 12% | 1% | 123 / 182 | 16.8 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm + trend half | +15.9% | -27.2% | 2025-04-08 | 0.86 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | storm + trend out | +13.3% | -30.9% | 2020-05-28 | 0.76 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | trend half | +16.7% | -30.6% | 2022-06-13 | 0.87 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.Q75.S67 | month-end | Caution/Exit | monthly EW | none | +19.8% | -34.9% | 2022-06-13 | 0.90 | 494 | 48% | +17.6% | -0.6% | 13% | 2% | 149 / 198 | 18.0 | 18 |
| G15.K75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -41.8% | 2026-11-23 | 1.03 | 1080 | 36% | +7.0% | -2.7% | 7% | 0% | 54 / 95 | 15.2 | 25 |
| G15.K75.G67 | daily | Caution/Exit | monthly EW | storm | +23.4% | -40.8% | 2026-11-23 | 1.03 | 1080 | 36% | +7.0% | -2.7% | 7% | 0% | 54 / 95 | 15.2 | 25 |
| G15.K75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -34.8% | 2026-11-23 | 1.05 | 947 | 38% | +7.7% | -2.3% | 7% | 0% | 70 / 104 | 14.6 | 25 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.1% | -33.2% | 2026-11-20 | 1.10 | 632 | 42% | +12.2% | -2.9% | 11% | 0% | 97 / 145 | 13.6 | 25 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -33.0% | 2025-04-21 | 1.10 | 632 | 42% | +12.2% | -2.9% | 11% | 0% | 97 / 145 | 13.6 | 25 |
| G15.K75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -36.9% | 2025-04-04 | 1.08 | 566 | 42% | +11.3% | -3.3% | 11% | 0% | 98 / 146 | 12.5 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -30.6% | 2025-04-08 | 1.08 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.9% | -30.5% | 2025-04-08 | 1.08 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -34.1% | 2025-04-04 | 1.04 | 480 | 45% | +13.1% | -2.6% | 11% | 0% | 119 / 168 | 12.1 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.7% | -29.3% | 2023-02-21 | 1.04 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.2% | -32.8% | 2019-10-08 | 0.93 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.1% | -33.8% | 2009-07-08 | 1.01 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.2% | -50.6% | 2009-07-08 | 0.97 | 506 | 46% | +15.3% | -1.8% | 13% | 2% | 125 / 178 | 13.4 | 25 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.5% | -34.2% | 2025-04-11 | 0.98 | 488 | 45% | +11.3% | -2.2% | 10% | 1% | 116 / 160 | 11.7 | 25 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.0% | -33.3% | 2025-04-11 | 0.98 | 488 | 45% | +11.3% | -2.2% | 10% | 1% | 116 / 160 | 11.7 | 25 |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -34.7% | 2025-04-11 | 1.02 | 457 | 47% | +11.7% | -1.5% | 10% | 1% | 115 / 160 | 11.0 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | drift | storm | +24.7% | -33.3% | 2026-11-20 | 1.04 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm | +23.8% | -32.2% | 2026-11-20 | 1.03 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| G15.K75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -28.3% | 2025-04-08 | 1.05 | 533 | 49% | +15.9% | -0.4% | 13% | 1% | 123 / 183 | 14.7 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.7% | -29.6% | 2026-11-20 | 1.00 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.3% | -35.2% | 2019-10-22 | 0.89 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.9% | -36.0% | 2009-07-08 | 0.93 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| G15.K75.G67 | month-end | Caution/Exit | monthly EW | none | +21.6% | -58.4% | 2008-10-27 | 0.86 | 528 | 48% | +17.3% | -0.5% | 13% | 2% | 151 / 197 | 15.6 | 25 |
| E15.Q75.E67 | daily | Caution/Exit | drift | storm | +23.0% | -49.1% | 2026-11-20 | 0.99 | 1084 | 34% | +7.6% | -3.0% | 7% | 0% | 48 / 93 | 15.0 | 25 |
| E15.Q75.E67 | daily | Caution/Exit | monthly EW | storm | +22.3% | -47.9% | 2026-11-20 | 0.98 | 1084 | 34% | +7.6% | -3.0% | 7% | 0% | 48 / 93 | 15.0 | 25 |
| E15.Q75.E67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -41.6% | 2026-11-20 | 0.97 | 959 | 36% | +8.3% | -2.6% | 8% | 0% | 64 / 100 | 14.4 | 25 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.3% | -39.2% | 2026-11-20 | 1.01 | 660 | 41% | +11.9% | -3.5% | 11% | 1% | 95 / 138 | 13.7 | 25 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.5% | -36.6% | 2026-11-20 | 1.01 | 660 | 41% | +11.9% | -3.5% | 11% | 1% | 95 / 138 | 13.7 | 25 |
| E15.Q75.E67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -39.0% | 2025-04-21 | 0.98 | 594 | 42% | +10.5% | -3.8% | 10% | 0% | 96 / 137 | 12.5 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.9% | -37.2% | 2026-11-20 | 1.02 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -35.3% | 2026-11-20 | 1.03 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -33.4% | 2025-04-08 | 0.97 | 505 | 43% | +12.5% | -3.0% | 12% | 1% | 112 / 161 | 12.3 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.3% | -33.0% | 2026-11-05 | 1.00 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.0% | -35.4% | 2019-10-02 | 0.90 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.7% | -42.3% | 2022-10-12 | 0.94 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.8% | -56.3% | 2022-10-12 | 0.88 | 536 | 44% | +15.0% | -2.8% | 13% | 2% | 121 / 171 | 13.8 | 25 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -39.6% | 2026-11-20 | 1.02 | 493 | 47% | +14.0% | -1.5% | 12% | 1% | 125 / 164 | 12.2 | 25 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -36.5% | 2026-11-20 | 1.02 | 493 | 47% | +14.0% | -1.5% | 12% | 1% | 125 / 164 | 12.2 | 25 |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -36.7% | 2026-12-21 | 1.06 | 460 | 50% | +14.5% | -0.2% | 12% | 1% | 126 / 163 | 11.4 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | drift | storm | +25.1% | -36.6% | 2026-11-20 | 1.03 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm | +24.1% | -34.6% | 2026-11-20 | 1.02 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.7% | 2025-04-08 | 1.04 | 535 | 48% | +16.6% | -0.6% | 14% | 2% | 123 / 180 | 14.4 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.4% | -31.6% | 2026-11-20 | 1.01 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.3% | -31.8% | 2019-10-02 | 0.91 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | trend half | +20.8% | -36.7% | 2009-07-08 | 0.94 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| E15.Q75.E67 | month-end | Caution/Exit | monthly EW | none | +22.6% | -58.3% | 2008-10-27 | 0.87 | 535 | 48% | +18.1% | -0.5% | 14% | 3% | 151 / 194 | 15.5 | 25 |
| G15.Q75.G67.V75 | daily | Caution/Exit | drift | storm | +26.1% | -42.0% | 2026-11-20 | 1.12 | 830 | 36% | +8.7% | -2.4% | 8% | 0% | 58 / 101 | 12.4 | 19 |
| G15.Q75.G67.V75 | daily | Caution/Exit | monthly EW | storm | +25.1% | -41.0% | 2026-11-20 | 1.11 | 830 | 36% | +8.7% | -2.4% | 8% | 0% | 58 / 101 | 12.4 | 19 |
| G15.Q75.G67.V75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -36.5% | 2019-10-02 | 1.10 | 738 | 39% | +9.4% | -2.1% | 8% | 0% | 76 / 109 | 12.0 | 19 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.8% | -38.2% | 2019-09-27 | 1.17 | 487 | 41% | +15.7% | -2.8% | 13% | 0% | 101 / 153 | 11.1 | 19 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -37.7% | 2019-09-27 | 1.16 | 487 | 41% | +15.7% | -2.8% | 13% | 0% | 101 / 153 | 11.1 | 19 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -45.2% | 2019-09-27 | 1.07 | 436 | 43% | +14.0% | -2.9% | 12% | 0% | 104 / 154 | 10.3 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.3% | -34.9% | 2019-10-02 | 1.20 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -34.0% | 2019-10-02 | 1.21 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -38.1% | 2019-10-02 | 1.11 | 362 | 50% | +17.5% | -0.2% | 13% | 0% | 126 / 183 | 10.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.4% | -37.8% | 2019-10-02 | 1.20 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.2% | -42.1% | 2019-10-02 | 1.11 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.1% | -38.2% | 2019-10-02 | 1.13 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.6% | -52.4% | 2009-07-08 | 1.05 | 380 | 49% | +21.0% | -0.3% | 14% | 1% | 134 / 194 | 11.0 | 19 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -37.1% | 2019-10-02 | 1.10 | 381 | 45% | +15.8% | -2.0% | 12% | 1% | 124 / 171 | 9.8 | 19 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.0% | -35.6% | 2019-10-02 | 1.10 | 381 | 45% | +15.8% | -2.0% | 12% | 1% | 124 / 171 | 9.8 | 19 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -48.5% | 2019-10-02 | 1.07 | 359 | 48% | +15.5% | -0.6% | 12% | 1% | 121 / 170 | 9.3 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | drift | storm | +28.4% | -35.9% | 2019-10-02 | 1.17 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm | +27.1% | -34.9% | 2019-10-02 | 1.16 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -36.5% | 2019-10-02 | 1.14 | 414 | 51% | +19.5% | +0.4% | 14% | 1% | 151 / 193 | 11.9 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.3% | -39.2% | 2019-10-02 | 1.16 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -43.9% | 2019-10-02 | 1.07 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -38.3% | 2019-10-02 | 1.06 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | none | +24.7% | -57.9% | 2008-10-27 | 0.94 | 413 | 50% | +21.2% | +0.2% | 14% | 2% | 152 / 205 | 12.6 | 19 |
| G15.Q75.G67.V67 | daily | Caution/Exit | drift | storm | +27.4% | -37.4% | 2026-11-20 | 1.15 | 766 | 36% | +9.0% | -2.4% | 8% | 0% | 58 / 102 | 11.5 | 18 |
| G15.Q75.G67.V67 | daily | Caution/Exit | monthly EW | storm | +26.1% | -36.5% | 2026-11-20 | 1.14 | 766 | 36% | +9.0% | -2.4% | 8% | 0% | 58 / 102 | 11.5 | 18 |
| G15.Q75.G67.V67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -41.6% | 2019-10-02 | 1.12 | 684 | 39% | +9.8% | -2.1% | 8% | 0% | 75 / 109 | 11.2 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.3% | -46.8% | 2019-09-27 | 1.14 | 453 | 42% | +16.3% | -2.9% | 12% | 0% | 102 / 154 | 10.4 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -45.9% | 2019-09-27 | 1.14 | 453 | 42% | +16.3% | -2.9% | 12% | 0% | 102 / 154 | 10.4 | 18 |
| G15.Q75.G67.V67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -45.7% | 2019-09-27 | 1.08 | 407 | 43% | +14.6% | -2.9% | 13% | 0% | 106 / 155 | 9.6 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -43.9% | 2019-10-02 | 1.16 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -43.3% | 2019-10-02 | 1.15 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -39.2% | 2019-10-02 | 1.10 | 336 | 49% | +18.0% | -0.3% | 13% | 0% | 126 / 184 | 9.3 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.7% | -43.4% | 2019-10-02 | 1.17 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -44.4% | 2019-10-02 | 1.11 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.2% | -47.2% | 2020-03-20 | 1.09 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.6% | -58.4% | 2020-03-20 | 0.98 | 353 | 48% | +21.4% | -0.8% | 14% | 1% | 132 / 194 | 10.2 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -52.3% | 2019-10-02 | 1.08 | 347 | 46% | +17.1% | -1.8% | 12% | 1% | 127 / 174 | 9.2 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -50.7% | 2019-10-02 | 1.08 | 347 | 46% | +17.1% | -1.8% | 12% | 1% | 127 / 174 | 9.2 | 18 |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -44.6% | 2019-10-02 | 1.10 | 328 | 49% | +17.1% | -0.2% | 12% | 1% | 126 / 174 | 8.7 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | drift | storm | +28.9% | -41.6% | 2019-10-02 | 1.19 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm | +27.4% | -40.6% | 2019-10-02 | 1.17 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -41.4% | 2019-10-02 | 1.16 | 367 | 51% | +20.9% | +0.5% | 15% | 1% | 151 / 200 | 11.0 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.4% | -40.6% | 2019-10-02 | 1.20 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.1% | -41.1% | 2019-10-02 | 1.14 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -40.2% | 2019-10-02 | 1.10 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| G15.Q75.G67.V67 | month-end | Caution/Exit | monthly EW | none | +25.0% | -57.9% | 2008-10-27 | 0.95 | 370 | 51% | +22.7% | +0.2% | 15% | 1% | 152 / 210 | 11.6 | 18 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | 20/15/15/10/15/10 | G15.Q75.M67 | H15.Q75.H67 | G15.Q75.H67 | G15.Q75.R67 | G15.Q75.S67 | G15.K75.G67 | E15.Q75.E67 | G15.Q75.G67.V75 | G15.Q75.G67.V67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | +0.0% | +0.0% | -17.9% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -38.5% |
| 2009 | +26.8% | +20.8% | +42.1% | +44.8% | +26.8% | +26.8% | +0.0% | +0.0% | +22.5% | +23.9% | +41.1% | +41.1% | +23.5% |
| 2010 | +51.7% | +54.1% | +60.8% | +54.0% | +51.7% | +51.7% | +0.0% | +0.0% | +51.2% | +53.5% | +58.3% | +59.4% | +12.8% |
| 2011 | +9.2% | +2.7% | +7.2% | +5.1% | +9.2% | +9.2% | +0.0% | +0.0% | +7.0% | -1.6% | +15.0% | +10.2% | -0.0% |
| 2012 | +9.3% | +9.6% | +2.1% | +12.4% | +8.8% | +10.4% | +2.2% | +2.2% | +9.1% | +7.9% | +13.5% | +13.6% | +13.4% |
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
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -11.3% | -11.3% | -5.7% | -11.3% | -11.3% | -11.3% | +0.0% | +0.0% | -11.3% | -11.3% | -11.3% | -11.3% | -38.5% |
| 2009 | +31.4% | +25.0% | +45.7% | +37.8% | +31.4% | +31.4% | +0.0% | +0.0% | +29.4% | +24.8% | +58.7% | +64.2% | +23.5% |
| 2010 | +52.4% | +50.9% | +46.9% | +44.6% | +52.4% | +52.4% | +0.0% | +0.0% | +54.6% | +47.6% | +50.8% | +52.9% | +12.8% |
| 2011 | +14.9% | +1.1% | +10.0% | +5.3% | +14.9% | +14.9% | +0.0% | +0.0% | +12.6% | +5.8% | +19.3% | +13.9% | -0.0% |
| 2012 | +13.3% | +13.3% | +10.9% | +14.3% | +15.9% | +16.0% | +0.3% | +0.3% | +14.6% | +13.3% | +16.0% | +19.1% | +13.4% |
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
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | +0.0% | +0.0% | -17.9% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -38.5% |
| 2009 | +26.7% | +21.2% | +41.4% | +44.2% | +26.7% | +26.7% | +0.0% | +0.0% | +22.8% | +24.0% | +40.8% | +40.8% | +23.5% |
| 2010 | +50.6% | +53.4% | +61.2% | +54.8% | +50.6% | +50.6% | +0.0% | +0.0% | +50.3% | +53.4% | +57.0% | +58.1% | +12.8% |
| 2011 | +11.6% | +3.7% | +8.0% | +6.4% | +11.6% | +11.6% | +0.0% | +0.0% | +8.9% | -2.1% | +17.2% | +13.9% | -0.0% |
| 2012 | +9.2% | +9.7% | +1.5% | +11.3% | +8.0% | +9.7% | +1.9% | +1.9% | +9.0% | +6.6% | +13.6% | +13.8% | +13.4% |
| 2013 | +56.5% | +56.9% | +57.3% | +52.8% | +54.1% | +52.1% | +51.5% | +51.5% | +58.7% | +54.3% | +60.1% | +59.4% | +29.6% |
| 2014 | +26.2% | +25.3% | +25.8% | +25.1% | +22.8% | +25.5% | +29.3% | +29.3% | +25.6% | +26.8% | +26.4% | +27.1% | +11.4% |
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

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +32.3% | +51.7% | +115.5% | +43.8% | +72.0% |  | +63.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +33.0% | +53.5% | +112.3% | +44.7% | +68.2% |  | +62.3% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +25.9% | +52.6% | +127.2% | +46.0% | +63.1% |  | +62.9% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +25.9% | +53.9% | +120.0% | +45.4% | +57.6% |  | +60.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +18.5% | +54.5% | +129.8% | +42.4% | +66.4% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +18.2% | +55.9% | +122.0% | +42.9% | +61.4% |  | +60.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +15.4% | +61.1% | +121.1% | +40.7% | +52.4% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +14.1% | +60.1% | +121.0% | +40.7% | +50.7% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +14.6% | +55.6% | +113.9% | +42.6% | +46.6% |  | +54.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +18.2% | +50.0% | +125.8% | +44.9% | +53.6% |  | +58.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +18.2% | +50.0% | +128.0% | +44.9% | +56.8% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +18.2% | +51.4% | +119.0% | +44.9% | +56.9% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +14.6% | +48.8% | +116.7% | +39.7% | +62.4% |  | +56.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.1% | +37.0% | +94.3% | +38.3% | +43.6% |  | +46.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.0% | +19.8% | +69.3% | +33.7% | +26.8% |  | +33.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +19.0% | +41.3% | +106.3% | +36.4% | +48.2% |  | +50.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +18.7% | +65.6% | +149.4% | +51.2% | +71.5% |  | +71.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +30.4% | +25.5% | +73.0% | +34.3% | +33.4% |  | +39.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +31.6% | +33.0% | +92.4% | +42.5% | +29.7% |  | +45.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +33.7% | +25.5% | +66.1% | +31.2% | +33.4% |  | +38.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +9.4% | +28.9% | +89.4% | +33.8% | +20.2% |  | +36.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +35.5% | +93.0% | +195.2% | +52.8% | +114.6% |  | +98.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +42.1% | +66.5% | +139.7% | +35.0% | +85.5% |  | +73.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +35.8% | +68.4% | +130.1% | +38.5% | +62.1% |  | +67.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +18.2% | +47.5% | +105.4% | +42.9% | +53.6% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +18.2% | +50.4% | +127.9% | +42.9% | +59.7% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +18.2% | +62.5% | +148.2% | +42.9% | +90.9% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +18.2% | +53.6% | +152.1% | +42.9% | +65.7% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +18.2% | +65.8% | +174.0% | +42.9% | +97.7% |  | +79.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +18.2% | +66.5% | +151.5% | +42.9% | +101.8% |  | +76.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +18.2% | +74.5% | +126.7% | +42.9% | +48.0% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +18.2% | +101.7% | +146.5% | +42.9% | +67.8% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +18.2% | +106.0% | +167.1% | +42.9% | +67.8% |  | +80.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +18.2% | +105.9% | +149.9% | +42.9% | +78.2% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +41.7% | +55.9% | +122.0% | +48.2% | +61.4% |  | +65.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +41.7% | +93.0% | +195.2% | +48.2% | +114.6% |  | +98.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +18.2% | +93.0% | +195.2% | +42.9% | +114.6% |  | +92.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +35.5% | +55.9% | +122.0% | +52.8% | +61.4% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +35.5% | +55.9% | +122.0% | +92.8% | +61.4% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | -3.0% | +55.9% | +122.0% | +42.3% | +61.4% |  | +55.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +35.5% | +55.9% | +122.0% | +52.8% | +61.4% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +35.5% | +55.9% | +122.0% | +89.3% | +61.4% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +34.0% | +55.9% | +122.0% | +62.2% | +61.4% |  | +67.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +34.0% | +93.0% | +195.2% | +62.2% | +114.6% |  | +99.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +34.0% | +93.0% | +195.2% | +104.6% | +114.6% |  | +108.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.1% | +93.0% | +195.2% | +47.1% | +114.6% |  | +89.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.0% | +93.0% | +195.2% | +62.2% | +114.6% |  | +99.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.0% | +93.0% | +195.2% | +100.8% | +114.6% |  | +107.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.0% | +47.4% | +124.7% | +38.5% | +55.1% |  | +59.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.9% | +48.5% | +120.3% | +38.3% | +50.5% |  | +58.1% |
| G15.Q75.G67 | month-end | drift | storm | +23.3% | +51.6% | +121.7% | +46.1% | +73.5% |  | +63.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +22.9% | +52.1% | +112.7% | +47.4% | +69.7% |  | +61.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +22.7% | +31.6% | +85.7% | +41.2% | +48.9% |  | +46.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +22.4% | +13.4% | +61.5% | +35.2% | +29.4% |  | +32.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +27.6% | +35.3% | +97.7% | +46.8% | +54.3% |  | +52.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +32.4% | +60.4% | +140.0% | +58.4% | +81.6% |  | +74.6% |
| 50/50/0/0/0/0 | daily | drift | storm | +18.8% | +62.9% | +111.9% | +40.6% | +75.0% |  | +61.8% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +18.5% | +64.5% | +110.5% | +40.6% | +73.3% |  | +61.5% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +18.3% | +66.1% | +126.1% | +42.2% | +63.7% |  | +63.3% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +17.5% | +67.3% | +120.5% | +40.5% | +62.0% |  | +61.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +13.7% | +68.8% | +129.0% | +40.4% | +66.6% |  | +63.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +13.2% | +69.2% | +123.0% | +39.7% | +65.2% |  | +62.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.6% | +48.7% | +96.0% | +33.4% | +50.4% |  | +48.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | +30.1% | +71.6% | +27.2% | +35.8% |  | +35.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +13.4% | +53.3% | +108.1% | +31.6% | +55.0% |  | +52.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +13.7% | +79.4% | +150.5% | +47.8% | +75.0% |  | +73.3% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.4% | +64.7% | +124.8% | +36.1% | +42.7% |  | +58.4% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.4% | +64.8% | +122.4% | +35.6% | +40.2% |  | +57.1% |
| 50/50/0/0/0/0 | month-end | drift | storm | +17.6% | +59.6% | +123.0% | +53.4% | +68.2% |  | +64.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +17.1% | +60.1% | +115.9% | +54.5% | +65.5% |  | +62.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +16.9% | +39.9% | +90.1% | +47.1% | +48.9% |  | +48.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +16.6% | +21.7% | +66.7% | +39.9% | +33.0% |  | +35.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +21.6% | +43.7% | +102.4% | +51.8% | +53.7% |  | +54.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +26.2% | +68.6% | +143.6% | +64.1% | +76.0% |  | +75.7% |
| 20/15/15/10/15/10 | daily | drift | storm | +27.8% | +56.3% | +54.0% | +26.5% | +80.7% |  | +49.1% |
| 20/15/15/10/15/10 | daily | monthly EW | storm | +28.0% | +56.5% | +52.7% | +27.5% | +78.1% |  | +48.6% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | storm | +28.0% | +54.6% | +62.9% | +30.6% | +66.0% |  | +48.4% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | storm | +28.2% | +54.2% | +58.7% | +31.0% | +63.7% |  | +47.2% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | storm | +34.1% | +50.9% | +65.7% | +32.4% | +63.0% |  | +49.2% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm | +34.7% | +49.5% | +60.6% | +33.0% | +61.1% |  | +47.8% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.9% | +32.3% | +47.0% | +29.3% | +44.9% |  | +37.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend out | +29.1% | +16.6% | +34.1% | +25.7% | +29.9% |  | +27.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | trend half | +32.8% | +36.2% | +57.5% | +34.2% | +48.4% |  | +41.8% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | none | +35.3% | +58.2% | +83.3% | +44.8% | +68.4% |  | +58.0% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.1% | +45.3% | +59.9% | +31.5% | +87.6% |  | +51.5% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.3% | +45.9% | +54.9% | +32.3% | +86.6% |  | +50.6% |
| 20/15/15/10/15/10 | month-end | drift | storm | +36.3% | +48.8% | +69.4% | +34.1% | +79.4% |  | +53.6% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm | +37.0% | +47.8% | +67.5% | +35.0% | +76.2% |  | +52.7% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend half | +34.8% | +30.4% | +51.6% | +30.6% | +57.5% |  | +41.0% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend out | +32.6% | +14.7% | +36.9% | +26.3% | +40.2% |  | +30.1% |
| 20/15/15/10/15/10 | month-end | monthly EW | trend half | +38.7% | +33.3% | +62.0% | +38.0% | +62.2% |  | +46.8% |
| 20/15/15/10/15/10 | month-end | monthly EW | none | +44.8% | +54.3% | +90.2% | +46.7% | +86.1% |  | +64.4% |
| G15.Q75.M67 | daily | drift | storm | +26.0% | +48.4% | +97.1% | +32.0% | +57.6% |  | +52.2% |
| G15.Q75.M67 | daily | monthly EW | storm | +26.4% | +49.1% | +92.6% | +32.5% | +55.5% |  | +51.2% |
| G15.Q75.M67 | daily, 3-day confirmation | drift | storm | +35.0% | +36.9% | +103.9% | +38.1% | +48.8% |  | +52.5% |
| G15.Q75.M67 | daily, 3-day confirmation | monthly EW | storm | +35.3% | +37.1% | +94.8% | +38.0% | +45.7% |  | +50.2% |
| G15.Q75.M67 | daily, 5-day confirmation | drift | storm | +35.9% | +36.7% | +108.0% | +37.0% | +42.5% |  | +52.0% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm | +36.4% | +37.6% | +98.7% | +37.9% | +38.3% |  | +49.8% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.5% | +20.5% | +73.5% | +34.9% | +25.6% |  | +37.6% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.7% | +5.2% | +50.9% | +31.7% | +13.3% |  | +26.4% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | trend half | +34.5% | +24.3% | +84.4% | +40.3% | +29.6% |  | +42.6% |
| G15.Q75.M67 | daily, 5-day confirmation | monthly EW | none | +37.0% | +46.1% | +123.5% | +51.0% | +46.8% |  | +60.9% |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.5% | +41.4% | +100.6% | +32.3% | +61.0% |  | +53.8% |
| G15.Q75.M67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.6% | +42.6% | +96.0% | +32.6% | +58.1% |  | +52.6% |
| G15.Q75.M67 | month-end | drift | storm | +28.7% | +46.3% | +112.3% | +31.7% | +50.9% |  | +54.0% |
| G15.Q75.M67 | month-end | monthly EW | storm | +28.7% | +46.8% | +105.6% | +31.5% | +47.2% |  | +52.0% |
| G15.Q75.M67 | month-end | monthly EW | storm + trend half | +27.6% | +28.8% | +79.1% | +27.2% | +31.5% |  | +38.8% |
| G15.Q75.M67 | month-end | monthly EW | storm + trend out | +26.6% | +12.6% | +55.3% | +22.9% | +16.7% |  | +26.8% |
| G15.Q75.M67 | month-end | monthly EW | trend half | +35.4% | +31.7% | +91.0% | +35.1% | +36.0% |  | +45.8% |
| G15.Q75.M67 | month-end | monthly EW | none | +43.7% | +53.2% | +132.8% | +44.8% | +57.0% |  | +66.3% |
| H15.Q75.H67 | daily | drift | storm | +32.3% | +44.4% | +98.9% | +31.6% | +72.2% |  | +55.9% |
| H15.Q75.H67 | daily | monthly EW | storm | +33.0% | +43.1% | +98.1% | +32.0% | +72.8% |  | +55.8% |
| H15.Q75.H67 | daily, 3-day confirmation | drift | storm | +25.9% | +53.0% | +114.5% | +31.9% | +68.3% |  | +58.7% |
| H15.Q75.H67 | daily, 3-day confirmation | monthly EW | storm | +25.9% | +51.4% | +109.2% | +31.5% | +68.4% |  | +57.3% |
| H15.Q75.H67 | daily, 5-day confirmation | drift | storm | +18.5% | +52.7% | +124.8% | +35.8% | +58.1% |  | +58.0% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm | +18.2% | +51.8% | +117.7% | +35.5% | +57.6% |  | +56.2% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.1% | +35.7% | +91.0% | +30.7% | +40.0% |  | +43.1% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.0% | +20.9% | +66.9% | +26.0% | +23.2% |  | +31.0% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | trend half | +19.0% | +39.2% | +100.3% | +29.2% | +44.1% |  | +46.3% |
| H15.Q75.H67 | daily, 5-day confirmation | monthly EW | none | +18.7% | +59.4% | +138.6% | +43.7% | +66.5% |  | +65.4% |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.0% | +29.3% | +127.1% | +26.9% | +86.8% |  | +60.6% |
| H15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.9% | +28.0% | +121.4% | +27.1% | +87.5% |  | +59.4% |
| H15.Q75.H67 | month-end | drift | storm | +23.3% | +46.9% | +106.1% | +31.0% | +56.0% |  | +52.7% |
| H15.Q75.H67 | month-end | monthly EW | storm | +22.9% | +46.1% | +100.6% | +30.4% | +55.6% |  | +51.1% |
| H15.Q75.H67 | month-end | monthly EW | storm + trend half | +22.7% | +29.2% | +76.2% | +25.7% | +37.0% |  | +38.2% |
| H15.Q75.H67 | month-end | monthly EW | storm + trend out | +22.4% | +14.0% | +54.2% | +21.1% | +19.8% |  | +26.3% |
| H15.Q75.H67 | month-end | monthly EW | trend half | +27.6% | +32.1% | +87.8% | +31.3% | +41.7% |  | +44.1% |
| H15.Q75.H67 | month-end | monthly EW | none | +32.4% | +52.4% | +127.0% | +38.6% | +65.8% |  | +63.2% |
| G15.Q75.H67 | daily | drift | storm | +32.3% | +42.2% | +109.6% | +34.9% | +75.0% |  | +58.8% |
| G15.Q75.H67 | daily | monthly EW | storm | +33.0% | +42.8% | +106.4% | +35.9% | +73.3% |  | +58.3% |
| G15.Q75.H67 | daily, 3-day confirmation | drift | storm | +25.9% | +45.3% | +118.2% | +36.6% | +65.0% |  | +58.2% |
| G15.Q75.H67 | daily, 3-day confirmation | monthly EW | storm | +25.9% | +44.5% | +111.1% | +36.8% | +64.2% |  | +56.5% |
| G15.Q75.H67 | daily, 5-day confirmation | drift | storm | +18.5% | +45.0% | +124.7% | +39.2% | +58.1% |  | +57.1% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm | +18.2% | +44.4% | +116.9% | +39.3% | +56.7% |  | +55.1% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.1% | +26.6% | +89.4% | +34.9% | +41.2% |  | +42.0% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.0% | +10.6% | +64.6% | +30.4% | +26.4% |  | +30.0% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | trend half | +19.0% | +30.7% | +101.1% | +37.2% | +45.1% |  | +46.6% |
| G15.Q75.H67 | daily, 5-day confirmation | monthly EW | none | +18.7% | +53.3% | +143.7% | +51.6% | +65.0% |  | +66.5% |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.0% | +30.5% | +132.6% | +35.5% | +88.6% |  | +64.1% |
| G15.Q75.H67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.9% | +30.2% | +126.9% | +36.0% | +84.9% |  | +62.2% |
| G15.Q75.H67 | month-end | drift | storm | +23.3% | +42.4% | +118.8% | +39.9% | +56.5% |  | +56.2% |
| G15.Q75.H67 | month-end | monthly EW | storm | +22.9% | +42.7% | +111.4% | +39.3% | +54.1% |  | +54.1% |
| G15.Q75.H67 | month-end | monthly EW | storm + trend half | +22.7% | +24.2% | +84.6% | +33.9% | +35.9% |  | +40.3% |
| G15.Q75.H67 | month-end | monthly EW | storm + trend out | +22.4% | +7.5% | +60.6% | +28.6% | +19.0% |  | +27.6% |
| G15.Q75.H67 | month-end | monthly EW | trend half | +27.6% | +27.4% | +96.8% | +42.3% | +40.1% |  | +46.8% |
| G15.Q75.H67 | month-end | monthly EW | none | +32.4% | +50.0% | +139.0% | +52.8% | +63.4% |  | +67.5% |
| G15.Q75.R67 | daily | drift | storm | +0.0% | +42.7% | +112.2% | +24.8% | +72.3% |  | +50.4% |
| G15.Q75.R67 | daily | monthly EW | storm | +0.0% | +42.6% | +109.2% | +25.6% | +69.0% |  | +49.3% |
| G15.Q75.R67 | daily, 3-day confirmation | drift | storm | +0.0% | +34.0% | +123.3% | +26.9% | +74.4% |  | +51.7% |
| G15.Q75.R67 | daily, 3-day confirmation | monthly EW | storm | +0.0% | +34.5% | +115.0% | +28.3% | +71.2% |  | +49.8% |
| G15.Q75.R67 | daily, 5-day confirmation | drift | storm | +0.0% | +29.5% | +124.7% | +21.7% | +72.4% |  | +49.7% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm | +0.0% | +30.4% | +116.4% | +23.6% | +66.0% |  | +47.3% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm + trend half | +0.0% | +14.9% | +87.8% | +20.9% | +50.0% |  | +34.7% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.0% | +0.8% | +62.2% | +18.0% | +34.6% |  | +23.1% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | trend half | +0.0% | +18.8% | +99.8% | +28.6% | +54.9% |  | +40.4% |
| G15.Q75.R67 | daily, 5-day confirmation | monthly EW | none | +0.0% | +39.0% | +144.0% | +39.4% | +76.4% |  | +59.7% |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +0.0% | +32.7% | +114.5% | +34.1% | +99.7% |  | +56.2% |
| G15.Q75.R67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +0.0% | +32.4% | +108.9% | +34.2% | +93.2% |  | +53.7% |
| G15.Q75.R67 | month-end | drift | storm | +0.0% | +41.2% | +112.2% | +21.4% | +68.8% |  | +48.7% |
| G15.Q75.R67 | month-end | monthly EW | storm | +0.0% | +41.3% | +104.0% | +22.3% | +58.5% |  | +45.2% |
| G15.Q75.R67 | month-end | monthly EW | storm + trend half | +0.0% | +24.0% | +77.5% | +17.8% | +40.3% |  | +31.9% |
| G15.Q75.R67 | month-end | monthly EW | storm + trend out | +0.0% | +8.6% | +53.8% | +13.3% | +23.4% |  | +19.8% |
| G15.Q75.R67 | month-end | monthly EW | trend half | +0.0% | +26.7% | +89.0% | +25.9% | +44.7% |  | +37.3% |
| G15.Q75.R67 | month-end | monthly EW | none | +0.0% | +47.2% | +130.2% | +36.6% | +68.1% |  | +56.4% |
| G15.Q75.S67 | daily | drift | storm | +0.0% | +42.7% | +112.2% | +24.8% | +72.3% |  | +50.4% |
| G15.Q75.S67 | daily | monthly EW | storm | +0.0% | +42.6% | +109.2% | +25.6% | +69.0% |  | +49.3% |
| G15.Q75.S67 | daily, 3-day confirmation | drift | storm | +0.0% | +34.0% | +123.3% | +26.9% | +74.4% |  | +51.7% |
| G15.Q75.S67 | daily, 3-day confirmation | monthly EW | storm | +0.0% | +34.5% | +115.0% | +28.3% | +71.2% |  | +49.8% |
| G15.Q75.S67 | daily, 5-day confirmation | drift | storm | +0.0% | +29.5% | +124.7% | +21.7% | +72.4% |  | +49.7% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm | +0.0% | +30.4% | +116.4% | +23.6% | +66.0% |  | +47.3% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm + trend half | +0.0% | +14.9% | +87.8% | +20.9% | +50.0% |  | +34.7% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.0% | +0.8% | +62.2% | +18.0% | +34.6% |  | +23.1% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | trend half | +0.0% | +18.8% | +99.8% | +28.6% | +54.9% |  | +40.4% |
| G15.Q75.S67 | daily, 5-day confirmation | monthly EW | none | +0.0% | +39.0% | +144.0% | +39.4% | +76.4% |  | +59.7% |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +0.0% | +32.7% | +114.5% | +34.1% | +99.7% |  | +56.2% |
| G15.Q75.S67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +0.0% | +32.4% | +108.9% | +34.2% | +93.2% |  | +53.7% |
| G15.Q75.S67 | month-end | drift | storm | +0.0% | +41.2% | +112.2% | +21.4% | +67.7% |  | +48.5% |
| G15.Q75.S67 | month-end | monthly EW | storm | +0.0% | +41.3% | +104.0% | +22.3% | +57.5% |  | +45.0% |
| G15.Q75.S67 | month-end | monthly EW | storm + trend half | +0.0% | +24.0% | +77.5% | +17.8% | +39.8% |  | +31.8% |
| G15.Q75.S67 | month-end | monthly EW | storm + trend out | +0.0% | +8.6% | +53.8% | +13.3% | +23.4% |  | +19.8% |
| G15.Q75.S67 | month-end | monthly EW | trend half | +0.0% | +26.7% | +89.0% | +25.9% | +44.0% |  | +37.1% |
| G15.Q75.S67 | month-end | monthly EW | none | +0.0% | +47.2% | +130.2% | +36.6% | +66.6% |  | +56.1% |
| G15.K75.G67 | daily | drift | storm | +21.8% | +48.1% | +107.6% | +39.0% | +69.3% |  | +57.2% |
| G15.K75.G67 | daily | monthly EW | storm | +21.8% | +49.4% | +102.7% | +40.2% | +66.9% |  | +56.2% |
| G15.K75.G67 | daily, 3-day confirmation | drift | storm | +20.7% | +39.6% | +109.6% | +43.9% | +60.6% |  | +54.9% |
| G15.K75.G67 | daily, 3-day confirmation | monthly EW | storm | +20.2% | +40.3% | +103.5% | +43.2% | +56.2% |  | +52.7% |
| G15.K75.G67 | daily, 5-day confirmation | drift | storm | +15.3% | +38.0% | +109.2% | +40.6% | +57.6% |  | +52.1% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm | +14.8% | +39.2% | +103.2% | +40.9% | +51.5% |  | +49.9% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.7% | +22.3% | +78.4% | +36.4% | +36.3% |  | +37.6% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.6% | +7.0% | +55.9% | +31.9% | +21.9% |  | +26.2% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | trend half | +15.5% | +26.1% | +90.1% | +34.5% | +41.1% |  | +41.5% |
| G15.K75.G67 | daily, 5-day confirmation | monthly EW | none | +15.3% | +47.8% | +129.7% | +49.1% | +61.8% |  | +60.7% |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.2% | +30.8% | +116.5% | +34.4% | +43.2% |  | +51.0% |
| G15.K75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.8% | +32.0% | +112.2% | +34.2% | +39.5% |  | +49.5% |
| G15.K75.G67 | month-end | drift | storm | +22.1% | +40.8% | +120.6% | +44.7% | +60.7% |  | +57.8% |
| G15.K75.G67 | month-end | monthly EW | storm | +21.3% | +41.1% | +112.6% | +46.0% | +58.4% |  | +55.9% |
| G15.K75.G67 | month-end | monthly EW | storm + trend half | +21.2% | +22.2% | +85.0% | +40.3% | +41.7% |  | +42.1% |
| G15.K75.G67 | month-end | monthly EW | storm + trend out | +21.0% | +5.4% | +60.3% | +34.6% | +26.0% |  | +29.5% |
| G15.K75.G67 | month-end | monthly EW | trend half | +21.2% | +25.6% | +95.5% | +44.8% | +46.5% |  | +46.7% |
| G15.K75.G67 | month-end | monthly EW | none | +21.3% | +48.7% | +136.4% | +55.1% | +68.8% |  | +66.1% |
| E15.Q75.E67 | daily | drift | storm | +27.4% | +41.6% | +112.7% | +32.6% | +71.9% |  | +57.2% |
| E15.Q75.E67 | daily | monthly EW | storm | +27.8% | +43.1% | +109.8% | +33.3% | +64.6% |  | +55.7% |
| E15.Q75.E67 | daily, 3-day confirmation | drift | storm | +23.4% | +44.4% | +117.1% | +36.6% | +67.6% |  | +57.8% |
| E15.Q75.E67 | daily, 3-day confirmation | monthly EW | storm | +23.2% | +45.5% | +113.0% | +36.1% | +59.4% |  | +55.5% |
| E15.Q75.E67 | daily, 5-day confirmation | drift | storm | +16.5% | +44.4% | +120.5% | +33.1% | +80.4% |  | +59.0% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm | +16.1% | +45.8% | +116.6% | +34.8% | +70.7% |  | +56.8% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.0% | +28.1% | +89.2% | +30.8% | +55.8% |  | +44.0% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.9% | +12.2% | +64.5% | +26.7% | +40.9% |  | +32.0% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | trend half | +16.9% | +32.2% | +101.5% | +32.8% | +60.8% |  | +48.8% |
| E15.Q75.E67 | daily, 5-day confirmation | monthly EW | none | +16.6% | +54.8% | +144.9% | +43.2% | +81.4% |  | +68.2% |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.1% | +46.6% | +116.5% | +28.6% | +60.8% |  | +56.7% |
| E15.Q75.E67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.8% | +47.7% | +114.1% | +29.4% | +52.0% |  | +54.8% |
| E15.Q75.E67 | month-end | drift | storm | +17.3% | +51.0% | +113.4% | +39.7% | +76.1% |  | +59.5% |
| E15.Q75.E67 | month-end | monthly EW | storm | +16.6% | +52.0% | +106.6% | +39.7% | +66.4% |  | +56.2% |
| E15.Q75.E67 | month-end | monthly EW | storm + trend half | +16.3% | +33.2% | +79.8% | +34.9% | +48.4% |  | +42.5% |
| E15.Q75.E67 | month-end | monthly EW | storm + trend out | +16.0% | +16.3% | +55.8% | +30.2% | +31.3% |  | +30.0% |
| E15.Q75.E67 | month-end | monthly EW | trend half | +21.0% | +36.4% | +91.0% | +41.7% | +53.8% |  | +48.8% |
| E15.Q75.E67 | month-end | monthly EW | none | +25.6% | +59.2% | +132.0% | +50.9% | +78.0% |  | +69.1% |
| G15.Q75.G67.V75 | daily | drift | storm | +38.4% | +21.9% | +110.1% | +55.4% | +82.9% |  | +61.7% |
| G15.Q75.G67.V75 | daily | monthly EW | storm | +38.5% | +23.0% | +104.3% | +56.5% | +78.8% |  | +60.2% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | drift | storm | +34.2% | +13.0% | +124.1% | +55.3% | +70.5% |  | +59.4% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | monthly EW | storm | +34.0% | +13.3% | +115.7% | +54.5% | +65.1% |  | +56.5% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | drift | storm | +33.2% | +21.6% | +127.3% | +53.9% | +71.8% |  | +61.6% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm | +33.2% | +21.8% | +118.8% | +53.9% | +65.3% |  | +58.6% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.6% | +12.1% | +91.5% | +48.7% | +46.6% |  | +45.9% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.0% | +3.0% | +67.0% | +43.5% | +29.2% |  | +34.1% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | trend half | +31.5% | +15.7% | +104.0% | +44.1% | +51.0% |  | +49.3% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | none | +33.8% | +29.6% | +147.4% | +64.2% | +74.8% |  | +70.0% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.6% | +19.8% | +131.2% | +49.0% | +63.5% |  | +60.0% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.9% | +20.7% | +123.6% | +49.2% | +60.0% |  | +57.9% |
| G15.Q75.G67.V75 | month-end | drift | storm | +49.5% | +23.9% | +118.5% | +57.4% | +83.1% |  | +66.5% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm | +49.4% | +24.1% | +106.9% | +57.7% | +78.2% |  | +63.3% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend half | +46.6% | +12.0% | +80.4% | +51.2% | +55.0% |  | +49.0% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend out | +43.8% | +0.7% | +56.6% | +44.8% | +33.8% |  | +35.9% |
| G15.Q75.G67.V75 | month-end | monthly EW | trend half | +49.1% | +15.1% | +93.2% | +59.2% | +60.3% |  | +55.4% |
| G15.Q75.G67.V75 | month-end | monthly EW | none | +53.9% | +31.0% | +136.0% | +72.5% | +90.1% |  | +76.7% |
| G15.Q75.G67.V67 | daily | drift | storm | +37.3% | +21.3% | +102.1% | +57.3% | +79.4% |  | +59.5% |
| G15.Q75.G67.V67 | daily | monthly EW | storm | +37.4% | +22.4% | +95.0% | +58.2% | +74.7% |  | +57.5% |
| G15.Q75.G67.V67 | daily, 3-day confirmation | drift | storm | +34.2% | +2.0% | +115.1% | +57.1% | +73.6% |  | +56.4% |
| G15.Q75.G67.V67 | daily, 3-day confirmation | monthly EW | storm | +34.0% | +2.4% | +105.2% | +55.4% | +68.4% |  | +53.1% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | drift | storm | +33.2% | +10.5% | +117.1% | +54.1% | +74.2% |  | +57.8% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm | +33.2% | +10.6% | +106.9% | +52.9% | +68.1% |  | +54.3% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.6% | +4.7% | +88.6% | +48.5% | +49.1% |  | +44.3% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.0% | -1.1% | +71.2% | +44.0% | +31.4% |  | +34.7% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | trend half | +31.5% | +7.1% | +109.7% | +43.9% | +53.6% |  | +49.2% |
| G15.Q75.G67.V67 | daily, 5-day confirmation | monthly EW | none | +33.8% | +15.7% | +154.4% | +63.1% | +77.8% |  | +69.0% |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.1% | -4.8% | +137.7% | +50.1% | +65.4% |  | +57.1% |
| G15.Q75.G67.V67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +36.4% | -3.5% | +127.8% | +50.3% | +62.2% |  | +54.6% |
| G15.Q75.G67.V67 | month-end | drift | storm | +54.5% | +14.5% | +110.3% | +52.5% | +84.0% |  | +63.2% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm | +55.2% | +14.8% | +97.6% | +52.0% | +79.1% |  | +59.7% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm + trend half | +52.3% | +10.5% | +77.6% | +45.3% | +57.9% |  | +48.7% |
| G15.Q75.G67.V67 | month-end | monthly EW | storm + trend out | +49.4% | +6.3% | +59.0% | +38.7% | +38.2% |  | +38.3% |
| G15.Q75.G67.V67 | month-end | monthly EW | trend half | +54.9% | +12.7% | +93.2% | +48.0% | +63.3% |  | +54.4% |
| G15.Q75.G67.V67 | month-end | monthly EW | none | +59.9% | +19.3% | +132.3% | +61.6% | +91.0% |  | +72.8% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | 0.0% | -25.4% | -24.2% | -23.4% | -28.2% | -26.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | 0.0% | -25.4% | -24.2% | -23.4% | -28.2% | -25.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | 0.0% | -22.9% | -24.2% | -25.3% | -28.2% | -30.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | 0.0% | -23.9% | -24.3% | -26.5% | -27.7% | -29.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | 0.0% | -26.9% | -24.3% | -25.5% | -28.8% | -31.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | 0.0% | -26.7% | -24.3% | -24.2% | -27.8% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | 0.0% | -26.9% | -25.0% | -24.1% | -29.6% | -29.2% |
| G15.Q75.G67 | storm + trend half | 0.0% | -26.3% | -20.6% | -22.0% | -26.9% | -25.4% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.4% | -16.6% | -22.0% | -24.8% | -24.5% |
| G15.Q75.G67 | trend half | -24.3% | -28.2% | -25.5% | -27.4% | -27.1% | -25.4% |
| G15.Q75.G67 | none | -43.6% | -28.8% | -34.2% | -32.5% | -29.6% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | 0.0% | -19.3% | -16.1% | -20.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | 0.0% | -20.1% | -18.3% | -22.0% | -26.2% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -8.6% | -19.3% | -16.1% | -26.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | 0.0% | -22.5% | -20.6% | -18.7% | -16.7% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | 0.0% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| 50/50/0/0/0/0 | storm | 0.0% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | 0.0% | -26.8% | -20.9% | -24.2% | -26.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | 0.0% | -30.3% | -17.0% | -24.2% | -24.1% | -24.1% |
| 50/50/0/0/0/0 | trend half | -24.2% | -28.6% | -25.9% | -29.4% | -26.6% | -25.4% |
| 50/50/0/0/0/0 | none | -43.5% | -27.7% | -34.8% | -34.4% | -29.2% | -27.9% |
| 20/15/15/10/15/10 | storm | -17.9% | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm + trend half | -9.1% | -27.0% | -19.7% | -15.1% | -23.8% | -19.5% |
| 20/15/15/10/15/10 | storm + trend out | 0.0% | -28.2% | -17.3% | -15.1% | -19.3% | -18.3% |
| 20/15/15/10/15/10 | trend half | -25.3% | -28.1% | -24.5% | -24.9% | -24.0% | -19.5% |
| 20/15/15/10/15/10 | none | -45.9% | -28.4% | -31.9% | -33.3% | -28.7% | -22.3% |
| G15.Q75.M67 | storm | 0.0% | -27.9% | -24.9% | -19.2% | -29.5% | -27.6% |
| G15.Q75.M67 | storm + trend half | 0.0% | -27.4% | -20.9% | -19.2% | -27.2% | -25.1% |
| G15.Q75.M67 | storm + trend out | 0.0% | -27.4% | -16.9% | -19.2% | -25.0% | -24.4% |
| G15.Q75.M67 | trend half | -24.5% | -29.3% | -25.0% | -28.7% | -27.2% | -25.1% |
| G15.Q75.M67 | none | -43.8% | -31.9% | -33.1% | -35.7% | -29.6% | -27.6% |
| H15.Q75.H67 | storm | 0.0% | -25.8% | -22.5% | -19.4% | -31.5% | -29.5% |
| H15.Q75.H67 | storm + trend half | 0.0% | -27.0% | -18.8% | -19.4% | -27.7% | -27.1% |
| H15.Q75.H67 | storm + trend out | 0.0% | -28.8% | -15.1% | -19.4% | -24.0% | -27.1% |
| H15.Q75.H67 | trend half | -24.3% | -28.6% | -23.6% | -41.7% | -28.0% | -27.1% |
| H15.Q75.H67 | none | -43.6% | -29.1% | -31.9% | -55.0% | -32.0% | -29.5% |
| G15.Q75.H67 | storm | 0.0% | -27.2% | -25.0% | -19.0% | -29.1% | -28.2% |
| G15.Q75.H67 | storm + trend half | 0.0% | -28.2% | -20.8% | -19.0% | -25.8% | -25.6% |
| G15.Q75.H67 | storm + trend out | 0.0% | -30.0% | -16.7% | -19.0% | -22.5% | -25.4% |
| G15.Q75.H67 | trend half | -24.3% | -30.1% | -26.5% | -29.8% | -26.0% | -25.6% |
| G15.Q75.H67 | none | -43.6% | -31.0% | -35.8% | -37.3% | -29.6% | -28.2% |
| G15.Q75.R67 | storm | 0.0% | -25.9% | -23.2% | -20.3% | -30.0% | -28.2% |
| G15.Q75.R67 | storm + trend half | 0.0% | -27.3% | -19.8% | -20.3% | -26.5% | -25.6% |
| G15.Q75.R67 | storm + trend out | 0.0% | -29.4% | -16.5% | -20.3% | -23.2% | -25.4% |
| G15.Q75.R67 | trend half | 0.0% | -28.6% | -23.8% | -30.6% | -26.5% | -25.6% |
| G15.Q75.R67 | none | 0.0% | -28.5% | -31.1% | -37.5% | -30.0% | -28.2% |
| G15.Q75.S67 | storm | 0.0% | -25.9% | -23.2% | -20.3% | -30.0% | -28.2% |
| G15.Q75.S67 | storm + trend half | 0.0% | -27.3% | -19.8% | -20.3% | -26.5% | -25.6% |
| G15.Q75.S67 | storm + trend out | 0.0% | -29.4% | -16.5% | -20.3% | -23.2% | -25.4% |
| G15.Q75.S67 | trend half | 0.0% | -28.6% | -23.8% | -30.6% | -26.5% | -25.6% |
| G15.Q75.S67 | none | 0.0% | -28.5% | -31.1% | -37.5% | -30.0% | -28.2% |
| G15.K75.G67 | storm | 0.0% | -24.0% | -24.7% | -25.2% | -29.3% | -26.4% |
| G15.K75.G67 | storm + trend half | 0.0% | -25.4% | -20.9% | -25.2% | -27.2% | -23.6% |
| G15.K75.G67 | storm + trend out | 0.0% | -27.4% | -17.2% | -25.2% | -25.3% | -22.7% |
| G15.K75.G67 | trend half | -24.4% | -27.3% | -27.2% | -29.6% | -27.3% | -23.6% |
| G15.K75.G67 | none | -43.8% | -27.9% | -36.8% | -35.0% | -29.4% | -26.4% |
| E15.Q75.E67 | storm | 0.0% | -26.8% | -25.5% | -22.5% | -29.5% | -28.6% |
| E15.Q75.E67 | storm + trend half | 0.0% | -27.8% | -21.4% | -22.5% | -27.2% | -26.1% |
| E15.Q75.E67 | storm + trend out | 0.0% | -29.6% | -17.4% | -22.5% | -25.2% | -26.1% |
| E15.Q75.E67 | trend half | -24.3% | -29.7% | -27.4% | -42.2% | -27.4% | -26.1% |
| E15.Q75.E67 | none | -43.6% | -30.6% | -37.0% | -56.2% | -29.8% | -28.6% |
| G15.Q75.G67.V75 | storm | 0.0% | -30.0% | -25.9% | -19.6% | -28.5% | -26.3% |
| G15.Q75.G67.V75 | storm + trend half | 0.0% | -28.4% | -21.6% | -19.6% | -25.8% | -22.9% |
| G15.Q75.G67.V75 | storm + trend out | 0.0% | -27.4% | -17.4% | -19.6% | -23.3% | -21.6% |
| G15.Q75.G67.V75 | trend half | -27.2% | -31.0% | -27.6% | -25.2% | -26.1% | -22.9% |
| G15.Q75.G67.V75 | none | -47.6% | -35.3% | -37.5% | -30.4% | -29.0% | -26.3% |
| G15.Q75.G67.V67 | storm | 0.0% | -33.8% | -26.6% | -18.7% | -27.6% | -24.6% |
| G15.Q75.G67.V67 | storm + trend half | 0.0% | -30.3% | -22.0% | -18.7% | -24.9% | -21.1% |
| G15.Q75.G67.V67 | storm + trend out | 0.0% | -27.4% | -17.4% | -18.7% | -22.4% | -19.7% |
| G15.Q75.G67.V67 | trend half | -27.2% | -34.4% | -30.7% | -24.3% | -25.1% | -21.1% |
| G15.Q75.G67.V67 | none | -47.6% | -42.1% | -42.7% | -29.5% | -28.1% | -24.6% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 33%, median share of time held 40%, median round trips 6, median re-buy price vs the previous exit +25.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| FIX | 2008-09-04 → 2026-08-07 | 17.9 | 4 | 16% | +13755% | +444% | 34% | -56% | -21% | +240% | +27% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 36% | +7747% | +12% | 3% | -69% | -28% | +37% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 40% | +7547% | +902% | 53% | -82% | -19% | +343% | +47% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 7 | 34% | +3358% | +206% | 32% | -34% | -13% | +97% | +32% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 25% | +2740% | -39% | -15% | -54% | -18% | +42% | +15% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 10 | 67% | +2699% | +557% | 56% | -39% | -23% | +449% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 29% | +1982% | +17% | 5% | -59% | -18% | +45% | +18% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 44% | +1826% | +137% | 29% | -51% | -19% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 13 | 55% | +1426% | +211% | 42% | -70% | -18% | +142% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 39% | +1275% | +278% | 51% | -58% | -16% | +88% | +17% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +7% | 3% | -58% | -9% | +23% | +539% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| TDG | 2009-07-09 → 2016-12-14 | 7.4 | 3 | 88% | +1181% | +745% | 84% | -23% | +4% | +227% | +23% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VRTX | 2008-09-30 → 2022-12-30 | 14.2 | 7 | 17% | +769% | -3% | -1% | -54% | -22% | +27% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 38%, median share of time held 46%, median round trips 8, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| FIX | 2008-09-04 → 2026-08-07 | 17.9 | 4 | 16% | +13755% | +444% | 34% | -56% | -21% | +240% | +27% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 7 | 40% | +8484% | +792% | 49% | -82% | -19% | +343% | +37% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 9 | 37% | +3358% | +157% | 27% | -34% | -13% | +97% | +28% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| TDG | 2009-07-09 → 2020-03-11 | 10.7 | 5 | 80% | +2772% | +1073% | 73% | -31% | -5% | +255% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 11 | 70% | +2699% | +478% | 53% | -39% | -23% | +449% | +18% |
| AXON | 2015-01-05 → 2025-05-02 | 10.3 | 9 | 30% | +2345% | +57% | 14% | -59% | -18% | +45% | +11% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 3 | 22% | +2089% | +143% | 29% | -44% | -0% | +89% | +359% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 14 | 53% | +1608% | +184% | 37% | -70% | -18% | +142% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| VRTX | 2008-09-30 → 2024-10-28 | 16.1 | 9 | 27% | +1333% | +40% | 13% | -54% | -22% | +37% | +22% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 6 | 22% | +1248% | +67% | 20% | -64% | -12% | +55% | +16% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| UTHR | 2008-06-27 → 2026-07-01 | 18.0 | 8 | 24% | +1035% | +142% | 36% | -60% | -8% | +59% | +31% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 37%, median share of time held 47%, median round trips 4, median re-buy price vs the previous exit +58.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| TDG | 2009-07-09 → 2025-09-30 | 16.2 | 5 | 55% | +9755% | +716% | 46% | -63% | -9% | +228% | +80% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 2 | 20% | +9321% | +467% | 38% | -56% | -21% | +616% | +1561% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 57% | +7547% | +975% | 55% | -82% | -19% | +343% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 41% | +3729% | +869% | 62% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 59% | +3451% | +678% | 57% | -65% | -23% | +686% | +28% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2009-09-22 → 2021-10-04 | 12.0 | 6 | 46% | +3302% | +269% | 37% | -34% | -14% | +158% | +34% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 54% | +3002% | +44% | 11% | -60% | -44% | +167% | +72% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| CPRT | 2008-05-13 → 2024-09-30 | 16.4 | 3 | 32% | +1903% | +273% | 44% | -52% | -10% | +324% | +142% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 69% | +1443% | +422% | 60% | -48% | -14% | +178% | +25% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 10 | 67% | +1426% | +324% | 53% | -70% | -8% | +141% | +19% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-06-30 | 12.2 | 4 | 33% | +1303% | +49% | 15% | -64% | -12% | +50% | +28% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 33% | +1244% | +45% | 14% | -58% | -24% | +71% | +96% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 5 | 76% | +1196% | +469% | 68% | -47% | +1% | +122% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 37%, median share of time held 47%, median round trips 4, median re-buy price vs the previous exit +33.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| TDG | 2009-07-09 → 2025-09-30 | 16.2 | 4 | 44% | +9755% | +651% | 44% | -63% | -12% | +228% | +24% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 2 | 20% | +9321% | +467% | 38% | -56% | -21% | +616% | +1561% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 59% | +7747% | +260% | 29% | -69% | -28% | +196% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 57% | +7547% | +975% | 55% | -82% | -19% | +343% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 7 | 38% | +3732% | +489% | 49% | -66% | -22% | +120% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2009-09-22 → 2021-10-04 | 12.0 | 6 | 46% | +3302% | +269% | 37% | -34% | -14% | +158% | +34% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 36% | +2740% | -3% | -1% | -54% | -18% | +84% | +13% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 77% | +2699% | +754% | 64% | -39% | -23% | +686% | +26% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 50% | +2082% | +1% | 0% | -60% | -44% | +167% | +72% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 9 | 61% | +1826% | +416% | 55% | -51% | -14% | +196% | +10% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 31% | +1594% | +134% | 30% | -38% | +18% | +98% | +623% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 47% | +1443% | +243% | 45% | -48% | -14% | +105% | +28% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 12 | 60% | +1426% | +269% | 48% | -70% | -8% | +142% | +16% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-01-31 | 11.8 | 5 | 19% | +1305% | +34% | 11% | -64% | -12% | +55% | +45% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 3 | 13% | +1244% | -15% | -6% | -58% | -24% | +23% | +553% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| ISRG | 2008-03-25 → 2025-09-30 | 17.5 | 6 | 22% | +1135% | +4% | 2% | -76% | -17% | +36% | +17% |
| VRTX | 2008-09-30 → 2024-04-30 | 15.6 | 8 | 22% | +1082% | +5% | 2% | -54% | -22% | +27% | +31% |
| NOW | 2015-07-29 → 2025-09-30 | 10.2 | 5 | 74% | +1080% | +652% | 82% | -51% | -14% | +609% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 33%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +33.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 3 | 18% | +9321% | +348% | 33% | -56% | -21% | +145% | +794% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 46% | +7747% | +215% | 26% | -69% | -28% | +131% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 54% | +7547% | +986% | 55% | -82% | -19% | +343% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 6 | 38% | +3358% | +212% | 32% | -34% | -13% | +115% | +60% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 36% | +2783% | +29% | 7% | -59% | -22% | +101% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 33% | +2740% | -24% | -8% | -54% | -34% | +118% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 32% | +2436% | +179% | 32% | -66% | -22% | +67% | +22% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 11 | 54% | +1826% | +268% | 44% | -51% | -14% | +104% | +11% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 27% | +1594% | +153% | 33% | -38% | +18% | +113% | +571% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 13 | 55% | +1426% | +211% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 66% | +1275% | +659% | 77% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| TDG | 2009-07-09 → 2016-12-14 | 7.4 | 3 | 88% | +1181% | +745% | 84% | -23% | +4% | +227% | +23% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 8 | 64% | +1140% | +415% | 65% | -51% | -14% | +243% | +12% |
| VRTX | 2008-09-30 → 2024-04-30 | 15.6 | 8 | 19% | +1082% | +2% | 1% | -54% | -22% | +27% | +31% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 33%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| FIX | 2008-09-04 → 2026-10-23 | 18.1 | 3 | 17% | +9397% | +352% | 33% | -56% | -21% | +145% | +794% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 46% | +7747% | +215% | 26% | -69% | -28% | +131% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 49% | +7547% | +742% | 49% | -82% | -19% | +343% | +72% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 6 | 38% | +3358% | +212% | 32% | -34% | -13% | +115% | +60% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 36% | +2783% | +29% | 7% | -59% | -22% | +101% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 33% | +2740% | -24% | -8% | -54% | -34% | +118% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 32% | +2436% | +179% | 32% | -66% | -22% | +67% | +22% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 11 | 54% | +1826% | +268% | 44% | -51% | -14% | +104% | +11% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2012-10-31 → 2023-06-30 | 10.7 | 2 | 27% | +1594% | +153% | 33% | -38% | +18% | +113% | +571% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 13 | 55% | +1426% | +211% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 59% | +1275% | +337% | 56% | -58% | -16% | +140% | +25% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| TDG | 2009-07-09 → 2016-12-14 | 7.4 | 3 | 88% | +1181% | +745% | 84% | -23% | +4% | +227% | +23% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 8 | 64% | +1140% | +415% | 65% | -51% | -14% | +243% | +12% |
| VRTX | 2008-09-30 → 2024-04-30 | 15.6 | 8 | 19% | +1082% | +2% | 1% | -54% | -22% | +27% | +31% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 33%, median share of time held 39%, median round trips 5, median re-buy price vs the previous exit +31.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| FIX | 2008-09-04 → 2026-10-23 | 18.1 | 3 | 17% | +9397% | +352% | 33% | -56% | -21% | +145% | +794% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 15 | 45% | +7747% | +218% | 27% | -69% | -27% | +74% | +19% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 6 | 48% | +7547% | +755% | 49% | -82% | -19% | +343% | +72% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 33% | +3999% | -32% | -10% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 55% | +3451% | +808% | 62% | -65% | -23% | +660% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 6 | 36% | +3358% | +246% | 35% | -34% | -13% | +139% | +45% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 39% | +2740% | +85% | 18% | -54% | -29% | +251% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TDG | 2009-07-09 → 2020-03-16 | 10.7 | 4 | 64% | +2003% | +432% | 55% | -49% | -37% | +227% | +24% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| CRM | 2008-03-04 → 2020-12-02 | 12.7 | 12 | 58% | +1426% | +201% | 40% | -70% | -18% | +116% | +19% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 58% | +1275% | +422% | 63% | -58% | -16% | +140% | +27% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 23% | +1250% | +84% | 23% | -58% | -9% | +41% | +37% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 55% | +1178% | +146% | 35% | -48% | -14% | +54% | +32% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 9 | 59% | +1140% | +229% | 47% | -51% | -14% | +104% | +19% |
| VRTX | 2008-09-30 → 2024-04-09 | 15.5 | 8 | 18% | +1117% | +4% | 2% | -54% | -22% | +27% | +31% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| URI | 2013-04-11 → 2024-06-17 | 11.2 | 4 | 19% | +1043% | +58% | 19% | -64% | -12% | +61% | +28% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 0, 2009: 7, 2010: 8, 2011: 27, 2012: 34, 2013: 25, 2014: 30, 2015: 40, 2016: 31, 2017: 29, 2018: 30, 2019: 34, 2020: 32, 2021: 43, 2022: 40, 2023: 25, 2024: 40, 2025: 48, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2009-09-30 | 2025-08-31 | 72 | 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-03-31 | 69 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-30 | 2026-04-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2009-07-31 | 2025-09-30 | 64 | 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 63 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| REGN | 2011-07-31 | 2023-10-31 | 62 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| ULTA | 2010-06-30 | 2023-04-30 | 61 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| CPRT | 2017-01-31 | 2024-08-30 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| VEEV | 2017-03-31 | 2021-10-31 | 56 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-05-30 | 53 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| AMZN | 2011-07-31 | 2021-08-31 | 52 | 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| HEI | 2011-10-31 | 2023-09-29 | 47 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| ADBE | 2016-12-30 | 2021-08-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ODFL | 2012-01-31 | 2023-12-31 | 44 | 2012, 2013, 2014, 2015, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| ISRG | 2010-10-31 | 2025-07-31 | 43 | 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| GILD | 2009-06-30 | 2015-12-31 | 39 | 2009, 2013, 2014, 2015 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| MNST | 2011-10-31 | 2016-10-31 | 37 | 2011, 2012, 2013, 2015, 2016 |
| ILMN | 2009-06-30 | 2019-09-30 | 37 | 2009, 2014, 2015, 2019 |
| 0700.HK | 2014-01-31 | 2018-11-30 | 36 | 2014, 2015, 2017, 2018 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| MA | 2012-08-31 | 2020-11-30 | 34 | 2012, 2013, 2019, 2020 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 0, 2009: 0, 2010: 0, 2011: 15, 2012: 20, 2013: 15, 2014: 22, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 25, 2020: 20, 2021: 30, 2022: 26, 2023: 11, 2024: 25, 2025: 36, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| MELI | 2011-07-31 | 2024-11-29 | 60 | 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-08-31 | 2026-04-30 | 55 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-10-31 | 54 | 2017, 2018, 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| AMZN | 2011-07-31 | 2021-08-31 | 52 | 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-08-31 | 44 | 2012, 2013, 2015, 2016, 2020, 2025 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| ULTA | 2011-08-31 | 2017-09-29 | 40 | 2011, 2012, 2013, 2016, 2017 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| MPWR | 2016-06-30 | 2022-10-31 | 35 | 2016, 2017, 2021, 2022 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| BKNG | 2011-07-31 | 2025-03-31 | 33 | 2011, 2012, 2014, 2015, 2024, 2025 |
| ODFL | 2012-09-30 | 2023-05-31 | 32 | 2012, 2013, 2014, 2015, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ADBE | 2018-03-30 | 2021-07-30 | 31 | 2018, 2019, 2020, 2021 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| AAPL | 2011-06-30 | 2016-02-29 | 28 | 2011, 2012, 2013, 2015, 2016 |
| ILMN | 2014-02-28 | 2019-09-30 | 28 | 2014, 2015, 2019 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ISRG | 2012-09-30 | 2025-07-31 | 25 | 2012, 2013, 2018, 2019, 2024, 2025 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| HEI | 2011-10-31 | 2020-05-31 | 24 | 2011, 2012, 2019, 2020 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| 0700.HK | 2015-02-27 | 2018-11-30 | 23 | 2015, 2017, 2018 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 0, 2009: 0, 2010: 0, 2011: 13, 2012: 15, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ULTA | 2011-08-31 | 2017-06-30 | 36 | 2011, 2012, 2013, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| MELI | 2011-11-30 | 2021-04-30 | 28 | 2011, 2017, 2018, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| AMZN | 2011-07-31 | 2018-11-30 | 23 | 2011, 2016, 2017, 2018 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| AAPL | 2011-06-30 | 2015-10-30 | 18 | 2011, 2012, 2015 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| BKNG | 2011-07-31 | 2024-06-30 | 17 | 2011, 2012, 2024 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CMG | 2011-06-30 | 2012-08-31 | 15 | 2011, 2012 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| WAB | 2012-08-31 | 2013-11-29 | 15 | 2012, 2013 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 0, 2009: 0, 2010: 0, 2011: 13, 2012: 15, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ULTA | 2011-08-31 | 2017-06-30 | 36 | 2011, 2012, 2013, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| MELI | 2011-11-30 | 2021-04-30 | 28 | 2011, 2017, 2018, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| AMZN | 2011-07-31 | 2018-11-30 | 23 | 2011, 2016, 2017, 2018 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| AAPL | 2011-06-30 | 2015-10-30 | 18 | 2011, 2012, 2015 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| BKNG | 2011-07-31 | 2024-06-30 | 17 | 2011, 2012, 2024 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CMG | 2011-06-30 | 2012-08-31 | 15 | 2011, 2012 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| WAB | 2012-08-31 | 2013-11-29 | 15 | 2012, 2013 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 0, 2009: 7, 2010: 8, 2011: 19, 2012: 18, 2013: 20, 2014: 17, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 24, 2023: 21, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-06-30 | 2023-04-30 | 52 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| DXCM | 2014-01-31 | 2020-12-31 | 48 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 37 | 2011, 2012, 2013, 2014, 2015, 2023 |
| MELI | 2010-08-31 | 2021-01-31 | 36 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2009-07-31 | 2012-07-31 | 35 | 2009, 2010, 2011, 2012 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| TDG | 2009-09-30 | 2024-02-29 | 31 | 2009, 2010, 2012, 2013, 2019, 2020, 2024 |
| AVGO | 2015-02-27 | 2025-11-30 | 30 | 2015, 2016, 2017, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 30 | 2015, 2016, 2022, 2023, 2024 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TEAM | 2018-06-29 | 2020-06-30 | 25 | 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ILMN | 2009-06-30 | 2015-07-31 | 24 | 2009, 2014, 2015 |
| MNST | 2011-10-31 | 2016-04-29 | 24 | 2011, 2012, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| GILD | 2009-06-30 | 2014-10-31 | 23 | 2009, 2013, 2014 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| FTNT | 2012-02-29 | 2022-10-31 | 19 | 2012, 2015, 2019, 2022 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| AMZN | 2011-09-30 | 2018-09-30 | 17 | 2011, 2016, 2017, 2018 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| BX | 2013-12-31 | 2022-10-31 | 17 | 2013, 2014, 2022 |
| TSCO | 2011-08-31 | 2013-03-31 | 17 | 2011, 2012, 2013 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| VRT | 2024-04-30 | 2026-10-30 | 17 | 2024, 2025, 2026 |
| ZS | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| HEI | 2017-08-31 | 2023-09-29 | 16 | 2017, 2018, 2019, 2023 |
| ISRG | 2010-10-31 | 2018-11-30 | 15 | 2010, 2011, 2012, 2013, 2018 |
| URI | 2013-07-31 | 2024-04-30 | 15 | 2013, 2014, 2023, 2024 |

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
| NVDA | 2016 | 2008-01-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-05-31 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2009-03-31 | 2009-03-31 | +21740% |
| TSLA | 2020 | 2014-03-31 | 2014-03-31 | +3425% |
| SMCI | 2023 | 2008-08-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-04-30 | 2014-01-31 | +5301% |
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
| LLY | 2023 | 2007-12-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | 2008-03-31 | 2010-12-31 | +5577% |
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
| ORLY | 2015 | 2009-05-31 | 2010-05-31 | +3070% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2008-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 2006-12-31; median earnings rows: 80
- Tickers with usable quarters: 531; median quarters per ticker: 80; earliest usable quarter overall: 1986-12-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
