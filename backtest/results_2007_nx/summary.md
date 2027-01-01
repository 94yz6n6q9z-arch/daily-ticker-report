# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 05:42 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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


**Universe: no sector/industry exclusions** — every name with fundamentals, one pool, the same rules.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +24.0% | -44.4% | 2026-11-23 | 1.07 | 1414 | 36% | +7.3% | -2.7% | 7% | 0% | 53 / 96 | 20.0 | 35 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -42.7% | 2026-11-23 | 1.08 | 1414 | 36% | +7.3% | -2.7% | 7% | 0% | 53 / 96 | 20.0 | 35 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -38.1% | 2026-12-16 | 1.07 | 1263 | 38% | +7.8% | -2.4% | 7% | 0% | 64 / 103 | 19.3 | 35 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.9% | -38.8% | 2026-11-20 | 1.09 | 833 | 42% | +12.3% | -2.9% | 11% | 1% | 99 / 145 | 17.9 | 35 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -36.1% | 2026-11-20 | 1.10 | 833 | 42% | +12.3% | -2.9% | 11% | 1% | 99 / 145 | 17.9 | 35 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -36.6% | 2025-04-21 | 1.09 | 761 | 42% | +10.9% | -3.1% | 11% | 0% | 99 / 144 | 16.5 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.9% | -33.5% | 2026-11-20 | 1.07 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -31.5% | 2025-04-07 | 1.09 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -33.6% | 2025-04-08 | 1.08 | 657 | 46% | +12.9% | -2.2% | 12% | 1% | 118 / 165 | 16.1 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +23.5% | -30.4% | 2025-04-07 | 1.11 | 838 | 46% | +14.3% | -2.1% | 12% | 2% | 126 / 176 | 21.9 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.4% | -30.3% | 2025-04-07 | 1.11 | 858 | 46% | +14.1% | -1.9% | 12% | 2% | 128 / 176 | 22.4 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.6% | -29.6% | 2025-04-04 | 1.09 | 658 | 49% | +25.7% | -0.8% | 15% | 3% | 167 / 284 | 27.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.9% | -31.8% | 2023-05-02 | 1.08 | 643 | 47% | +21.2% | -1.5% | 15% | 3% | 148 / 245 | 23.4 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.4% | -32.8% | 2026-11-20 | 1.07 | 676 | 47% | +17.5% | -1.6% | 14% | 2% | 132 / 201 | 20.2 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.2% | -31.5% | 2026-11-20 | 1.08 | 682 | 46% | +17.1% | -1.9% | 14% | 3% | 130 / 196 | 19.9 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.8% | -32.1% | 2026-11-20 | 1.10 | 705 | 46% | +17.4% | -2.2% | 13% | 3% | 132 / 197 | 20.7 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.3% | -29.0% | 2025-04-07 | 1.05 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.8% | -35.6% | 2019-10-02 | 0.94 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.3% | -34.0% | 2023-02-21 | 0.98 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.2% | -46.3% | 2009-07-08 | 0.91 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.1% | -32.4% | 2011-11-25 | 0.94 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +20.5% | -32.0% | 2011-11-25 | 1.01 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.1% | -32.4% | 2011-11-25 | 0.92 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.7% | -28.0% | 2019-01-16 | 1.01 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +32.0% | -36.1% | 2023-05-02 | 1.18 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.3% | -31.5% | 2025-04-07 | 1.16 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +26.6% | -31.5% | 2025-04-07 | 1.13 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +23.5% | -31.5% | 2025-04-07 | 1.07 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +24.3% | -31.5% | 2025-04-07 | 1.09 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +27.1% | -31.9% | 2025-04-21 | 1.14 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +25.1% | -31.5% | 2025-04-07 | 1.10 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +27.9% | -32.6% | 2025-04-21 | 1.15 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +28.0% | -32.7% | 2025-04-21 | 1.15 | 777 | 45% | +14.5% | -2.0% | 12% | 2% | 113 / 164 | 18.6 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +24.6% | -31.5% | 2025-04-07 | 1.09 | 791 | 47% | +14.3% | -1.6% | 12% | 2% | 103 / 157 | 18.3 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.0% | -33.5% | 2020-04-03 | 1.14 | 791 | 47% | +14.3% | -1.6% | 12% | 2% | 103 / 157 | 18.3 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +27.6% | -34.6% | 2020-04-03 | 1.14 | 791 | 47% | +14.3% | -1.6% | 12% | 2% | 103 / 157 | 18.3 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +27.7% | -34.6% | 2020-04-03 | 1.14 | 791 | 47% | +14.3% | -1.6% | 12% | 2% | 103 / 157 | 18.3 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +26.3% | -31.5% | 2025-04-07 | 1.12 | 710 | 45% | +15.0% | -2.6% | 13% | 2% | 124 / 175 | 18.2 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +31.4% | -31.5% | 2025-04-07 | 1.22 | 710 | 45% | +15.0% | -2.6% | 13% | 2% | 124 / 175 | 18.2 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +29.4% | -31.5% | 2025-04-07 | 1.19 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +26.9% | -36.1% | 2023-05-02 | 1.08 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +29.9% | -36.1% | 2023-05-02 | 1.12 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +23.2% | -34.4% | 2023-02-21 | 1.02 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +26.0% | -36.1% | 2023-05-02 | 1.04 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +28.0% | -36.1% | 2023-05-02 | 1.08 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +27.5% | -31.5% | 2025-04-07 | 1.11 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +32.6% | -31.5% | 2025-04-07 | 1.21 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +35.8% | -31.5% | 2025-04-07 | 1.25 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +28.6% | -31.5% | 2025-04-07 | 1.15 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.7% | -31.5% | 2025-04-07 | 1.17 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.8% | -31.5% | 2025-04-07 | 1.21 | 688 | 46% | +15.1% | -2.2% | 13% | 2% | 124 / 174 | 17.8 | 35 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.9% | -38.0% | 2026-11-23 | 1.03 | 649 | 45% | +13.2% | -2.3% | 11% | 1% | 119 / 164 | 15.8 | 35 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.6% | -34.9% | 2026-11-20 | 1.05 | 649 | 45% | +13.2% | -2.3% | 11% | 1% | 119 / 164 | 15.8 | 35 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.4% | 2026-12-21 | 1.07 | 612 | 47% | +13.1% | -1.0% | 11% | 1% | 118 / 161 | 14.7 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.1% | -33.5% | 2026-11-20 | 1.08 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -31.9% | 2026-11-20 | 1.09 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.3% | 2025-04-08 | 1.12 | 709 | 48% | +16.5% | -0.7% | 13% | 1% | 123 / 182 | 19.2 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.1% | -29.3% | 2026-11-20 | 1.05 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.6% | -34.3% | 2019-10-02 | 0.93 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.6% | -29.5% | 2018-12-24 | 0.99 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +23.0% | -51.2% | 2008-10-27 | 0.94 | 704 | 48% | +17.7% | -1.0% | 14% | 2% | 151 / 196 | 20.5 | 35 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +23.5% | -41.9% | 2026-11-23 | 1.07 | 1740 | 36% | +7.1% | -2.9% | 7% | 0% | 52 / 94 | 24.4 | 45 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +23.0% | -40.1% | 2026-11-23 | 1.08 | 1740 | 36% | +7.1% | -2.9% | 7% | 0% | 52 / 94 | 24.4 | 45 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -33.2% | 2026-11-23 | 1.08 | 1533 | 37% | +7.6% | -2.5% | 7% | 0% | 64 / 102 | 23.4 | 45 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -37.0% | 2026-11-20 | 1.09 | 1038 | 42% | +11.8% | -2.8% | 11% | 1% | 99 / 144 | 22.3 | 45 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.9% | -33.3% | 2026-11-20 | 1.11 | 1038 | 42% | +11.8% | -2.8% | 11% | 1% | 99 / 144 | 22.3 | 45 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -33.8% | 2025-04-21 | 1.09 | 940 | 43% | +10.6% | -2.8% | 11% | 0% | 100 / 144 | 20.4 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.1% | -31.3% | 2025-04-08 | 1.11 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -30.4% | 2025-04-08 | 1.13 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -31.2% | 2025-04-08 | 1.11 | 812 | 46% | +12.4% | -2.1% | 11% | 1% | 118 / 166 | 20.0 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.7% | -27.2% | 2018-12-24 | 1.10 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.3% | -33.5% | 2019-10-02 | 0.99 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.6% | -32.1% | 2023-05-02 | 1.01 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.1% | -47.9% | 2009-07-08 | 0.93 | 851 | 47% | +14.5% | -1.7% | 12% | 2% | 125 / 175 | 22.1 | 45 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -33.7% | 2025-04-21 | 1.07 | 794 | 45% | +12.9% | -2.3% | 11% | 1% | 118 / 162 | 19.2 | 45 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.0% | -32.2% | 2025-04-21 | 1.08 | 794 | 45% | +12.9% | -2.3% | 11% | 1% | 118 / 162 | 19.2 | 45 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.9% | 2025-04-21 | 1.09 | 737 | 48% | +12.8% | -0.9% | 12% | 1% | 118 / 161 | 17.7 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +24.7% | -31.1% | 2026-11-20 | 1.09 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +24.0% | -28.2% | 2025-04-08 | 1.10 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.2% | 2025-04-08 | 1.15 | 858 | 49% | +16.6% | -0.4% | 14% | 1% | 123 / 184 | 23.4 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.1% | -28.3% | 2018-12-24 | 1.08 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.8% | -33.6% | 2019-10-02 | 0.97 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +20.7% | -30.4% | 2008-10-27 | 1.02 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +22.9% | -52.6% | 2008-10-27 | 0.95 | 848 | 49% | +17.8% | -0.4% | 14% | 2% | 151 / 198 | 25.0 | 45 |
| G10.Q75 | daily | Caution/Exit | drift | storm | +23.8% | -46.1% | 2026-11-23 | 1.06 | 1402 | 36% | +7.2% | -2.7% | 7% | 0% | 54 / 96 | 19.9 | 35 |
| G10.Q75 | daily | Caution/Exit | monthly EW | storm | +23.4% | -44.5% | 2026-11-23 | 1.07 | 1402 | 36% | +7.2% | -2.7% | 7% | 0% | 54 / 96 | 19.9 | 35 |
| G10.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -37.7% | 2026-12-16 | 1.07 | 1247 | 38% | +7.8% | -2.4% | 7% | 0% | 65 / 103 | 19.1 | 35 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.2% | -40.5% | 2026-11-20 | 1.10 | 829 | 42% | +12.3% | -2.8% | 11% | 1% | 98 / 144 | 17.8 | 35 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.6% | -38.0% | 2026-11-20 | 1.11 | 829 | 42% | +12.3% | -2.8% | 11% | 1% | 98 / 144 | 17.8 | 35 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -36.1% | 2025-04-21 | 1.09 | 749 | 43% | +11.1% | -2.9% | 11% | 0% | 99 / 145 | 16.3 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.9% | -32.4% | 2025-04-07 | 1.11 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -31.2% | 2025-04-07 | 1.13 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -33.0% | 2025-04-08 | 1.11 | 639 | 47% | +13.4% | -1.8% | 12% | 0% | 119 / 167 | 15.9 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.1% | -28.5% | 2025-04-07 | 1.09 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.5% | -36.4% | 2019-10-02 | 0.97 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.2% | -30.2% | 2023-02-21 | 1.02 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.3% | -46.3% | 2009-07-08 | 0.95 | 672 | 47% | +15.4% | -1.8% | 13% | 2% | 126 / 176 | 17.6 | 35 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.8% | -39.3% | 2026-11-23 | 1.06 | 647 | 45% | +13.1% | -2.3% | 11% | 1% | 119 / 164 | 15.8 | 35 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.6% | -36.2% | 2026-11-20 | 1.08 | 647 | 45% | +13.1% | -2.3% | 11% | 1% | 119 / 164 | 15.8 | 35 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -34.4% | 2026-12-21 | 1.11 | 607 | 48% | +13.4% | -0.9% | 12% | 1% | 118 / 163 | 14.7 | 35 |
| G10.Q75 | month-end | Caution/Exit | drift | storm | +25.3% | -34.3% | 2026-11-20 | 1.09 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm | +24.6% | -32.9% | 2026-11-20 | 1.09 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G10.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -29.0% | 2025-04-08 | 1.13 | 706 | 48% | +16.6% | -0.7% | 13% | 1% | 123 / 182 | 19.1 | 35 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.2% | -30.3% | 2026-11-20 | 1.05 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.6% | -34.6% | 2019-10-02 | 0.93 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -30.3% | 2026-11-20 | 1.00 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | none | +23.7% | -50.4% | 2008-10-27 | 0.96 | 701 | 48% | +17.6% | -0.8% | 14% | 2% | 151 / 195 | 20.3 | 35 |
| G15.Q75.G67.V75 | daily | Caution/Exit | drift | storm | +23.6% | -39.7% | 2026-11-20 | 1.09 | 1113 | 36% | +7.8% | -2.7% | 7% | 0% | 55 / 99 | 16.3 | 27 |
| G15.Q75.G67.V75 | daily | Caution/Exit | monthly EW | storm | +22.9% | -37.9% | 2026-11-20 | 1.09 | 1113 | 36% | +7.8% | -2.7% | 7% | 0% | 55 / 99 | 16.3 | 27 |
| G15.Q75.G67.V75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -43.2% | 2019-10-02 | 1.06 | 999 | 38% | +8.3% | -2.4% | 8% | 0% | 67 / 105 | 15.8 | 27 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.2% | -48.2% | 2019-09-27 | 1.05 | 652 | 40% | +13.4% | -3.5% | 11% | 0% | 99 / 149 | 14.5 | 27 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.5% | -46.6% | 2019-09-27 | 1.06 | 652 | 40% | +13.4% | -3.5% | 11% | 0% | 99 / 149 | 14.5 | 27 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -45.9% | 2019-09-27 | 1.03 | 592 | 42% | +11.9% | -3.5% | 11% | 0% | 100 / 149 | 13.4 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.9% | -45.8% | 2019-10-02 | 1.06 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.3% | -44.4% | 2019-10-02 | 1.07 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -40.5% | 2019-10-02 | 1.05 | 503 | 46% | +14.5% | -2.4% | 12% | 1% | 119 / 172 | 13.0 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.3% | -44.0% | 2019-10-02 | 1.08 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -44.3% | 2019-10-02 | 1.01 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.1% | -46.1% | 2019-10-02 | 0.98 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.5% | -55.3% | 2020-03-20 | 0.85 | 528 | 44% | +16.8% | -2.8% | 13% | 2% | 124 / 181 | 14.2 | 27 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.8% | -54.2% | 2019-10-02 | 1.01 | 493 | 44% | +15.2% | -2.9% | 12% | 1% | 120 / 170 | 12.6 | 27 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.5% | -52.4% | 2019-10-02 | 1.03 | 493 | 44% | +15.2% | -2.9% | 12% | 1% | 120 / 170 | 12.6 | 27 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -46.8% | 2019-10-02 | 1.06 | 464 | 46% | +14.8% | -2.4% | 12% | 1% | 118 / 167 | 11.7 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | drift | storm | +24.2% | -46.4% | 2020-03-12 | 1.08 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm | +23.2% | -45.3% | 2020-03-12 | 1.07 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -44.8% | 2020-04-09 | 1.12 | 541 | 47% | +17.8% | -0.7% | 15% | 1% | 122 / 187 | 15.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.1% | -44.9% | 2019-10-02 | 1.08 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.8% | -45.6% | 2019-10-02 | 1.01 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | trend half | +20.0% | -45.6% | 2020-03-18 | 0.98 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | none | +20.6% | -59.6% | 2008-10-27 | 0.87 | 545 | 46% | +18.9% | -1.3% | 15% | 1% | 123 / 198 | 16.1 | 27 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | +0.0% | +0.0% | +0.0% | +0.0% | -38.5% |
| 2009 | +35.4% | +29.3% | +35.4% | +45.4% | +23.5% |
| 2010 | +42.5% | +42.7% | +40.7% | +50.9% | +12.8% |
| 2011 | +4.1% | +4.1% | +6.6% | +7.2% | -0.0% |
| 2012 | +9.9% | +13.3% | +12.1% | +9.5% | +13.4% |
| 2013 | +50.5% | +49.6% | +50.7% | +53.7% | +29.6% |
| 2014 | +16.2% | +16.4% | +16.3% | +15.6% | +11.4% |
| 2015 | +10.8% | +12.5% | +14.1% | +13.4% | -0.7% |
| 2016 | +6.1% | +5.4% | +2.8% | +9.6% | +9.5% |
| 2017 | +59.4% | +56.1% | +61.8% | +58.2% | +19.4% |
| 2018 | +13.3% | +15.7% | +10.9% | -3.1% | -6.2% |
| 2019 | +36.5% | +41.0% | +34.6% | +4.6% | +28.9% |
| 2020 | +77.9% | +76.8% | +82.9% | +57.7% | +16.3% |
| 2021 | +38.7% | +29.5% | +37.0% | +39.2% | +26.9% |
| 2022 | -13.7% | -14.2% | -13.8% | -12.0% | -19.4% |
| 2023 | +30.1% | +40.4% | +41.3% | +32.9% | +24.2% |
| 2024 | +44.6% | +43.9% | +46.9% | +47.5% | +23.3% |
| 2025 | +39.2% | +26.7% | +37.4% | +38.1% | +16.4% |
| 2026 | +1.5% | +15.3% | +5.1% | +12.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | +0.0% | +0.0% | +0.0% | +0.0% | -38.5% |
| 2009 | +36.6% | +30.2% | +36.6% | +54.1% | +23.5% |
| 2010 | +42.2% | +41.8% | +41.0% | +45.7% | +12.8% |
| 2011 | +11.0% | +3.0% | +11.6% | +6.7% | -0.0% |
| 2012 | +16.8% | +16.8% | +16.3% | +20.3% | +13.4% |
| 2013 | +48.6% | +54.8% | +48.3% | +50.8% | +29.6% |
| 2014 | +23.0% | +22.3% | +24.3% | +22.8% | +11.4% |
| 2015 | +8.2% | +10.1% | +7.8% | +7.0% | -0.7% |
| 2016 | -4.6% | -4.0% | -2.9% | -2.1% | +9.5% |
| 2017 | +55.8% | +53.7% | +56.0% | +55.6% | +19.4% |
| 2018 | +9.2% | +10.1% | +10.1% | -3.7% | -6.2% |
| 2019 | +41.9% | +45.6% | +42.5% | -0.1% | +28.9% |
| 2020 | +73.4% | +74.8% | +76.9% | +57.1% | +16.3% |
| 2021 | +33.5% | +27.3% | +32.3% | +36.0% | +26.9% |
| 2022 | -12.5% | -13.8% | -13.8% | -11.1% | -19.4% |
| 2023 | +30.3% | +34.5% | +31.6% | +38.5% | +24.2% |
| 2024 | +49.4% | +46.5% | +47.2% | +48.8% | +23.3% |
| 2025 | +35.1% | +27.0% | +32.4% | +37.4% | +16.4% |
| 2026 | +3.2% | +14.0% | +6.3% | +16.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | +0.0% | +0.0% | +0.0% | +0.0% | -38.5% |
| 2009 | +35.1% | +29.4% | +35.1% | +44.8% | +23.5% |
| 2010 | +43.0% | +44.3% | +41.4% | +50.8% | +12.8% |
| 2011 | +3.9% | +3.2% | +7.3% | +7.8% | -0.0% |
| 2012 | +9.9% | +13.5% | +11.9% | +9.8% | +13.4% |
| 2013 | +50.8% | +49.6% | +50.7% | +54.5% | +29.6% |
| 2014 | +21.2% | +20.6% | +21.5% | +21.9% | +11.4% |
| 2015 | +10.1% | +11.7% | +13.4% | +12.2% | -0.7% |
| 2016 | +5.9% | +5.0% | +2.4% | +9.2% | +9.5% |
| 2017 | +61.8% | +58.4% | +63.6% | +61.2% | +19.4% |
| 2018 | +12.8% | +16.3% | +10.8% | -3.9% | -6.2% |
| 2019 | +35.1% | +41.1% | +33.4% | +4.4% | +28.9% |
| 2020 | +84.4% | +83.7% | +89.4% | +65.2% | +16.3% |
| 2021 | +38.5% | +30.0% | +37.0% | +39.1% | +26.9% |
| 2022 | -14.2% | -14.9% | -14.3% | -12.4% | -19.4% |
| 2023 | +29.6% | +39.7% | +40.5% | +33.5% | +24.2% |
| 2024 | +46.8% | +44.1% | +48.8% | +46.4% | +23.3% |
| 2025 | +38.7% | +26.5% | +36.7% | +35.5% | +16.4% |
| 2026 | +1.9% | +12.6% | +6.4% | +14.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +29.3% | +48.5% | +120.2% | +34.5% | +82.5% |  | +63.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +30.0% | +50.2% | +117.2% | +36.1% | +80.9% |  | +62.9% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +27.4% | +48.5% | +126.1% | +37.8% | +74.9% |  | +62.9% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.7% | +49.8% | +119.3% | +37.9% | +72.8% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +25.7% | +45.9% | +129.9% | +30.6% | +78.6% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +25.8% | +47.2% | +123.6% | +31.1% | +75.8% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +25.5% | +55.0% | +119.0% | +28.6% | +67.5% |  | +59.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +23.8% | +56.7% | +115.1% | +28.6% | +67.2% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.2% | +54.0% | +119.9% | +34.2% | +56.1% |  | +57.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.8% | +47.2% | +130.1% | +34.2% | +64.1% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.8% | +44.8% | +132.6% | +34.2% | +71.1% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.8% | +45.7% | +123.6% | +34.2% | +70.4% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.2% | +44.3% | +120.3% | +30.9% | +75.7% |  | +58.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.9% | +29.2% | +98.3% | +28.7% | +54.9% |  | +47.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.0% | +13.0% | +75.3% | +26.2% | +35.7% |  | +34.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.8% | +33.3% | +110.8% | +26.9% | +59.5% |  | +51.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +26.4% | +56.4% | +151.6% | +36.0% | +85.8% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +35.0% | +19.0% | +77.3% | +26.2% | +46.3% |  | +40.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +36.7% | +25.6% | +95.9% | +32.9% | +43.9% |  | +47.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +38.5% | +19.0% | +70.7% | +23.4% | +46.3% |  | +39.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +25.8% | +20.1% | +91.0% | +21.8% | +36.7% |  | +39.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +54.1% | +84.3% | +188.6% | +31.9% | +129.6% |  | +97.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +52.4% | +58.5% | +138.7% | +27.3% | +105.1% |  | +76.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +44.1% | +59.8% | +130.8% | +30.5% | +80.9% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +25.8% | +42.4% | +110.3% | +31.1% | +66.2% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +25.8% | +42.2% | +120.1% | +31.1% | +79.6% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +25.8% | +59.0% | +161.1% | +31.1% | +105.5% |  | +76.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +25.8% | +41.9% | +130.1% | +31.1% | +94.3% |  | +64.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +25.8% | +58.7% | +172.3% | +31.1% | +121.8% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +25.8% | +63.8% | +170.9% | +31.1% | +119.3% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +25.8% | +53.4% | +122.5% | +31.1% | +73.5% |  | +61.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +25.8% | +78.5% | +151.8% | +31.1% | +90.5% |  | +75.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.8% | +78.2% | +161.3% | +31.1% | +99.8% |  | +79.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +25.8% | +83.2% | +158.7% | +31.1% | +101.4% |  | +80.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +41.9% | +47.2% | +123.6% | +43.3% | +75.8% |  | +66.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +41.9% | +84.3% | +188.6% | +43.3% | +129.6% |  | +97.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +25.8% | +84.3% | +188.6% | +31.1% | +129.6% |  | +91.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +54.1% | +47.2% | +123.6% | +31.9% | +75.8% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +54.1% | +47.2% | +123.6% | +63.8% | +75.8% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +11.7% | +47.2% | +123.6% | +22.2% | +75.8% |  | +56.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +54.1% | +47.2% | +123.6% | +31.9% | +75.8% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +54.1% | +47.2% | +123.6% | +60.1% | +75.8% |  | +72.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +52.7% | +47.2% | +123.6% | +45.9% | +75.8% |  | +69.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +52.7% | +84.3% | +188.6% | +45.9% | +129.6% |  | +100.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +52.7% | +84.3% | +188.6% | +81.3% | +129.6% |  | +107.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +10.7% | +84.3% | +188.6% | +32.0% | +129.6% |  | +89.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +52.7% | +84.3% | +188.6% | +45.9% | +129.6% |  | +100.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +52.7% | +84.3% | +188.6% | +77.1% | +129.6% |  | +106.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.7% | +42.4% | +131.8% | +30.4% | +63.1% |  | +60.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.9% | +43.0% | +128.8% | +31.0% | +60.5% |  | +59.4% |
| G15.Q75.G67 | month-end | drift | storm | +28.7% | +50.8% | +130.9% | +29.9% | +85.0% |  | +65.1% |
| G15.Q75.G67 | month-end | monthly EW | storm | +28.6% | +51.5% | +122.4% | +31.2% | +75.6% |  | +61.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +27.4% | +30.9% | +96.0% | +27.3% | +55.9% |  | +47.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.2% | +12.7% | +72.2% | +23.4% | +37.7% |  | +34.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +34.4% | +34.5% | +109.0% | +30.8% | +60.3% |  | +53.8% |
| G15.Q75.G67 | month-end | monthly EW | none | +42.5% | +59.4% | +151.6% | +39.2% | +85.1% |  | +75.6% |
| 50/50/0/0/0/0 | daily | drift | storm | +18.6% | +55.3% | +112.2% | +34.2% | +73.5% |  | +58.8% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +18.4% | +56.1% | +109.6% | +34.6% | +74.8% |  | +58.7% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +20.6% | +53.2% | +118.0% | +42.7% | +67.9% |  | +60.5% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +20.3% | +53.6% | +111.6% | +42.3% | +67.8% |  | +59.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +20.9% | +52.2% | +122.5% | +41.3% | +68.9% |  | +61.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +20.8% | +51.8% | +116.8% | +41.9% | +68.7% |  | +60.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.6% | +33.3% | +93.1% | +36.7% | +53.2% |  | +47.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.4% | +16.5% | +71.4% | +31.6% | +38.5% |  | +35.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +20.4% | +37.4% | +105.3% | +33.3% | +57.1% |  | +50.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +21.3% | +60.9% | +144.0% | +45.5% | +76.9% |  | +69.7% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.0% | +55.5% | +127.2% | +31.2% | +64.1% |  | +60.0% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +21.3% | +54.5% | +125.4% | +31.5% | +65.4% |  | +59.6% |
| 50/50/0/0/0/0 | month-end | drift | storm | +23.4% | +55.4% | +127.5% | +34.9% | +74.5% |  | +63.1% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +23.0% | +55.9% | +119.5% | +35.7% | +69.9% |  | +60.8% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +21.9% | +35.8% | +94.9% | +30.8% | +52.8% |  | +47.2% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +20.7% | +17.9% | +72.3% | +26.0% | +36.8% |  | +34.7% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +28.5% | +39.6% | +108.1% | +33.2% | +56.8% |  | +53.2% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +36.3% | +64.2% | +149.1% | +42.1% | +78.7% |  | +74.1% |
| G10.Q75 | daily | drift | storm | +29.0% | +47.3% | +122.7% | +35.2% | +77.1% |  | +62.3% |
| G10.Q75 | daily | monthly EW | storm | +29.7% | +48.9% | +119.4% | +36.6% | +76.3% |  | +62.2% |
| G10.Q75 | daily, 3-day confirmation | drift | storm | +27.4% | +45.2% | +134.4% | +45.0% | +70.2% |  | +64.4% |
| G10.Q75 | daily, 3-day confirmation | monthly EW | storm | +27.7% | +46.4% | +126.8% | +45.1% | +67.8% |  | +62.8% |
| G10.Q75 | daily, 5-day confirmation | drift | storm | +25.7% | +43.8% | +137.1% | +41.6% | +73.5% |  | +64.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm | +25.8% | +45.0% | +130.5% | +42.5% | +70.5% |  | +62.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.9% | +27.3% | +101.5% | +38.8% | +50.0% |  | +48.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.0% | +11.3% | +75.3% | +35.1% | +31.2% |  | +35.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | trend half | +25.8% | +31.3% | +114.1% | +35.3% | +54.4% |  | +52.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | none | +26.4% | +54.0% | +159.4% | +46.1% | +80.2% |  | +73.2% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.1% | +39.8% | +129.3% | +31.5% | +75.2% |  | +61.8% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.3% | +40.5% | +126.4% | +32.0% | +74.7% |  | +61.4% |
| G10.Q75 | month-end | drift | storm | +28.4% | +51.8% | +136.0% | +31.3% | +82.2% |  | +66.0% |
| G10.Q75 | month-end | monthly EW | storm | +28.4% | +52.5% | +127.6% | +32.4% | +73.1% |  | +62.8% |
| G10.Q75 | month-end | monthly EW | storm + trend half | +27.2% | +31.6% | +98.7% | +28.4% | +53.2% |  | +47.8% |
| G10.Q75 | month-end | monthly EW | storm + trend out | +25.9% | +13.2% | +72.6% | +24.5% | +34.7% |  | +34.2% |
| G10.Q75 | month-end | monthly EW | trend half | +34.1% | +35.3% | +111.4% | +31.3% | +57.4% |  | +53.9% |
| G10.Q75 | month-end | monthly EW | none | +42.2% | +60.7% | +156.5% | +39.8% | +82.5% |  | +76.3% |
| G15.Q75.G67.V75 | daily | drift | storm | +33.4% | +20.7% | +110.3% | +40.7% | +88.3% |  | +58.7% |
| G15.Q75.G67.V75 | daily | monthly EW | storm | +33.7% | +21.6% | +104.7% | +42.9% | +86.7% |  | +57.9% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | drift | storm | +33.8% | +4.0% | +114.1% | +42.2% | +86.4% |  | +56.1% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | monthly EW | storm | +33.9% | +4.5% | +106.3% | +42.0% | +85.2% |  | +54.4% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | drift | storm | +35.8% | +10.3% | +119.7% | +34.2% | +90.3% |  | +58.1% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm | +36.1% | +10.6% | +111.7% | +33.7% | +87.2% |  | +55.9% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.3% | +4.8% | +94.4% | +31.9% | +64.9% |  | +45.8% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.5% | -0.9% | +77.8% | +29.9% | +44.4% |  | +36.4% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | trend half | +34.2% | +7.2% | +110.9% | +29.6% | +69.3% |  | +50.3% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | none | +36.8% | +15.7% | +148.0% | +39.9% | +97.0% |  | +67.5% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.0% | -8.0% | +142.2% | +37.5% | +69.0% |  | +55.3% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.8% | -7.2% | +135.3% | +38.9% | +67.8% |  | +54.1% |
| G15.Q75.G67.V75 | month-end | drift | storm | +46.5% | +4.6% | +121.7% | +39.0% | +100.1% |  | +62.4% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm | +46.5% | +4.9% | +111.0% | +39.1% | +89.4% |  | +58.2% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend half | +42.8% | -0.5% | +91.5% | +34.9% | +68.6% |  | +47.5% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend out | +39.2% | -5.7% | +73.1% | +30.7% | +49.3% |  | +37.3% |
| G15.Q75.G67.V75 | month-end | monthly EW | trend half | +48.2% | +1.4% | +108.0% | +36.8% | +72.9% |  | +53.4% |
| G15.Q75.G67.V75 | month-end | monthly EW | none | +57.0% | +8.9% | +147.2% | +45.3% | +98.9% |  | +71.4% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | 0.0% | -27.2% | -24.9% | -18.0% | -28.4% | -25.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | 0.0% | -26.3% | -24.9% | -17.6% | -28.5% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | 0.0% | -23.9% | -24.2% | -24.4% | -28.4% | -29.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | 0.0% | -24.8% | -24.2% | -24.9% | -28.0% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | 0.0% | -28.4% | -24.2% | -22.8% | -28.8% | -30.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | 0.0% | -28.3% | -24.2% | -22.0% | -28.1% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | 0.0% | -28.4% | -24.8% | -21.9% | -29.5% | -28.3% |
| G15.Q75.G67 | storm + trend half | 0.0% | -27.2% | -20.6% | -20.3% | -26.9% | -24.8% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.3% | -16.8% | -20.3% | -24.5% | -23.9% |
| G15.Q75.G67 | trend half | -24.9% | -29.1% | -25.4% | -29.6% | -27.1% | -24.8% |
| G15.Q75.G67 | none | -44.4% | -30.6% | -33.9% | -39.2% | -29.9% | -27.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | 0.0% | -20.6% | -16.3% | -19.2% | -23.3% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | 0.0% | -21.9% | -18.4% | -20.3% | -26.2% | -25.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -10.2% | -20.6% | -16.3% | -22.6% | -23.3% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | 0.0% | -27.2% | -20.5% | -17.9% | -19.9% | -14.0% |
| G15.Q75.G67 | storm, V-shape 2x all | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 1x all | 0.0% | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | 0.0% | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x all | 0.0% | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | 0.0% | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | 0.0% | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V stop-sized all | 0.0% | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in V windows | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | 0.0% | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| 50/50/0/0/0/0 | storm | 0.0% | -26.0% | -24.0% | -21.6% | -29.0% | -25.6% |
| 50/50/0/0/0/0 | storm + trend half | 0.0% | -27.2% | -20.3% | -21.6% | -25.6% | -23.2% |
| 50/50/0/0/0/0 | storm + trend out | 0.0% | -29.0% | -16.7% | -21.6% | -22.2% | -21.8% |
| 50/50/0/0/0/0 | trend half | -26.2% | -28.8% | -25.6% | -29.5% | -25.8% | -23.2% |
| 50/50/0/0/0/0 | none | -46.4% | -29.4% | -34.3% | -39.3% | -29.4% | -25.6% |
| G10.Q75 | storm | 0.0% | -27.4% | -24.3% | -21.1% | -29.3% | -27.6% |
| G10.Q75 | storm + trend half | 0.0% | -27.6% | -20.5% | -21.1% | -26.6% | -24.8% |
| G10.Q75 | storm + trend out | 0.0% | -28.4% | -16.8% | -21.1% | -24.1% | -23.9% |
| G10.Q75 | trend half | -24.9% | -29.5% | -25.3% | -28.6% | -26.8% | -24.8% |
| G10.Q75 | none | -44.4% | -31.3% | -33.7% | -38.2% | -29.7% | -27.6% |
| G15.Q75.G67.V75 | storm | 0.0% | -35.4% | -25.7% | -17.2% | -28.7% | -26.1% |
| G15.Q75.G67.V75 | storm + trend half | 0.0% | -31.3% | -21.6% | -17.2% | -25.7% | -22.7% |
| G15.Q75.G67.V75 | storm + trend out | 0.0% | -27.8% | -17.6% | -17.2% | -22.8% | -21.3% |
| G15.Q75.G67.V75 | trend half | -26.8% | -35.4% | -27.2% | -25.3% | -25.9% | -22.7% |
| G15.Q75.G67.V75 | none | -47.4% | -43.6% | -36.5% | -34.2% | -29.2% | -26.1% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 28%, median share of time held 37%, median round trips 5, median re-buy price vs the previous exit +29.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| FIX | 2008-09-04 → 2026-08-07 | 17.9 | 5 | 16% | +13755% | +394% | 32% | -56% | -21% | +240% | +125% |
| TDG | 2009-07-09 → 2024-11-27 | 15.4 | 4 | 44% | +8640% | +692% | 46% | -63% | -6% | +227% | +24% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 41% | +8484% | +686% | 46% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 41% | +7747% | +35% | 7% | -69% | -28% | +75% | +23% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 39% | +6859% | +289% | 32% | -66% | -15% | +120% | +53% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 9 | 37% | +3358% | +157% | 27% | -34% | -13% | +97% | +28% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 11 | 34% | +2860% | -7% | -2% | -59% | -27% | +45% | +23% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 31% | +2740% | -33% | -12% | -54% | -18% | +42% | +21% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 10 | 67% | +2699% | +557% | 56% | -39% | -23% | +449% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 11 | 37% | +2436% | +171% | 31% | -66% | -22% | +67% | +21% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 10% | +1779% | +0% | 0% | -58% | -13% | +23% | +83% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 14 | 53% | +1608% | +184% | 37% | -70% | -18% | +142% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 51% | +1578% | +223% | 42% | -51% | -14% | +104% | +19% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 35%, median share of time held 42%, median round trips 7, median re-buy price vs the previous exit +24.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| FIX | 2008-09-04 → 2026-08-07 | 17.9 | 6 | 19% | +13755% | +552% | 38% | -56% | -21% | +240% | +27% |
| TDG | 2009-07-09 → 2025-08-21 | 16.1 | 8 | 58% | +9646% | +849% | 49% | -63% | -13% | +255% | +28% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 44% | +8484% | +668% | 46% | -82% | -21% | +343% | +34% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 42% | +6859% | +255% | 30% | -66% | -15% | +120% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 37% | +3999% | +10% | 3% | -59% | -27% | +45% | +17% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| LNG | 2010-04-20 → 2024-01-16 | 13.7 | 7 | 24% | +3676% | +4% | 1% | -72% | -24% | +14% | +53% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 10 | 43% | +3358% | +199% | 31% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 11 | 70% | +2699% | +478% | 53% | -39% | -23% | +449% | +18% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 4 | 31% | +2089% | +195% | 35% | -44% | -0% | +89% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 14 | 53% | +1608% | +184% | 37% | -70% | -18% | +142% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 51% | +1578% | +223% | 42% | -51% | -14% | +104% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 4 | 48% | +1481% | +248% | 45% | -54% | -14% | +93% | +34% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| VRTX | 2008-09-30 → 2024-10-28 | 16.1 | 9 | 27% | +1333% | +40% | 13% | -54% | -22% | +37% | +22% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 62; median capture 37%, median share of time held 49%, median round trips 4, median re-buy price vs the previous exit +63.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 4 | 32% | +26942% | +345% | 27% | -48% | -3% | +129% | +445% |
| TDG | 2009-07-09 → 2025-09-30 | 16.2 | 5 | 55% | +9755% | +716% | 46% | -63% | -9% | +228% | +80% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 3 | 20% | +9321% | +415% | 36% | -56% | -21% | +616% | +345% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 57% | +8484% | +743% | 48% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 66% | +6859% | +276% | 31% | -66% | -23% | +277% | +249% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 7 | 50% | +3729% | +977% | 65% | -66% | -22% | +886% | +17% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 59% | +3451% | +678% | 57% | -65% | -23% | +686% | +28% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2009-09-22 → 2021-10-04 | 12.0 | 7 | 46% | +3302% | +239% | 35% | -34% | -14% | +158% | +40% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +57% | 13% | -60% | -44% | +167% | +38% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 51% | +2740% | +295% | 41% | -54% | -18% | +652% | +13% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 22% | +2385% | -53% | -23% | -65% | -32% | +5% | +447% |
| PWR | 2012-12-13 → 2026-12-31 | 14.0 | 3 | 15% | +2377% | +47% | 12% | -54% | +0% | +45% | +388% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| CPRT | 2008-07-14 → 2024-09-30 | 16.2 | 3 | 31% | +1862% | +265% | 44% | -50% | -12% | +324% | +142% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 74% | +1826% | +486% | 60% | -51% | -25% | +243% | +14% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 5 | 38% | +1622% | +80% | 21% | -64% | -10% | +64% | +67% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 33% | +1617% | +30% | 9% | -58% | -24% | +71% | +83% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 11 | 63% | +1608% | +287% | 48% | -70% | -9% | +141% | +19% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +816% | 80% | -51% | -14% | +609% | +16% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 59; median capture 35%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +38.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 4 | 29% | +26942% | +197% | 19% | -48% | -3% | +63% | +445% |
| TDG | 2009-07-09 → 2025-09-30 | 16.2 | 5 | 45% | +9755% | +603% | 42% | -63% | -12% | +228% | +26% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 3 | 20% | +9321% | +415% | 36% | -56% | -21% | +616% | +345% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 57% | +8484% | +743% | 48% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 59% | +7747% | +249% | 29% | -69% | -28% | +196% | +23% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 62% | +6859% | +185% | 25% | -66% | -41% | +277% | +299% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 9 | 47% | +3732% | +554% | 52% | -66% | -22% | +120% | +17% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2009-09-22 → 2021-10-04 | 12.0 | 7 | 46% | +3302% | +239% | 35% | -34% | -14% | +158% | +40% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 9 | 53% | +3002% | -20% | -6% | -60% | -44% | +167% | +55% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 43% | +2740% | +47% | 11% | -54% | -18% | +170% | +27% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 77% | +2699% | +754% | 64% | -39% | -23% | +686% | +26% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 22% | +2385% | -53% | -23% | -65% | -32% | +5% | +447% |
| PWR | 2012-12-13 → 2026-12-31 | 14.0 | 3 | 15% | +2377% | +47% | 12% | -54% | +0% | +45% | +388% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 10 | 65% | +1826% | +353% | 51% | -51% | -14% | +196% | +10% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 28% | +1625% | +122% | 28% | -64% | -10% | +64% | +17% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 5 | 15% | +1617% | -24% | -10% | -58% | -24% | +23% | +65% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 13 | 57% | +1608% | +238% | 43% | -70% | -9% | +142% | +18% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 5 | 65% | +1497% | +722% | 76% | -51% | -14% | +609% | +15% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 52% | +1443% | +177% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 33%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +35.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| FIX | 2008-09-04 → 2026-12-31 | 18.3 | 4 | 18% | +9321% | +307% | 31% | -56% | -21% | +145% | +223% |
| TDG | 2009-07-09 → 2024-11-27 | 15.4 | 4 | 44% | +8640% | +692% | 46% | -63% | -6% | +227% | +24% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 54% | +8484% | +752% | 48% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 47% | +7747% | +206% | 26% | -69% | -28% | +131% | +23% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 47% | +6859% | +147% | 21% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 40% | +3999% | +2% | 1% | -59% | -27% | +101% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 8 | 41% | +3358% | +162% | 27% | -34% | -13% | +115% | +37% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 40% | +2740% | +15% | 4% | -54% | -34% | +221% | +23% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 10 | 41% | +2436% | +210% | 35% | -66% | -22% | +67% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 19% | +2385% | -32% | -12% | -65% | -21% | +5% | +341% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 58% | +1826% | +223% | 40% | -51% | -14% | +104% | +12% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| HEI | 2011-12-02 → 2026-03-10 | 14.3 | 5 | 11% | +1625% | -7% | -2% | -58% | -13% | +23% | +65% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 14 | 53% | +1608% | +184% | 37% | -70% | -18% | +142% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 57% | +1578% | +462% | 61% | -51% | -14% | +243% | +12% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 27% | +1555% | +113% | 27% | -64% | -10% | +57% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 62% | +1303% | +591% | 73% | -58% | -16% | +140% | +17% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 58; median capture 33%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +35.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| FIX | 2008-09-04 → 2026-10-23 | 18.1 | 4 | 18% | +9397% | +310% | 31% | -56% | -21% | +145% | +223% |
| TDG | 2009-07-09 → 2024-11-27 | 15.4 | 4 | 44% | +8640% | +692% | 46% | -63% | -6% | +227% | +24% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 49% | +8484% | +560% | 42% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 47% | +7747% | +206% | 26% | -69% | -28% | +131% | +23% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 46% | +6859% | +161% | 23% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 40% | +3999% | +2% | 1% | -59% | -27% | +101% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 8 | 41% | +3358% | +162% | 27% | -34% | -13% | +115% | +37% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 40% | +2740% | +15% | 4% | -54% | -34% | +221% | +23% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 10 | 41% | +2436% | +210% | 35% | -66% | -22% | +67% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 19% | +2385% | -32% | -12% | -65% | -21% | +5% | +341% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 58% | +1826% | +223% | 40% | -51% | -14% | +104% | +12% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| HEI | 2011-12-02 → 2026-03-10 | 14.3 | 5 | 11% | +1625% | -7% | -2% | -58% | -13% | +23% | +65% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 14 | 53% | +1608% | +184% | 37% | -70% | -18% | +142% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 57% | +1578% | +462% | 61% | -51% | -14% | +243% | +12% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 27% | +1555% | +113% | 27% | -64% | -10% | +57% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 56; median capture 29%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +36.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| FIX | 2008-09-04 → 2026-10-23 | 18.1 | 4 | 18% | +9397% | +310% | 31% | -56% | -21% | +145% | +223% |
| TDG | 2009-07-09 → 2024-11-27 | 15.4 | 5 | 46% | +8640% | +398% | 36% | -63% | -37% | +227% | +93% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 49% | +8484% | +570% | 43% | -82% | -19% | +343% | +31% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 15 | 45% | +7747% | +218% | 27% | -69% | -27% | +74% | +19% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 50% | +6859% | +244% | 29% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 38% | +3999% | -26% | -8% | -59% | -27% | +45% | +30% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 55% | +3451% | +808% | 62% | -65% | -23% | +660% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2009-09-22 → 2021-08-17 | 11.9 | 8 | 39% | +3358% | +190% | 30% | -34% | -13% | +139% | +37% |
| LNG | 2010-04-20 → 2023-01-04 | 12.7 | 6 | 22% | +3201% | +6% | 2% | -72% | -24% | +14% | +87% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 46% | +2740% | +171% | 30% | -54% | -34% | +449% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 42% | +2436% | +439% | 52% | -66% | -22% | +412% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 54% | +1826% | +54% | 15% | -51% | -23% | +83% | +23% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 6 | 23% | +1779% | +73% | 19% | -58% | -13% | +41% | +51% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| CRM | 2008-03-04 → 2021-12-20 | 13.8 | 13 | 55% | +1608% | +175% | 36% | -70% | -18% | +116% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 52% | +1578% | +260% | 45% | -51% | -14% | +104% | +19% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +121% | 29% | -38% | -6% | +136% | +613% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 58% | +1456% | +88% | 23% | -48% | -23% | +54% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 24% | +1303% | +91% | 25% | -64% | -10% | +61% | +42% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |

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
| 2018-08-29 | 21 | 15 / 6 | 38% | 4.1% | 48% | +10.0% | -1.0% | 11 | 8 | 4 | 2 | 52 |
| 2020-02-19 | 32 | 25 / 7 | 41% | 7.3% | 59% | +19.3% | +23.4% | 13 | 18 | 11 | 9 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.6% | +20.6% | 13 | 14 | 10 | 9 | 42 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | TRGP | 42.64 (2018-08-27) | 26.51 (2018-12-24) | 38% | db | 2019-01-04, 30.62 | 11.1% | 2019-08-27, 26.97 | stop | -11.9% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | TPL | 84.77 (2018-08-27) | 42.75 (2018-12-21) | 50% | third | 2019-01-07, 61.34 | 7.5% | 2019-04-10, 88.42 | peak | +44.1% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | FANG | 103.40 (2018-05-21) | 64.91 (2018-12-24) | 37% | third | 2019-01-08, 79.52 | 2.2% | 2019-01-22, 76.87 | stop | -3.3% |  | 1x |
| 2018-08-29 | OKE | 42.19 (2018-07-13) | 30.78 (2018-12-24) | 27% | third | 2019-01-08, 35.68 | 3.1% | 2019-03-20, 42.28 | peak | +18.5% |  | 1x |
| 2018-08-29 | EOG | 94.68 (2018-07-30) | 60.50 (2018-12-24) | 36% | third | 2019-01-10, 72.37 | 0.7% | 2019-01-11, 70.73 | stop | -2.3% | yes | 2x |
| 2018-08-29 | 0700.HK | 415.27 (2018-01-23) | 221.18 (2018-10-30) | 47% | third | 2019-01-10, 288.54 | 0.9% | 2019-01-14, 282.23 | stop | -2.2% |  | 1x |
| 2018-08-29 | NUE | 58.62 (2018-01-11) | 42.56 (2018-12-24) | 27% | third | 2019-01-10, 48.43 | 1.1% | 2019-01-15, 47.91 | stop | -1.1% |  | 1x |
| 2018-08-29 | OXY | 70.67 (2018-06-11) | 47.87 (2018-12-24) | 32% | third | 2019-01-11, 55.51 | 0.1% | 2019-01-14, 54.97 | stop | -1.0% | yes | 2x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | STLD | 43.37 (2018-05-17) | 24.72 (2018-12-24) | 43% | third | 2019-01-31, 31.34 | 1.3% | 2019-02-07, 30.83 | stop | -1.6% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2018-08-29 | 7974.T | 3909.83 (2018-01-23) | 2241.51 (2019-01-04) | 43% | db | 2019-04-05, 2710.01 | 13.7% | 2020-04-06, 3598.83 | time | +32.8% |  | 1x |
| 2020-02-19 | LITE | 92.85 (2020-02-12) | 62.14 (2020-03-20) | 33% | third | 2020-03-25, 75.05 | 3.6% | 2020-03-26, 71.30 | stop | -5.0% |  | 1x |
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
| 2020-02-19 | ISRG | 205.00 (2020-01-23) | 122.58 (2020-03-23) | 40% | third | 2020-03-26, 167.16 | 10.2% | 2020-07-17, 216.91 | peak | +29.8% |  | 1x |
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
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | TPL | 89.91 (2019-04-12) | 31.54 (2020-03-23) | 65% | third | 2020-04-13, 52.68 | 3.2% | 2020-04-21, 47.37 | stop | -10.1% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% | yes | 2x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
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
