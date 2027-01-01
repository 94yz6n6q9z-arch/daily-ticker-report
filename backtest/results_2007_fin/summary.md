# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 06:15 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7237 | +0.8% | +2.6% | +5.7% | +11.8% | 56% | +23.8% | +2.8% |
| 2 | 7444 | +0.5% | +1.5% | +3.0% | +6.3% | 56% | +18.1% | -2.7% |
| 3 | 7536 | +0.5% | +1.3% | +2.7% | +5.7% | 55% | +17.5% | -3.3% |
| 4 | 7508 | +0.5% | +1.7% | +3.4% | +7.3% | 57% | +19.2% | -1.7% |
| 5 | 7531 | +0.7% | +1.8% | +3.4% | +6.9% | 57% | +18.7% | -2.1% |
| 6 | 7425 | +0.7% | +2.2% | +4.3% | +8.7% | 59% | +20.5% | -0.3% |
| 7 | 7442 | +0.7% | +2.0% | +4.2% | +8.9% | 58% | +20.8% | -0.1% |
| 8 | 7431 | +0.8% | +2.7% | +5.2% | +9.6% | 56% | +21.5% | +0.6% |
| 9 | 7338 | +0.8% | +2.0% | +4.9% | +10.0% | 59% | +21.8% | +1.0% |
| 10 | 7104 | +1.1% | +3.5% | +7.2% | +15.3% | 60% | +27.0% | +6.3% |

Top decile minus bottom decile, 12M excess return: **+3.5 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 69425 | 14.9% | 3.5% | 5.1% |
| Score decile 10 | 6649 | 23.4% | 6.5% | 7.5% |
| Score decile 1 | 6803 | 17.6% | 5.4% | 6.0% |
| Score top quintile ∩ buy state | 5424 | 19.8% | 5.0% | 6.5% |
| Score top decile ∩ buy state | 2801 | 22.4% | 6.5% | 7.9% |
| Financials lane top decile ∩ buy state | 331 | 8.8% | 1.2% | 4.8% |
| Current gates proxy | 8467 | 16.8% | 4.9% | 9.7% |
| Inflection (buy state + accelerating growth) | 9512 | 16.4% | 4.2% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 11781 | 16.5% | 4.0% | 5.3% |
| Buy state, any score (all tickers) | 87487 | 15.3% | 4.1% | 5.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.7% / 63% (n=4077)
- 2020–22: +3.7% / 50% (n=1220)
- 2023–26: +18.3% / 58% (n=1352)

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
| Exit | 3882 | +1.3% | +3.8% | +15.2% | 61% |
| Caution | 2207 | +0.5% | +2.3% | +11.6% | 58% |
| Pullback-buy | 36 | +3.5% | +4.3% | +9.3% | 71% |
| Breakout | 699 | +0.5% | +0.6% | +9.8% | 55% |
| Confirmed trend | 4950 | +0.9% | +2.7% | +12.7% | 58% |
| Base | 2702 | +0.8% | +2.2% | +10.1% | 59% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.3% | +25.6% | 0.63 | -24.4% | 41% | 2 |
| Financials lane: top quintile ∩ Buy state | +12.2% | +21.0% | 0.65 | -37.1% | 51% | 3 |
| Score top decile | +22.3% | +21.5% | 1.05 | -48.6% | 65% | 31 |
| Score top quintile ∩ Buy state | +18.8% | +20.5% | 0.95 | -42.5% | 62% | 25 |
| Score top decile ∩ Buy state | +21.0% | +22.0% | 0.98 | -50.0% | 63% | 13 |
| Score top decile ∩ Confirmed trend | +23.1% | +23.0% | 1.03 | -49.9% | 64% | 12 |
| Buy state only (all tickers) | +16.1% | +14.0% | 1.14 | -38.6% | 72% | 409 |
| Inflection (buy state + accelerating growth) | +17.5% | +18.7% | 0.96 | -43.1% | 62% | 44 |
| Score top quintile ∩ Buy state OR Inflection | +17.2% | +18.3% | 0.96 | -44.0% | 61% | 54 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.3% | +23.0% | 1.00 | -58.0% | 64% | 41 |
| 12-1 momentum top decile (all) | +24.1% | +19.6% | 1.21 | -44.7% | 69% | 157 |
| Scored universe (equal weight) | +18.0% | +17.8% | 1.02 | -43.8% | 65% | 323 |
| All tickers (equal weight) | +15.3% | +15.1% | 1.02 | -42.4% | 71% | 1574 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +19.8% | 1.19 | -24.8% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.0% | +20.8% | 1.22 | -27.7% | 59% | 12 |
| Score top decile + NDX storm-warning regime | +23.6% | +18.3% | 1.26 | -19.8% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.4% | +16.8% | 1.14 | -21.7% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.5% | +14.5% | 1.25 | -18.5% | 59% | 323 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.3% | +19.8% | 1.21 | -23.3% | 59% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.4% | +20.7% | 1.24 | -24.3% | 60% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.1% | +18.4% | 1.28 | -19.4% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.4% | +16.9% | 1.14 | -21.6% | 57% | 44 |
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
| Score top quintile | with fundamentals | 741 | 51% | **40%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 741 | 43% | **28%** | 16% | 33% |
| Current gates proxy | with fundamentals | 741 | 46% | **30%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 741 | 76% | **53%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 741 | 80% | **57%** | 29% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3319): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 111 | 20% | 37% | 41% | 51% |
| 2009 | 61 | 11% | 43% | 46% | 56% |
| 2010 | 16 | 56% | 50% | 62% | 69% |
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


**Universe: core + financials lane in one pool** (exclusions kept; a bank enters the list only if its revenue growth makes the cut).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +25.7% | -41.7% | 2026-11-23 | 1.09 | 1170 | 36% | +8.1% | -2.8% | 8% | 0% | 54 / 98 | 16.8 | 29 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +25.2% | -40.1% | 2026-11-23 | 1.09 | 1170 | 36% | +8.1% | -2.8% | 8% | 0% | 54 / 98 | 16.8 | 29 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -36.3% | 2026-12-16 | 1.09 | 1035 | 38% | +8.9% | -2.4% | 8% | 0% | 68 / 106 | 16.1 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.6% | -34.4% | 2026-11-20 | 1.15 | 687 | 43% | +14.1% | -2.6% | 12% | 1% | 99 / 149 | 15.1 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -31.7% | 2025-04-21 | 1.16 | 687 | 43% | +14.1% | -2.6% | 12% | 1% | 99 / 149 | 15.1 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -34.7% | 2025-04-21 | 1.14 | 622 | 44% | +12.5% | -2.6% | 12% | 0% | 100 / 148 | 13.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -31.8% | 2023-02-21 | 1.13 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -30.8% | 2023-02-21 | 1.14 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -31.6% | 2025-04-08 | 1.12 | 533 | 47% | +15.3% | -1.4% | 13% | 1% | 122 / 172 | 13.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.7% | -29.5% | 2025-04-07 | 1.16 | 688 | 47% | +16.5% | -2.0% | 13% | 1% | 128 / 182 | 18.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.3% | -29.5% | 2025-04-07 | 1.15 | 702 | 47% | +16.6% | -1.5% | 14% | 1% | 129 / 182 | 18.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.8% | -30.2% | 2026-11-20 | 1.08 | 548 | 50% | +29.0% | +0.1% | 17% | 4% | 189 / 317 | 25.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.6% | -33.4% | 2023-02-21 | 1.12 | 523 | 48% | +26.1% | -0.4% | 17% | 3% | 161 / 273 | 21.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.1% | -31.9% | 2026-11-20 | 1.10 | 551 | 49% | +21.2% | -0.8% | 15% | 2% | 142 / 218 | 17.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.7% | -30.7% | 2023-02-21 | 1.10 | 557 | 48% | +20.7% | -0.9% | 15% | 3% | 139 / 212 | 17.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.7% | -30.9% | 2026-11-20 | 1.11 | 590 | 48% | +19.7% | -1.4% | 14% | 3% | 142 / 208 | 18.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -30.8% | 2023-02-21 | 1.12 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -33.8% | 2019-10-02 | 1.00 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.5% | -30.7% | 2022-06-13 | 1.06 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.3% | -46.6% | 2009-07-08 | 1.00 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.1% | -30.0% | 2011-10-03 | 1.00 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.7% | -29.7% | 2023-05-02 | 1.07 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.1% | -30.0% | 2011-10-03 | 0.97 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.2% | -27.9% | 2011-12-19 | 1.09 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.3% | -38.2% | 2023-02-21 | 1.25 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.2% | -32.7% | 2023-02-21 | 1.21 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.3% | -32.1% | 2023-02-21 | 1.18 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.9% | -31.7% | 2020-04-03 | 1.12 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.8% | -33.1% | 2020-04-03 | 1.14 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.3% | -38.8% | 2020-04-03 | 1.17 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.8% | -34.4% | 2020-04-03 | 1.16 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.2% | -40.1% | 2020-04-03 | 1.19 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.2% | -39.6% | 2020-04-03 | 1.18 | 632 | 47% | +16.8% | -1.7% | 14% | 2% | 118 / 171 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.3% | -31.0% | 2020-04-03 | 1.15 | 643 | 48% | +16.7% | -1.4% | 13% | 2% | 106 / 164 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.8% | -34.1% | 2020-04-03 | 1.19 | 643 | 48% | +16.7% | -1.4% | 13% | 2% | 106 / 164 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.5% | -35.5% | 2020-04-03 | 1.20 | 643 | 48% | +16.7% | -1.4% | 13% | 2% | 106 / 164 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.5% | -35.0% | 2020-04-03 | 1.20 | 643 | 48% | +16.7% | -1.4% | 13% | 2% | 106 / 164 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.5% | -30.0% | 2025-04-07 | 1.19 | 578 | 47% | +17.8% | -1.6% | 14% | 2% | 128 / 183 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.9% | -30.0% | 2025-04-07 | 1.29 | 578 | 47% | +17.8% | -1.6% | 14% | 2% | 128 / 183 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.2% | -30.8% | 2023-02-21 | 1.25 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.9% | -38.2% | 2023-02-21 | 1.14 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.3% | -38.2% | 2023-02-21 | 1.19 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.7% | -38.2% | 2023-02-21 | 1.08 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.2% | -38.2% | 2023-02-21 | 1.11 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.3% | -38.2% | 2023-02-21 | 1.15 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.6% | -31.2% | 2023-02-21 | 1.18 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.1% | -31.2% | 2023-02-21 | 1.28 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.6% | -31.2% | 2023-02-21 | 1.32 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.5% | -31.2% | 2023-02-21 | 1.21 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.4% | -31.2% | 2023-02-21 | 1.24 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.5% | -31.2% | 2023-02-21 | 1.28 | 560 | 47% | +17.8% | -1.4% | 14% | 2% | 128 / 182 | 15.0 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -34.5% | 2026-11-20 | 1.06 | 544 | 46% | +14.6% | -1.8% | 12% | 1% | 119 / 166 | 13.3 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.2% | 2025-04-21 | 1.07 | 544 | 46% | +14.6% | -1.8% | 12% | 1% | 119 / 166 | 13.3 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -33.1% | 2025-04-21 | 1.09 | 511 | 48% | +14.7% | -0.6% | 13% | 1% | 119 / 165 | 12.5 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.4% | -32.4% | 2026-11-20 | 1.09 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.6% | -31.1% | 2026-11-20 | 1.09 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -32.3% | 2023-02-21 | 1.10 | 596 | 48% | +17.9% | -0.5% | 14% | 1% | 123 / 185 | 16.2 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.2% | -29.8% | 2023-02-21 | 1.06 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.4% | -33.9% | 2019-10-02 | 0.94 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.0% | -30.1% | 2018-12-24 | 1.01 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.8% | -51.2% | 2008-10-27 | 0.95 | 589 | 49% | +19.6% | -0.5% | 15% | 2% | 151 / 199 | 17.3 | 29 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +25.6% | -40.8% | 2026-11-23 | 1.09 | 1450 | 36% | +7.8% | -3.0% | 7% | 0% | 49 / 94 | 20.1 | 37 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +25.1% | -39.3% | 2026-11-23 | 1.10 | 1450 | 36% | +7.8% | -3.0% | 7% | 0% | 49 / 94 | 20.1 | 37 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -34.5% | 2026-12-16 | 1.09 | 1271 | 37% | +8.5% | -2.6% | 8% | 0% | 63 / 103 | 19.2 | 37 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -34.0% | 2026-11-20 | 1.16 | 853 | 42% | +13.2% | -2.6% | 11% | 1% | 99 / 145 | 18.3 | 37 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -32.6% | 2025-04-21 | 1.17 | 853 | 42% | +13.2% | -2.6% | 11% | 1% | 99 / 145 | 18.3 | 37 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -34.1% | 2025-04-21 | 1.12 | 775 | 43% | +11.4% | -2.9% | 11% | 0% | 99 / 143 | 16.6 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.0% | -31.2% | 2025-04-08 | 1.15 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -30.1% | 2025-04-08 | 1.17 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -31.4% | 2025-04-08 | 1.14 | 659 | 46% | +13.7% | -1.8% | 12% | 1% | 121 / 167 | 16.3 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -29.0% | 2023-05-02 | 1.15 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -31.9% | 2019-10-02 | 1.04 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.9% | -31.5% | 2022-06-13 | 1.08 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.4% | -45.4% | 2009-07-08 | 1.01 | 690 | 47% | +16.4% | -1.4% | 13% | 2% | 127 / 177 | 18.0 | 37 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -33.8% | 2025-04-21 | 1.09 | 663 | 46% | +14.3% | -1.6% | 12% | 1% | 118 / 163 | 15.8 | 37 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -32.4% | 2025-04-21 | 1.09 | 663 | 46% | +14.3% | -1.6% | 12% | 1% | 118 / 163 | 15.8 | 37 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -33.1% | 2025-04-21 | 1.10 | 615 | 48% | +14.2% | -0.5% | 12% | 0% | 119 / 162 | 14.7 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +26.9% | -31.5% | 2026-11-20 | 1.11 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +26.1% | -29.2% | 2025-04-08 | 1.12 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -29.9% | 2025-04-08 | 1.15 | 716 | 49% | +17.6% | -0.4% | 14% | 1% | 123 / 183 | 19.3 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -28.8% | 2018-12-24 | 1.11 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.6% | -33.9% | 2019-10-02 | 1.00 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +22.7% | -29.9% | 2018-12-24 | 1.04 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +25.0% | -50.0% | 2008-10-27 | 0.97 | 705 | 49% | +19.3% | -0.4% | 15% | 2% | 151 / 198 | 20.6 | 37 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2007 | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -38.5% |
| 2009 | +39.9% | +34.7% | +23.5% |
| 2010 | +49.9% | +51.6% | +12.8% |
| 2011 | +8.4% | +3.3% | -0.0% |
| 2012 | +11.5% | +10.9% | +13.4% |
| 2013 | +55.3% | +55.5% | +29.6% |
| 2014 | +20.1% | +16.8% | +11.4% |
| 2015 | +12.4% | +14.0% | -0.7% |
| 2016 | +11.9% | +11.6% | +9.5% |
| 2017 | +60.9% | +57.1% | +19.4% |
| 2018 | +16.7% | +19.7% | -6.2% |
| 2019 | +35.7% | +50.2% | +28.9% |
| 2020 | +84.4% | +89.1% | +16.3% |
| 2021 | +39.5% | +29.7% | +26.9% |
| 2022 | -15.2% | -15.9% | -19.4% |
| 2023 | +34.4% | +40.8% | +24.2% |
| 2024 | +43.3% | +47.6% | +23.3% |
| 2025 | +30.4% | +21.4% | +16.4% |
| 2026 | +16.4% | +33.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2007 | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -6.1% | -38.5% |
| 2009 | +39.4% | +31.5% | +23.5% |
| 2010 | +45.8% | +44.8% | +12.8% |
| 2011 | +15.3% | +4.4% | -0.0% |
| 2012 | +14.9% | +16.0% | +13.4% |
| 2013 | +52.5% | +62.7% | +29.6% |
| 2014 | +21.7% | +21.1% | +11.4% |
| 2015 | +12.1% | +11.5% | -0.7% |
| 2016 | -0.3% | -2.1% | +9.5% |
| 2017 | +58.5% | +58.9% | +19.4% |
| 2018 | +9.9% | +13.3% | -6.2% |
| 2019 | +38.5% | +50.4% | +28.9% |
| 2020 | +80.5% | +82.8% | +16.3% |
| 2021 | +31.5% | +24.7% | +26.9% |
| 2022 | -15.3% | -16.0% | -19.4% |
| 2023 | +36.5% | +47.9% | +24.2% |
| 2024 | +51.8% | +49.3% | +23.3% |
| 2025 | +30.0% | +23.0% | +16.4% |
| 2026 | +10.7% | +25.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | S&P 500 |
|---|---:|---:|---:|
| 2007 | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -38.5% |
| 2009 | +39.2% | +34.4% | +23.5% |
| 2010 | +50.5% | +52.6% | +12.8% |
| 2011 | +10.1% | +4.0% | -0.0% |
| 2012 | +11.4% | +10.9% | +13.4% |
| 2013 | +55.5% | +55.4% | +29.6% |
| 2014 | +26.1% | +22.3% | +11.4% |
| 2015 | +11.9% | +13.3% | -0.7% |
| 2016 | +11.4% | +10.9% | +9.5% |
| 2017 | +63.5% | +59.6% | +19.4% |
| 2018 | +17.0% | +20.8% | -6.2% |
| 2019 | +34.3% | +50.0% | +28.9% |
| 2020 | +91.2% | +96.4% | +16.3% |
| 2021 | +38.8% | +31.3% | +26.9% |
| 2022 | -15.8% | -16.3% | -19.4% |
| 2023 | +34.0% | +40.8% | +24.2% |
| 2024 | +42.0% | +46.1% | +23.3% |
| 2025 | +29.2% | +22.0% | +16.4% |
| 2026 | +17.0% | +28.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +32.6% | +50.0% | +128.2% | +37.1% | +72.2% |  | +64.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +33.5% | +51.7% | +124.9% | +38.8% | +68.0% |  | +63.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +31.9% | +44.7% | +138.2% | +39.6% | +68.3% |  | +64.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +32.4% | +46.0% | +132.4% | +39.5% | +62.9% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +29.7% | +45.1% | +143.0% | +35.1% | +68.7% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +30.1% | +46.4% | +136.0% | +35.6% | +64.0% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +29.7% | +55.2% | +127.5% | +33.9% | +61.2% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +29.7% | +53.7% | +129.2% | +33.9% | +61.2% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.1% | +54.2% | +125.0% | +38.1% | +47.7% |  | +57.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.5% | +47.2% | +138.4% | +38.6% | +54.5% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.5% | +45.5% | +142.2% | +38.6% | +58.4% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.5% | +46.7% | +132.7% | +38.6% | +59.1% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.9% | +45.6% | +129.4% | +34.9% | +63.7% |  | +59.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.2% | +28.6% | +106.3% | +31.5% | +47.0% |  | +48.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.2% | +12.5% | +79.6% | +27.4% | +30.9% |  | +35.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +30.1% | +32.7% | +119.0% | +31.6% | +51.4% |  | +52.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +30.7% | +55.5% | +165.1% | +45.5% | +73.4% |  | +74.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +36.8% | +17.8% | +84.5% | +27.7% | +37.1% |  | +40.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +39.4% | +24.9% | +104.4% | +34.7% | +33.4% |  | +47.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +40.3% | +17.8% | +77.0% | +25.3% | +37.1% |  | +39.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +30.1% | +21.7% | +99.2% | +26.6% | +27.5% |  | +41.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +64.6% | +82.7% | +213.4% | +41.2% | +116.1% |  | +103.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +63.6% | +57.4% | +153.4% | +28.7% | +92.8% |  | +79.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +53.5% | +58.8% | +144.9% | +31.5% | +69.8% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +30.1% | +40.2% | +118.0% | +35.6% | +59.1% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +30.1% | +42.9% | +125.8% | +35.6% | +73.4% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +30.1% | +54.0% | +161.4% | +35.6% | +100.4% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +30.1% | +45.9% | +133.2% | +35.6% | +89.2% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +30.1% | +57.1% | +169.4% | +35.6% | +118.1% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +30.1% | +57.6% | +170.8% | +35.6% | +114.6% |  | +81.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +30.1% | +61.3% | +128.9% | +35.6% | +63.4% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +30.1% | +86.0% | +159.4% | +35.6% | +79.4% |  | +78.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.1% | +90.0% | +167.8% | +35.6% | +88.9% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +30.1% | +89.6% | +167.3% | +35.6% | +89.8% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +60.3% | +46.4% | +136.0% | +48.0% | +64.0% |  | +70.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +60.3% | +82.7% | +213.4% | +48.0% | +116.1% |  | +104.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +30.1% | +82.7% | +213.4% | +35.6% | +116.1% |  | +95.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +64.6% | +46.4% | +136.0% | +41.2% | +64.0% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +64.6% | +46.4% | +136.0% | +74.4% | +64.0% |  | +77.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +15.5% | +46.4% | +136.0% | +27.9% | +64.0% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +64.6% | +46.4% | +136.0% | +41.2% | +64.0% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +64.6% | +46.4% | +136.0% | +70.6% | +64.0% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +63.1% | +46.4% | +136.0% | +57.9% | +64.0% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +63.1% | +82.7% | +213.4% | +57.9% | +116.1% |  | +106.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +63.1% | +82.7% | +213.4% | +95.1% | +116.1% |  | +114.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +14.4% | +82.7% | +213.4% | +39.6% | +116.1% |  | +93.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +63.1% | +82.7% | +213.4% | +57.9% | +116.1% |  | +106.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +63.1% | +82.7% | +213.4% | +90.7% | +116.1% |  | +113.2% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.4% | +42.8% | +146.5% | +35.7% | +65.3% |  | +65.7% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +39.1% | +43.6% | +143.6% | +36.4% | +61.3% |  | +64.8% |
| G15.Q75.G67 | month-end | drift | storm | +29.5% | +48.2% | +143.1% | +36.1% | +74.2% |  | +66.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.5% | +48.0% | +133.7% | +37.6% | +68.7% |  | +63.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.3% | +28.3% | +103.9% | +32.5% | +48.3% |  | +48.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +27.0% | +10.8% | +77.2% | +27.6% | +29.3% |  | +34.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +31.1% | +31.7% | +117.2% | +38.6% | +53.0% |  | +54.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +34.5% | +55.7% | +163.9% | +48.5% | +79.1% |  | +76.3% |
| 50/50/0/0/0/0 | daily | drift | storm | +23.4% | +63.0% | +122.2% | +39.2% | +71.3% |  | +63.8% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +23.3% | +64.3% | +120.2% | +39.4% | +69.4% |  | +63.3% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +26.1% | +60.9% | +136.5% | +43.6% | +65.6% |  | +66.6% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +25.9% | +61.7% | +129.7% | +42.3% | +63.7% |  | +64.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +25.2% | +62.0% | +137.2% | +42.3% | +64.7% |  | +66.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +25.3% | +62.0% | +131.1% | +42.3% | +63.8% |  | +64.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.0% | +42.3% | +102.8% | +36.3% | +49.7% |  | +51.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.8% | +24.5% | +77.3% | +30.4% | +35.8% |  | +38.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +24.9% | +46.7% | +115.6% | +34.4% | +53.7% |  | +55.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +25.8% | +71.7% | +160.0% | +50.5% | +72.3% |  | +76.1% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.1% | +60.6% | +130.7% | +38.6% | +51.7% |  | +61.9% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +27.5% | +60.2% | +128.6% | +39.1% | +49.3% |  | +61.0% |
| 50/50/0/0/0/0 | month-end | drift | storm | +23.9% | +60.2% | +137.7% | +48.2% | +67.7% |  | +67.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +23.6% | +60.9% | +128.4% | +49.4% | +64.4% |  | +65.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +22.5% | +40.7% | +101.0% | +43.0% | +47.4% |  | +50.9% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +21.3% | +22.6% | +76.2% | +36.8% | +31.3% |  | +37.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +27.3% | +44.4% | +113.8% | +47.6% | +51.5% |  | +56.9% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +32.9% | +69.1% | +157.1% | +58.7% | +73.5% |  | +78.2% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.5% | -25.0% | -21.6% | -27.6% | -25.9% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.5% | -25.0% | -21.7% | -27.6% | -25.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.0% | -24.6% | -25.9% | -27.4% | -30.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.0% | -24.8% | -26.6% | -26.6% | -29.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.0% | -24.8% | -25.7% | -27.0% | -31.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -26.8% | -24.8% | -24.5% | -27.0% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.0% | -25.4% | -24.4% | -28.6% | -29.2% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.3% | -21.1% | -22.6% | -25.6% | -25.4% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.4% | -17.1% | -22.6% | -22.9% | -24.5% |
| G15.Q75.G67 | trend half | -23.8% | -28.2% | -26.3% | -30.4% | -25.7% | -25.4% |
| G15.Q75.G67 | none | -43.6% | -28.8% | -35.3% | -37.4% | -28.7% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.3% | -16.7% | -21.4% | -21.7% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.1% | -18.8% | -22.6% | -24.8% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.6% | -19.3% | -16.7% | -28.1% | -21.7% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.5% | -21.2% | -18.1% | -17.4% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.8% | -25.2% | -22.6% | -28.4% | -28.1% |
| 50/50/0/0/0/0 | storm | -4.4% | -23.8% | -24.1% | -23.6% | -28.7% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | -2.2% | -26.3% | -20.3% | -23.6% | -25.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | 0.0% | -29.5% | -16.5% | -23.6% | -22.2% | -24.1% |
| 50/50/0/0/0/0 | trend half | -23.2% | -28.0% | -25.3% | -31.3% | -25.7% | -25.4% |
| 50/50/0/0/0/0 | none | -42.6% | -27.3% | -34.0% | -38.2% | -29.2% | -27.9% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 33%, median share of time held 41%, median round trips 6, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 41% | +7747% | +35% | 7% | -69% | -28% | +75% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 42% | +7547% | +784% | 50% | -82% | -19% | +343% | +39% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 30% | +3268% | +135% | 24% | -64% | -17% | +97% | +32% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 10 | 67% | +2699% | +557% | 56% | -39% | -23% | +449% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 10 | 35% | +2436% | +215% | 35% | -66% | -22% | +67% | +20% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 35% | +1982% | +80% | 19% | -59% | -18% | +45% | +20% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |
| CNC | 2009-12-22 → 2018-12-19 | 9.0 | 4 | 33% | +1006% | +94% | 28% | -47% | -16% | +69% | +25% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 5 | 23% | +891% | -54% | -33% | -62% | -41% | +58% | +50% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 36%, median share of time held 46%, median round trips 8, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| NFLX | 2009-08-13 → 2022-01-05 | 12.4 | 8 | 44% | +8484% | +668% | 46% | -82% | -21% | +343% | +34% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +97% | 20% | -59% | -18% | +45% | +16% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 11 | 70% | +2699% | +478% | 53% | -39% | -23% | +449% | +18% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 7 | 70% | +2223% | +871% | 72% | -47% | -10% | +255% | +11% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 3 | 22% | +2089% | +143% | 29% | -44% | -0% | +89% | +359% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 7 | 26% | +1555% | +84% | 22% | -64% | -10% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 10 | 60% | +1090% | +191% | 43% | -31% | -15% | +79% | +14% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 10 | 55% | +1061% | +130% | 34% | -31% | -15% | +74% | +16% |
| UTHR | 2008-06-27 → 2026-07-01 | 18.0 | 8 | 21% | +1035% | +77% | 23% | -60% | -8% | +59% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 40%, median share of time held 54%, median round trips 4, median re-buy price vs the previous exit +39.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 4 | 32% | +26942% | +345% | 27% | -48% | -3% | +129% | +445% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 7 | 50% | +7870% | +576% | 44% | -63% | -10% | +228% | +23% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 58% | +7547% | +848% | 52% | -82% | -19% | +343% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 6 | 48% | +3729% | +1153% | 69% | -66% | -22% | +886% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 59% | +3451% | +678% | 57% | -65% | -23% | +686% | +28% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 54% | +3214% | +409% | 46% | -64% | -17% | +158% | +22% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 59% | +3002% | +121% | 23% | -60% | -44% | +167% | +39% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CPRT | 2009-08-18 → 2024-09-30 | 15.1 | 3 | 32% | +2288% | +292% | 43% | -44% | -5% | +324% | +163% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 74% | +1826% | +486% | 60% | -51% | -25% | +243% | +14% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 63% | +1668% | +301% | 48% | -70% | -9% | +141% | +19% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 34% | +1648% | +169% | 35% | -41% | +10% | +61% | +159% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 5 | 37% | +1622% | +65% | 18% | -64% | -10% | +50% | +73% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 50% | +1610% | +320% | 51% | -61% | -9% | +322% | +105% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +816% | 80% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| ISRG | 2008-02-07 → 2025-09-30 | 17.6 | 6 | 28% | +1248% | +51% | 16% | -76% | -17% | +36% | +17% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 5 | 35% | +1244% | +48% | 15% | -58% | -24% | +71% | +90% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 41%, median share of time held 51%, median round trips 5, median re-buy price vs the previous exit +33.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 4 | 29% | +26942% | +197% | 19% | -48% | -3% | +63% | +445% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 6 | 41% | +7870% | +522% | 42% | -63% | -12% | +228% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 65% | +7747% | +811% | 51% | -69% | -16% | +196% | +17% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 58% | +7547% | +848% | 52% | -82% | -19% | +343% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 6 | 46% | +3732% | +1154% | 69% | -66% | -22% | +886% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 54% | +3214% | +409% | 46% | -64% | -17% | +158% | +22% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 39% | +2740% | +42% | 10% | -54% | -18% | +170% | +13% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 77% | +2699% | +754% | 64% | -39% | -23% | +686% | +26% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 7 | 56% | +2082% | +56% | 14% | -60% | -44% | +167% | +39% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 10 | 65% | +1826% | +353% | 51% | -51% | -14% | +196% | +10% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 57% | +1668% | +249% | 44% | -70% | -9% | +142% | +18% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 24% | +1625% | +48% | 14% | -64% | -10% | +55% | +67% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 50% | +1610% | +320% | 51% | -61% | -9% | +322% | +105% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +778% | 78% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 49% | +1443% | +163% | 35% | -48% | -23% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| ISRG | 2008-02-07 → 2025-09-30 | 17.6 | 6 | 22% | +1248% | +13% | 5% | -76% | -17% | +36% | +17% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 15% | +1244% | -13% | -5% | -58% | -24% | +23% | +83% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 2 | 33% | +1156% | +228% | 47% | -44% | -5% | +247% | +283% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 5 | 37% | +1112% | +123% | 32% | -57% | -11% | +90% | +50% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 39%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +32.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 55% | +7547% | +858% | 52% | -82% | -19% | +343% | +32% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 7 | 44% | +3268% | +302% | 40% | -64% | -17% | +115% | +26% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 42% | +2783% | +97% | 20% | -59% | -22% | +101% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 36% | +2740% | +11% | 3% | -54% | -34% | +221% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 40% | +2436% | +495% | 55% | -66% | -22% | +386% | +20% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 41% | +1971% | +373% | 51% | -61% | -9% | +411% | +112% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 58% | +1826% | +223% | 40% | -51% | -14% | +104% | +12% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 62% | +1578% | +501% | 64% | -51% | -14% | +243% | +14% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 23% | +1555% | +42% | 13% | -64% | -10% | +55% | +67% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 62% | +1303% | +591% | 73% | -58% | -16% | +140% | +17% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +7% | 3% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 4 | 23% | +1156% | +78% | 23% | -44% | -5% | +62% | +47% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 39%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 50% | +7547% | +642% | 46% | -82% | -19% | +343% | +51% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 7 | 44% | +3268% | +302% | 40% | -64% | -17% | +115% | +26% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 42% | +2783% | +97% | 20% | -59% | -22% | +101% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 36% | +2740% | +11% | 3% | -54% | -34% | +221% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 73% | +2699% | +926% | 70% | -39% | -23% | +659% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 40% | +2436% | +495% | 55% | -66% | -22% | +386% | +20% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 58% | +1826% | +223% | 40% | -51% | -14% | +104% | +12% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 62% | +1578% | +501% | 64% | -51% | -14% | +243% | +14% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 23% | +1555% | +42% | 13% | -64% | -10% | +55% | +67% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +7% | 3% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 4 | 23% | +1156% | +78% | 23% | -44% | -5% | +62% | +47% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 32%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +32.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 21% | +25288% | +62% | 9% | -48% | -12% | +74% | +239% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 44% | +7747% | +123% | 18% | -69% | -28% | +74% | +23% |
| NFLX | 2009-08-13 → 2021-04-27 | 11.7 | 7 | 50% | +7547% | +654% | 47% | -82% | -19% | +343% | +51% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +45% | +34% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 55% | +3451% | +808% | 62% | -65% | -23% | +660% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 42% | +3268% | +289% | 39% | -64% | -17% | +139% | +19% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 40% | +2740% | +73% | 16% | -54% | -34% | +251% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 39% | +2436% | +527% | 57% | -66% | -22% | +412% | +20% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 54% | +1826% | +54% | 15% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| TDG | 2008-01-03 → 2020-03-16 | 12.2 | 6 | 56% | +1601% | +340% | 52% | -49% | -37% | +227% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 57% | +1578% | +284% | 48% | -51% | -14% | +104% | +19% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 24% | +1303% | +75% | 21% | -64% | -10% | +61% | +48% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 6 | 24% | +1250% | +88% | 24% | -58% | -9% | +41% | +51% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 18, 2009: 25, 2010: 24, 2011: 28, 2012: 34, 2013: 25, 2014: 30, 2015: 40, 2016: 31, 2017: 29, 2018: 30, 2019: 34, 2020: 32, 2021: 43, 2022: 40, 2023: 25, 2024: 40, 2025: 48, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2008-11-30 | 2025-08-31 | 85 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-30 | 2021-08-31 | 84 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-30 | 2025-09-30 | 72 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-03-31 | 69 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2008-11-30 | 2024-08-30 | 68 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| MPWR | 2008-11-30 | 2022-10-31 | 67 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2026-04-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| REGN | 2011-07-31 | 2023-10-31 | 62 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| ULTA | 2010-05-31 | 2023-04-30 | 62 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| VEEV | 2017-03-31 | 2021-10-31 | 56 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-05-30 | 53 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| AAPL | 2008-11-30 | 2016-02-29 | 50 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| HEI | 2011-08-31 | 2023-09-29 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| ISRG | 2008-11-30 | 2025-07-31 | 48 | 2008, 2009, 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2016-12-30 | 2021-08-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| GILD | 2008-11-30 | 2015-12-31 | 46 | 2008, 2009, 2013, 2014, 2015 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-09-30 | 44 | 2008, 2009, 2014, 2015, 2019 |
| ODFL | 2012-01-31 | 2023-12-31 | 44 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| MA | 2009-04-30 | 2020-11-30 | 42 | 2009, 2012, 2013, 2019, 2020 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| MNST | 2011-10-31 | 2016-10-31 | 37 | 2011, 2012, 2013, 2015, 2016 |
| 0700.HK | 2014-01-31 | 2018-11-30 | 36 | 2014, 2015, 2017, 2018 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| UTHR | 2008-11-30 | 2016-03-31 | 35 | 2008, 2009, 2010, 2014, 2015, 2016 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 13, 2009: 17, 2010: 13, 2011: 17, 2012: 20, 2013: 15, 2014: 22, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 25, 2020: 20, 2021: 30, 2022: 26, 2023: 11, 2024: 25, 2025: 36, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-08-31 | 84 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| MELI | 2010-08-31 | 2024-11-29 | 71 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-30 | 2025-03-31 | 65 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2026-04-30 | 55 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ULTA | 2010-05-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| FTNT | 2015-08-31 | 2023-03-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-10-31 | 54 | 2017, 2018, 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| AAPL | 2008-11-30 | 2016-02-29 | 50 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| CPRT | 2009-02-27 | 2020-10-30 | 48 | 2009, 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-08-31 | 44 | 2012, 2013, 2015, 2016, 2020, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| ILMN | 2008-11-30 | 2019-09-30 | 41 | 2008, 2009, 2014, 2015, 2019 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| ISRG | 2008-11-30 | 2025-07-31 | 37 | 2008, 2009, 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| MPWR | 2016-06-30 | 2022-10-31 | 35 | 2016, 2017, 2021, 2022 |
| UTHR | 2008-11-30 | 2016-02-29 | 34 | 2008, 2009, 2010, 2014, 2015, 2016 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| ODFL | 2012-09-30 | 2023-05-31 | 32 | 2012, 2013, 2014, 2015, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| CMG | 2010-09-30 | 2015-05-31 | 31 | 2010, 2011, 2012, 2014, 2015 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 31 | 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| SMCI | 2011-04-29 | 2025-03-31 | 26 | 2011, 2015, 2024, 2025 |
| MTZ | 2009-12-31 | 2026-11-30 | 25 | 2009, 2010, 2012, 2014, 2018, 2026 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 13, 2011: 16, 2012: 15, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| AMZN | 2009-01-30 | 2018-11-30 | 51 | 2009, 2010, 2011, 2016, 2017, 2018 |
| ULTA | 2010-05-31 | 2017-06-30 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-30 | 2024-06-30 | 49 | 2008, 2009, 2010, 2011, 2012, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AAPL | 2008-11-30 | 2015-10-30 | 33 | 2008, 2009, 2010, 2011, 2012, 2015 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| CPRT | 2009-02-27 | 2020-10-30 | 30 | 2009, 2017, 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| CMG | 2010-09-30 | 2012-08-31 | 24 | 2010, 2011, 2012 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2016-02-29 | 23 | 2008, 2009, 2010, 2014, 2015, 2016 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| WAB | 2008-11-30 | 2013-11-29 | 21 | 2008, 2009, 2012, 2013 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 13, 2011: 16, 2012: 15, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| AMZN | 2009-01-30 | 2018-11-30 | 51 | 2009, 2010, 2011, 2016, 2017, 2018 |
| ULTA | 2010-05-31 | 2017-06-30 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-30 | 2024-06-30 | 49 | 2008, 2009, 2010, 2011, 2012, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AAPL | 2008-11-30 | 2015-10-30 | 33 | 2008, 2009, 2010, 2011, 2012, 2015 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| CPRT | 2009-02-27 | 2020-10-30 | 30 | 2009, 2017, 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CNC | 2012-04-30 | 2016-06-30 | 25 | 2012, 2014, 2015, 2016 |
| CMG | 2010-09-30 | 2012-08-31 | 24 | 2010, 2011, 2012 |
| ODFL | 2012-09-30 | 2023-05-31 | 24 | 2012, 2013, 2014, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2016-02-29 | 23 | 2008, 2009, 2010, 2014, 2015, 2016 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| WAB | 2008-11-30 | 2013-11-29 | 21 | 2008, 2009, 2012, 2013 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 20, 2010: 19, 2011: 18, 2012: 18, 2013: 20, 2014: 17, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 24, 2023: 21, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-05-31 | 2023-04-30 | 53 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| DXCM | 2014-01-31 | 2020-12-31 | 48 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2012-07-31 | 43 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 37 | 2011, 2012, 2013, 2014, 2015, 2023 |
| AMZN | 2009-01-30 | 2018-09-30 | 36 | 2009, 2010, 2011, 2016, 2017, 2018 |
| TDG | 2008-12-31 | 2024-02-29 | 35 | 2008, 2009, 2010, 2012, 2013, 2019, 2020, 2024 |
| MELI | 2010-08-31 | 2021-01-31 | 34 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| PANW | 2015-05-31 | 2024-01-31 | 30 | 2015, 2016, 2022, 2023, 2024 |
| AVGO | 2015-02-27 | 2025-11-30 | 30 | 2015, 2016, 2017, 2024, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| GILD | 2008-11-30 | 2014-10-31 | 28 | 2008, 2009, 2013, 2014 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TEAM | 2018-06-29 | 2020-06-30 | 25 | 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| MNST | 2011-10-31 | 2016-04-29 | 24 | 2011, 2012, 2015, 2016 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| CMG | 2010-10-31 | 2012-06-29 | 20 | 2010, 2011, 2012 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| FTNT | 2012-02-29 | 2022-10-31 | 19 | 2012, 2015, 2019, 2022 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 18 | 2008, 2010, 2011, 2012 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| TSCO | 2011-07-31 | 2013-03-31 | 18 | 2011, 2012, 2013 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| VRT | 2024-04-30 | 2026-10-30 | 17 | 2024, 2025, 2026 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| HEI | 2011-08-31 | 2023-09-29 | 17 | 2011, 2017, 2018, 2019, 2023 |
| FFIV | 2010-02-28 | 2011-06-30 | 17 | 2010, 2011 |
| BX | 2013-12-31 | 2022-10-31 | 17 | 2013, 2014, 2022 |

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
| 2330.TW | 2020 | 2010-03-31 | 2010-12-31 | +5577% |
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
