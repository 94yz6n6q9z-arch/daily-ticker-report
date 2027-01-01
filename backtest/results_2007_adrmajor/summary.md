# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:39 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1713 tickers with prices · 693 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8519 | +0.6% | +2.1% | +4.5% | +9.3% | 53% | +21.2% | +1.6% |
| 2 | 8758 | +0.5% | +1.3% | +2.5% | +5.2% | 54% | +17.0% | -2.5% |
| 3 | 8886 | +0.3% | +1.1% | +2.3% | +4.9% | 53% | +16.8% | -2.8% |
| 4 | 8938 | +0.5% | +1.4% | +2.8% | +5.7% | 55% | +17.7% | -2.0% |
| 5 | 8918 | +0.6% | +1.5% | +2.7% | +5.7% | 56% | +17.6% | -2.0% |
| 6 | 8822 | +0.6% | +1.7% | +3.6% | +7.6% | 56% | +19.5% | -0.2% |
| 7 | 8800 | +0.7% | +1.9% | +3.9% | +8.6% | 58% | +20.5% | +0.8% |
| 8 | 8729 | +0.7% | +2.3% | +4.4% | +8.5% | 55% | +20.4% | +0.8% |
| 9 | 8638 | +0.6% | +1.9% | +4.4% | +9.3% | 57% | +21.1% | +1.6% |
| 10 | 8342 | +1.0% | +3.2% | +6.2% | +12.7% | 57% | +24.4% | +5.0% |

Top decile minus bottom decile, 12M excess return: **+3.3 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 81891 | 14.3% | 3.4% | 5.6% |
| Score decile 10 | 7800 | 21.5% | 5.8% | 7.9% |
| Score decile 1 | 8006 | 16.5% | 5.3% | 7.2% |
| Score top quintile ∩ buy state | 6161 | 19.2% | 4.9% | 6.8% |
| Score top decile ∩ buy state | 3203 | 20.8% | 5.8% | 8.1% |
| Financials lane top decile ∩ buy state | 524 | 10.9% | 0.8% | 5.0% |
| Current gates proxy | 10042 | 16.7% | 4.8% | 9.6% |
| Inflection (buy state + accelerating growth) | 11237 | 16.1% | 4.1% | 5.5% |
| Score top quintile ∩ buy state OR Inflection | 13784 | 16.2% | 3.9% | 5.5% |
| Buy state, any score (all tickers) | 81080 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.2% / 61% (n=4730)
- 2020–22: +2.2% / 46% (n=1447)
- 2023–26: +14.5% / 54% (n=1623)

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
| Exit | 4689 | +1.2% | +3.6% | +13.1% | 59% |
| Caution | 2655 | +0.5% | +2.0% | +9.5% | 55% |
| Pullback-buy | 45 | +2.4% | +3.5% | +7.8% | 68% |
| Breakout | 777 | +0.3% | +0.7% | +9.1% | 54% |
| Confirmed trend | 5638 | +0.8% | +2.5% | +11.6% | 57% |
| Base | 3211 | +0.6% | +1.7% | +8.4% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +13.0% | +24.6% | 0.61 | -28.5% | 48% | 3 |
| Financials lane: top quintile ∩ Buy state | +10.7% | +19.4% | 0.62 | -32.4% | 54% | 5 |
| Score top decile | +21.8% | +20.9% | 1.06 | -46.7% | 64% | 36 |
| Score top quintile ∩ Buy state | +18.0% | +20.1% | 0.93 | -43.2% | 62% | 29 |
| Score top decile ∩ Buy state | +18.9% | +21.1% | 0.93 | -50.7% | 61% | 15 |
| Score top decile ∩ Confirmed trend | +21.2% | +21.7% | 1.00 | -49.9% | 63% | 13 |
| Buy state only (all tickers) | +13.2% | +16.0% | 0.86 | -47.1% | 65% | 378 |
| Inflection (buy state + accelerating growth) | +16.5% | +17.9% | 0.95 | -44.0% | 62% | 52 |
| Score top quintile ∩ Buy state OR Inflection | +16.1% | +17.8% | 0.93 | -44.8% | 63% | 64 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.0% | +21.9% | 0.99 | -57.0% | 63% | 49 |
| 12-1 momentum top decile (all) | +19.9% | +21.0% | 0.97 | -53.8% | 68% | 149 |
| Scored universe (equal weight) | +16.8% | +17.5% | 0.98 | -44.5% | 65% | 381 |
| All tickers (equal weight) | +13.5% | +18.0% | 0.80 | -49.1% | 63% | 1495 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +21.6% | +18.8% | 1.14 | -24.6% | 57% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.9% | +19.4% | 1.21 | -27.3% | 58% | 13 |
| Score top decile + NDX storm-warning regime | +22.5% | +17.8% | 1.24 | -20.7% | 58% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.9% | +15.9% | 1.17 | -19.7% | 57% | 52 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.5% | +14.1% | 1.22 | -18.7% | 59% | 381 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.0% | +18.9% | 1.16 | -22.5% | 57% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.3% | +19.4% | 1.23 | -24.9% | 58% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.0% | +17.9% | 1.26 | -20.7% | 58% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.8% | +16.1% | 1.16 | -21.1% | 57% | 52 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.5% | +14.4% | 1.20 | -23.2% | 59% | 381 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3432** across 1348 tickers (911 episodes in names with fundamentals). Median gain 182%, median length 505 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3432 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 911 | 90% | **69%** | 36% | 40% |
| Score top quintile | with fundamentals | 911 | 50% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 911 | 41% | **28%** | 15% | 32% |
| Current gates proxy | with fundamentals | 911 | 41% | **27%** | 18% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 911 | 75% | **51%** | 25% | 32% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 911 | 78% | **55%** | 27% | 34% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3382): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 145 | 22% | 35% | 41% | 52% |
| 2009 | 76 | 14% | 41% | 43% | 54% |
| 2010 | 19 | 42% | 42% | 47% | 58% |
| 2011 | 21 | 29% | 62% | 67% | 71% |
| 2012 | 33 | 30% | 61% | 61% | 85% |
| 2013 | 15 | 53% | 73% | 73% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 9 | 56% | 78% | 78% | 78% |
| 2016 | 35 | 49% | 80% | 83% | 89% |
| 2017 | 23 | 57% | 74% | 87% | 91% |
| 2018 | 13 | 69% | 100% | 100% | 100% |
| 2019 | 33 | 58% | 79% | 88% | 91% |
| 2020 | 206 | 16% | 48% | 50% | 70% |
| 2021 | 8 | 0% | 0% | 0% | 12% |
| 2022 | 76 | 38% | 50% | 53% | 61% |
| 2023 | 50 | 36% | 72% | 72% | 80% |
| 2024 | 48 | 42% | 48% | 58% | 75% |
| 2025 | 83 | 19% | 52% | 54% | 78% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-05-24 | 2011-04-04 | +10170% | – |  | – |  | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2018-02-28 | 14% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| GMAB.CO | 2011-11-02 | 2017-09-08 | +3991% | 2013-09-30 | 12% | 2012-07-31 | 55% | yes | -14% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-05-31 | 35% | 2019-02-28 | 47% | yes | -22% |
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
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2014-02-28 | 36% | 2013-02-28 | 51% | yes | -19% |
| MPWR | 2011-09-28 | 2018-09-04 | +1494% | 2014-07-31 | 19% | 2012-03-30 | 50% | yes | -17% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +22.6% | -39.0% | 2026-11-20 | 1.00 | 1253 | 36% | +6.9% | -2.8% | 7% | 0% | 52 / 94 | 17.4 | 30 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.9% | -37.7% | 2026-11-20 | 1.00 | 1253 | 36% | +6.9% | -2.8% | 7% | 0% | 52 / 94 | 17.4 | 30 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -32.9% | 2026-11-20 | 1.00 | 1106 | 38% | +7.5% | -2.4% | 7% | 0% | 69 / 102 | 16.6 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -35.5% | 2026-11-20 | 1.14 | 728 | 43% | +12.9% | -2.5% | 11% | 1% | 99 / 146 | 15.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -33.2% | 2026-11-20 | 1.14 | 728 | 43% | +12.9% | -2.5% | 11% | 1% | 99 / 146 | 15.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -28.5% | 2025-04-07 | 1.09 | 653 | 43% | +11.4% | -2.9% | 11% | 0% | 100 / 146 | 14.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.2% | -31.9% | 2026-11-20 | 1.12 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -30.2% | 2026-11-20 | 1.12 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -28.0% | 2026-11-23 | 1.07 | 553 | 46% | +13.6% | -2.1% | 12% | 0% | 119 / 171 | 14.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.2% | -27.9% | 2023-05-02 | 1.17 | 734 | 46% | +15.4% | -1.9% | 12% | 1% | 126 / 179 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +24.8% | -28.0% | 2023-05-02 | 1.16 | 750 | 47% | +15.4% | -1.5% | 12% | 1% | 126 / 179 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.9% | -30.4% | 2026-11-20 | 1.07 | 584 | 50% | +28.3% | +0.3% | 16% | 4% | 196 / 327 | 28.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.0% | -31.1% | 2023-05-02 | 1.08 | 550 | 48% | +24.0% | -0.9% | 15% | 3% | 164 / 282 | 22.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +23.7% | -32.9% | 2026-11-20 | 1.04 | 580 | 49% | +19.1% | -0.8% | 14% | 3% | 146 / 216 | 18.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.5% | -30.9% | 2026-11-20 | 1.08 | 584 | 48% | +19.5% | -0.9% | 14% | 3% | 141 / 210 | 18.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.4% | -31.5% | 2026-11-20 | 1.08 | 621 | 47% | +18.7% | -2.0% | 13% | 2% | 136 / 201 | 18.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.9% | -27.8% | 2026-11-20 | 1.08 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.1% | -33.7% | 2019-10-02 | 0.95 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.1% | -29.4% | 2009-07-07 | 1.01 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.2% | -48.9% | 2009-07-07 | 0.94 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.9% | -39.8% | 2026-11-20 | 1.01 | 613 | 49% | +10.7% | -0.6% | 9% | 1% | 95 / 150 | 13.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.4% | -28.9% | 2026-11-20 | 1.11 | 601 | 47% | +13.8% | -1.7% | 12% | 1% | 114 / 170 | 15.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +24.8% | -30.2% | 2026-11-20 | 1.09 | 504 | 44% | +14.6% | -2.7% | 12% | 1% | 110 / 168 | 12.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +24.7% | -29.7% | 2026-03-30 | 1.11 | 569 | 47% | +15.6% | -1.7% | 12% | 1% | 126 / 179 | 15.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +25.3% | -29.3% | 2026-11-20 | 1.14 | 533 | 47% | +16.5% | -1.7% | 12% | 1% | 127 / 181 | 14.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.1% | -29.5% | 2026-11-25 | 1.09 | 487 | 46% | +15.6% | -1.9% | 12% | 1% | 123 / 178 | 12.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +25.3% | -28.9% | 2023-05-02 | 1.13 | 463 | 49% | +17.5% | -0.9% | 12% | 1% | 131 / 184 | 12.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +23.7% | -29.9% | 2023-02-24 | 1.08 | 537 | 48% | +16.8% | -1.2% | 12% | 1% | 129 / 183 | 14.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +26.3% | -34.1% | 2026-11-20 | 1.15 | 661 | 48% | +16.1% | -1.3% | 12% | 1% | 126 / 179 | 17.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +27.1% | -34.6% | 2026-11-20 | 1.18 | 781 | 48% | +16.6% | -1.3% | 13% | 1% | 127 / 177 | 20.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +26.4% | -33.2% | 2026-11-20 | 1.16 | 759 | 47% | +16.4% | -1.7% | 12% | 1% | 127 / 177 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +24.8% | -30.5% | 2026-11-20 | 1.11 | 579 | 48% | +16.4% | -1.3% | 13% | 1% | 125 / 178 | 15.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +24.9% | -30.3% | 2026-11-20 | 1.12 | 590 | 47% | +16.2% | -1.6% | 13% | 2% | 126 / 179 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +25.4% | -28.9% | 2026-11-20 | 1.13 | 590 | 47% | +16.4% | -1.5% | 13% | 2% | 126 / 179 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +25.6% | -27.5% | 2026-11-20 | 1.14 | 592 | 48% | +16.5% | -1.2% | 12% | 1% | 126 / 178 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +25.4% | -28.8% | 2026-11-20 | 1.13 | 590 | 47% | +16.5% | -1.5% | 13% | 2% | 126 / 179 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +25.4% | -30.1% | 2026-11-20 | 1.13 | 590 | 47% | +16.4% | -1.7% | 13% | 2% | 126 / 179 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +25.4% | -30.1% | 2026-11-20 | 1.13 | 590 | 47% | +16.4% | -1.7% | 13% | 2% | 126 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +25.3% | -28.8% | 2026-11-20 | 1.13 | 590 | 47% | +16.3% | -1.5% | 12% | 2% | 126 / 179 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +25.3% | -27.4% | 2026-11-20 | 1.13 | 592 | 47% | +16.3% | -1.2% | 12% | 1% | 125 / 178 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +24.7% | -28.8% | 2026-11-20 | 1.11 | 597 | 47% | +14.1% | -1.7% | 13% | 2% | 118 / 172 | 15.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +24.8% | -27.3% | 2026-11-20 | 1.12 | 597 | 47% | +14.2% | -1.7% | 13% | 2% | 118 / 172 | 15.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +27.1% | -32.5% | 2026-11-20 | 1.19 | 785 | 48% | +16.5% | -1.2% | 13% | 1% | 125 / 175 | 20.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +27.2% | -32.0% | 2026-11-20 | 1.19 | 785 | 48% | +16.4% | -1.2% | 13% | 1% | 124 / 175 | 20.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +27.0% | -34.0% | 2026-11-20 | 1.18 | 785 | 48% | +16.3% | -1.4% | 13% | 1% | 125 / 175 | 20.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +26.4% | -30.8% | 2026-11-20 | 1.17 | 762 | 48% | +16.3% | -1.6% | 13% | 1% | 126 / 175 | 19.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +26.5% | -30.4% | 2026-11-20 | 1.18 | 762 | 48% | +16.3% | -1.6% | 13% | 1% | 125 / 175 | 19.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +26.3% | -30.9% | 2026-11-20 | 1.15 | 663 | 48% | +16.3% | -1.2% | 12% | 1% | 125 / 178 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +26.9% | -30.3% | 2026-11-20 | 1.19 | 778 | 49% | +15.9% | -0.8% | 12% | 1% | 116 / 167 | 19.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +26.9% | -31.4% | 2026-11-20 | 1.19 | 792 | 47% | +14.9% | -1.4% | 13% | 1% | 119 / 170 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +26.6% | -32.2% | 2026-11-20 | 1.18 | 792 | 48% | +14.7% | -1.4% | 13% | 1% | 119 / 170 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +26.9% | -30.0% | 2026-11-20 | 1.19 | 778 | 49% | +15.9% | -0.8% | 12% | 1% | 116 / 167 | 19.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +26.6% | -29.4% | 2026-11-20 | 1.19 | 785 | 48% | +14.3% | -1.0% | 12% | 1% | 110 / 162 | 18.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +27.4% | -30.4% | 2026-11-20 | 1.21 | 696 | 47% | +16.9% | -1.5% | 13% | 1% | 124 / 176 | 18.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +26.0% | -31.3% | 2026-11-20 | 1.16 | 647 | 47% | +16.4% | -1.9% | 12% | 1% | 121 / 175 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +27.2% | -28.5% | 2026-11-20 | 1.21 | 705 | 48% | +16.2% | -1.3% | 12% | 1% | 114 / 168 | 17.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +27.1% | -33.9% | 2026-11-20 | 1.19 | 785 | 48% | +16.5% | -1.3% | 13% | 1% | 126 / 175 | 20.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +26.0% | -31.5% | 2026-11-20 | 1.17 | 797 | 48% | +15.0% | -1.2% | 12% | 1% | 117 / 167 | 19.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +26.3% | -30.0% | 2026-11-20 | 1.15 | 663 | 48% | +16.2% | -1.2% | 12% | 1% | 125 / 177 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +27.1% | -30.0% | 2026-11-20 | 1.20 | 707 | 48% | +15.2% | -1.3% | 13% | 1% | 119 / 171 | 17.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +27.2% | -30.8% | 2026-11-20 | 1.20 | 732 | 47% | +16.8% | -1.5% | 13% | 1% | 124 / 176 | 19.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +26.9% | -31.3% | 2026-11-20 | 1.18 | 754 | 47% | +16.5% | -1.7% | 13% | 1% | 123 / 175 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +27.1% | -32.0% | 2026-11-20 | 1.19 | 766 | 48% | +16.6% | -1.5% | 13% | 1% | 125 / 175 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +26.8% | -31.9% | 2026-11-25 | 1.18 | 740 | 48% | +16.8% | -0.9% | 13% | 1% | 128 / 178 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +27.0% | -31.4% | 2026-11-20 | 1.19 | 757 | 48% | +16.6% | -1.2% | 13% | 1% | 126 / 177 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +26.8% | -32.5% | 2026-11-20 | 1.18 | 771 | 48% | +16.3% | -1.2% | 13% | 1% | 126 / 176 | 20.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +25.7% | -28.9% | 2026-11-20 | 1.15 | 558 | 47% | +16.7% | -1.7% | 13% | 1% | 128 / 182 | 15.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +25.0% | -31.6% | 2026-11-20 | 1.11 | 575 | 47% | +16.1% | -1.7% | 13% | 2% | 125 / 179 | 15.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.19 | 753 | 48% | +17.0% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +27.5% | -32.3% | 2026-11-20 | 1.20 | 753 | 48% | +17.0% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +27.5% | -32.3% | 2026-11-20 | 1.20 | 753 | 48% | +17.0% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +27.6% | -33.8% | 2026-11-20 | 1.20 | 749 | 48% | +17.7% | -0.8% | 13% | 1% | 132 / 180 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +27.6% | -32.3% | 2026-11-20 | 1.21 | 753 | 48% | +17.1% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +27.6% | -31.0% | 2026-11-20 | 1.21 | 753 | 48% | +17.1% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +27.2% | -31.3% | 2026-11-20 | 1.19 | 753 | 48% | +17.0% | -0.8% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +27.2% | -32.3% | 2026-11-20 | 1.19 | 756 | 48% | +16.9% | -0.9% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +26.4% | -31.1% | 2026-11-20 | 1.18 | 770 | 48% | +15.6% | -0.8% | 13% | 1% | 119 / 170 | 19.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.7% | 2026-11-20 | 1.18 | 778 | 48% | +15.5% | -1.1% | 13% | 1% | 119 / 169 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.1% | -30.7% | 2026-11-20 | 1.20 | 763 | 48% | +16.4% | -0.8% | 13% | 1% | 126 / 175 | 19.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.6% | -32.2% | 2026-11-20 | 1.21 | 757 | 48% | +17.2% | -0.8% | 13% | 1% | 128 / 177 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.5% | -35.1% | 2026-11-20 | 1.19 | 754 | 48% | +17.1% | -0.9% | 13% | 1% | 128 / 178 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.1% | -30.1% | 2026-11-20 | 1.17 | 778 | 48% | +15.5% | -1.3% | 12% | 1% | 120 / 169 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.5% | -30.5% | 2026-11-20 | 1.18 | 774 | 49% | +15.0% | -0.7% | 11% | 1% | 116 / 167 | 19.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +27.2% | -32.3% | 2026-11-20 | 1.19 | 756 | 48% | +16.9% | -0.9% | 13% | 1% | 128 / 178 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +27.3% | -31.3% | 2026-11-20 | 1.20 | 756 | 48% | +16.9% | -0.9% | 13% | 1% | 128 / 177 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -32.3% | 2026-11-20 | 1.18 | 782 | 48% | +17.0% | -1.1% | 14% | 1% | 127 / 178 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -32.3% | 2026-11-20 | 1.18 | 788 | 48% | +16.9% | -1.2% | 14% | 1% | 127 / 178 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.19 | 803 | 47% | +16.9% | -1.4% | 14% | 1% | 126 / 176 | 20.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.0% | -31.3% | 2026-11-20 | 1.19 | 782 | 48% | +17.1% | -1.1% | 14% | 1% | 127 / 178 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +27.2% | -32.3% | 2026-11-20 | 1.19 | 780 | 48% | +17.1% | -0.9% | 14% | 1% | 128 / 179 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.2% | -32.3% | 2026-11-20 | 1.19 | 765 | 48% | +16.7% | -1.0% | 13% | 1% | 128 / 177 | 20.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.0% | -32.3% | 2026-11-20 | 1.19 | 794 | 48% | +16.9% | -1.1% | 14% | 1% | 127 / 178 | 20.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.3% | -32.3% | 2026-11-20 | 1.20 | 820 | 48% | +16.8% | -1.4% | 14% | 1% | 125 / 175 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.19 | 798 | 48% | +17.0% | -0.9% | 14% | 1% | 126 / 178 | 21.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +27.4% | -32.7% | 2026-11-20 | 1.19 | 798 | 48% | +17.1% | -0.9% | 14% | 1% | 127 / 178 | 21.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +27.1% | -32.1% | 2026-11-20 | 1.19 | 794 | 48% | +17.0% | -1.1% | 14% | 1% | 128 / 178 | 20.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +27.6% | -34.3% | 2026-11-20 | 1.20 | 750 | 48% | +17.8% | -0.9% | 13% | 1% | 132 / 180 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +28.0% | -35.0% | 2026-11-20 | 1.20 | 789 | 48% | +18.9% | -1.0% | 14% | 1% | 132 / 182 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +27.6% | -32.4% | 2026-11-20 | 1.20 | 747 | 49% | +17.9% | -0.8% | 13% | 1% | 132 / 180 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +27.4% | -33.5% | 2026-11-20 | 1.20 | 748 | 49% | +17.2% | -0.7% | 13% | 1% | 132 / 180 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +27.6% | -33.9% | 2026-11-20 | 1.20 | 752 | 48% | +17.1% | -0.9% | 13% | 1% | 130 / 179 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +27.9% | -33.6% | 2026-11-20 | 1.20 | 787 | 48% | +18.6% | -0.8% | 13% | 1% | 132 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +27.5% | -34.5% | 2026-11-20 | 1.19 | 789 | 48% | +17.9% | -1.2% | 13% | 1% | 132 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +27.5% | -35.0% | 2026-11-20 | 1.19 | 789 | 48% | +17.9% | -1.2% | 13% | 1% | 132 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +28.1% | -34.2% | 2026-11-20 | 1.21 | 789 | 48% | +18.8% | -1.0% | 14% | 1% | 132 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +27.7% | -34.4% | 2026-11-20 | 1.20 | 787 | 49% | +18.0% | -0.8% | 14% | 1% | 132 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.19 | 798 | 48% | +17.0% | -0.9% | 14% | 1% | 126 / 178 | 21.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.4% | -29.2% | 2011-10-03 | 0.95 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +20.9% | -29.1% | 2011-10-03 | 1.03 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.3% | -29.2% | 2011-10-03 | 0.93 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.0% | -26.9% | 2012-01-20 | 1.01 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +33.9% | -33.2% | 2023-05-02 | 1.23 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.4% | -31.7% | 2023-05-02 | 1.16 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +27.4% | -30.2% | 2026-11-20 | 1.15 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +24.2% | -30.2% | 2026-11-20 | 1.09 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +24.8% | -30.8% | 2020-04-03 | 1.10 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +27.0% | -36.1% | 2020-04-03 | 1.13 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +25.4% | -32.1% | 2020-04-03 | 1.11 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +27.6% | -37.4% | 2020-04-03 | 1.14 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +27.6% | -37.0% | 2020-04-03 | 1.14 | 660 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 170 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +25.2% | -30.8% | 2020-04-03 | 1.11 | 670 | 48% | +15.2% | -1.4% | 12% | 1% | 106 / 163 | 16.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.4% | -34.2% | 2020-04-03 | 1.15 | 670 | 48% | +15.2% | -1.4% | 12% | 1% | 106 / 163 | 16.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +27.7% | -35.5% | 2020-04-03 | 1.15 | 670 | 48% | +15.2% | -1.4% | 12% | 1% | 106 / 163 | 16.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +28.0% | -35.1% | 2020-04-03 | 1.16 | 670 | 48% | +15.2% | -1.4% | 12% | 1% | 106 / 163 | 16.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +26.8% | -30.2% | 2026-11-20 | 1.13 | 611 | 46% | +16.0% | -2.0% | 13% | 1% | 129 / 182 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +31.8% | -30.2% | 2026-11-20 | 1.23 | 611 | 46% | +16.0% | -2.0% | 13% | 1% | 129 / 182 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +30.4% | -30.2% | 2026-11-20 | 1.22 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +28.8% | -33.2% | 2023-05-02 | 1.13 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.0% | -33.2% | 2023-05-02 | 1.18 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.9% | -32.1% | 2023-02-22 | 1.09 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +28.0% | -33.2% | 2023-05-02 | 1.10 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.0% | -33.2% | 2023-05-02 | 1.14 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.3% | -30.2% | 2026-11-20 | 1.16 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +34.4% | -30.2% | 2026-11-20 | 1.26 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +37.8% | -31.5% | 2023-10-26 | 1.30 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.1% | -30.2% | 2026-11-20 | 1.20 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +33.6% | -30.2% | 2026-11-20 | 1.22 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.7% | -30.2% | 2026-11-20 | 1.26 | 589 | 47% | +16.3% | -1.6% | 13% | 2% | 127 / 180 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.3% | -34.0% | 2026-11-20 | 1.10 | 699 | 46% | +14.9% | -2.0% | 12% | 2% | 129 / 179 | 18.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.6% | -32.1% | 2026-11-20 | 1.10 | 699 | 46% | +14.9% | -2.0% | 12% | 2% | 129 / 179 | 18.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -30.9% | 2026-11-23 | 1.09 | 705 | 46% | +13.3% | -2.6% | 11% | 1% | 119 / 167 | 17.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +22.2% | -50.4% | 2009-07-08 | 0.92 | 699 | 46% | +14.9% | -2.0% | 12% | 2% | 129 / 179 | 18.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.4% | -32.1% | 2026-11-20 | 1.22 | 699 | 46% | +14.9% | -2.0% | 12% | 2% | 129 / 179 | 18.5 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -34.0% | 2026-11-20 | 1.00 | 573 | 45% | +12.6% | -2.2% | 10% | 1% | 116 / 160 | 13.5 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.0% | -31.6% | 2026-11-20 | 0.99 | 573 | 45% | +12.6% | -2.2% | 10% | 1% | 116 / 160 | 13.5 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -31.8% | 2019-01-14 | 1.02 | 537 | 47% | +12.8% | -1.0% | 10% | 1% | 115 / 160 | 12.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.3% | -30.0% | 2025-04-07 | 1.13 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.1% | -28.5% | 2025-04-07 | 1.12 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -28.4% | 2018-12-24 | 1.13 | 634 | 47% | +16.0% | -0.7% | 13% | 1% | 123 / 182 | 17.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -28.1% | 2018-12-24 | 1.08 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.9% | -34.9% | 2019-10-02 | 0.95 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.8% | -31.5% | 2008-10-27 | 1.00 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +22.9% | -54.7% | 2008-10-27 | 0.93 | 628 | 47% | +17.7% | -1.2% | 13% | 2% | 151 / 196 | 18.2 | 30 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +49.0% | +23.5% |
| 2010 | +48.6% | +12.8% |
| 2011 | +5.2% | -0.0% |
| 2012 | +10.3% | +13.4% |
| 2013 | +56.2% | +29.6% |
| 2014 | +18.3% | +11.4% |
| 2015 | +19.7% | -0.7% |
| 2016 | +10.7% | +9.5% |
| 2017 | +61.8% | +19.4% |
| 2018 | +17.8% | -6.2% |
| 2019 | +34.0% | +28.9% |
| 2020 | +99.0% | +16.3% |
| 2021 | +33.2% | +26.9% |
| 2022 | -15.1% | -19.4% |
| 2023 | +33.5% | +24.2% |
| 2024 | +27.2% | +23.3% |
| 2025 | +20.6% | +16.4% |
| 2026 | +4.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -5.6% | -38.5% |
| 2009 | +40.4% | +23.5% |
| 2010 | +47.0% | +12.8% |
| 2011 | +7.3% | -0.0% |
| 2012 | +17.4% | +13.4% |
| 2013 | +52.2% | +29.6% |
| 2014 | +19.6% | +11.4% |
| 2015 | +18.0% | -0.7% |
| 2016 | +8.7% | +9.5% |
| 2017 | +52.0% | +19.4% |
| 2018 | +14.7% | -6.2% |
| 2019 | +38.7% | +28.9% |
| 2020 | +89.6% | +16.3% |
| 2021 | +27.4% | +26.9% |
| 2022 | -15.5% | -19.4% |
| 2023 | +37.8% | +24.2% |
| 2024 | +45.5% | +23.3% |
| 2025 | +16.8% | +16.4% |
| 2026 | +6.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +48.2% | +23.5% |
| 2010 | +49.2% | +12.8% |
| 2011 | +7.2% | -0.0% |
| 2012 | +10.1% | +13.4% |
| 2013 | +56.6% | +29.6% |
| 2014 | +24.4% | +11.4% |
| 2015 | +21.3% | -0.7% |
| 2016 | +8.2% | +9.5% |
| 2017 | +64.1% | +19.4% |
| 2018 | +18.1% | -6.2% |
| 2019 | +33.0% | +28.9% |
| 2020 | +107.2% | +16.3% |
| 2021 | +34.1% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +32.6% | +24.2% |
| 2024 | +26.3% | +23.3% |
| 2025 | +20.1% | +16.4% |
| 2026 | +7.3% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +3.6% | +47.6% | +116.8% | +29.5% | +52.6% |  | +50.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +3.9% | +49.6% | +113.7% | +31.2% | +49.1% |  | +49.5% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +34.3% | +43.2% | +132.0% | +37.3% | +54.9% |  | +60.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +35.2% | +44.2% | +126.0% | +36.9% | +50.9% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +38.8% | +43.7% | +135.7% | +33.7% | +47.9% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +39.3% | +44.7% | +127.2% | +34.7% | +44.0% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +39.3% | +55.3% | +127.9% | +32.3% | +47.1% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +38.7% | +54.7% | +124.4% | +32.3% | +44.2% |  | +58.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +29.3% | +56.2% | +112.8% | +32.1% | +39.2% |  | +53.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +33.6% | +52.1% | +124.4% | +33.4% | +42.1% |  | +57.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +34.7% | +51.2% | +121.8% | +33.4% | +43.6% |  | +57.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +34.7% | +51.4% | +121.8% | +32.8% | +42.1% |  | +56.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +32.5% | +47.0% | +118.5% | +29.5% | +39.1% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.4% | +27.3% | +92.8% | +30.8% | +30.1% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +33.5% | +11.6% | +62.8% | +26.9% | +16.9% |  | +30.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +37.3% | +31.4% | +101.9% | +29.4% | +34.2% |  | +46.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +39.9% | +53.6% | +148.4% | +40.4% | +52.9% |  | +67.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +38.0% | +16.7% | +70.2% | +29.0% | +21.6% |  | +35.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +41.3% | +23.7% | +90.2% | +35.3% | +18.8% |  | +41.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +41.4% | +16.7% | +63.1% | +28.1% | +21.6% |  | +34.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +39.3% | +15.3% | +92.7% | +26.9% | +11.5% |  | +37.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +89.5% | +74.9% | +217.7% | +39.3% | +78.2% |  | +99.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +68.7% | +53.9% | +142.1% | +22.8% | +60.3% |  | +69.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +63.1% | +55.5% | +133.5% | +29.8% | +46.1% |  | +65.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +39.3% | +41.8% | +96.0% | +34.7% | +41.1% |  | +50.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +39.3% | +41.8% | +110.1% | +34.7% | +45.2% |  | +54.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +39.3% | +55.9% | +129.1% | +34.7% | +68.4% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +39.3% | +41.8% | +124.9% | +34.7% | +49.2% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +39.3% | +55.9% | +144.6% | +34.7% | +72.8% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +39.3% | +59.7% | +135.2% | +34.7% | +74.9% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +39.3% | +60.2% | +111.5% | +34.7% | +35.2% |  | +56.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +39.3% | +88.2% | +128.9% | +34.7% | +48.2% |  | +67.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +39.3% | +88.2% | +142.5% | +34.7% | +47.7% |  | +70.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +39.3% | +92.0% | +136.9% | +34.7% | +54.5% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +61.8% | +44.7% | +127.2% | +31.0% | +44.0% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +61.8% | +74.9% | +217.7% | +31.0% | +78.2% |  | +92.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +39.3% | +74.9% | +217.7% | +34.7% | +78.2% |  | +89.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +89.5% | +44.7% | +127.2% | +39.3% | +44.0% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +89.5% | +44.7% | +127.2% | +71.6% | +44.0% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +32.0% | +44.7% | +127.2% | +31.5% | +44.0% |  | +55.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +89.5% | +44.7% | +127.2% | +39.3% | +44.0% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +89.5% | +44.7% | +127.2% | +68.2% | +44.0% |  | +74.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +87.7% | +44.7% | +127.2% | +51.4% | +44.0% |  | +71.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +87.7% | +74.9% | +217.7% | +51.4% | +78.2% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +87.7% | +74.9% | +217.7% | +86.6% | +78.2% |  | +109.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.8% | +74.9% | +217.7% | +38.2% | +78.2% |  | +88.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +87.7% | +74.9% | +217.7% | +51.4% | +78.2% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +87.7% | +74.9% | +217.7% | +82.9% | +78.2% |  | +108.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +29.3% | +39.7% | +134.6% | +35.4% | +48.7% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +29.6% | +40.5% | +127.8% | +37.1% | +45.7% |  | +56.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +30.2% | +49.2% | +150.0% | +42.5% | +54.7% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +62.1% | +67.5% | +217.2% | +66.8% | +81.0% |  | +98.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.0% | +35.8% | +121.8% | +33.3% | +44.0% |  | +53.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.5% | +35.9% | +117.6% | +34.2% | +40.9% |  | +51.8% |
| G15.Q75.G67 | month-end | drift | storm | +30.4% | +47.5% | +124.4% | +38.2% | +52.9% |  | +58.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +30.4% | +47.9% | +116.2% | +38.8% | +49.0% |  | +56.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +29.2% | +28.2% | +85.8% | +33.6% | +33.3% |  | +42.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +27.9% | +10.7% | +59.0% | +28.4% | +18.6% |  | +28.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +32.9% | +31.6% | +97.5% | +37.1% | +37.7% |  | +47.4% |
| G15.Q75.G67 | month-end | monthly EW | none | +37.8% | +55.6% | +143.2% | +46.4% | +58.7% |  | +68.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -26.8% | -24.4% | -23.3% | -24.1% | -24.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -26.8% | -24.4% | -23.3% | -24.1% | -24.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -22.7% | -24.5% | -25.8% | -26.2% | -30.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.3% | -24.9% | -27.4% | -25.4% | -28.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -26.9% | -24.5% | -25.9% | -23.6% | -32.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -26.6% | -24.5% | -24.7% | -23.4% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -26.3% | -24.5% | -24.7% | -25.0% | -29.2% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.6% | -20.5% | -23.0% | -22.1% | -25.5% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.7% | -16.1% | -23.0% | -19.9% | -25.5% |
| G15.Q75.G67 | trend half | -25.8% | -28.5% | -25.4% | -28.0% | -23.0% | -25.5% |
| G15.Q75.G67 | none | -46.3% | -29.0% | -34.6% | -35.2% | -26.3% | -27.9% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.6% | -16.1% | -22.0% | -18.4% | -21.4% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.4% | -18.4% | -23.0% | -20.4% | -26.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -19.6% | -16.1% | -26.1% | -18.4% | -21.4% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.8% | -20.5% | -18.6% | -20.4% | -15.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.0% | -24.9% | -23.0% | -24.4% | -27.9% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 35%, median share of time held 43%, median round trips 6, median re-buy price vs the previous exit +24.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 38% | +7747% | +20% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 39% | +6510% | +766% | 52% | -82% | -19% | +283% | +47% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 37% | +3268% | +151% | 26% | -64% | -17% | +97% | +18% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 10 | 67% | +2699% | +557% | 56% | -39% | -23% | +449% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 10 | 31% | +1982% | +4% | 1% | -59% | -18% | +45% | +18% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 44% | +1826% | +92% | 22% | -51% | -19% | +83% | +17% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 8 | 39% | +1291% | +122% | 30% | -85% | -23% | +137% | +24% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |
| NVMI.TA | 2011-07-13 → 2022-03-02 | 10.6 | 3 | 20% | +989% | +64% | 21% | -46% | -17% | +138% | +208% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 85% | +953% | +526% | 78% | -46% | -5% | +240% | +30% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 38%, median share of time held 47%, median round trips 8, median re-buy price vs the previous exit +19.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 7 | 39% | +7320% | +671% | 47% | -82% | -19% | +283% | +37% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 40% | +3268% | +128% | 23% | -64% | -17% | +97% | +17% |
| TDG | 2008-01-03 → 2021-08-18 | 13.6 | 8 | 67% | +2931% | +861% | 66% | -63% | -10% | +255% | +12% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 11 | 70% | +2699% | +478% | 53% | -39% | -23% | +449% | +18% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 11 | 32% | +1982% | +12% | 4% | -59% | -18% | +45% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 34% | +1577% | +90% | 23% | -56% | -13% | +116% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 21% | +1367% | +74% | 21% | -46% | -4% | +36% | +296% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 10 | 60% | +1090% | +191% | 43% | -31% | -15% | +79% | +14% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 10 | 55% | +1061% | +130% | 34% | -31% | -15% | +74% | +16% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 56; median capture 38%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +40.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 53% | +7941% | +738% | 48% | -63% | -10% | +319% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 5 | 74% | +6510% | +572% | 45% | -82% | -15% | +231% | +65% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 41% | +3729% | +869% | 62% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 65% | +3634% | +179% | 28% | -66% | -24% | +296% | +266% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 59% | +3451% | +678% | 57% | -65% | -23% | +686% | +28% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 9 | 61% | +3214% | +458% | 49% | -64% | -17% | +165% | +18% |
| NVMI.TA | 2011-07-13 → 2026-10-30 | 15.3 | 4 | 35% | +3091% | +60% | 14% | -52% | -19% | +116% | +253% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 56% | +3002% | +28% | 7% | -60% | -44% | +167% | +38% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 5 | 19% | +2816% | -20% | -7% | -48% | -12% | +2% | +170% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 32% | +2380% | +276% | 41% | -44% | -5% | +292% | +178% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 34% | +1648% | +169% | 35% | -41% | +10% | +61% | +159% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +100% | 24% | -64% | -9% | +64% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 30% | +1510% | +79% | 21% | -76% | -13% | +36% | +17% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +797% | 79% | -51% | -14% | +609% | +16% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 10 | 67% | +1479% | +338% | 54% | -70% | -8% | +141% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 38%, median share of time held 54%, median round trips 4, median re-buy price vs the previous exit +31.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 5 | 43% | +7941% | +671% | 47% | -63% | -11% | +319% | +14% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 65% | +7747% | +811% | 51% | -69% | -16% | +196% | +17% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 5 | 74% | +6510% | +572% | 45% | -82% | -15% | +231% | +65% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 5 | 40% | +3732% | +870% | 62% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 9 | 61% | +3214% | +458% | 49% | -64% | -17% | +165% | +18% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 39% | +2740% | +42% | 10% | -54% | -18% | +170% | +13% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 77% | +2699% | +754% | 64% | -39% | -23% | +686% | +26% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 52% | +2082% | -10% | -3% | -60% | -44% | +167% | +38% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 9 | 61% | +1826% | +416% | 55% | -51% | -14% | +196% | +10% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 23% | +1510% | +33% | 10% | -76% | -13% | +36% | +17% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 19% | +1503% | +48% | 14% | -64% | -9% | +55% | +48% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 66% | +1497% | +617% | 71% | -51% | -14% | +609% | +19% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 60% | +1479% | +282% | 49% | -70% | -8% | +142% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 61% | +1443% | +280% | 49% | -48% | -23% | +130% | +25% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 24% | +1250% | -5% | -2% | -58% | -24% | +23% | +90% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 14% | +1156% | +23% | 8% | -44% | -5% | +23% | +355% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 20% | +1130% | -5% | -2% | -56% | -13% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 34% | +1112% | +135% | 34% | -57% | -11% | +90% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 35%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 47% | +7747% | +352% | 35% | -69% | -23% | +118% | +14% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 65% | +6510% | +230% | 28% | -82% | -15% | +151% | +41% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 39% | +3634% | -5% | -1% | -66% | -17% | +18% | +161% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 49% | +3268% | +321% | 41% | -64% | -17% | +142% | +17% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +14% | 4% | -59% | -22% | +101% | +18% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 72% | +2699% | +937% | 70% | -39% | -23% | +667% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 53% | +1826% | +178% | 35% | -51% | -14% | +83% | +17% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 58% | +1303% | +472% | 66% | -58% | -16% | +140% | +18% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 5 | 54% | +1291% | +723% | 80% | -85% | -23% | +661% | +21% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 18% | +1250% | +42% | 14% | -58% | -9% | +33% | +71% |
| SMCI | 2014-06-11 → 2024-12-31 | 10.6 | 3 | 27% | +1246% | +237% | 47% | -85% | +0% | +158% | +121% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 39%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +27.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 47% | +7747% | +352% | 35% | -69% | -23% | +118% | +14% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 58% | +6510% | +427% | 40% | -82% | -15% | +216% | +72% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 49% | +3268% | +321% | 41% | -64% | -17% | +142% | +17% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +14% | 4% | -59% | -22% | +101% | +18% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| ULTA | 2009-08-26 → 2019-08-20 | 10.0 | 6 | 72% | +2699% | +937% | 70% | -39% | -23% | +667% | +26% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 53% | +1826% | +178% | 35% | -51% | -14% | +83% | +17% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 5 | 54% | +1291% | +723% | 80% | -85% | -23% | +661% | +21% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 18% | +1250% | +42% | 14% | -58% | -9% | +33% | +71% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 33%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +27.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +92% | 15% | -69% | -28% | +75% | +20% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 55% | +6510% | +539% | 44% | -82% | -10% | +216% | +69% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 34% | +3999% | -40% | -14% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 44% | +3634% | +73% | 15% | -66% | -16% | +161% | +48% |
| ULTA | 2009-08-26 → 2023-05-31 | 13.8 | 7 | 54% | +3451% | +846% | 63% | -65% | -23% | +660% | +30% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 39% | +3268% | +183% | 30% | -64% | -17% | +139% | +19% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 38% | +2740% | +87% | 19% | -54% | -18% | +232% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 57% | +1479% | +251% | 45% | -70% | -18% | +144% | +19% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +32% | 10% | -46% | -4% | +36% | +439% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 18% | +1303% | +42% | 13% | -64% | -11% | +61% | +75% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +441% | 64% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| SHOP.TO | 2017-10-20 → 2026-01-26 | 8.3 | 5 | 57% | +1220% | +693% | 80% | -85% | -23% | +527% | +22% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 57% | +1178% | +130% | 33% | -48% | -23% | +54% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| GOOG | 2009-08-06 → 2022-01-20 | 12.5 | 9 | 53% | +1090% | +176% | 41% | -31% | -15% | +79% | +15% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +127% | 33% | -31% | -15% | +74% | +15% |
| NVMI.TA | 2011-07-13 → 2022-04-05 | 10.7 | 3 | 24% | +965% | +60% | 20% | -46% | -19% | +138% | +208% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 19, 2009: 27, 2010: 30, 2011: 30, 2012: 41, 2013: 33, 2014: 36, 2015: 47, 2016: 37, 2017: 32, 2018: 33, 2019: 35, 2020: 36, 2021: 50, 2022: 47, 2023: 36, 2024: 50, 2025: 48, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-30 | 2025-10-31 | 99 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| AMZN | 2008-11-30 | 2021-08-31 | 85 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NFLX | 2009-11-30 | 2019-10-31 | 79 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| MPWR | 2008-11-30 | 2022-10-31 | 76 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| BKNG | 2008-11-30 | 2025-09-30 | 76 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-05-31 | 75 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-04-30 | 70 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2008-11-30 | 2024-11-29 | 67 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| NOW | 2014-12-31 | 2025-07-31 | 65 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| AVGO | 2015-01-30 | 2026-12-31 | 65 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 64 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| ULTA | 2010-05-31 | 2023-04-30 | 63 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| ADBE | 2016-09-30 | 2021-08-31 | 60 | 2016, 2017, 2018, 2019, 2020, 2021 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-06-30 | 55 | 2015, 2016, 2022, 2023, 2024, 2025 |
| ISRG | 2008-11-30 | 2025-09-30 | 53 | 2008, 2009, 2010, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| NVMI.TA | 2017-11-30 | 2026-09-30 | 52 | 2017, 2018, 2021, 2022, 2025, 2026 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 50 | 2014, 2015, 2017, 2018, 2021 |
| HEI | 2011-09-30 | 2023-09-29 | 48 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| NOVO-B.CO | 2011-06-30 | 2024-12-31 | 48 | 2011, 2012, 2013, 2023, 2024 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| GILD | 2008-11-30 | 2015-12-31 | 46 | 2008, 2009, 2013, 2014, 2015 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-09-30 | 45 | 2008, 2009, 2014, 2015, 2019 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| URI | 2013-07-31 | 2025-05-30 | 45 | 2013, 2014, 2015, 2023, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ODFL | 2012-01-31 | 2023-05-31 | 43 | 2012, 2013, 2014, 2015, 2022, 2023 |
| MA | 2009-04-30 | 2020-11-30 | 41 | 2009, 2012, 2013, 2019, 2020 |
| MNST | 2011-10-31 | 2026-12-31 | 40 | 2011, 2012, 2013, 2015, 2016, 2026 |
| TSCO | 2010-01-31 | 2023-06-30 | 40 | 2010, 2011, 2012, 2013, 2021, 2022, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 15, 2009: 21, 2010: 18, 2011: 18, 2012: 24, 2013: 20, 2014: 25, 2015: 37, 2016: 27, 2017: 22, 2018: 27, 2019: 25, 2020: 22, 2021: 38, 2022: 31, 2023: 14, 2024: 31, 2025: 38, 2026: 35. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-08-31 | 85 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| NFLX | 2009-11-30 | 2019-10-31 | 79 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| MELI | 2010-08-31 | 2024-11-29 | 71 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| AXON | 2015-01-30 | 2026-05-31 | 71 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-30 | 2025-03-31 | 65 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| ULTA | 2010-05-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| FTNT | 2015-08-31 | 2023-04-30 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| TDG | 2012-01-31 | 2025-10-31 | 54 | 2012, 2013, 2015, 2016, 2025 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 53 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2015-06-30 | 2022-10-31 | 48 | 2015, 2016, 2017, 2021, 2022 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ILMN | 2008-11-30 | 2019-09-30 | 45 | 2008, 2009, 2014, 2015, 2019 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 37 | 2015, 2017, 2018, 2021 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| GMAB.CO | 2014-11-30 | 2021-09-30 | 36 | 2014, 2015, 2016, 2017, 2020, 2021 |
| UTHR | 2008-11-30 | 2016-03-31 | 36 | 2008, 2009, 2010, 2014, 2015, 2016 |
| ISRG | 2008-11-30 | 2025-09-30 | 36 | 2008, 2009, 2010, 2012, 2013, 2018, 2019, 2024, 2025 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-06-30 | 35 | 2015, 2016, 2022, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| CMG | 2010-09-30 | 2015-06-30 | 32 | 2010, 2011, 2012, 2014, 2015 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| SMCI | 2011-04-29 | 2025-03-31 | 29 | 2011, 2015, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ODFL | 2012-12-31 | 2023-05-31 | 28 | 2012, 2013, 2014, 2015, 2022, 2023 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 16, 2011: 16, 2012: 18, 2013: 17, 2014: 19, 2015: 21, 2016: 20, 2017: 19, 2018: 22, 2019: 12, 2020: 15, 2021: 17, 2022: 18, 2023: 14, 2024: 22, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-04-30 | 62 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| ULTA | 2010-05-31 | 2017-06-30 | 48 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-30 | 2012-09-30 | 47 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| AMZN | 2009-01-30 | 2018-10-31 | 40 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-02-28 | 36 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-08-31 | 33 | 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AXON | 2015-01-30 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AAPL | 2008-11-30 | 2015-10-30 | 27 | 2008, 2010, 2011, 2012, 2015 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| AVGO | 2015-06-30 | 2017-11-30 | 25 | 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2023-03-31 | 24 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 24 | 2012, 2013, 2014, 2015, 2016 |
| NOW | 2018-08-31 | 2020-10-30 | 24 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 24 | 2019, 2020, 2021 |
| TDG | 2012-01-31 | 2016-10-31 | 24 | 2012, 2013, 2016 |
| CMG | 2010-09-30 | 2012-07-31 | 23 | 2010, 2011, 2012 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 23 | 2008, 2009, 2010, 2022, 2023 |
| MPWR | 2015-09-30 | 2022-09-30 | 23 | 2015, 2016, 2017, 2021, 2022 |
| FTAI | 2023-12-31 | 2026-01-30 | 21 | 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CNC | 2012-05-31 | 2016-06-30 | 20 | 2012, 2014, 2015, 2016 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 19 | 2021, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| UTHR | 2008-11-30 | 2015-05-31 | 19 | 2008, 2009, 2010, 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| XPO | 2011-05-31 | 2015-05-31 | 17 | 2011, 2012, 2014, 2015 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 17 | 2012, 2013, 2022, 2023 |
| ODFL | 2013-02-28 | 2023-05-31 | 17 | 2013, 2014, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 16, 2011: 16, 2012: 18, 2013: 17, 2014: 19, 2015: 21, 2016: 20, 2017: 19, 2018: 22, 2019: 12, 2020: 15, 2021: 17, 2022: 18, 2023: 14, 2024: 22, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-04-30 | 62 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| ULTA | 2010-05-31 | 2017-06-30 | 48 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-30 | 2012-09-30 | 47 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| AMZN | 2009-01-30 | 2018-10-31 | 40 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2021-02-28 | 36 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-08-31 | 33 | 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AXON | 2015-01-30 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AAPL | 2008-11-30 | 2015-10-30 | 27 | 2008, 2010, 2011, 2012, 2015 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| AVGO | 2015-06-30 | 2017-11-30 | 25 | 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2023-03-31 | 24 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 24 | 2012, 2013, 2014, 2015, 2016 |
| NOW | 2018-08-31 | 2020-10-30 | 24 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 24 | 2019, 2020, 2021 |
| TDG | 2012-01-31 | 2016-10-31 | 24 | 2012, 2013, 2016 |
| CMG | 2010-09-30 | 2012-07-31 | 23 | 2010, 2011, 2012 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 23 | 2008, 2009, 2010, 2022, 2023 |
| MPWR | 2015-09-30 | 2022-09-30 | 23 | 2015, 2016, 2017, 2021, 2022 |
| FTAI | 2023-12-31 | 2026-01-30 | 21 | 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CNC | 2012-05-31 | 2016-06-30 | 20 | 2012, 2014, 2015, 2016 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 19 | 2021, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| UTHR | 2008-11-30 | 2015-05-31 | 19 | 2008, 2009, 2010, 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| XPO | 2011-05-31 | 2015-05-31 | 17 | 2011, 2012, 2014, 2015 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 17 | 2012, 2013, 2022, 2023 |
| ODFL | 2013-02-28 | 2023-05-31 | 17 | 2013, 2014, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 21, 2010: 20, 2011: 18, 2012: 21, 2013: 23, 2014: 19, 2015: 18, 2016: 21, 2017: 19, 2018: 21, 2019: 15, 2020: 18, 2021: 19, 2022: 23, 2023: 25, 2024: 21, 2025: 17, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-02-28 | 53 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| ULTA | 2010-05-31 | 2023-03-31 | 51 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| NVDA | 2017-04-30 | 2025-07-31 | 47 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-08-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2008-11-30 | 2012-07-31 | 43 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-01-31 | 2020-12-31 | 43 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 35 | 2017, 2018, 2022, 2023, 2024, 2026 |
| GMAB.CO | 2013-11-29 | 2017-06-30 | 35 | 2013, 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| REGN | 2011-07-31 | 2014-09-30 | 30 | 2011, 2012, 2013, 2014 |
| TDG | 2008-12-31 | 2020-02-28 | 29 | 2008, 2009, 2010, 2012, 2013, 2019, 2020 |
| VEEV | 2017-03-31 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| MELI | 2010-08-31 | 2020-11-30 | 28 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-06-30 | 27 | 2008, 2009, 2014, 2015 |
| GILD | 2008-11-30 | 2014-10-31 | 27 | 2008, 2009, 2013, 2014 |
| AVGO | 2015-01-30 | 2024-12-31 | 26 | 2015, 2016, 2017, 2024 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| AMZN | 2009-06-30 | 2018-09-30 | 25 | 2009, 2010, 2011, 2016, 2017, 2018 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| PANW | 2015-05-31 | 2023-11-30 | 24 | 2015, 2016, 2022, 2023 |
| MNST | 2011-10-31 | 2016-04-29 | 24 | 2011, 2012, 2015, 2016 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| ASURB.MX | 2012-12-31 | 2023-07-31 | 22 | 2012, 2013, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| CMG | 2010-10-31 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| FTAI | 2023-12-31 | 2026-01-30 | 19 | 2023, 2024, 2025, 2026 |
| TSCO | 2010-01-31 | 2012-10-31 | 19 | 2010, 2011, 2012 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| FTNT | 2012-02-29 | 2022-10-31 | 18 | 2012, 2015, 2019, 2022 |
| INCY | 2014-03-31 | 2016-02-29 | 18 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2021-11-30 | 17 | 2018, 2019, 2021 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 17 | 2025, 2026 |
| FFIV | 2010-02-28 | 2011-05-31 | 16 | 2010, 2011 |
| NVMI.TA | 2017-11-30 | 2022-07-31 | 15 | 2017, 2018, 2021, 2022 |
| META | 2014-09-30 | 2024-10-31 | 15 | 2014, 2015, 2016, 2017, 2024 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 15 | 9 / 6 | 43% | 6.3% | 53% | +11.4% | +6.4% | 7 | 7 | 4 | 0 | 77 |
| 2020-02-19 | 26 | 19 / 7 | 37% | 7.6% | 58% | +17.2% | +19.7% | 11 | 15 | 9 | 8 | 20 |
| 2025-02-19 | 25 | 16 / 9 | 40% | 5.3% | 48% | +19.6% | -1.4% | 13 | 12 | 8 | 8 | 42 |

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
| 2018-08-29 | TCELL.IS | 3.01 (2018-01-23) | 1.07 (2018-09-05) | 65% | third | 2019-01-16, 1.83 | 6.1% | 2019-03-25, 1.67 | stop | -8.5% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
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
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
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
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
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
| NVDA | 2016 | 2007-12-31 | 2014-11-30 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-05-31 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-31 | 2023-05-31 | +1347% |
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
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2018-02-28 | +1191% |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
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

- FMP symbols requested: 700; with income statements: 692; with ≥ 40 quarters (10y): 617; median first quarter: 1997-03-31; median earnings rows: 116
- FMP errors (top): {'failed': 1}
- Tickers with usable quarters: 693; median quarters per ticker: 119; earliest usable quarter overall: 1985-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
