# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 08:03 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1734 tickers with prices · 1904 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19744 | +0.5% | +1.5% | +3.4% | +7.6% | 49% | +19.8% | +1.7% |
| 2 | 20446 | +0.3% | +0.9% | +1.9% | +4.3% | 49% | +16.6% | -1.6% |
| 3 | 20600 | +0.3% | +0.8% | +1.7% | +3.3% | 49% | +15.5% | -2.5% |
| 4 | 20949 | +0.2% | +0.8% | +1.4% | +3.0% | 49% | +15.2% | -2.9% |
| 5 | 20916 | +0.3% | +1.1% | +1.9% | +4.1% | 51% | +16.3% | -1.8% |
| 6 | 20778 | +0.5% | +1.4% | +2.9% | +6.1% | 52% | +18.4% | +0.2% |
| 7 | 20629 | +0.4% | +1.1% | +2.5% | +5.7% | 52% | +18.0% | -0.2% |
| 8 | 20611 | +0.5% | +1.6% | +3.5% | +6.9% | 52% | +19.1% | +0.9% |
| 9 | 20312 | +0.6% | +1.8% | +4.0% | +8.6% | 54% | +20.8% | +2.7% |
| 10 | 19932 | +0.8% | +2.4% | +4.9% | +9.7% | 54% | +21.9% | +3.8% |

Top decile minus bottom decile, 12M excess return: **+2.0 pp**; rank correlation of decile vs 12M excess: **0.56**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 191591 | 14.2% | 3.8% | 6.4% |
| Score decile 10 | 18658 | 19.8% | 5.7% | 8.9% |
| Score decile 1 | 18437 | 16.9% | 5.4% | 7.7% |
| Score top quintile ∩ buy state | 13019 | 19.6% | 5.9% | 7.8% |
| Score top decile ∩ buy state | 6741 | 21.2% | 6.7% | 8.8% |
| Financials lane top decile ∩ buy state | 1374 | 16.9% | 2.3% | 6.8% |
| Current gates proxy | 16608 | 17.6% | 5.5% | 8.7% |
| Inflection (buy state + accelerating growth) | 23159 | 16.8% | 4.7% | 7.0% |
| Score top quintile ∩ buy state OR Inflection | 29375 | 16.8% | 4.5% | 6.7% |
| Buy state, any score (all tickers) | 81792 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.1% / 57% (n=11248)
- 2020–22: +4.5% / 49% (n=3535)
- 2023–26: +10.1% / 49% (n=3875)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 125455 | +0.6% / +0.1% | 51% | +2.0% / +0.5% | 51% | +8.1% / +0.7% | 51% | +0.1% | +0.1% |
| Caution | 56140 | +0.2% / -0.1% | 50% | +0.5% / -0.3% | 49% | +2.6% / -1.6% | 47% | -0.1% | -1.7% |
| Ignition | 49 | +1.2% / +0.3% | 53% | +4.0% / +0.1% | 51% | +13.4% / -1.0% | 48% | +0.7% | +9.0% |
| Pullback-buy | 826 | +0.3% / -0.9% | 46% | +2.4% / -0.0% | 50% | +9.6% / -0.6% | 49% | +0.1% | +5.3% |
| Breakout | 11178 | +0.3% / -0.2% | 49% | +1.0% / -0.5% | 48% | +5.7% / -0.4% | 49% | -0.0% | +2.1% |
| Confirmed trend | 75290 | +0.4% / -0.0% | 50% | +1.2% / -0.1% | 50% | +5.8% / +0.1% | 50% | +0.2% | +2.1% |
| Base | 78158 | +0.1% / -0.1% | 49% | +0.3% / -0.4% | 48% | +2.3% / -1.1% | 48% | -0.2% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 12074 | +0.8% | +2.5% | +10.9% | 56% |
| Caution | 6425 | +0.4% | +1.7% | +7.1% | 51% |
| Pullback-buy | 153 | +1.6% | +4.3% | +18.2% | 56% |
| Breakout | 1710 | +0.5% | +1.6% | +9.1% | 53% |
| Confirmed trend | 11831 | +0.9% | +2.6% | +10.5% | 54% |
| Base | 8076 | +0.5% | +1.2% | +5.9% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +10.6% | +27.1% | 0.51 | -59.3% | 51% | 8 |
| Financials lane: top quintile ∩ Buy state | +7.1% | +21.9% | 0.44 | -66.1% | 57% | 13 |
| Score top decile | +18.9% | +19.5% | 0.99 | -49.2% | 65% | 87 |
| Score top quintile ∩ Buy state | +18.7% | +18.6% | 1.02 | -46.0% | 67% | 61 |
| Score top decile ∩ Buy state | +21.2% | +19.0% | 1.12 | -38.6% | 67% | 32 |
| Score top decile ∩ Confirmed trend | +22.2% | +19.4% | 1.14 | -37.7% | 68% | 28 |
| Buy state only (all tickers) | +13.3% | +15.9% | 0.87 | -47.3% | 65% | 382 |
| Inflection (buy state + accelerating growth) | +15.3% | +17.3% | 0.91 | -49.3% | 65% | 108 |
| Score top quintile ∩ Buy state OR Inflection | +15.3% | +17.0% | 0.93 | -49.4% | 66% | 137 |
| Current gates proxy (beat≥2Q, rev≥20%) | +19.7% | +20.5% | 0.99 | -55.6% | 64% | 81 |
| 12-1 momentum top decile (all) | +20.0% | +20.9% | 0.98 | -53.7% | 69% | 151 |
| Scored universe (equal weight) | +15.0% | +17.2% | 0.90 | -45.3% | 66% | 894 |
| All tickers (equal weight) | +13.4% | +17.9% | 0.80 | -48.9% | 63% | 1515 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.5% | +16.4% | 1.33 | -22.0% | 62% | 32 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.0% | +16.6% | 1.34 | -19.7% | 63% | 28 |
| Score top decile + NDX storm-warning regime | +20.3% | +15.3% | 1.29 | -21.7% | 59% | 87 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.5% | +14.7% | 1.24 | -19.8% | 60% | 108 |
| Scored universe (equal weight) + NDX storm-warning regime | +16.1% | +13.5% | 1.18 | -18.8% | 59% | 894 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.7% | +16.5% | 1.33 | -19.8% | 62% | 32 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +23.2% | +16.8% | 1.33 | -17.5% | 63% | 28 |
| Score top decile + NDX storm-warning, all-or-nothing | +20.5% | +15.4% | 1.29 | -21.7% | 59% | 87 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.4% | +14.8% | 1.22 | -20.2% | 60% | 108 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +16.1% | +13.7% | 1.16 | -22.1% | 60% | 894 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3451** across 1359 tickers (2384 episodes in names with fundamentals). Median gain 183%, median length 506 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3451 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 2384 | 92% | **71%** | 40% | 41% |
| Score top quintile | with fundamentals | 2384 | 49% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 2384 | 41% | **28%** | 16% | 32% |
| Current gates proxy | with fundamentals | 2384 | 26% | **18%** | 12% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 2384 | 68% | **46%** | 23% | 32% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 2384 | 75% | **52%** | 27% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3400): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 362 | 21% | 29% | 36% | 57% |
| 2009 | 155 | 12% | 26% | 34% | 57% |
| 2010 | 38 | 29% | 42% | 42% | 71% |
| 2011 | 53 | 32% | 43% | 51% | 66% |
| 2012 | 123 | 31% | 45% | 54% | 82% |
| 2013 | 69 | 35% | 39% | 52% | 78% |
| 2014 | 36 | 53% | 42% | 61% | 81% |
| 2015 | 37 | 38% | 76% | 81% | 89% |
| 2016 | 104 | 31% | 67% | 70% | 82% |
| 2017 | 56 | 48% | 64% | 77% | 86% |
| 2018 | 37 | 54% | 65% | 70% | 84% |
| 2019 | 87 | 48% | 64% | 72% | 87% |
| 2020 | 524 | 17% | 41% | 45% | 67% |
| 2021 | 20 | 30% | 45% | 50% | 55% |
| 2022 | 211 | 41% | 55% | 57% | 68% |
| 2023 | 124 | 39% | 67% | 72% | 86% |
| 2024 | 145 | 42% | 63% | 70% | 85% |
| 2025 | 178 | 16% | 49% | 52% | 83% |
| 2026 | 25 | 4% | 8% | 8% | 16% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-05-24 | 2011-04-04 | +10170% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-10-31 | 22% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| 267260.KS | 2022-01-25 | 2026-05-07 | +6926% | 2024-04-30 | 7% | 2022-07-31 | 69% | yes | -28% |
| 0027.HK | 2008-10-09 | 2014-01-17 | +6894% | 2010-04-30 | 31% | 2010-08-31 | 19% | yes | -27% |
| 298040.KS | 2022-09-14 | 2026-05-07 | +6817% | 2025-02-28 | 14% | 2023-05-31 | 78% | yes | -47% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-31 | 1% | 2026-02-27 | 6% | yes | -57% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2025-07-31 | 3% | 2024-04-30 | 19% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| GVT&D.NS | 2022-07-17 | 2026-06-19 | +4382% | 2024-08-30 | 4% | 2023-06-30 | 48% | yes | -25% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| GMAB.CO | 2011-11-02 | 2017-09-08 | +3991% | 2014-11-30 | 9% | 2012-08-31 | 42% | yes | -14% |
| 5803.T | 2023-06-20 | 2026-05-13 | +3658% | 2025-02-28 | 18% | 2025-08-31 | 7% | yes | -40% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-08-30 | 30% | 2019-02-28 | 47% | yes | -22% |
| 010120.KS | 2022-09-23 | 2026-05-07 | +3278% | – |  | 2023-04-30 | 73% | yes | -41% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| NEM.DE | 2012-08-24 | 2020-09-02 | +3049% | 2012-12-31 | 77% | – |  | yes | -10% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| SRT3.DE | 2014-10-10 | 2021-08-24 | +2575% | 2016-02-29 | 37% | 2015-05-31 | 57% | yes | -21% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| DIM.PA | 2014-10-13 | 2021-09-10 | +2421% | 2015-02-27 | 71% | 2015-10-30 | 43% | yes | -16% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2023-10-31 | 38% | 2023-01-31 | 51% | yes | -37% |
| 5801.T | 2024-01-21 | 2026-05-26 | +2356% | – |  | – |  | no | -48% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +19.2% | -35.2% | 2026-11-23 | 1.17 | 3049 | 36% | +7.0% | -2.6% | 6% | 0% | 52 / 91 | 40.7 | 75 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +18.4% | -32.8% | 2026-11-23 | 1.16 | 3049 | 36% | +7.0% | -2.6% | 6% | 0% | 52 / 91 | 40.7 | 75 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +19.1% | -26.9% | 2011-10-07 | 1.21 | 2728 | 37% | +7.4% | -2.4% | 6% | 0% | 64 / 97 | 39.1 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +20.5% | -30.4% | 2026-11-20 | 1.23 | 1824 | 41% | +11.0% | -3.3% | 9% | 1% | 98 / 136 | 36.5 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +19.6% | -28.0% | 2026-11-20 | 1.24 | 1824 | 41% | +11.0% | -3.3% | 9% | 1% | 98 / 136 | 36.5 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +18.4% | -25.7% | 2011-10-07 | 1.18 | 1673 | 41% | +9.3% | -3.6% | 9% | 0% | 97 / 135 | 33.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +21.8% | -29.8% | 2026-11-20 | 1.27 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +20.8% | -28.0% | 2011-11-25 | 1.28 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +20.5% | -28.0% | 2018-12-24 | 1.25 | 1499 | 46% | +14.1% | -2.2% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.0% | -28.7% | 2011-11-25 | 1.20 | 1428 | 43% | +11.3% | -2.9% | 10% | 0% | 113 / 156 | 32.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +20.4% | -27.4% | 2018-12-24 | 1.30 | 1815 | 45% | +13.5% | -2.7% | 11% | 1% | 119 / 165 | 44.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +20.7% | -27.5% | 2018-12-24 | 1.33 | 1874 | 45% | +13.7% | -2.3% | 11% | 1% | 122 / 167 | 46.3 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.6% | -25.4% | 2011-10-03 | 1.32 | 1512 | 48% | +23.7% | -1.2% | 15% | 3% | 170 / 283 | 63.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.1% | -24.8% | 2026-11-20 | 1.32 | 1436 | 46% | +19.0% | -1.9% | 14% | 2% | 144 / 240 | 50.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.1% | -29.7% | 2011-11-25 | 1.27 | 1516 | 45% | +15.0% | -2.6% | 11% | 1% | 122 / 174 | 38.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +21.4% | -29.1% | 2018-12-24 | 1.30 | 1519 | 45% | +15.1% | -2.6% | 11% | 1% | 122 / 173 | 38.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +21.6% | -27.6% | 2026-11-20 | 1.31 | 1526 | 45% | +14.9% | -2.8% | 11% | 1% | 121 / 172 | 38.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.2% | -26.7% | 2018-12-24 | 1.32 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.3% | -27.5% | 2019-02-21 | 1.25 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +18.8% | -29.8% | 2009-03-20 | 1.21 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +19.7% | -51.6% | 2009-03-20 | 1.03 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +16.9% | -28.7% | 2011-11-25 | 1.13 | 1556 | 46% | +8.2% | -2.3% | 9% | 1% | 96 / 136 | 31.3 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +18.6% | -28.0% | 2011-11-25 | 1.20 | 1523 | 45% | +11.0% | -2.7% | 11% | 1% | 110 / 155 | 34.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +21.1% | -31.4% | 2011-11-25 | 1.29 | 1271 | 43% | +12.4% | -3.2% | 10% | 1% | 107 / 152 | 28.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +20.1% | -27.7% | 2011-11-25 | 1.26 | 1463 | 45% | +13.5% | -2.8% | 10% | 1% | 118 / 163 | 35.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +20.8% | -28.1% | 2011-11-25 | 1.29 | 1344 | 44% | +14.0% | -3.0% | 11% | 1% | 115 / 162 | 32.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.1% | -29.6% | 2018-12-24 | 1.31 | 1217 | 43% | +14.6% | -3.0% | 11% | 1% | 115 / 163 | 29.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +21.1% | -30.4% | 2011-11-25 | 1.29 | 937 | 46% | +15.0% | -2.2% | 11% | 0% | 114 / 161 | 22.3 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +22.8% | -28.3% | 2011-11-25 | 1.37 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +22.6% | -27.8% | 2018-12-24 | 1.34 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +16.2% | -28.4% | 2011-11-25 | 1.16 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +17.6% | -30.7% | 2011-11-25 | 1.20 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +17.0% | -28.4% | 2011-11-25 | 1.16 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.3% | -22.6% | 2019-01-16 | 1.29 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +27.7% | -31.7% | 2023-02-24 | 1.40 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +22.9% | -28.9% | 2023-02-24 | 1.31 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +22.3% | -28.0% | 2011-11-25 | 1.31 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +20.2% | -28.0% | 2011-11-25 | 1.26 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +21.1% | -28.0% | 2011-11-25 | 1.29 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +23.3% | -28.0% | 2011-11-25 | 1.35 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +21.9% | -28.0% | 2011-11-25 | 1.32 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +24.1% | -28.0% | 2011-11-25 | 1.37 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +24.1% | -28.0% | 2011-11-25 | 1.38 | 1679 | 44% | +14.2% | -2.7% | 11% | 1% | 112 / 155 | 37.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +21.3% | -28.0% | 2011-11-25 | 1.30 | 1704 | 45% | +13.8% | -2.5% | 10% | 1% | 101 / 148 | 36.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +23.7% | -28.0% | 2011-11-25 | 1.37 | 1704 | 45% | +13.8% | -2.5% | 10% | 1% | 101 / 148 | 36.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +24.6% | -28.0% | 2011-11-25 | 1.39 | 1704 | 45% | +13.8% | -2.5% | 10% | 1% | 101 / 148 | 36.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +24.6% | -28.0% | 2011-11-25 | 1.40 | 1704 | 45% | +13.8% | -2.5% | 10% | 1% | 101 / 148 | 36.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +21.9% | -28.0% | 2011-11-25 | 1.28 | 1558 | 44% | +13.7% | -2.9% | 11% | 1% | 119 / 164 | 36.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +26.5% | -28.0% | 2011-11-25 | 1.43 | 1558 | 44% | +13.7% | -2.9% | 11% | 1% | 119 / 164 | 36.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +25.5% | -28.0% | 2011-11-25 | 1.43 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +23.0% | -31.7% | 2023-02-24 | 1.26 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +25.3% | -31.7% | 2023-02-24 | 1.30 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +20.3% | -31.7% | 2023-02-24 | 1.23 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +22.0% | -31.7% | 2023-02-24 | 1.20 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +24.0% | -31.7% | 2023-02-24 | 1.26 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +22.9% | -28.0% | 2011-11-25 | 1.29 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +27.7% | -28.0% | 2011-11-25 | 1.43 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +29.9% | -28.0% | 2011-11-25 | 1.46 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +25.5% | -28.0% | 2011-11-25 | 1.43 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +26.7% | -28.0% | 2011-11-25 | 1.37 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +28.6% | -28.0% | 2011-11-25 | 1.43 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +26.9% | -28.0% | 2011-11-25 | 1.38 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +27.9% | -28.0% | 2011-11-25 | 1.41 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +28.3% | -28.0% | 2011-11-25 | 1.42 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +28.5% | -28.0% | 2011-11-25 | 1.42 | 1499 | 45% | +14.1% | -2.7% | 11% | 1% | 119 / 163 | 36.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +27.6% | -28.3% | 2011-11-25 | 1.51 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.7% | -28.3% | 2011-11-25 | 1.50 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +29.4% | -28.2% | 2010-06-08 | 1.44 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +27.9% | -28.9% | 2011-11-25 | 1.51 | 1751 | 46% | +16.0% | -2.3% | 12% | 1% | 118 / 161 | 41.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.1% | -28.9% | 2011-11-25 | 1.50 | 1751 | 46% | +16.0% | -2.3% | 12% | 1% | 118 / 161 | 41.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +27.9% | -29.3% | 2011-11-25 | 1.50 | 1713 | 46% | +16.1% | -2.4% | 12% | 1% | 123 / 167 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.1% | -29.3% | 2011-11-25 | 1.49 | 1713 | 46% | +16.1% | -2.4% | 12% | 1% | 123 / 167 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +27.5% | -29.2% | 2026-11-20 | 1.48 | 1750 | 45% | +15.9% | -2.5% | 12% | 1% | 122 / 166 | 42.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.7% | -29.2% | 2026-11-20 | 1.47 | 1750 | 45% | +15.9% | -2.5% | 12% | 1% | 122 / 166 | 42.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.3% | -28.3% | 2011-11-25 | 1.46 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +28.2% | -28.2% | 2010-06-08 | 1.41 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.0% | -28.3% | 2011-11-25 | 1.48 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +29.1% | -28.2% | 2010-06-08 | 1.43 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +30.4% | -28.3% | 2011-11-25 | 1.49 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +29.3% | -28.2% | 2010-06-08 | 1.44 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +30.6% | -28.3% | 2011-11-25 | 1.49 | 1763 | 45% | +15.1% | -2.5% | 11% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +29.4% | -28.2% | 2010-06-08 | 1.44 | 1763 | 46% | +14.9% | -2.0% | 12% | 1% | 113 / 157 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.0% | -32.1% | 2026-11-20 | 1.28 | 1732 | 45% | +14.2% | -2.5% | 11% | 1% | 123 / 167 | 42.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +21.1% | -27.0% | 2026-11-20 | 1.30 | 1732 | 45% | +14.2% | -2.5% | 11% | 1% | 123 / 167 | 42.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +20.3% | -26.5% | 2026-11-25 | 1.28 | 1742 | 45% | +12.1% | -2.6% | 10% | 0% | 115 / 157 | 40.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +20.0% | -44.8% | 2009-03-20 | 1.07 | 1732 | 45% | +14.2% | -2.5% | 11% | 1% | 123 / 167 | 42.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +28.6% | -27.0% | 2026-11-20 | 1.44 | 1732 | 45% | +14.2% | -2.5% | 11% | 1% | 123 / 167 | 42.6 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.2% | -31.0% | 2026-11-23 | 1.21 | 1387 | 43% | +12.6% | -3.2% | 11% | 1% | 115 / 154 | 31.4 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.3% | -27.9% | 2026-11-20 | 1.22 | 1387 | 43% | +12.6% | -3.2% | 11% | 1% | 115 / 154 | 31.4 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.3% | -27.2% | 2026-11-23 | 1.21 | 1298 | 45% | +11.7% | -2.8% | 10% | 1% | 117 / 154 | 29.6 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +22.4% | -30.5% | 2026-11-20 | 1.28 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +21.8% | -28.2% | 2026-11-20 | 1.30 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -25.8% | 2026-11-20 | 1.33 | 1527 | 47% | +14.4% | -1.1% | 11% | 1% | 123 / 176 | 39.7 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.8% | -26.1% | 2026-11-20 | 1.32 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.7% | -27.6% | 2019-02-21 | 1.24 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.8% | -29.6% | 2008-10-27 | 1.24 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +21.3% | -51.6% | 2008-10-27 | 1.08 | 1503 | 48% | +15.7% | -1.0% | 12% | 2% | 151 / 189 | 41.9 | 75 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +25.8% | -36.5% | 2026-11-25 | 1.24 | 1399 | 36% | +8.0% | -2.8% | 7% | 0% | 49 / 90 | 18.5 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +24.7% | -34.3% | 2026-11-25 | 1.23 | 1399 | 36% | +8.0% | -2.8% | 7% | 0% | 49 / 90 | 18.5 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -31.7% | 2023-05-02 | 1.25 | 1217 | 38% | +8.7% | -2.4% | 7% | 0% | 68 / 98 | 17.5 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.9% | -36.4% | 2023-05-02 | 1.20 | 809 | 44% | +12.9% | -2.7% | 11% | 0% | 97 / 136 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.2% | -36.0% | 2023-05-02 | 1.21 | 809 | 44% | +12.9% | -2.7% | 11% | 0% | 97 / 136 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -34.5% | 2023-05-02 | 1.13 | 725 | 43% | +10.4% | -3.5% | 10% | 0% | 97 / 135 | 14.5 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -34.6% | 2023-05-24 | 1.18 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -33.6% | 2023-05-24 | 1.21 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.1% | -32.7% | 2023-05-02 | 1.20 | 676 | 46% | +15.5% | -1.9% | 12% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -33.4% | 2023-05-24 | 1.12 | 631 | 44% | +12.1% | -3.0% | 11% | 1% | 111 / 154 | 14.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -33.2% | 2023-05-24 | 1.20 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.6% | -32.9% | 2023-05-24 | 1.10 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.5% | -31.2% | 2009-07-10 | 1.14 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -51.8% | 2008-10-09 | 1.05 | 676 | 47% | +15.5% | -2.0% | 13% | 2% | 118 / 164 | 16.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.3% | -29.4% | 2026-11-20 | 1.33 | 934 | 48% | +17.1% | -1.4% | 13% | 1% | 109 / 155 | 21.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.4% | -28.9% | 2026-11-20 | 1.33 | 934 | 47% | +16.7% | -1.1% | 13% | 1% | 109 / 155 | 21.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.3% | -30.0% | 2023-05-24 | 1.43 | 934 | 48% | +17.1% | -1.4% | 13% | 1% | 109 / 155 | 21.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.5% | -29.0% | 2023-05-02 | 1.40 | 934 | 47% | +16.7% | -1.1% | 13% | 1% | 109 / 155 | 21.3 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.8% | -31.5% | 2023-05-02 | 1.28 | 815 | 46% | +16.5% | -2.3% | 13% | 2% | 123 / 167 | 20.0 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.8% | -30.1% | 2023-05-02 | 1.30 | 815 | 46% | +16.5% | -2.3% | 13% | 2% | 123 / 167 | 20.0 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -30.2% | 2023-05-02 | 1.26 | 817 | 45% | +13.4% | -2.6% | 11% | 1% | 111 / 153 | 18.4 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.3% | -39.4% | 2023-05-02 | 1.22 | 624 | 46% | +15.9% | -1.8% | 12% | 1% | 116 / 156 | 14.4 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -38.8% | 2023-05-02 | 1.20 | 624 | 46% | +15.9% | -1.8% | 12% | 1% | 116 / 156 | 14.4 | 31 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -35.8% | 2023-05-02 | 1.17 | 583 | 47% | +14.5% | -1.5% | 12% | 1% | 113 / 154 | 13.4 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +28.5% | -30.6% | 2026-11-20 | 1.32 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +27.4% | -29.6% | 2016-02-09 | 1.33 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -29.8% | 2023-03-10 | 1.32 | 703 | 48% | +17.2% | -0.6% | 13% | 2% | 123 / 174 | 18.1 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.6% | -26.7% | 2023-02-24 | 1.33 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -30.0% | 2019-02-20 | 1.23 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +24.8% | -30.6% | 2008-10-27 | 1.27 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +27.6% | -53.3% | 2008-10-27 | 1.16 | 686 | 50% | +19.6% | -0.1% | 14% | 2% | 152 / 193 | 19.6 | 31 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | drift | storm | +23.9% | -37.0% | 2026-11-25 | 1.13 | 1352 | 36% | +7.4% | -2.9% | 7% | 0% | 46 / 88 | 17.4 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | monthly EW | storm | +22.9% | -34.7% | 2026-11-25 | 1.12 | 1352 | 36% | +7.4% | -2.9% | 7% | 0% | 46 / 88 | 17.4 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -31.9% | 2026-11-25 | 1.13 | 1176 | 38% | +8.0% | -2.6% | 7% | 0% | 64 / 96 | 16.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.7% | -37.8% | 2023-05-02 | 1.16 | 776 | 44% | +13.1% | -2.6% | 11% | 0% | 97 / 136 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -37.7% | 2023-05-02 | 1.17 | 776 | 44% | +13.1% | -2.6% | 11% | 0% | 97 / 136 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -36.4% | 2023-05-02 | 1.07 | 695 | 43% | +10.5% | -3.3% | 10% | 0% | 97 / 135 | 13.9 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -36.4% | 2023-05-24 | 1.14 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -35.5% | 2023-05-24 | 1.17 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.8% | -35.8% | 2023-05-02 | 1.15 | 645 | 46% | +15.6% | -2.1% | 12% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -35.7% | 2023-05-24 | 1.08 | 600 | 44% | +12.3% | -3.0% | 11% | 1% | 112 / 154 | 13.7 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -35.2% | 2023-05-24 | 1.17 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.6% | -35.0% | 2023-05-24 | 1.07 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.5% | -31.0% | 2009-07-10 | 1.11 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.9% | -52.3% | 2008-10-09 | 1.02 | 645 | 46% | +15.6% | -2.3% | 13% | 2% | 118 / 164 | 15.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.5% | -31.0% | 2023-05-24 | 1.31 | 897 | 47% | +17.3% | -1.6% | 13% | 1% | 110 / 155 | 20.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.4% | -30.7% | 2023-05-02 | 1.29 | 897 | 47% | +16.9% | -1.2% | 13% | 1% | 110 / 155 | 20.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.5% | -33.3% | 2023-05-24 | 1.40 | 897 | 47% | +17.3% | -1.6% | 13% | 1% | 110 / 155 | 20.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.4% | -33.3% | 2023-05-02 | 1.36 | 897 | 47% | +16.9% | -1.2% | 13% | 1% | 110 / 155 | 20.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.1% | -32.3% | 2023-05-24 | 1.17 | 779 | 45% | +15.3% | -2.9% | 12% | 2% | 120 / 164 | 18.8 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.1% | -31.1% | 2023-05-24 | 1.18 | 779 | 45% | +15.3% | -2.9% | 12% | 2% | 120 / 164 | 18.8 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -31.3% | 2023-05-24 | 1.14 | 781 | 44% | +12.6% | -2.9% | 11% | 1% | 110 / 151 | 17.4 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.4% | -38.7% | 2023-05-02 | 1.10 | 594 | 46% | +14.4% | -2.0% | 11% | 1% | 114 / 154 | 13.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.0% | -38.2% | 2023-05-02 | 1.09 | 594 | 46% | +14.4% | -2.0% | 11% | 1% | 114 / 154 | 13.5 | 30 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -35.0% | 2023-05-02 | 1.06 | 555 | 48% | +13.8% | -1.5% | 11% | 1% | 112 / 152 | 12.6 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | drift | storm | +28.5% | -32.7% | 2016-02-09 | 1.27 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -31.9% | 2016-02-09 | 1.27 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -30.2% | 2023-02-24 | 1.25 | 668 | 48% | +16.9% | -0.6% | 12% | 2% | 123 / 172 | 17.0 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.6% | -27.8% | 2018-12-24 | 1.28 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -30.8% | 2019-02-13 | 1.20 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | trend half | +24.8% | -30.0% | 2008-10-27 | 1.23 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | none | +27.6% | -52.3% | 2008-10-27 | 1.13 | 655 | 49% | +19.0% | -0.4% | 14% | 2% | 151 / 189 | 18.3 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | drift | storm | +25.7% | -40.6% | 2026-11-20 | 1.23 | 1319 | 36% | +8.2% | -2.7% | 7% | 0% | 49 / 91 | 17.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | monthly EW | storm | +24.5% | -38.8% | 2026-11-20 | 1.22 | 1319 | 36% | +8.2% | -2.7% | 7% | 0% | 49 / 91 | 17.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -36.7% | 2026-11-20 | 1.24 | 1148 | 39% | +8.9% | -2.4% | 7% | 0% | 67 / 98 | 16.7 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.5% | -35.3% | 2023-05-02 | 1.22 | 753 | 44% | +13.6% | -2.5% | 11% | 0% | 97 / 139 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -34.1% | 2023-05-02 | 1.24 | 753 | 44% | +13.6% | -2.5% | 11% | 0% | 97 / 139 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -32.1% | 2023-05-02 | 1.15 | 676 | 43% | +11.1% | -3.1% | 10% | 0% | 99 / 137 | 13.8 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.8% | -34.7% | 2023-05-24 | 1.18 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -33.3% | 2023-05-24 | 1.21 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.3% | -33.0% | 2023-05-02 | 1.21 | 628 | 47% | +16.3% | -1.8% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.8% | -37.0% | 2023-05-25 | 1.10 | 585 | 45% | +12.7% | -2.8% | 11% | 1% | 112 / 156 | 13.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.6% | -32.8% | 2023-05-24 | 1.21 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.7% | -32.4% | 2023-02-22 | 1.11 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.4% | -31.3% | 2009-07-10 | 1.14 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.7% | -52.0% | 2008-10-09 | 1.04 | 628 | 47% | +16.3% | -1.9% | 13% | 2% | 119 / 166 | 15.4 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.2% | -29.4% | 2023-05-24 | 1.33 | 892 | 48% | +17.5% | -1.3% | 13% | 1% | 109 / 156 | 20.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.2% | -29.2% | 2023-05-02 | 1.32 | 892 | 48% | +17.1% | -1.1% | 13% | 1% | 109 / 156 | 20.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.1% | -30.3% | 2023-05-24 | 1.42 | 892 | 48% | +17.5% | -1.3% | 13% | 1% | 109 / 156 | 20.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.1% | -29.7% | 2023-05-02 | 1.39 | 892 | 48% | +17.1% | -1.1% | 13% | 1% | 109 / 156 | 20.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.4% | -32.5% | 2026-11-20 | 1.26 | 769 | 46% | +16.7% | -2.6% | 13% | 2% | 126 / 168 | 19.0 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.4% | -30.4% | 2023-05-24 | 1.28 | 769 | 46% | +16.7% | -2.6% | 13% | 2% | 126 / 168 | 19.0 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -34.2% | 2023-10-26 | 1.22 | 770 | 45% | +13.6% | -2.7% | 11% | 1% | 112 / 154 | 17.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -39.1% | 2023-05-02 | 1.18 | 586 | 46% | +15.9% | -1.8% | 11% | 1% | 116 / 156 | 13.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.8% | -38.2% | 2023-05-02 | 1.17 | 586 | 46% | +15.9% | -1.8% | 11% | 1% | 116 / 156 | 13.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.0% | 2023-05-02 | 1.13 | 546 | 48% | +14.8% | -0.9% | 11% | 1% | 117 / 155 | 12.7 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | drift | storm | +28.3% | -32.3% | 2026-11-20 | 1.31 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -30.6% | 2026-11-20 | 1.32 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -30.8% | 2023-03-20 | 1.30 | 663 | 48% | +16.9% | -0.7% | 12% | 2% | 123 / 174 | 17.1 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.4% | -28.2% | 2026-11-20 | 1.32 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -30.7% | 2019-02-20 | 1.22 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -31.8% | 2008-10-27 | 1.25 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | none | +27.0% | -54.8% | 2008-10-27 | 1.14 | 647 | 49% | +19.4% | -0.5% | 14% | 2% | 152 / 193 | 18.5 | 29 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +24.0% | -34.8% | 2026-11-25 | 1.15 | 1368 | 36% | +7.4% | -2.9% | 7% | 0% | 48 / 89 | 17.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +23.3% | -31.4% | 2026-11-25 | 1.16 | 1368 | 36% | +7.4% | -2.9% | 7% | 0% | 48 / 89 | 17.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -31.7% | 2023-05-02 | 1.18 | 1194 | 38% | +8.1% | -2.6% | 7% | 0% | 64 / 97 | 17.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.1% | -36.3% | 2023-05-02 | 1.20 | 792 | 44% | +13.2% | -2.9% | 11% | 0% | 96 / 136 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -36.0% | 2023-05-02 | 1.21 | 792 | 44% | +13.2% | -2.9% | 11% | 0% | 96 / 136 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -34.5% | 2023-05-02 | 1.12 | 715 | 43% | +10.4% | -3.5% | 10% | 0% | 97 / 134 | 14.1 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.8% | -34.6% | 2023-05-24 | 1.17 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -33.6% | 2023-05-24 | 1.20 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.3% | -32.7% | 2023-05-02 | 1.20 | 661 | 46% | +15.9% | -2.0% | 12% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -33.4% | 2023-05-24 | 1.13 | 621 | 44% | +12.1% | -3.0% | 11% | 1% | 112 / 153 | 14.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.7% | -33.2% | 2023-05-24 | 1.20 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.8% | -32.9% | 2023-05-24 | 1.10 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -33.0% | 2009-07-10 | 1.14 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.2% | -52.7% | 2008-10-09 | 1.05 | 661 | 46% | +15.9% | -2.6% | 13% | 2% | 118 / 163 | 15.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.6% | -29.2% | 2023-05-24 | 1.33 | 917 | 47% | +17.4% | -1.5% | 13% | 1% | 108 / 154 | 20.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.7% | -28.4% | 2023-05-02 | 1.32 | 917 | 48% | +17.0% | -1.1% | 13% | 1% | 108 / 154 | 20.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.9% | -30.0% | 2023-05-24 | 1.43 | 917 | 47% | +17.4% | -1.5% | 13% | 1% | 108 / 154 | 20.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.9% | -29.0% | 2023-05-02 | 1.40 | 917 | 48% | +17.0% | -1.1% | 13% | 1% | 108 / 154 | 20.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.6% | -31.5% | 2023-05-02 | 1.21 | 791 | 45% | +15.9% | -2.8% | 13% | 2% | 121 / 165 | 19.2 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.8% | -30.1% | 2023-05-02 | 1.24 | 791 | 45% | +15.9% | -2.8% | 13% | 2% | 121 / 165 | 19.2 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -30.2% | 2023-05-02 | 1.21 | 797 | 45% | +12.7% | -2.8% | 11% | 1% | 110 / 151 | 17.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.7% | -39.6% | 2023-05-02 | 1.13 | 608 | 46% | +14.8% | -1.8% | 11% | 1% | 116 / 154 | 13.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -39.1% | 2023-05-02 | 1.13 | 608 | 46% | +14.8% | -1.8% | 11% | 1% | 116 / 154 | 13.8 | 31 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -35.8% | 2023-05-02 | 1.09 | 568 | 48% | +13.4% | -1.0% | 11% | 1% | 114 / 152 | 12.9 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +28.2% | -33.8% | 2016-02-09 | 1.29 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +27.3% | -32.8% | 2016-02-09 | 1.31 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -31.1% | 2016-02-09 | 1.28 | 690 | 48% | +16.5% | -0.7% | 12% | 2% | 123 / 172 | 17.6 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -26.7% | 2023-02-24 | 1.31 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -30.3% | 2019-02-20 | 1.22 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +24.7% | -32.0% | 2008-10-27 | 1.25 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +27.3% | -55.1% | 2008-10-27 | 1.14 | 674 | 49% | +18.9% | -0.4% | 14% | 2% | 152 / 190 | 19.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | drift | storm | +24.9% | -34.7% | 2026-11-20 | 1.19 | 1374 | 36% | +7.6% | -3.0% | 7% | 0% | 49 / 89 | 18.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +23.8% | -32.2% | 2026-11-20 | 1.19 | 1374 | 36% | +7.6% | -3.0% | 7% | 0% | 49 / 89 | 18.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -31.6% | 2023-05-02 | 1.20 | 1200 | 38% | +8.3% | -2.6% | 7% | 0% | 66 / 97 | 17.2 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.7% | -36.6% | 2023-05-02 | 1.22 | 795 | 44% | +13.2% | -2.9% | 11% | 0% | 97 / 136 | 16.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.0% | -36.3% | 2023-05-02 | 1.23 | 795 | 44% | +13.2% | -2.9% | 11% | 0% | 97 / 136 | 16.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -34.4% | 2023-05-02 | 1.14 | 715 | 43% | +10.8% | -3.4% | 10% | 0% | 96 / 135 | 14.3 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.3% | -33.4% | 2023-05-24 | 1.20 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -32.2% | 2023-05-24 | 1.22 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.7% | -32.3% | 2023-05-02 | 1.21 | 667 | 46% | +15.7% | -1.9% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -31.5% | 2023-05-24 | 1.14 | 627 | 44% | +12.4% | -2.9% | 11% | 1% | 111 / 154 | 14.3 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.1% | -31.8% | 2023-05-24 | 1.22 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -31.5% | 2023-05-24 | 1.12 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -30.4% | 2009-07-10 | 1.17 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.1% | -50.2% | 2008-10-09 | 1.07 | 667 | 46% | +15.6% | -2.1% | 12% | 1% | 118 / 164 | 16.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.8% | -28.8% | 2026-11-20 | 1.34 | 925 | 47% | +17.2% | -1.5% | 13% | 1% | 108 / 155 | 21.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.9% | -28.4% | 2026-11-20 | 1.34 | 925 | 47% | +16.8% | -1.1% | 13% | 1% | 108 / 155 | 21.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.8% | -28.8% | 2026-11-20 | 1.43 | 925 | 47% | +17.2% | -1.5% | 13% | 1% | 108 / 155 | 21.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.9% | -29.0% | 2010-06-07 | 1.40 | 925 | 47% | +16.8% | -1.1% | 13% | 1% | 108 / 155 | 21.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.9% | -31.1% | 2023-05-24 | 1.23 | 798 | 45% | +15.6% | -2.6% | 13% | 2% | 120 / 165 | 19.5 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.0% | -29.6% | 2023-05-02 | 1.25 | 798 | 45% | +15.6% | -2.6% | 13% | 2% | 120 / 165 | 19.5 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -29.4% | 2023-05-02 | 1.21 | 802 | 45% | +13.0% | -2.6% | 11% | 1% | 110 / 153 | 18.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.3% | -39.4% | 2023-05-02 | 1.21 | 613 | 45% | +15.3% | -2.2% | 12% | 1% | 112 / 155 | 14.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -38.9% | 2023-05-02 | 1.21 | 613 | 45% | +15.3% | -2.2% | 12% | 1% | 112 / 155 | 14.0 | 31 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -35.7% | 2023-05-02 | 1.18 | 573 | 47% | +14.0% | -1.8% | 12% | 1% | 112 / 154 | 13.2 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | drift | storm | +27.2% | -30.6% | 2026-11-20 | 1.26 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +26.0% | -29.6% | 2016-02-09 | 1.26 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.6% | 2023-03-13 | 1.24 | 690 | 48% | +16.8% | -0.7% | 13% | 2% | 123 / 175 | 17.8 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -27.7% | 2018-12-24 | 1.27 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.7% | -30.6% | 2019-02-20 | 1.18 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -30.9% | 2008-10-27 | 1.21 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +26.3% | -53.5% | 2008-10-27 | 1.11 | 679 | 49% | +18.6% | -0.5% | 14% | 2% | 151 / 190 | 19.1 | 31 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +25.0% | -35.5% | 2026-11-25 | 1.21 | 1275 | 36% | +7.3% | -2.9% | 7% | 0% | 51 / 91 | 16.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +23.9% | -33.1% | 2026-11-25 | 1.20 | 1275 | 36% | +7.3% | -2.9% | 7% | 0% | 51 / 91 | 16.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -29.8% | 2026-11-25 | 1.19 | 1116 | 38% | +7.8% | -2.6% | 7% | 0% | 68 / 97 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.7% | -29.3% | 2023-02-21 | 1.21 | 732 | 42% | +11.9% | -3.2% | 10% | 0% | 96 / 137 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.2% | -28.6% | 2023-02-21 | 1.23 | 732 | 42% | +11.9% | -3.2% | 10% | 0% | 96 / 137 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -29.6% | 2018-12-24 | 1.12 | 657 | 41% | +9.5% | -3.9% | 9% | 0% | 94 / 134 | 13.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.5% | -28.9% | 2023-02-21 | 1.22 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -28.1% | 2023-02-21 | 1.26 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.4% | -26.8% | 2023-02-22 | 1.27 | 610 | 47% | +15.2% | -1.9% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -33.4% | 2019-01-03 | 1.10 | 569 | 44% | +11.1% | -3.4% | 11% | 0% | 109 / 152 | 12.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.3% | -28.1% | 2023-02-21 | 1.25 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -32.2% | 2019-02-22 | 1.14 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.2% | -30.4% | 2008-10-09 | 1.18 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.9% | -52.7% | 2008-10-09 | 1.08 | 610 | 47% | +15.2% | -1.8% | 12% | 1% | 118 / 164 | 14.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.1% | -26.7% | 2023-02-21 | 1.36 | 864 | 47% | +16.8% | -1.7% | 13% | 1% | 105 / 152 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.4% | -27.4% | 2025-04-07 | 1.37 | 864 | 47% | +16.4% | -1.6% | 13% | 1% | 105 / 152 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.3% | -27.5% | 2023-02-21 | 1.46 | 864 | 47% | +16.8% | -1.7% | 13% | 1% | 105 / 152 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.4% | -27.4% | 2025-04-07 | 1.43 | 864 | 47% | +16.4% | -1.6% | 13% | 1% | 105 / 152 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.1% | -27.8% | 2026-11-20 | 1.29 | 745 | 47% | +16.2% | -2.0% | 12% | 1% | 126 / 168 | 18.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.2% | -25.8% | 2023-02-21 | 1.33 | 745 | 47% | +16.2% | -2.0% | 12% | 1% | 126 / 168 | 18.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -26.9% | 2018-11-20 | 1.25 | 755 | 45% | +12.3% | -2.6% | 11% | 1% | 112 / 152 | 17.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -30.7% | 2026-12-14 | 1.18 | 561 | 47% | +14.5% | -1.5% | 10% | 1% | 117 / 156 | 12.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.8% | -29.8% | 2023-05-02 | 1.17 | 561 | 47% | +14.5% | -1.5% | 10% | 1% | 117 / 156 | 12.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -32.7% | 2016-05-23 | 1.07 | 525 | 48% | +12.9% | -0.7% | 10% | 1% | 117 / 153 | 12.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +28.7% | -28.6% | 2026-11-20 | 1.33 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -28.0% | 2016-02-09 | 1.35 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -27.1% | 2018-11-20 | 1.30 | 643 | 48% | +15.9% | -0.4% | 12% | 1% | 123 / 173 | 16.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -25.1% | 2018-12-24 | 1.35 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -30.7% | 2019-02-13 | 1.24 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +24.9% | -32.4% | 2008-10-27 | 1.27 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +27.8% | -56.0% | 2008-10-27 | 1.15 | 624 | 50% | +19.3% | +0.0% | 14% | 2% | 153 / 194 | 17.9 | 29 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +23.4% | -33.6% | 2026-11-25 | 1.16 | 1394 | 36% | +7.2% | -2.8% | 7% | 0% | 54 / 93 | 18.9 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +22.7% | -30.2% | 2026-11-25 | 1.16 | 1394 | 36% | +7.2% | -2.8% | 7% | 0% | 54 / 93 | 18.9 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -26.8% | 2023-02-21 | 1.15 | 1236 | 38% | +7.6% | -2.5% | 7% | 0% | 69 / 99 | 18.1 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.4% | -30.7% | 2011-10-03 | 1.17 | 807 | 42% | +11.6% | -3.1% | 10% | 0% | 98 / 138 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -30.3% | 2011-10-03 | 1.20 | 807 | 42% | +11.6% | -3.1% | 10% | 0% | 98 / 138 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.3% | -29.2% | 2011-10-07 | 1.10 | 731 | 41% | +9.3% | -3.9% | 9% | 0% | 96 / 135 | 14.6 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.0% | -28.9% | 2023-02-21 | 1.18 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.8% | -28.1% | 2023-02-21 | 1.22 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.9% | -26.8% | 2023-02-22 | 1.22 | 670 | 47% | +14.8% | -1.8% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -28.3% | 2011-10-07 | 1.10 | 630 | 45% | +11.1% | -2.9% | 10% | 0% | 110 / 155 | 14.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.1% | -28.1% | 2023-02-21 | 1.21 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.1% | -30.5% | 2019-02-21 | 1.10 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.9% | -30.7% | 2008-10-09 | 1.13 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.3% | -53.1% | 2008-10-09 | 1.04 | 670 | 47% | +15.0% | -1.6% | 12% | 1% | 118 / 166 | 16.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.1% | -28.2% | 2011-10-03 | 1.33 | 925 | 47% | +16.5% | -1.7% | 13% | 1% | 108 / 155 | 21.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.2% | -26.2% | 2025-04-07 | 1.33 | 925 | 47% | +16.1% | -1.7% | 13% | 1% | 108 / 155 | 21.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.5% | -28.3% | 2023-10-26 | 1.43 | 925 | 47% | +16.5% | -1.7% | 13% | 1% | 108 / 155 | 21.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.3% | -29.9% | 2010-07-02 | 1.40 | 925 | 47% | +16.1% | -1.7% | 13% | 1% | 108 / 155 | 21.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.0% | -26.8% | 2023-02-21 | 1.23 | 811 | 47% | +15.3% | -2.0% | 12% | 1% | 127 / 170 | 20.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.3% | -25.8% | 2023-02-21 | 1.26 | 811 | 47% | +15.3% | -2.0% | 12% | 1% | 127 / 170 | 20.5 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -25.9% | 2011-10-03 | 1.20 | 822 | 46% | +12.0% | -2.2% | 11% | 0% | 113 / 156 | 19.0 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -30.7% | 2026-12-14 | 1.14 | 625 | 46% | +13.3% | -1.8% | 10% | 1% | 116 / 156 | 14.3 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.6% | -29.1% | 2023-05-02 | 1.13 | 625 | 46% | +13.3% | -1.8% | 10% | 1% | 116 / 156 | 14.3 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -30.8% | 2016-05-05 | 1.07 | 587 | 47% | +11.7% | -1.5% | 10% | 1% | 116 / 153 | 13.3 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +27.2% | -27.1% | 2026-11-20 | 1.29 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +26.6% | -25.4% | 2016-02-09 | 1.32 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -27.1% | 2018-11-20 | 1.24 | 709 | 48% | +15.5% | -0.4% | 12% | 1% | 123 / 179 | 18.7 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.7% | -26.2% | 2018-12-24 | 1.32 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -30.8% | 2019-02-13 | 1.21 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +23.8% | -32.1% | 2008-10-27 | 1.24 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +26.5% | -55.5% | 2008-10-27 | 1.12 | 691 | 50% | +19.0% | -0.0% | 14% | 2% | 153 / 198 | 20.2 | 31 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +35.8% | +26.3% | +29.3% | +26.3% | +30.0% | +20.4% | +36.0% | +30.6% | +23.5% |
| 2010 | +31.4% | +42.8% | +45.1% | +42.8% | +42.1% | +44.3% | +44.5% | +46.5% | +12.8% |
| 2011 | -16.0% | -9.0% | -12.3% | -9.0% | -8.7% | -10.9% | -10.2% | -10.3% | -0.0% |
| 2012 | +28.9% | +24.6% | +24.8% | +24.6% | +21.1% | +36.7% | +21.7% | +18.0% | +13.4% |
| 2013 | +43.9% | +59.0% | +60.1% | +59.0% | +60.0% | +56.7% | +53.6% | +50.9% | +29.6% |
| 2014 | +19.1% | +29.1% | +24.0% | +29.1% | +27.6% | +27.5% | +30.1% | +22.2% | +11.4% |
| 2015 | +12.2% | +10.0% | +11.6% | +10.0% | +8.4% | +13.4% | +9.4% | +11.5% | -0.7% |
| 2016 | +1.5% | +9.0% | +8.8% | +9.0% | +8.9% | +9.0% | +5.8% | +1.8% | +9.5% |
| 2017 | +66.4% | +80.1% | +81.6% | +80.1% | +79.6% | +80.4% | +67.3% | +64.0% | +19.4% |
| 2018 | -5.9% | +2.8% | +3.3% | +3.2% | +3.3% | +3.8% | +7.5% | +10.9% | -6.2% |
| 2019 | +40.2% | +44.8% | +43.7% | +40.1% | +43.8% | +44.0% | +31.1% | +31.1% | +28.9% |
| 2020 | +92.0% | +111.0% | +114.9% | +122.4% | +120.6% | +118.4% | +102.8% | +78.3% | +16.3% |
| 2021 | +33.3% | +32.7% | +26.4% | +32.2% | +30.2% | +27.9% | +54.1% | +57.3% | +26.9% |
| 2022 | -15.8% | -18.4% | -17.8% | -18.6% | -18.4% | -16.5% | -17.0% | -17.0% | -19.4% |
| 2023 | +17.0% | +14.2% | +12.7% | +13.2% | +13.2% | +16.6% | +22.7% | +22.7% | +24.2% |
| 2024 | +33.2% | +37.8% | +40.3% | +39.3% | +39.8% | +37.1% | +45.0% | +44.3% | +23.3% |
| 2025 | +34.8% | +18.9% | +21.0% | +13.4% | +17.2% | +19.2% | +16.0% | +22.2% | +16.4% |
| 2026 | +2.0% | +9.9% | +11.2% | +15.8% | +14.8% | +12.5% | +18.8% | +19.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.2% | -4.2% | -4.2% | -4.5% | -4.2% | -4.2% | -5.1% | -4.8% | -38.5% |
| 2009 | +34.1% | +40.3% | +55.9% | +40.3% | +59.3% | +30.6% | +41.2% | +27.9% | +23.5% |
| 2010 | +34.8% | +46.4% | +44.6% | +46.4% | +41.5% | +50.2% | +46.0% | +46.0% | +12.8% |
| 2011 | -10.8% | +6.3% | -1.8% | +6.3% | +5.0% | +7.1% | +6.6% | -0.1% | -0.0% |
| 2012 | +31.1% | +20.6% | +21.7% | +20.6% | +21.7% | +23.5% | +14.7% | +15.9% | +13.4% |
| 2013 | +47.4% | +57.4% | +51.6% | +57.4% | +59.2% | +52.9% | +56.3% | +59.6% | +29.6% |
| 2014 | +20.8% | +19.8% | +20.7% | +19.8% | +21.0% | +18.7% | +17.1% | +19.2% | +11.4% |
| 2015 | +16.5% | +17.3% | +16.5% | +16.2% | +13.9% | +17.5% | +18.6% | +17.3% | -0.7% |
| 2016 | -0.4% | +4.2% | +4.3% | +5.1% | -0.6% | +3.9% | -1.4% | +3.8% | +9.5% |
| 2017 | +63.7% | +77.3% | +76.3% | +77.9% | +77.1% | +75.4% | +66.4% | +62.4% | +19.4% |
| 2018 | -1.9% | +6.4% | +5.2% | +5.9% | +7.2% | +5.5% | +14.4% | +13.7% | -6.2% |
| 2019 | +41.1% | +46.1% | +45.6% | +47.5% | +44.7% | +46.9% | +40.8% | +38.6% | +28.9% |
| 2020 | +84.0% | +113.8% | +101.6% | +117.0% | +104.0% | +101.8% | +118.8% | +103.9% | +16.3% |
| 2021 | +26.5% | +26.3% | +22.2% | +26.1% | +24.4% | +23.1% | +35.5% | +34.6% | +26.9% |
| 2022 | -15.6% | -17.6% | -17.4% | -17.9% | -17.6% | -16.8% | -16.1% | -16.1% | -19.4% |
| 2023 | +20.3% | +34.2% | +37.6% | +29.9% | +33.4% | +33.4% | +40.8% | +41.6% | +24.2% |
| 2024 | +40.5% | +52.4% | +56.0% | +52.8% | +52.1% | +50.1% | +53.0% | +50.1% | +23.3% |
| 2025 | +34.0% | +27.5% | +30.9% | +21.9% | +28.8% | +24.2% | +29.0% | +31.6% | +16.4% |
| 2026 | +0.1% | +6.6% | +8.9% | +9.9% | +7.9% | +5.4% | +12.0% | +12.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +37.3% | +27.5% | +30.0% | +27.5% | +30.8% | +21.7% | +37.0% | +31.2% | +23.5% |
| 2010 | +31.3% | +45.6% | +47.2% | +45.6% | +44.4% | +47.5% | +46.9% | +48.8% | +12.8% |
| 2011 | -16.1% | -9.2% | -12.9% | -9.2% | -8.8% | -11.0% | -10.4% | -11.1% | -0.0% |
| 2012 | +28.5% | +25.4% | +25.7% | +25.4% | +22.0% | +36.5% | +21.5% | +17.6% | +13.4% |
| 2013 | +49.1% | +66.9% | +69.0% | +66.9% | +68.7% | +64.6% | +59.7% | +56.5% | +29.6% |
| 2014 | +22.1% | +36.6% | +30.1% | +36.6% | +33.7% | +34.3% | +37.6% | +27.7% | +11.4% |
| 2015 | +11.4% | +8.7% | +10.7% | +8.7% | +6.9% | +12.5% | +7.3% | +10.2% | -0.7% |
| 2016 | +0.9% | +8.7% | +8.6% | +8.7% | +8.5% | +8.7% | +5.6% | +1.5% | +9.5% |
| 2017 | +70.0% | +81.1% | +82.6% | +81.1% | +81.0% | +81.4% | +68.2% | +65.2% | +19.4% |
| 2018 | -6.1% | +3.8% | +4.4% | +4.4% | +4.3% | +4.7% | +8.2% | +10.9% | -6.2% |
| 2019 | +39.9% | +43.0% | +42.0% | +38.0% | +41.8% | +42.0% | +30.6% | +30.1% | +28.9% |
| 2020 | +95.9% | +116.1% | +120.9% | +128.2% | +127.6% | +125.4% | +108.5% | +84.1% | +16.3% |
| 2021 | +33.1% | +31.2% | +24.9% | +29.3% | +28.4% | +26.5% | +50.6% | +54.1% | +26.9% |
| 2022 | -16.0% | -19.0% | -18.4% | -19.1% | -19.0% | -17.0% | -17.4% | -17.4% | -19.4% |
| 2023 | +16.2% | +12.9% | +11.5% | +12.3% | +12.0% | +15.1% | +22.3% | +22.4% | +24.2% |
| 2024 | +34.2% | +37.6% | +40.0% | +39.1% | +39.3% | +36.9% | +42.8% | +41.7% | +23.3% |
| 2025 | +37.4% | +15.0% | +16.9% | +9.2% | +13.4% | +15.3% | +12.3% | +18.4% | +16.4% |
| 2026 | +7.3% | +9.0% | +10.9% | +16.0% | +14.6% | +11.7% | +18.1% | +19.3% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +30.5% | +39.8% | +114.3% | +16.5% | +60.2% |  | +52.3% |
| G15.Q75.G67 | daily | monthly EW | storm | +29.4% | +39.3% | +113.3% | +17.0% | +56.4% |  | +51.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +28.5% | +39.5% | +134.6% | +13.6% | +55.5% |  | +54.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.4% | +39.9% | +130.6% | +13.6% | +51.1% |  | +52.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +30.8% | +46.9% | +134.0% | +16.4% | +58.9% |  | +57.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +29.6% | +47.2% | +130.4% | +17.2% | +54.7% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +26.3% | +44.7% | +127.8% | +21.4% | +51.8% |  | +54.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +30.2% | +46.7% | +115.8% | +18.1% | +50.2% |  | +52.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +30.2% | +48.8% | +116.9% | +18.8% | +51.2% |  | +53.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +28.6% | +56.1% | +107.6% | +27.0% | +44.5% |  | +52.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +28.2% | +49.3% | +118.4% | +23.3% | +48.5% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +28.1% | +49.7% | +131.8% | +21.4% | +58.1% |  | +57.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +28.1% | +46.6% | +130.9% | +21.4% | +56.5% |  | +56.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +29.0% | +50.8% | +130.7% | +19.0% | +55.0% |  | +56.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.4% | +33.3% | +99.3% | +16.4% | +42.9% |  | +44.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.2% | +20.5% | +71.9% | +15.6% | +31.6% |  | +33.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +40.1% | +36.2% | +109.9% | +17.8% | +47.8% |  | +50.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +53.5% | +53.5% | +155.2% | +21.4% | +65.3% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +23.3% | +26.5% | +85.8% | +14.1% | +35.7% |  | +37.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +24.5% | +29.9% | +101.6% | +19.6% | +33.7% |  | +41.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +37.0% | +26.5% | +83.1% | +14.4% | +35.7% |  | +39.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +29.6% | +27.8% | +106.6% | +21.0% | +45.2% |  | +46.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +65.5% | +80.2% | +219.7% | +14.0% | +86.6% |  | +93.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +40.6% | +60.2% | +142.7% | +16.5% | +65.0% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +34.8% | +59.2% | +142.6% | +16.3% | +59.7% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +29.6% | +48.0% | +104.1% | +17.2% | +54.9% |  | +50.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +29.6% | +53.2% | +120.0% | +17.2% | +58.0% |  | +55.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +29.6% | +68.9% | +149.9% | +17.2% | +75.6% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +29.6% | +58.4% | +136.6% | +17.2% | +61.4% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +29.6% | +74.5% | +168.1% | +17.2% | +79.2% |  | +73.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +29.6% | +74.3% | +165.9% | +17.2% | +80.7% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +29.6% | +56.3% | +128.4% | +17.2% | +58.7% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +29.6% | +74.1% | +164.9% | +17.2% | +77.0% |  | +72.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +29.6% | +80.0% | +184.1% | +17.2% | +82.5% |  | +78.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +29.6% | +80.0% | +184.1% | +17.2% | +84.5% |  | +79.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +41.7% | +47.2% | +130.4% | +17.0% | +54.7% |  | +58.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +41.7% | +80.2% | +219.7% | +17.0% | +86.6% |  | +89.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +29.6% | +80.2% | +219.7% | +17.2% | +86.6% |  | +86.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +65.5% | +47.2% | +130.4% | +14.0% | +54.7% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +65.5% | +47.2% | +130.4% | +34.4% | +54.7% |  | +66.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.3% | +47.2% | +130.4% | +11.2% | +54.7% |  | +53.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +65.5% | +47.2% | +130.4% | +14.0% | +54.7% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +65.5% | +47.2% | +130.4% | +33.1% | +54.7% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +58.3% | +47.2% | +130.4% | +19.5% | +54.7% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +58.3% | +80.2% | +219.7% | +19.5% | +86.6% |  | +92.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +58.3% | +80.2% | +219.7% | +40.2% | +86.6% |  | +97.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +29.3% | +80.2% | +219.7% | +18.1% | +86.6% |  | +86.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +58.3% | +80.2% | +219.7% | +19.5% | +86.6% |  | +92.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +58.3% | +80.2% | +219.7% | +39.1% | +86.6% |  | +96.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +54.6% | +58.5% | +189.1% | +38.9% | +86.6% |  | +85.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +54.3% | +68.9% | +216.2% | +39.1% | +86.6% |  | +93.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +55.5% | +76.9% | +219.8% | +39.1% | +86.6% |  | +95.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +56.8% | +79.1% | +219.7% | +39.1% | +86.6% |  | +96.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +31.3% | +42.1% | +128.2% | +15.5% | +61.7% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +30.5% | +42.1% | +125.0% | +16.5% | +58.0% |  | +54.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +54.6% | +47.4% | +149.6% | +20.2% | +68.1% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +61.9% | +71.2% | +209.5% | +29.1% | +91.0% |  | +92.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.9% | +33.6% | +125.2% | +13.5% | +65.8% |  | +54.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.1% | +33.3% | +123.5% | +14.0% | +63.1% |  | +52.8% |
| G15.Q75.G67 | month-end | drift | storm | +27.9% | +48.2% | +120.1% | +19.5% | +61.7% |  | +55.5% |
| G15.Q75.G67 | month-end | monthly EW | storm | +27.9% | +48.1% | +115.3% | +20.3% | +58.9% |  | +54.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +26.9% | +32.9% | +87.0% | +19.4% | +45.8% |  | +42.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +25.8% | +19.0% | +62.0% | +18.6% | +33.4% |  | +31.8% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +36.5% | +35.7% | +100.1% | +22.3% | +51.0% |  | +49.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +47.6% | +54.2% | +145.8% | +24.7% | +70.3% |  | +68.5% |
| Db8x4.Q75x50.Dn30x5 | daily | drift | storm | +25.9% | +49.3% | +169.5% | +24.1% | +72.7% |  | +68.3% |
| Db8x4.Q75x50.Dn30x5 | daily | monthly EW | storm | +26.3% | +50.8% | +168.3% | +25.5% | +66.5% |  | +67.5% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +15.9% | +54.2% | +167.4% | +17.2% | +40.6% |  | +59.0% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +15.2% | +55.6% | +162.6% | +16.9% | +41.0% |  | +58.3% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +18.7% | +52.1% | +157.0% | +13.6% | +52.7% |  | +58.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +17.6% | +53.8% | +152.1% | +14.9% | +52.5% |  | +58.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.6% | +51.4% | +148.5% | +19.5% | +49.5% |  | +56.5% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.1% | +38.5% | +117.8% | +13.0% | +37.9% |  | +45.1% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.6% | +24.5% | +87.5% | +11.2% | +24.2% |  | +33.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +27.0% | +42.1% | +129.1% | +11.2% | +41.5% |  | +50.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +35.2% | +61.7% | +178.3% | +15.2% | +60.5% |  | +70.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +24.7% | +47.8% | +173.4% | +17.4% | +70.9% |  | +66.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +23.9% | +49.1% | +168.6% | +19.2% | +67.2% |  | +65.6% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.0% | +53.5% | +181.2% | +5.0% | +59.9% |  | +65.5% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.3% | +55.0% | +179.7% | +5.2% | +53.4% |  | +64.3% |
| Db8x4.Q75x50.Dn30x5 | month-end | drift | storm | +31.3% | +54.5% | +159.3% | +34.0% | +70.8% |  | +70.0% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm | +31.2% | +55.7% | +151.0% | +35.0% | +65.7% |  | +67.7% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +32.4% | +38.7% | +112.3% | +33.0% | +50.4% |  | +53.4% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +33.5% | +23.4% | +78.9% | +30.8% | +36.1% |  | +40.6% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +42.5% | +42.2% | +126.7% | +31.7% | +55.3% |  | +59.7% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | none | +51.5% | +63.4% | +185.2% | +35.2% | +76.5% |  | +82.3% |
| Db8x4.Q75x50.Dn30x3 | daily | drift | storm | +25.9% | +50.1% | +152.9% | +26.6% | +72.8% |  | +65.7% |
| Db8x4.Q75x50.Dn30x3 | daily | monthly EW | storm | +26.5% | +51.9% | +151.8% | +28.3% | +66.0% |  | +64.9% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | drift | storm | +14.7% | +54.6% | +174.5% | +14.9% | +41.4% |  | +60.0% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | monthly EW | storm | +14.3% | +55.9% | +169.6% | +14.6% | +42.1% |  | +59.3% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | drift | storm | +20.7% | +51.2% | +165.8% | +12.3% | +54.2% |  | +60.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm | +20.1% | +52.9% | +160.2% | +13.5% | +54.4% |  | +60.2% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +50.1% | +156.2% | +16.8% | +52.1% |  | +57.2% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.1% | +37.6% | +124.7% | +11.4% | +39.4% |  | +46.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.0% | +23.5% | +93.4% | +9.3% | +25.5% |  | +34.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | trend half | +30.3% | +41.1% | +136.9% | +5.1% | +43.2% |  | +51.3% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | none | +38.4% | +60.7% | +188.5% | +8.8% | +62.5% |  | +71.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | drift | storm | +27.2% | +49.0% | +154.0% | +17.7% | +73.1% |  | +64.2% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | monthly EW | storm | +26.9% | +50.2% | +149.8% | +19.5% | +69.5% |  | +63.2% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.9% | +43.6% | +155.8% | +7.5% | +64.9% |  | +60.1% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.4% | +45.3% | +153.8% | +7.9% | +58.2% |  | +58.9% |
| Db8x4.Q75x50.Dn30x3 | month-end | drift | storm | +44.6% | +55.3% | +149.8% | +37.9% | +74.4% |  | +72.4% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm | +45.1% | +56.4% | +138.9% | +38.5% | +69.6% |  | +69.7% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend half | +45.4% | +38.2% | +106.6% | +35.6% | +53.5% |  | +55.9% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend out | +45.8% | +21.8% | +78.0% | +32.6% | +38.5% |  | +43.3% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | trend half | +57.5% | +42.1% | +119.9% | +31.7% | +58.6% |  | +61.9% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | none | +69.6% | +65.0% | +169.6% | +35.4% | +80.8% |  | +84.1% |
| Db8x4.Q75x50.Dn25x5 | daily | drift | storm | +25.9% | +46.7% | +178.2% | +22.3% | +70.6% |  | +68.7% |
| Db8x4.Q75x50.Dn25x5 | daily | monthly EW | storm | +26.3% | +48.4% | +176.2% | +23.8% | +63.3% |  | +67.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | drift | storm | +15.9% | +50.8% | +182.0% | +16.8% | +41.7% |  | +61.4% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | monthly EW | storm | +15.2% | +52.3% | +177.3% | +16.2% | +41.6% |  | +60.5% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | drift | storm | +18.7% | +46.9% | +172.0% | +12.9% | +53.5% |  | +60.8% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm | +17.6% | +49.0% | +166.7% | +13.9% | +52.5% |  | +59.9% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.6% | +46.8% | +162.0% | +17.5% | +50.6% |  | +58.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.1% | +33.8% | +126.9% | +12.8% | +38.5% |  | +46.0% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.6% | +19.9% | +92.3% | +11.7% | +25.3% |  | +33.5% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | trend half | +27.0% | +37.3% | +137.4% | +8.9% | +42.1% |  | +50.5% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | none | +35.2% | +56.7% | +191.1% | +10.5% | +60.4% |  | +70.8% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | drift | storm | +24.7% | +44.8% | +178.9% | +15.3% | +68.7% |  | +66.5% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | monthly EW | storm | +23.9% | +46.2% | +174.4% | +16.9% | +64.5% |  | +65.2% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.0% | +49.6% | +179.5% | +1.9% | +55.5% |  | +62.9% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.3% | +51.3% | +178.9% | +2.1% | +47.8% |  | +61.7% |
| Db8x4.Q75x50.Dn25x5 | month-end | drift | storm | +31.3% | +55.7% | +163.3% | +30.8% | +68.2% |  | +69.8% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm | +31.2% | +57.4% | +155.9% | +30.6% | +62.7% |  | +67.6% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend half | +32.4% | +40.2% | +113.8% | +29.3% | +49.0% |  | +52.9% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend out | +33.5% | +24.6% | +78.0% | +27.9% | +36.0% |  | +40.0% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | trend half | +42.5% | +43.7% | +127.2% | +27.3% | +53.6% |  | +58.8% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | none | +51.5% | +65.1% | +188.0% | +28.4% | +72.8% |  | +81.2% |
| Db8x2.Q75x50.Dn30x5 | daily | drift | storm | +22.6% | +48.4% | +156.0% | +23.2% | +69.8% |  | +64.0% |
| Db8x2.Q75x50.Dn30x5 | daily | monthly EW | storm | +22.9% | +50.0% | +154.8% | +24.7% | +64.1% |  | +63.3% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +15.1% | +53.8% | +182.3% | +15.4% | +36.0% |  | +60.5% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +14.5% | +55.3% | +177.3% | +15.3% | +36.4% |  | +59.8% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +22.2% | +50.9% | +171.4% | +12.7% | +50.6% |  | +61.6% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +21.5% | +52.8% | +165.3% | +14.0% | +49.9% |  | +60.7% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.0% | +50.6% | +161.4% | +18.6% | +46.7% |  | +58.1% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.8% | +37.6% | +128.7% | +12.1% | +35.6% |  | +47.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.1% | +23.7% | +96.5% | +10.2% | +22.3% |  | +34.9% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +31.2% | +41.2% | +140.6% | +10.3% | +39.2% |  | +52.5% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +40.0% | +60.7% | +193.0% | +14.3% | +57.8% |  | +73.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +28.7% | +47.5% | +157.7% | +17.3% | +69.6% |  | +64.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +28.4% | +48.9% | +152.5% | +19.1% | +66.2% |  | +63.0% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.6% | +51.7% | +166.8% | +5.7% | +60.0% |  | +61.8% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +24.4% | +53.2% | +165.7% | +5.9% | +54.2% |  | +60.7% |
| Db8x2.Q75x50.Dn30x5 | month-end | drift | storm | +48.5% | +53.3% | +152.0% | +33.2% | +72.1% |  | +71.8% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm | +48.9% | +54.4% | +141.3% | +34.4% | +66.9% |  | +69.2% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +49.3% | +37.6% | +108.4% | +32.0% | +51.5% |  | +55.8% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +49.6% | +22.4% | +79.4% | +29.5% | +37.1% |  | +43.6% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +61.6% | +41.1% | +121.8% | +30.7% | +56.4% |  | +62.3% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | none | +74.1% | +62.1% | +172.3% | +34.5% | +77.8% |  | +84.1% |
| Db8x4.Q75x33.Dn30x5 | daily | drift | storm | +19.8% | +52.5% | +151.6% | +24.1% | +68.4% |  | +63.3% |
| Db8x4.Q75x33.Dn30x5 | daily | monthly EW | storm | +20.3% | +54.0% | +150.1% | +25.2% | +64.4% |  | +62.8% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | drift | storm | +11.8% | +53.3% | +180.5% | +19.2% | +40.2% |  | +61.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +11.3% | +55.2% | +175.7% | +19.2% | +40.4% |  | +60.3% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | drift | storm | +13.4% | +51.1% | +171.2% | +15.8% | +52.9% |  | +60.9% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +12.5% | +53.2% | +165.0% | +17.3% | +52.5% |  | +60.1% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.7% | +50.8% | +159.5% | +22.3% | +49.5% |  | +58.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.1% | +37.8% | +126.0% | +15.1% | +37.9% |  | +46.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.8% | +23.7% | +92.0% | +12.9% | +24.2% |  | +33.3% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +21.6% | +41.4% | +137.5% | +13.3% | +41.5% |  | +51.1% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +29.3% | +61.0% | +191.6% | +17.6% | +60.6% |  | +72.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +17.6% | +51.5% | +158.2% | +17.9% | +69.5% |  | +62.9% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +16.9% | +52.7% | +152.8% | +19.7% | +66.8% |  | +61.8% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.8% | +52.8% | +166.8% | +7.2% | +60.4% |  | +62.0% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.3% | +54.2% | +165.8% | +7.4% | +57.4% |  | +61.6% |
| Db8x4.Q75x33.Dn30x5 | month-end | drift | storm | +22.7% | +56.8% | +152.5% | +33.4% | +70.1% |  | +67.1% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm | +22.7% | +57.5% | +141.0% | +34.2% | +65.6% |  | +64.2% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend half | +24.0% | +40.0% | +106.7% | +32.3% | +50.5% |  | +50.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend out | +25.3% | +24.2% | +76.6% | +30.2% | +36.4% |  | +38.5% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | trend half | +33.4% | +43.8% | +118.8% | +31.0% | +55.4% |  | +56.5% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | none | +41.7% | +66.0% | +168.9% | +34.4% | +76.3% |  | +77.5% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +32.6% | +45.3% | +172.4% | +27.4% | +71.2% |  | +69.8% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +33.2% | +45.8% | +167.9% | +27.2% | +64.0% |  | +67.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +24.2% | +39.9% | +158.7% | +24.0% | +38.8% |  | +57.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +23.6% | +39.4% | +152.3% | +22.0% | +39.2% |  | +55.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +27.4% | +38.8% | +152.5% | +23.3% | +49.8% |  | +58.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +26.4% | +39.0% | +148.9% | +23.6% | +49.0% |  | +57.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +25.2% | +37.9% | +143.1% | +28.0% | +48.1% |  | +56.5% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.7% | +25.2% | +115.8% | +21.0% | +34.9% |  | +44.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.9% | +12.5% | +86.3% | +18.4% | +21.6% |  | +33.2% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +38.1% | +28.5% | +128.1% | +15.4% | +38.2% |  | +49.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +49.7% | +46.1% | +177.2% | +19.2% | +56.3% |  | +69.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +33.6% | +43.4% | +156.8% | +23.9% | +68.0% |  | +65.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +33.0% | +44.0% | +152.5% | +24.8% | +63.7% |  | +63.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.0% | +45.7% | +172.0% | +9.7% | +57.7% |  | +62.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.3% | +45.6% | +167.8% | +9.6% | +50.7% |  | +60.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +32.2% | +49.9% | +155.3% | +41.5% | +70.5% |  | +69.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +32.1% | +49.8% | +150.9% | +41.9% | +64.7% |  | +67.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +33.3% | +33.8% | +110.8% | +39.3% | +49.6% |  | +53.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +34.4% | +19.3% | +76.4% | +36.6% | +35.4% |  | +40.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +43.4% | +37.2% | +126.7% | +37.3% | +54.4% |  | +59.8% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +52.6% | +57.2% | +189.4% | +40.0% | +75.4% |  | +82.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +25.9% | +42.5% | +134.1% | +28.9% | +78.6% |  | +62.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +26.1% | +43.1% | +130.8% | +28.9% | +71.8% |  | +60.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +25.5% | +38.7% | +134.4% | +23.9% | +44.8% |  | +53.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +25.2% | +38.8% | +128.6% | +22.0% | +43.5% |  | +51.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +22.3% | +38.9% | +131.0% | +23.3% | +54.6% |  | +54.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +21.8% | +39.7% | +126.3% | +23.5% | +52.9% |  | +52.8% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +20.5% | +37.9% | +122.8% | +27.7% | +52.0% |  | +52.2% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.1% | +25.3% | +97.0% | +20.5% | +38.8% |  | +40.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.4% | +12.2% | +70.8% | +17.5% | +25.5% |  | +29.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +31.9% | +28.7% | +108.2% | +14.9% | +42.2% |  | +45.2% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +44.2% | +46.9% | +152.1% | +19.1% | +60.4% |  | +64.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +24.8% | +39.1% | +126.1% | +25.4% | +71.5% |  | +57.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +24.4% | +39.2% | +120.7% | +26.2% | +67.2% |  | +55.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.4% | +42.7% | +136.1% | +11.2% | +71.6% |  | +57.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.8% | +42.0% | +133.3% | +11.1% | +64.3% |  | +55.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +19.4% | +47.2% | +144.3% | +42.5% | +70.6% |  | +64.8% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +19.5% | +47.5% | +140.6% | +42.7% | +64.3% |  | +62.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +20.2% | +31.8% | +104.0% | +39.2% | +49.6% |  | +49.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +20.9% | +17.5% | +72.3% | +35.7% | +35.8% |  | +36.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +29.3% | +35.2% | +119.9% | +37.2% | +54.4% |  | +55.2% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +38.0% | +54.7% | +178.5% | +40.8% | +74.9% |  | +77.4% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -28.0% | -19.6% | -22.7% | -19.3% | -21.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -27.4% | -19.8% | -20.5% | -16.4% | -22.1% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -27.5% | -19.7% | -19.7% | -16.0% | -20.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.8% | -21.5% | -20.4% | -15.5% | -24.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.1% | -21.2% | -20.7% | -17.5% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -29.3% | -20.3% | -21.6% | -16.2% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.1% | -20.3% | -21.6% | -15.9% | -22.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -26.0% | -19.8% | -21.6% | -16.2% | -23.3% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.7% | -15.2% | -21.2% | -13.8% | -20.0% |
| G15.Q75.G67 | storm + trend out | 0.0% | -26.7% | -10.1% | -21.2% | -12.4% | -18.1% |
| G15.Q75.G67 | trend half | -28.8% | -28.1% | -22.1% | -29.7% | -15.6% | -20.0% |
| G15.Q75.G67 | none | -50.3% | -30.0% | -32.9% | -37.0% | -19.3% | -22.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.1% | -12.3% | -20.1% | -11.4% | -15.9% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -22.5% | -14.7% | -21.2% | -11.8% | -20.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.6% | -20.1% | -12.3% | -25.7% | -11.4% | -15.9% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.1% | -17.8% | -18.2% | -15.8% | -15.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -27.1% | -19.9% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -27.1% | -20.1% | -21.2% | -15.8% | -22.3% |
| Db8x4.Q75x50.Dn30x5 | storm | -4.4% | -25.1% | -21.9% | -26.1% | -23.2% | -25.0% |
| Db8x4.Q75x50.Dn30x5 | storm [executed one close later] | -7.2% | -26.9% | -20.7% | -27.1% | -24.6% | -23.8% |
| Db8x4.Q75x50.Dn30x5 | storm + trend half | -2.2% | -27.6% | -17.6% | -26.1% | -20.0% | -22.2% |
| Db8x4.Q75x50.Dn30x5 | storm + trend out | 0.0% | -30.7% | -13.3% | -26.1% | -16.9% | -19.6% |
| Db8x4.Q75x50.Dn30x5 | trend half | -29.8% | -28.6% | -23.4% | -30.6% | -20.6% | -22.2% |
| Db8x4.Q75x50.Dn30x5 | none | -51.8% | -27.3% | -33.0% | -34.0% | -24.2% | -25.0% |
| Db8x4.Q75x50.Dn30x3 | storm | -4.4% | -25.1% | -22.6% | -26.6% | -24.0% | -25.9% |
| Db8x4.Q75x50.Dn30x3 | storm [executed one close later] | -7.2% | -26.9% | -21.2% | -27.9% | -25.3% | -25.2% |
| Db8x4.Q75x50.Dn30x3 | storm + trend half | -2.2% | -27.5% | -18.2% | -26.6% | -20.9% | -23.5% |
| Db8x4.Q75x50.Dn30x3 | storm + trend out | 0.0% | -30.6% | -13.8% | -26.6% | -17.9% | -21.3% |
| Db8x4.Q75x50.Dn30x3 | trend half | -30.1% | -28.5% | -24.0% | -29.7% | -21.4% | -23.5% |
| Db8x4.Q75x50.Dn30x3 | none | -52.3% | -27.2% | -33.7% | -32.6% | -24.9% | -25.9% |
| Db8x4.Q75x50.Dn25x5 | storm | -4.4% | -25.1% | -21.7% | -26.1% | -23.3% | -23.9% |
| Db8x4.Q75x50.Dn25x5 | storm [executed one close later] | -7.2% | -26.9% | -20.7% | -27.2% | -24.4% | -22.2% |
| Db8x4.Q75x50.Dn25x5 | storm + trend half | -2.2% | -27.6% | -17.5% | -26.1% | -20.1% | -21.3% |
| Db8x4.Q75x50.Dn25x5 | storm + trend out | 0.0% | -30.7% | -13.2% | -26.1% | -16.9% | -20.8% |
| Db8x4.Q75x50.Dn25x5 | trend half | -29.9% | -28.6% | -23.9% | -30.7% | -20.7% | -21.3% |
| Db8x4.Q75x50.Dn25x5 | none | -52.0% | -27.3% | -33.9% | -34.0% | -24.5% | -23.9% |
| Db8x2.Q75x50.Dn30x5 | storm | -4.4% | -25.1% | -22.2% | -26.1% | -23.7% | -22.9% |
| Db8x2.Q75x50.Dn30x5 | storm [executed one close later] | -7.2% | -26.9% | -21.0% | -27.1% | -25.1% | -21.8% |
| Db8x2.Q75x50.Dn30x5 | storm + trend half | -2.2% | -27.6% | -18.0% | -26.1% | -20.5% | -20.4% |
| Db8x2.Q75x50.Dn30x5 | storm + trend out | 0.0% | -30.7% | -13.9% | -26.1% | -17.4% | -18.1% |
| Db8x2.Q75x50.Dn30x5 | trend half | -30.4% | -28.6% | -23.7% | -30.6% | -21.0% | -20.4% |
| Db8x2.Q75x50.Dn30x5 | none | -52.7% | -27.3% | -33.1% | -34.0% | -24.7% | -22.9% |
| Db8x4.Q75x33.Dn30x5 | storm | -4.4% | -25.1% | -22.9% | -25.0% | -23.2% | -24.5% |
| Db8x4.Q75x33.Dn30x5 | storm [executed one close later] | -7.2% | -26.9% | -21.5% | -27.0% | -24.6% | -23.4% |
| Db8x4.Q75x33.Dn30x5 | storm + trend half | -2.2% | -27.6% | -18.3% | -25.0% | -20.0% | -21.8% |
| Db8x4.Q75x33.Dn30x5 | storm + trend out | 0.0% | -30.7% | -13.7% | -25.0% | -16.9% | -19.2% |
| Db8x4.Q75x33.Dn30x5 | trend half | -28.5% | -28.6% | -24.2% | -28.2% | -20.6% | -21.8% |
| Db8x4.Q75x33.Dn30x5 | none | -50.2% | -27.3% | -34.0% | -31.1% | -24.2% | -24.5% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm | -4.4% | -25.4% | -19.1% | -23.5% | -22.9% | -24.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -7.2% | -26.3% | -18.3% | -23.2% | -24.5% | -22.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend half | -2.2% | -27.9% | -15.8% | -23.5% | -19.6% | -21.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend out | 0.0% | -31.1% | -12.5% | -23.5% | -16.4% | -20.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | trend half | -30.4% | -28.9% | -22.3% | -29.2% | -20.3% | -21.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | none | -52.7% | -27.5% | -31.6% | -33.2% | -24.1% | -24.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm | -4.4% | -22.7% | -21.3% | -23.5% | -21.3% | -22.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -7.2% | -23.8% | -20.5% | -23.2% | -23.4% | -21.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend half | -2.2% | -25.7% | -17.5% | -23.5% | -18.3% | -20.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend out | 0.0% | -29.5% | -13.8% | -23.5% | -15.3% | -19.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | trend half | -30.7% | -27.3% | -23.8% | -29.2% | -19.0% | -20.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | none | -53.1% | -25.9% | -33.2% | -33.2% | -22.8% | -22.5% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 84; median capture 27%, median share of time held 33%, median round trips 5, median re-buy price vs the previous exit +28.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 17% | +13115% | +121% | 16% | -45% | +1% | +118% | +5882% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 22% | +6968% | +66% | 12% | -63% | -10% | +106% | +185% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 38% | +4761% | +28% | 6% | -69% | -28% | +75% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 12 | 42% | +4031% | +291% | 37% | -53% | -11% | +82% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 37% | +3268% | +68% | 15% | -64% | -17% | +97% | +19% |
| ASELS.IS | 2010-09-21 → 2026-07-15 | 15.8 | 7 | 12% | +3228% | +53% | 12% | -78% | -18% | +55% | +37% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 26% | +3131% | +14% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 29% | +2740% | -34% | -12% | -54% | -18% | +42% | +23% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 52% | +2474% | +131% | 26% | -38% | -26% | +69% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 19% | +2436% | -9% | -3% | -66% | -22% | +45% | +22% |
| 0175.HK | 2009-04-16 → 2018-02-12 | 8.8 | 3 | 22% | +2344% | +414% | 51% | -71% | -27% | +275% | +190% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 32% | +1869% | +158% | 32% | -82% | -19% | +132% | +47% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 92; median capture 32%, median share of time held 37%, median round trips 7, median re-buy price vs the previous exit +21.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 3 | 19% | +13115% | +139% | 18% | -45% | +1% | +118% | +1820% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 9 | 35% | +7782% | +83% | 14% | -63% | -13% | +106% | +30% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 37% | +5064% | +233% | 30% | -38% | -11% | +75% | +15% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 45% | +4761% | +26% | 6% | -69% | -28% | +75% | +17% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 14 | 46% | +4031% | +311% | 38% | -53% | -11% | +82% | +18% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 37% | +3268% | +68% | 15% | -64% | -17% | +97% | +19% |
| ASELS.IS | 2010-09-21 → 2026-07-15 | 15.8 | 10 | 21% | +3228% | +158% | 27% | -78% | -18% | +92% | +15% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 31% | +3131% | +56% | 13% | -48% | -16% | +67% | +39% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 37% | +2783% | +79% | 17% | -59% | -18% | +45% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 15 | 58% | +2474% | +210% | 35% | -38% | -26% | +71% | +12% |
| 0175.HK | 2009-04-16 → 2018-03-29 | 9.0 | 4 | 22% | +2390% | +360% | 47% | -71% | -27% | +275% | +14% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 32% | +2110% | +130% | 27% | -82% | -19% | +132% | +37% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 109; median capture 35%, median share of time held 40%, median round trips 4, median re-buy price vs the previous exit +70.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-09-30 | 16.4 | 5 | 67% | +10911% | +2175% | 66% | -30% | +1% | +478% | +23% |
| 6920.T | 2012-02-06 → 2022-12-30 | 10.9 | 3 | 47% | +10289% | +2061% | 66% | -67% | +1% | +780% | +167% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 61% | +9097% | +939% | 52% | -64% | -11% | +310% | +35% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 51% | +7941% | +374% | 35% | -63% | -10% | +197% | +75% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 17% | +5138% | +141% | 22% | -59% | -16% | +81% | +367% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 2 | 74% | +5097% | +2900% | 86% | -85% | +45% | +1963% | +73% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 40% | +5064% | +153% | 24% | -38% | -18% | +40% | +87% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 11 | 67% | +4761% | +988% | 61% | -69% | -16% | +489% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1258% | 70% | -52% | -27% | +420% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 53% | +4031% | +886% | 62% | -53% | -7% | +191% | +15% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 4 | 46% | +3729% | +917% | 64% | -66% | -22% | +887% | +22% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 66% | +3634% | +210% | 31% | -66% | -15% | +296% | +247% |
| ASELS.IS | 2010-09-21 → 2026-12-31 | 16.3 | 7 | 17% | +3432% | +51% | 12% | -78% | -18% | +64% | +37% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 6 | 68% | +3404% | +826% | 63% | -64% | -17% | +169% | +19% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 42% | +3341% | +271% | 37% | -48% | +63% | +128% | +827% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 60% | +3002% | +88% | 18% | -60% | -44% | +167% | +38% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 51% | +2740% | +245% | 37% | -54% | -18% | +559% | +29% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 34% | +2576% | +214% | 35% | -56% | -10% | +142% | +52% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 7 | 75% | +2474% | +582% | 59% | -38% | -26% | +176% | +27% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 32% | +2380% | +276% | 41% | -44% | -5% | +292% | +178% |
| LRCX | 2015-02-25 → 2026-12-31 | 11.8 | 4 | 29% | +2302% | -70% | -38% | -60% | -48% | +1% | +359% |
| KLAC | 2012-08-30 → 2024-09-18 | 12.1 | 2 | 35% | +2231% | +212% | 36% | -40% | -5% | +230% | +647% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 16 | 52% | +2134% | +54% | 14% | -46% | -13% | +57% | +13% |
| BESI.AS | 2012-05-17 → 2022-08-31 | 10.3 | 2 | 11% | +2060% | -46% | -20% | -64% | -43% | -4% | +3875% |
| SOLARINDS.NS | 2015-05-15 → 2026-12-31 | 11.6 | 3 | 47% | +2019% | +353% | 49% | -41% | -7% | +370% | +136% |
| ULTA | 2010-08-20 → 2023-05-25 | 12.8 | 6 | 58% | +2000% | +502% | 59% | -65% | -6% | +295% | +26% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| CDR.WA | 2013-05-02 → 2021-03-31 | 7.9 | 3 | 28% | +1987% | -4% | -2% | -61% | -60% | +102% | +402% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 2 | 37% | +1885% | +175% | 34% | -38% | +23% | +124% | +623% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 88; median capture 35%, median share of time held 44%, median round trips 4, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-09-30 | 16.4 | 5 | 67% | +10911% | +2175% | 66% | -30% | +1% | +478% | +23% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 61% | +9097% | +939% | 52% | -64% | -11% | +310% | +35% |
| 6920.T | 2012-02-06 → 2022-08-31 | 10.6 | 2 | 27% | +8761% | +198% | 24% | -64% | +1% | +194% | +2872% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 5 | 29% | +7941% | +105% | 16% | -63% | -11% | +197% | +166% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 69% | +5097% | +1837% | 75% | -85% | +19% | +286% | +31% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 35% | +5064% | +106% | 18% | -38% | -18% | +39% | +32% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 12 | 65% | +4761% | +814% | 57% | -69% | -16% | +196% | +14% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 5 | 61% | +4069% | +1061% | 66% | -52% | -27% | +290% | +21% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 53% | +4031% | +886% | 62% | -53% | -7% | +191% | +15% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 56% | +3634% | +22% | 6% | -66% | -14% | +54% | +512% |
| ASELS.IS | 2010-09-21 → 2026-12-31 | 16.3 | 7 | 17% | +3432% | +51% | 12% | -78% | -18% | +64% | +37% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 6 | 68% | +3404% | +826% | 63% | -64% | -17% | +169% | +19% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 3 | 40% | +3341% | +160% | 27% | -48% | +4% | +63% | +435% |
| BESI.AS | 2012-05-17 → 2022-01-28 | 9.7 | 2 | 1% | +3312% | -19% | -6% | -64% | -15% | -4% | +4113% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 4 | 44% | +3256% | +791% | 62% | -66% | -22% | +887% | +22% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 43% | +2740% | +28% | 7% | -54% | -18% | +137% | +35% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 34% | +2576% | +214% | 35% | -56% | -10% | +142% | +52% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 7 | 75% | +2474% | +582% | 59% | -38% | -26% | +176% | +27% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 57% | +2082% | +32% | 9% | -60% | -44% | +167% | +38% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 4 | 76% | +1869% | +301% | 47% | -82% | -33% | +466% | +31% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 9 | 67% | +1826% | +499% | 60% | -51% | -14% | +243% | +10% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 49% | +1819% | +129% | 28% | -77% | -20% | +134% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 58% | +1668% | +283% | 47% | -70% | -9% | +142% | +16% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 15% | +1624% | +5% | 2% | -71% | -12% | +11% | +74% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 3 | 26% | +1609% | +129% | 29% | -52% | +2% | +95% | +372% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 86; median capture 28%, median share of time held 37%, median round trips 5, median re-buy price vs the previous exit +30.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 23% | +13115% | +345% | 31% | -45% | +1% | +339% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 42% | +9097% | +409% | 36% | -64% | -14% | +230% | +135% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 53% | +5097% | +1975% | 77% | -85% | -23% | +436% | +19% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 17 | 41% | +4761% | +23% | 5% | -69% | -28% | +75% | +20% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 46% | +4031% | +704% | 56% | -53% | -16% | +175% | +12% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 32% | +3634% | -15% | -4% | -66% | -17% | +13% | +223% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 42% | +3268% | +124% | 23% | -64% | -17% | +139% | +25% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 28% | +3131% | +42% | 10% | -48% | -12% | +74% | +95% |
| ASELS.IS | 2010-09-21 → 2026-10-30 | 16.1 | 7 | 14% | +3020% | +44% | 11% | -78% | -18% | +45% | +37% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 38% | +2783% | +30% | 8% | -59% | -22% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 36% | +2740% | +9% | 2% | -54% | -18% | +87% | +19% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 52% | +2474% | +131% | 26% | -38% | -26% | +69% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 20% | +2059% | -40% | -17% | -73% | -34% | +34% | +1106% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 52% | +1869% | +0% | 0% | -82% | -54% | +115% | +58% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-31 | 8.3 | 3 | 37% | +1799% | +352% | 51% | -61% | -5% | +368% | +108% |
| 0175.HK | 2009-04-16 → 2018-08-31 | 9.4 | 3 | 27% | +1759% | +291% | 47% | -71% | -27% | +275% | +190% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 85; median capture 29%, median share of time held 36%, median round trips 5, median re-buy price vs the previous exit +30.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 23% | +13115% | +345% | 31% | -45% | +1% | +339% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 42% | +9097% | +369% | 34% | -64% | -14% | +230% | +135% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 53% | +5097% | +1975% | 77% | -85% | -23% | +436% | +19% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 17 | 41% | +4761% | +23% | 5% | -69% | -28% | +75% | +20% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 46% | +4031% | +704% | 56% | -53% | -16% | +175% | +12% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 32% | +3634% | -14% | -4% | -66% | -16% | +13% | +221% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 42% | +3268% | +124% | 23% | -64% | -17% | +139% | +25% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 28% | +3131% | +42% | 10% | -48% | -12% | +74% | +95% |
| ASELS.IS | 2010-09-21 → 2026-10-30 | 16.1 | 7 | 14% | +3020% | +44% | 11% | -78% | -18% | +45% | +37% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 38% | +2783% | +30% | 8% | -59% | -22% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 36% | +2740% | +9% | 2% | -54% | -18% | +87% | +19% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 52% | +2474% | +131% | 26% | -38% | -26% | +69% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 50% | +1869% | +90% | 22% | -82% | -10% | +98% | +69% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| 0175.HK | 2009-04-16 → 2018-08-02 | 9.3 | 3 | 26% | +1824% | +305% | 47% | -71% | -27% | +275% | +190% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 86; median capture 32%, median share of time held 35%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 4 | 34% | +13115% | +932% | 48% | -45% | -4% | +339% | +167% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 42% | +9097% | +369% | 34% | -64% | -14% | +230% | +135% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 22% | +6968% | +66% | 12% | -63% | -10% | +106% | +185% |
| CPI.JO | 2009-04-16 → 2026-10-01 | 17.5 | 8 | 25% | +6346% | +437% | 40% | -62% | -16% | +451% | +32% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 51% | +5097% | +1497% | 70% | -85% | -23% | +322% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 40% | +4761% | +40% | 9% | -69% | -28% | +75% | +23% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 9% | +4658% | +15% | 4% | -59% | -19% | +82% | +393% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 11 | 44% | +4031% | +447% | 46% | -53% | -11% | +175% | +15% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 36% | +3999% | +22% | 5% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 31% | +3634% | +28% | 7% | -66% | -15% | +25% | +137% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 41% | +3268% | +99% | 20% | -64% | -17% | +97% | +19% |
| ASELS.IS | 2010-09-21 → 2026-07-15 | 15.8 | 7 | 12% | +3228% | +53% | 12% | -78% | -18% | +55% | +37% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 28% | +3131% | +42% | 10% | -48% | -12% | +74% | +95% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 39% | +2740% | +15% | 4% | -54% | -18% | +95% | +20% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 4 | 50% | +2715% | +469% | 52% | -46% | -9% | +210% | +27% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 52% | +2474% | +131% | 26% | -38% | -26% | +69% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 31% | +2436% | +339% | 46% | -66% | -22% | +312% | +21% |
| 0175.HK | 2009-04-16 → 2018-04-30 | 9.0 | 3 | 24% | +2213% | +387% | 50% | -71% | -27% | +275% | +190% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 17 | 39% | +2134% | +27% | 8% | -46% | -13% | +43% | +13% |
| TSLA | 2014-02-13 → 2022-04-29 | 8.2 | 3 | 35% | +2081% | +467% | 56% | -61% | -5% | +438% | +101% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SOLARINDS.NS | 2015-05-15 → 2026-12-31 | 11.6 | 3 | 18% | +2019% | +50% | 13% | -41% | +0% | +45% | +284% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 46% | +1869% | +212% | 38% | -82% | -10% | +195% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 23, 2009: 34, 2010: 40, 2011: 57, 2012: 65, 2013: 64, 2014: 70, 2015: 91, 2016: 85, 2017: 83, 2018: 95, 2019: 87, 2020: 93, 2021: 106, 2022: 111, 2023: 78, 2024: 106, 2025: 118, 2026: 111. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-09-30 | 100 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-31 | 2019-11-29 | 96 | 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| AXON | 2013-09-30 | 2026-05-31 | 91 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2008-11-30 | 2025-10-31 | 91 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| CSU.TO | 2010-02-28 | 2025-07-31 | 86 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2020, 2024, 2025 |
| MELI | 2010-08-31 | 2025-06-30 | 85 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-30 | 2025-09-30 | 84 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2017, 2024, 2025 |
| LOTB.BR | 2008-11-30 | 2025-02-28 | 80 | 2008, 2009, 2010, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2008-11-30 | 2026-12-31 | 77 | 2008, 2009, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 75 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-07-31 | 74 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-04-30 | 70 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| 2020.HK | 2010-11-30 | 2021-12-31 | 69 | 2010, 2011, 2014, 2015, 2016, 2018, 2019, 2020, 2021 |
| NOW | 2014-12-31 | 2025-07-31 | 67 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AVGO | 2014-12-31 | 2026-12-31 | 66 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ERF.PA | 2011-12-30 | 2022-01-31 | 65 | 2011, 2012, 2013, 2014, 2016, 2017, 2018, 2021, 2022 |
| REGN | 2011-08-31 | 2023-10-31 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| CPRT | 2009-01-30 | 2024-11-29 | 64 | 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| GMAB.CO | 2014-01-31 | 2021-11-30 | 63 | 2014, 2015, 2016, 2017, 2020, 2021 |
| ULTA | 2010-05-31 | 2023-02-28 | 63 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| 0027.HK | 2010-12-31 | 2018-11-30 | 63 | 2010, 2011, 2012, 2013, 2014, 2015, 2017, 2018 |
| 2331.HK | 2010-04-30 | 2022-12-30 | 62 | 2010, 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2020, 2021 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| 2018.HK | 2010-05-31 | 2018-06-29 | 62 | 2010, 2011, 2012, 2013, 2017, 2018 |
| 6920.T | 2017-06-30 | 2022-11-30 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2016-09-30 | 2021-08-31 | 60 | 2016, 2017, 2018, 2019, 2020, 2021 |
| SOLARINDS.NS | 2015-04-30 | 2025-12-31 | 60 | 2015, 2016, 2022, 2023, 2024, 2025 |
| 2313.HK | 2012-11-30 | 2020-01-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| NVMI.TA | 2017-12-31 | 2026-12-31 | 58 | 2017, 2018, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| BIMAS.IS | 2008-11-30 | 2025-05-30 | 57 | 2008, 2009, 2010, 2011, 2013, 2024, 2025 |
| EVO.ST | 2017-06-30 | 2022-06-30 | 56 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NEM.DE | 2015-10-30 | 2020-12-31 | 54 | 2015, 2016, 2017, 2018, 2019, 2020 |
| META | 2014-09-30 | 2025-11-30 | 54 | 2014, 2015, 2016, 2017, 2024, 2025 |
| RMS.PA | 2009-01-30 | 2024-08-30 | 53 | 2009, 2012, 2013, 2022, 2023, 2024 |
| LRCX | 2014-12-31 | 2026-12-31 | 52 | 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2026 |
| 2382.HK | 2014-04-30 | 2021-03-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2021 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 17, 2009: 25, 2010: 26, 2011: 31, 2012: 34, 2013: 32, 2014: 43, 2015: 56, 2016: 59, 2017: 56, 2018: 61, 2019: 57, 2020: 67, 2021: 75, 2022: 71, 2023: 40, 2024: 63, 2025: 78, 2026: 77. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-09-30 | 100 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-31 | 2019-11-29 | 96 | 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| CSU.TO | 2010-02-28 | 2025-07-31 | 86 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2020, 2024, 2025 |
| MELI | 2010-08-31 | 2025-06-30 | 77 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2015-01-30 | 2026-05-31 | 75 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| BKNG | 2008-11-30 | 2024-12-31 | 69 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ERF.PA | 2011-12-30 | 2022-01-31 | 65 | 2011, 2012, 2013, 2014, 2016, 2017, 2018, 2021, 2022 |
| 2313.HK | 2012-11-30 | 2020-01-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| NVDA | 2017-07-31 | 2026-04-30 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| LOTB.BR | 2016-01-31 | 2025-02-28 | 59 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| FTNT | 2015-08-31 | 2023-04-30 | 57 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NOW | 2018-05-31 | 2025-07-31 | 57 | 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BIMAS.IS | 2008-11-30 | 2025-05-30 | 57 | 2008, 2009, 2010, 2011, 2013, 2024, 2025 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ANET | 2017-08-31 | 2026-07-31 | 55 | 2017, 2018, 2019, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| MPWR | 2015-07-31 | 2023-02-28 | 55 | 2015, 2016, 2017, 2018, 2021, 2022, 2023 |
| TDG | 2012-01-31 | 2025-10-31 | 55 | 2012, 2013, 2015, 2016, 2017, 2020, 2025 |
| 2382.HK | 2014-04-30 | 2021-03-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2021 |
| ASELS.IS | 2017-05-31 | 2026-12-31 | 47 | 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 47 | 2015, 2016, 2017, 2018, 2020, 2021 |
| 003230.KS | 2018-07-31 | 2026-11-30 | 46 | 2018, 2019, 2023, 2024, 2025, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2016-01-31 | 46 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| TSLA | 2013-11-29 | 2022-10-31 | 46 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2020.HK | 2018-04-30 | 2021-12-31 | 45 | 2018, 2019, 2020, 2021 |
| REA.AX | 2010-04-30 | 2014-11-30 | 45 | 2010, 2011, 2012, 2013, 2014 |
| ULTA | 2010-05-31 | 2017-09-29 | 44 | 2010, 2011, 2012, 2013, 2016, 2017 |
| EVO.ST | 2018-06-29 | 2022-06-30 | 44 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-12-31 | 2021-07-30 | 44 | 2017, 2018, 2019, 2020, 2021 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| NTRA | 2021-03-31 | 2026-12-31 | 42 | 2021, 2022, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| VBL.NS | 2019-11-29 | 2025-04-30 | 41 | 2019, 2020, 2022, 2023, 2024, 2025 |
| PANW | 2015-11-30 | 2025-06-30 | 41 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| PME.AX | 2021-06-30 | 2026-03-31 | 40 | 2021, 2022, 2024, 2025, 2026 |
| 0175.HK | 2010-11-30 | 2026-08-31 | 39 | 2010, 2011, 2017, 2018, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 18, 2010: 22, 2011: 19, 2012: 22, 2013: 15, 2014: 19, 2015: 20, 2016: 23, 2017: 21, 2018: 25, 2019: 20, 2020: 20, 2021: 18, 2022: 24, 2023: 20, 2024: 27, 2025: 21, 2026: 24. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-31 | 2019-03-31 | 51 | 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| BKNG | 2008-11-30 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| CSU.TO | 2010-02-28 | 2016-02-29 | 38 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-01-31 | 2020-07-31 | 37 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-04-29 | 32 | 2013, 2014, 2020, 2021, 2022 |
| 2382.HK | 2015-10-30 | 2018-07-31 | 30 | 2015, 2016, 2017, 2018 |
| ILMN | 2008-11-30 | 2015-06-30 | 28 | 2008, 2009, 2014, 2015 |
| ULTA | 2010-05-31 | 2017-01-31 | 27 | 2010, 2011, 2012, 2016, 2017 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| SHOP.TO | 2018-10-31 | 2021-06-30 | 26 | 2018, 2019, 2020, 2021 |
| HTHT | 2016-10-31 | 2018-11-30 | 25 | 2016, 2017, 2018 |
| 6920.T | 2019-10-31 | 2021-12-31 | 25 | 2019, 2020, 2021 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 25 | 2018, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 24 | 2017, 2018, 2022, 2024, 2025 |
| AMZN | 2009-02-27 | 2018-09-30 | 24 | 2009, 2010, 2011, 2016, 2017, 2018 |
| 003230.KS | 2023-09-29 | 2025-11-30 | 23 | 2023, 2024, 2025 |
| REA.AX | 2010-04-30 | 2014-08-31 | 23 | 2010, 2013, 2014 |
| ERF.PA | 2012-01-31 | 2013-12-31 | 22 | 2012, 2013 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| VBL.NS | 2022-08-31 | 2024-06-30 | 21 | 2022, 2023, 2024 |
| PLTR | 2024-07-31 | 2026-03-31 | 21 | 2024, 2025, 2026 |
| 2313.HK | 2012-11-30 | 2018-11-30 | 19 | 2012, 2013, 2016, 2018 |
| DELTA.BK | 2021-11-30 | 2024-01-31 | 19 | 2021, 2022, 2023, 2024 |
| MELI | 2010-08-31 | 2020-11-30 | 19 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2024-08-30 | 18 | 2017, 2018, 2024 |
| ASELS.IS | 2017-05-31 | 2026-09-30 | 18 | 2017, 2018, 2024, 2026 |
| 0027.HK | 2012-10-31 | 2014-05-30 | 18 | 2012, 2013, 2014 |
| CMG | 2010-12-31 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| INCY | 2014-03-31 | 2015-12-31 | 18 | 2014, 2015 |
| BIMAS.IS | 2008-12-31 | 2010-10-31 | 17 | 2008, 2009, 2010 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 17 | 2022, 2023 |
| 068270.KS | 2012-05-31 | 2019-01-31 | 17 | 2012, 2016, 2018, 2019 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 17 | 2010, 2017, 2018 |
| TEAM | 2018-12-31 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2025-03-31 | 16 | 2023, 2024, 2025 |
| AXON | 2015-01-30 | 2024-04-30 | 16 | 2015, 2018, 2019, 2023, 2024 |
| 2018.HK | 2012-10-31 | 2017-11-30 | 15 | 2012, 2013, 2017 |
| REGN | 2012-12-31 | 2014-10-31 | 15 | 2012, 2013, 2014 |
| AAPL | 2008-11-30 | 2012-11-30 | 15 | 2008, 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-03-31 | 15 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 18, 2010: 22, 2011: 19, 2012: 22, 2013: 15, 2014: 19, 2015: 20, 2016: 23, 2017: 21, 2018: 25, 2019: 20, 2020: 20, 2021: 18, 2022: 24, 2023: 20, 2024: 27, 2025: 21, 2026: 24. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-31 | 2019-03-31 | 51 | 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| BKNG | 2008-11-30 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| CSU.TO | 2010-02-28 | 2016-02-29 | 38 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-01-31 | 2020-07-31 | 37 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-04-29 | 32 | 2013, 2014, 2020, 2021, 2022 |
| 2382.HK | 2015-10-30 | 2018-07-31 | 30 | 2015, 2016, 2017, 2018 |
| ILMN | 2008-11-30 | 2015-06-30 | 28 | 2008, 2009, 2014, 2015 |
| ULTA | 2010-05-31 | 2017-01-31 | 27 | 2010, 2011, 2012, 2016, 2017 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| SHOP.TO | 2018-10-31 | 2021-06-30 | 26 | 2018, 2019, 2020, 2021 |
| HTHT | 2016-10-31 | 2018-11-30 | 25 | 2016, 2017, 2018 |
| 6920.T | 2019-10-31 | 2021-12-31 | 25 | 2019, 2020, 2021 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 25 | 2018, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 24 | 2017, 2018, 2022, 2024, 2025 |
| AMZN | 2009-02-27 | 2018-09-30 | 24 | 2009, 2010, 2011, 2016, 2017, 2018 |
| 003230.KS | 2023-09-29 | 2025-11-30 | 23 | 2023, 2024, 2025 |
| REA.AX | 2010-04-30 | 2014-08-31 | 23 | 2010, 2013, 2014 |
| ERF.PA | 2012-01-31 | 2013-12-31 | 22 | 2012, 2013 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| VBL.NS | 2022-08-31 | 2024-06-30 | 21 | 2022, 2023, 2024 |
| PLTR | 2024-07-31 | 2026-03-31 | 21 | 2024, 2025, 2026 |
| 2313.HK | 2012-11-30 | 2018-11-30 | 19 | 2012, 2013, 2016, 2018 |
| DELTA.BK | 2021-11-30 | 2024-01-31 | 19 | 2021, 2022, 2023, 2024 |
| MELI | 2010-08-31 | 2020-11-30 | 19 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2024-08-30 | 18 | 2017, 2018, 2024 |
| ASELS.IS | 2017-05-31 | 2026-09-30 | 18 | 2017, 2018, 2024, 2026 |
| 0027.HK | 2012-10-31 | 2014-05-30 | 18 | 2012, 2013, 2014 |
| CMG | 2010-12-31 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| INCY | 2014-03-31 | 2015-12-31 | 18 | 2014, 2015 |
| BIMAS.IS | 2008-12-31 | 2010-10-31 | 17 | 2008, 2009, 2010 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 17 | 2022, 2023 |
| 068270.KS | 2012-05-31 | 2019-01-31 | 17 | 2012, 2016, 2018, 2019 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 17 | 2010, 2017, 2018 |
| TEAM | 2018-12-31 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| FTAI | 2023-12-31 | 2025-03-31 | 16 | 2023, 2024, 2025 |
| AXON | 2015-01-30 | 2024-04-30 | 16 | 2015, 2018, 2019, 2023, 2024 |
| 2018.HK | 2012-10-31 | 2017-11-30 | 15 | 2012, 2013, 2017 |
| REGN | 2012-12-31 | 2014-10-31 | 15 | 2012, 2013, 2014 |
| AAPL | 2008-11-30 | 2012-11-30 | 15 | 2008, 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-03-31 | 15 | 2015, 2016, 2017 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 22, 2010: 25, 2011: 20, 2012: 21, 2013: 23, 2014: 22, 2015: 23, 2016: 24, 2017: 19, 2018: 21, 2019: 21, 2020: 20, 2021: 23, 2022: 29, 2023: 24, 2024: 25, 2025: 18, 2026: 23. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| BKNG | 2008-11-30 | 2012-02-29 | 38 | 2008, 2009, 2010, 2011, 2012 |
| 6920.T | 2017-06-30 | 2021-09-30 | 37 | 2017, 2018, 2019, 2020, 2021 |
| 0027.HK | 2010-12-31 | 2014-02-28 | 36 | 2010, 2011, 2012, 2013, 2014 |
| NFLX | 2010-01-31 | 2019-01-31 | 36 | 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| SHOP.TO | 2017-08-31 | 2021-06-30 | 33 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2010-09-30 | 2016-06-30 | 31 | 2010, 2011, 2012, 2016 |
| TSLA | 2013-11-29 | 2022-03-31 | 30 | 2013, 2014, 2020, 2021, 2022 |
| 2382.HK | 2015-10-30 | 2018-07-31 | 30 | 2015, 2016, 2017, 2018 |
| REGN | 2011-08-31 | 2013-10-31 | 26 | 2011, 2012, 2013 |
| NVDA | 2017-04-30 | 2024-10-31 | 25 | 2017, 2018, 2023, 2024 |
| SUZLON.NS | 2022-04-29 | 2024-12-31 | 24 | 2022, 2023, 2024 |
| CDR.WA | 2016-11-30 | 2018-09-30 | 23 | 2016, 2017, 2018 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 23 | 2018, 2020, 2021 |
| DXCM | 2014-03-31 | 2020-07-31 | 23 | 2014, 2015, 2019, 2020 |
| GMAB.CO | 2014-01-31 | 2017-03-31 | 23 | 2014, 2015, 2016, 2017 |
| ILMN | 2008-11-30 | 2015-02-27 | 21 | 2008, 2009, 2014, 2015 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| 2331.HK | 2010-04-30 | 2022-02-28 | 20 | 2010, 2019, 2020, 2021, 2022 |
| VBL.NS | 2022-08-31 | 2024-03-31 | 20 | 2022, 2023, 2024 |
| HTHT | 2016-10-31 | 2018-07-31 | 20 | 2016, 2017, 2018 |
| PLTR | 2024-07-31 | 2026-03-31 | 20 | 2024, 2025, 2026 |
| SOLARINDS.NS | 2015-04-30 | 2023-03-31 | 19 | 2015, 2022, 2023 |
| AXON | 2013-09-30 | 2024-02-29 | 18 | 2013, 2014, 2015, 2019, 2023, 2024 |
| 2018.HK | 2010-06-30 | 2017-03-31 | 18 | 2010, 2011, 2013, 2017 |
| GILD | 2008-11-30 | 2014-10-31 | 18 | 2008, 2009, 2013, 2014 |
| LOTB.BR | 2008-12-31 | 2016-12-30 | 17 | 2008, 2009, 2016 |
| APP | 2024-11-29 | 2026-03-31 | 17 | 2024, 2025, 2026 |
| WTC.AX | 2018-08-31 | 2023-02-28 | 16 | 2018, 2019, 2022, 2023 |
| NEM.DE | 2015-10-30 | 2018-10-31 | 16 | 2015, 2016, 2018 |
| 003230.KS | 2024-04-30 | 2025-10-31 | 16 | 2024, 2025 |
| 1548.HK | 2018-04-30 | 2022-08-31 | 16 | 2018, 2019, 2022 |
| TEAM | 2018-07-31 | 2019-12-31 | 16 | 2018, 2019 |
| LPP.WA | 2012-11-30 | 2014-01-31 | 15 | 2012, 2013, 2014 |
| TIINDIA.NS | 2022-01-31 | 2023-05-31 | 15 | 2022, 2023 |
| DELTA.BK | 2021-11-30 | 2023-12-31 | 15 | 2021, 2022, 2023 |
| CMG | 2011-03-31 | 2012-05-31 | 15 | 2011, 2012 |
| FFIV | 2010-02-28 | 2011-05-31 | 15 | 2010, 2011 |
| 068270.KS | 2012-05-31 | 2018-12-31 | 15 | 2012, 2016, 2018 |
| RKLB | 2025-05-30 | 2026-06-30 | 14 | 2025, 2026 |
| INCY | 2014-05-30 | 2015-12-31 | 14 | 2014, 2015 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 42 | 31 / 11 | 39% | 6.2% | 52% | +11.6% | +8.1% | 20 | 20 | 14 | 10 | 62 |
| 2020-02-19 | 65 | 52 / 13 | 40% | 5.7% | 60% | +19.0% | +22.4% | 26 | 36 | 20 | 17 | 22 |
| 2025-02-19 | 58 | 41 / 17 | 38% | 5.2% | 50% | +17.3% | +4.7% | 29 | 28 | 21 | 12 | 42 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | SHREECEM.NS | 296.26 (2018-01-10) | 178.04 (2018-10-30) | 40% | third | 2019-01-04, 230.83 | 5.8% | 2019-01-14, 213.50 | stop | -7.5% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | ICICIBANK.NS | 5.41 (2018-01-26) | 3.96 (2018-10-05) | 27% | third | 2019-01-04, 4.97 | 10.6% | 2019-03-15, 5.45 | peak | +9.7% |  | 1x |
| 2018-08-29 | GAPB.MX | 7.54 (2018-04-18) | 4.73 (2018-11-26) | 37% | third | 2019-01-04, 6.10 | 7.1% | 2019-06-11, 7.69 | peak | +26.0% | yes | 2x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | BIMAS.IS | 4.24 (2017-09-07) | 2.06 (2018-08-31) | 52% | third | 2019-01-07, 3.14 | 11.2% | 2019-03-25, 2.78 | stop | -11.4% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | SHRIRAMFIN.NS | 4.21 (2018-04-13) | 2.19 (2018-10-08) | 48% | third | 2019-01-08, 2.95 | 2.8% | 2019-01-17, 2.78 | stop | -5.7% |  | 1x |
| 2018-08-29 | SOBI.ST | 29.85 (2018-08-29) | 18.60 (2018-11-13) | 38% | third | 2019-01-08, 23.40 | 4.5% | 2019-02-07, 21.45 | stop | -8.3% | yes | 2x |
| 2018-08-29 | DNP.WA | 3.10 (2018-05-17) | 2.06 (2018-11-07) | 34% | third | 2019-01-08, 2.70 | 10.9% | 2019-03-19, 3.18 | peak | +17.9% |  | 1x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% | yes | 2x |
| 2018-08-29 | EVO.ST | 16.16 (2018-07-24) | 10.95 (2018-12-27) | 32% | db | 2019-01-09, 12.37 | 9.0% | 2019-04-11, 16.29 | peak | +31.7% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 6669.TW | 4.34 (2018-06-18) | 1.61 (2018-10-11) | 63% | third | 2019-01-11, 2.69 | 6.4% | 2019-10-14, 4.39 | peak | +63.3% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | TCELL.IS | 3.01 (2018-01-23) | 1.07 (2018-09-05) | 65% | third | 2019-01-16, 1.83 | 6.1% | 2019-03-25, 1.67 | stop | -8.5% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | 2020.HK | 5.31 (2018-06-13) | 3.33 (2018-10-16) | 37% | third | 2019-01-18, 4.07 | 1.9% | 2019-03-04, 5.37 | peak | +32.2% | yes | 2x |
| 2018-08-29 | 6920.T | 19.91 (2018-03-08) | 10.87 (2018-10-29) | 45% | db | 2019-01-18, 13.43 | 18.2% | 2019-03-22, 20.68 | peak | +54.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | AKBNK.IS | 1.93 (2017-09-05) | 0.56 (2018-09-12) | 71% | third | 2019-01-31, 1.06 | 3.7% | 2019-02-06, 1.02 | stop | -3.8% |  | 1x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | 1530.HK | 2.57 (2018-06-04) | 0.97 (2019-01-03) | 62% | third | 2019-02-01, 1.53 | 1.8% | 2019-02-11, 1.49 | stop | -2.4% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | 0966.HK | 3.46 (2018-01-23) | 1.87 (2019-01-10) | 46% | third | 2019-02-25, 2.57 | 6.5% | 2019-02-28, 2.38 | stop | -7.4% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 1093.HK | 1.37 (2018-06-05) | 0.53 (2019-01-03) | 61% | third | 2019-04-09, 0.86 | 5.7% | 2019-04-18, 0.81 | stop | -6.0% |  | 1x |
| 2018-08-29 | 1548.HK | 4.14 (2018-01-29) | 1.21 (2018-12-27) | 71% | third | 2019-04-09, 2.45 | 10.7% | 2019-05-20, 2.15 | stop | -12.2% | yes | 2x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2331.HK | 2.50 (2020-01-17) | 1.48 (2020-03-18) | 41% | db | 2020-03-25, 1.80 | 15.0% | 2020-06-02, 2.54 | peak | +41.1% | yes | 2x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | DNP.WA | 4.39 (2020-01-23) | 3.25 (2020-03-12) | 26% | db | 2020-03-26, 3.59 | 6.0% | 2020-04-17, 4.46 | peak | +24.1% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | PAH3.DE | 56.95 (2020-01-10) | 24.34 (2020-03-19) | 57% | db | 2020-03-26, 32.59 | 21.8% | 2021-02-18, 58.57 | peak | +79.7% | yes | 2x |
| 2020-02-19 | LGEN.L | 4.22 (2019-12-16) | 1.60 (2020-03-23) | 62% | third | 2020-03-27, 2.54 | 2.6% | 2020-03-30, 2.38 | stop | -6.3% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | ASM.AS | 129.32 (2020-01-24) | 61.52 (2020-03-18) | 52% | third | 2020-03-30, 91.75 | 8.3% | 2020-04-03, 83.82 | stop | -8.6% | yes | 2x |
| 2020-02-19 | LSEG.L | 110.97 (2020-02-19) | 68.85 (2020-03-19) | 38% | third | 2020-03-30, 91.10 | 9.0% | 2020-07-31, 111.20 | peak | +22.1% |  | 1x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | DPLM.L | 27.72 (2020-02-19) | 15.19 (2020-03-19) | 45% | third | 2020-03-31, 19.95 | 2.9% | 2020-04-01, 18.58 | stop | -6.8% | yes | 2x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | EVO.ST | 42.10 (2020-02-19) | 27.03 (2020-03-19) | 36% | third | 2020-03-31, 33.36 | 3.9% | 2020-04-14, 45.45 | peak | +36.2% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 196170.KQ | 17.77 (2020-02-14) | 10.02 (2020-03-19) | 44% | third | 2020-03-31, 14.32 | 12.0% | 2020-05-04, 20.76 | peak | +45.0% |  | 1x |
| 2020-02-19 | 035420.KS | 160.88 (2020-01-16) | 110.82 (2020-03-23) | 31% | third | 2020-03-31, 135.12 | 5.6% | 2020-05-06, 168.70 | peak | +24.9% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | 035720.KS | 31.74 (2020-02-19) | 21.22 (2020-03-19) | 33% | third | 2020-04-03, 25.52 | 3.1% | 2020-05-06, 32.48 | peak | +27.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | 2020.HK | 8.74 (2020-01-16) | 5.13 (2020-03-19) | 41% | third | 2020-04-13, 6.63 | 4.4% | 2020-07-08, 8.84 | peak | +33.5% | yes | 2x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | 2313.HK | 12.32 (2020-01-17) | 7.69 (2020-03-23) | 38% | third | 2020-04-15, 9.63 | 4.1% | 2020-04-24, 9.16 | stop | -4.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | ASELS.IS | 1.19 (2020-02-19) | 0.77 (2020-03-23) | 36% | third | 2020-04-15, 0.94 | 2.6% | 2020-05-07, 0.91 | stop | -3.0% |  | 1x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | VBL.NS | 1.04 (2020-01-24) | 0.61 (2020-04-03) | 42% | db | 2020-04-20, 0.74 | 14.2% | 2020-12-08, 1.05 | peak | +41.2% |  | 1x |
| 2020-02-19 | 2588.HK | 7.54 (2019-12-16) | 3.32 (2020-03-19) | 56% | third | 2020-04-21, 4.80 | 1.4% | 2020-05-04, 4.48 | stop | -6.6% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | HCLTECH.NS | 6.77 (2020-02-14) | 4.08 (2020-04-03) | 40% | third | 2020-04-30, 5.60 | 11.2% | 2020-07-23, 6.79 | peak | +21.2% |  | 1x |
| 2020-02-19 | GAPB.MX | 9.94 (2020-01-15) | 3.36 (2020-03-23) | 66% | db | 2020-05-06, 5.05 | 32.5% | 2021-05-06, 7.98 | time | +57.9% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | 1810.HK | 1.79 (2020-01-22) | 1.22 (2020-03-23) | 32% | third | 2020-05-11, 1.48 | 4.8% | 2020-06-24, 1.79 | peak | +20.7% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | 1530.HK | 1.84 (2019-04-09) | 0.79 (2020-03-23) | 57% | third | 2020-05-18, 1.15 | 0.5% | 2020-05-21, 1.12 | stop | -2.0% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2020-02-19 | NRP.JO | 913.66 (2019-07-25) | 313.23 (2020-03-23) | 66% | third | 2020-06-03, 536.91 | 4.4% | 2020-06-11, 510.86 | stop | -4.9% | yes | 2x |
| 2025-02-19 | 9995.HK | 4.18 (2024-05-16) | 2.01 (2025-02-24) | 52% | third | 2025-04-09, 3.31 | 17.3% | 2025-04-15, 4.31 | peak | +30.2% |  | 1x |
| 2025-02-19 | BSE.NS | 22.99 (2025-01-16) | 14.45 (2025-03-11) | 37% | third | 2025-04-09, 21.27 | 18.7% | 2025-04-21, 24.33 | peak | +14.4% |  | 1x |
| 2025-02-19 | VBL.NS | 7.99 (2024-07-29) | 4.96 (2025-02-28) | 38% | third | 2025-04-09, 6.21 | 3.9% | 2025-05-08, 5.73 | stop | -7.7% |  | 1x |
| 2025-02-19 | 1209.HK | 4.46 (2024-10-07) | 3.30 (2025-02-20) | 26% | third | 2025-04-09, 4.09 | 9.8% | 2025-06-10, 4.53 | peak | +10.7% | yes | 2x |
| 2025-02-19 | GMRAIRPORT.NS | 1.21 (2024-07-31) | 0.79 (2025-02-27) | 35% | third | 2025-04-09, 0.99 | 5.9% | 2026-03-23, 0.90 | stop | -9.1% |  | 1x |
| 2025-02-19 | 278470.KS | 55.97 (2024-06-26) | 36.27 (2025-02-20) | 35% | third | 2025-04-11, 45.16 | 5.1% | 2025-05-08, 68.11 | peak | +50.8% |  | 1x |
| 2025-02-19 | 196170.KQ | 245.06 (2024-11-11) | 176.79 (2025-04-07) | 28% | db | 2025-04-11, 198.23 | 9.3% | 2025-05-16, 174.67 | stop | -11.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% |  | 1x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | ADYEN.AS | 1935.60 (2025-02-18) | 1355.27 (2025-04-07) | 30% | third | 2025-04-15, 1641.30 | 5.6% | 2025-06-05, 1947.69 | peak | +18.7% |  | 1x |
| 2025-02-19 | 7203.SR | 319.02 (2025-01-21) | 232.63 (2025-04-07) | 27% | third | 2025-04-16, 264.71 | 1.2% | 2025-04-21, 257.45 | stop | -2.7% |  | 1x |
| 2025-02-19 | POLICYBZR.NS | 25.82 (2025-01-03) | 15.25 (2025-03-13) | 41% | third | 2025-04-16, 19.24 | 2.4% | 2025-04-25, 18.70 | stop | -2.8% |  | 1x |
| 2025-02-19 | HDFCAMC.NS | 27.59 (2024-10-16) | 19.96 (2025-02-28) | 28% | third | 2025-04-16, 23.14 | 2.8% | 2025-06-06, 28.99 | peak | +25.3% |  | 1x |
| 2025-02-19 | 2020.HK | 12.87 (2024-10-07) | 9.14 (2025-04-07) | 29% | third | 2025-04-16, 10.60 | 2.0% | 2025-10-30, 10.16 | stop | -4.1% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | ETERNAL.NS | 3.58 (2024-12-06) | 2.31 (2025-03-13) | 36% | third | 2025-04-22, 2.79 | 2.1% | 2025-04-25, 2.68 | stop | -3.8% |  | 1x |
| 2025-02-19 | RAIL3.SA | 4.42 (2024-02-21) | 2.68 (2025-03-31) | 39% | db | 2025-04-22, 3.12 | 13.1% | 2025-08-20, 2.70 | stop | -13.5% | yes | 2x |
| 2025-02-19 | OBEROIRLTY.NS | 27.03 (2024-12-18) | 16.86 (2025-02-28) | 38% | db | 2025-04-22, 19.79 | 13.4% | 2026-01-20, 16.68 | stop | -15.7% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | SNOW | 234.03 (2024-02-27) | 130.53 (2025-04-04) | 44% | db | 2025-04-24, 158.66 | 13.7% | 2025-08-28, 241.00 | peak | +51.9% |  | 1x |
| 2025-02-19 | CPI.JO | 21860.38 (2024-11-15) | 14163.62 (2025-04-07) | 35% | third | 2025-04-24, 18160.87 | 7.9% | 2025-10-09, 22003.19 | peak | +21.2% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | NU | 15.89 (2024-11-11) | 9.60 (2025-04-04) | 40% | third | 2025-04-25, 12.01 | 2.6% | 2025-09-15, 15.91 | peak | +32.5% |  | 1x |
| 2025-02-19 | RIVN | 18.11 (2024-07-12) | 10.61 (2025-03-13) | 41% | db | 2025-04-25, 12.62 | 14.4% | 2025-12-12, 18.42 | peak | +46.0% |  | 1x |
| 2025-02-19 | 402340.KS | 77.05 (2024-07-11) | 50.54 (2025-04-09) | 34% | third | 2025-04-28, 60.24 | 1.4% | 2025-05-28, 78.60 | peak | +30.5% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | 3998.HK | 0.56 (2024-10-23) | 0.42 (2025-04-07) | 26% | db | 2025-04-28, 0.47 | 6.6% | 2025-09-17, 0.56 | peak | +20.6% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | 9633.HK | 5.74 (2024-05-02) | 3.98 (2025-04-07) | 31% | third | 2025-05-07, 4.64 | 1.6% | 2025-05-22, 4.57 | stop | -1.6% | yes | 2x |
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2014-11-30 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2009-10-30 | +17438% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-05-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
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
| FIX | 2023 | 2008-07-31 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-10-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-11-30 | 2017-01-31 | +3461% |
| MELI | 2017 | 2008-10-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-10-30 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2010-11-30 | 2010-12-31 | +3933% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2012-05-31 | 2012-05-31 | +1588% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 1905; with income statements: 1904; with ≥ 40 quarters (10y): 1659; median first quarter: 2008-03-31; median earnings rows: 68
- Tickers with usable quarters: 1904; median quarters per ticker: 71; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
