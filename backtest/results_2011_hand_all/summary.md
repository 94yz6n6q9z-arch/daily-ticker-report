# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 08:04 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1768 tickers with prices · 1904 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17001 | +0.4% | +1.2% | +3.0% | +7.5% | 49% | +20.8% | +2.2% |
| 2 | 17605 | +0.2% | +0.7% | +1.6% | +3.9% | 48% | +17.3% | -1.5% |
| 3 | 17741 | +0.3% | +0.6% | +1.1% | +2.6% | 47% | +15.9% | -2.8% |
| 4 | 18043 | +0.1% | +0.5% | +1.0% | +2.3% | 48% | +15.5% | -3.1% |
| 5 | 18095 | +0.3% | +0.9% | +1.5% | +3.2% | 49% | +16.6% | -2.1% |
| 6 | 18040 | +0.4% | +1.2% | +2.7% | +5.9% | 52% | +19.2% | +0.5% |
| 7 | 17850 | +0.3% | +1.0% | +2.2% | +5.3% | 51% | +18.7% | -0.1% |
| 8 | 17887 | +0.5% | +1.6% | +3.4% | +6.8% | 51% | +20.1% | +1.4% |
| 9 | 17688 | +0.5% | +1.6% | +3.5% | +7.8% | 53% | +21.1% | +2.4% |
| 10 | 17230 | +0.8% | +2.2% | +4.5% | +8.8% | 52% | +22.2% | +3.5% |

Top decile minus bottom decile, 12M excess return: **+1.3 pp**; rank correlation of decile vs 12M excess: **0.56**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 163662 | 14.3% | 3.8% | 5.6% |
| Score decile 10 | 15950 | 19.5% | 5.7% | 8.3% |
| Score decile 1 | 15674 | 17.3% | 5.5% | 6.7% |
| Score top quintile ∩ buy state | 11387 | 20.1% | 6.2% | 7.4% |
| Score top decile ∩ buy state | 5892 | 21.2% | 7.0% | 8.3% |
| Financials lane top decile ∩ buy state | 1229 | 17.7% | 2.0% | 6.7% |
| Current gates proxy | 15254 | 18.3% | 5.8% | 8.1% |
| Inflection (buy state + accelerating growth) | 20592 | 17.3% | 5.0% | 6.5% |
| Score top quintile ∩ buy state OR Inflection | 25912 | 17.4% | 4.8% | 6.3% |
| Buy state, any score (all tickers) | 68564 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +10.0% / 56% (n=8402)
- 2020–22: +4.8% / 49% (n=3576)
- 2023–26: +10.1% / 48% (n=3972)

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
| Exit | 9940 | +0.6% | +1.8% | +8.1% | 53% |
| Caution | 5682 | +0.5% | +1.8% | +7.4% | 51% |
| Pullback-buy | 134 | +1.6% | +4.3% | +20.4% | 56% |
| Breakout | 1534 | +0.6% | +1.8% | +9.7% | 53% |
| Confirmed trend | 10398 | +0.9% | +2.6% | +10.5% | 54% |
| Base | 7248 | +0.5% | +1.2% | +5.7% | 52% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.7% | +28.8% | 0.53 | -59.4% | 54% | 8 |
| Financials lane: top quintile ∩ Buy state | +9.9% | +20.7% | 0.57 | -57.5% | 62% | 14 |
| Score top decile | +22.9% | +16.4% | 1.35 | -29.3% | 67% | 95 |
| Score top quintile ∩ Buy state | +24.1% | +16.7% | 1.39 | -26.6% | 69% | 67 |
| Score top decile ∩ Buy state | +26.0% | +17.2% | 1.44 | -23.6% | 69% | 34 |
| Score top decile ∩ Confirmed trend | +27.5% | +17.2% | 1.51 | -24.7% | 72% | 30 |
| Buy state only (all tickers) | +17.7% | +13.9% | 1.25 | -23.3% | 70% | 410 |
| Inflection (buy state + accelerating growth) | +21.7% | +15.4% | 1.36 | -21.5% | 69% | 123 |
| Score top quintile ∩ Buy state OR Inflection | +21.2% | +15.0% | 1.37 | -21.0% | 69% | 154 |
| Current gates proxy (beat≥2Q, rev≥20%) | +25.0% | +16.6% | 1.44 | -19.8% | 68% | 96 |
| 12-1 momentum top decile (all) | +26.5% | +18.3% | 1.39 | -23.5% | 71% | 160 |
| Scored universe (equal weight) | +17.7% | +14.5% | 1.21 | -23.1% | 68% | 978 |
| All tickers (equal weight) | +16.5% | +14.7% | 1.12 | -26.2% | 67% | 1601 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.6% | +16.6% | 1.42 | -22.0% | 66% | 34 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.2% | +16.6% | 1.50 | -19.7% | 68% | 30 |
| Score top decile + NDX storm-warning regime | +22.3% | +14.7% | 1.45 | -16.7% | 64% | 95 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.6% | +14.4% | 1.44 | -17.0% | 66% | 123 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.6% | +12.9% | 1.33 | -17.7% | 64% | 978 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.9% | +16.8% | 1.42 | -19.8% | 66% | 34 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.4% | +16.8% | 1.49 | -17.5% | 68% | 30 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.5% | +14.9% | 1.45 | -18.0% | 64% | 95 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.5% | +14.7% | 1.41 | -20.2% | 66% | 123 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.6% | +13.2% | 1.30 | -22.1% | 65% | 978 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2499** across 1193 tickers (1815 episodes in names with fundamentals). Median gain 180%, median length 499 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2499 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 1815 | 93% | **76%** | 46% | 46% |
| Score top quintile | with fundamentals | 1815 | 50% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1815 | 42% | **30%** | 18% | 36% |
| Current gates proxy | with fundamentals | 1815 | 30% | **21%** | 14% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1815 | 73% | **51%** | 27% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1815 | 78% | **57%** | 32% | 39% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2446): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 130 | 32% | 44% | 54% | 83% |
| 2013 | 74 | 35% | 39% | 51% | 80% |
| 2014 | 39 | 49% | 41% | 59% | 82% |
| 2015 | 37 | 38% | 76% | 81% | 89% |
| 2016 | 107 | 30% | 67% | 70% | 81% |
| 2017 | 56 | 48% | 64% | 77% | 86% |
| 2018 | 37 | 54% | 65% | 70% | 84% |
| 2019 | 89 | 49% | 64% | 73% | 88% |
| 2020 | 537 | 17% | 41% | 45% | 67% |
| 2021 | 20 | 30% | 45% | 50% | 55% |
| 2022 | 211 | 41% | 55% | 57% | 68% |
| 2023 | 127 | 39% | 66% | 72% | 86% |
| 2024 | 146 | 42% | 63% | 71% | 85% |
| 2025 | 178 | 16% | 49% | 52% | 83% |
| 2026 | 27 | 4% | 7% | 7% | 15% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-10-31 | 22% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| 267260.KS | 2022-01-25 | 2026-05-07 | +6926% | 2024-04-30 | 7% | 2022-07-31 | 69% | yes | -28% |
| 298040.KS | 2022-09-14 | 2026-05-07 | +6817% | 2025-02-28 | 14% | 2023-05-31 | 78% | yes | -47% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-31 | 1% | 2026-02-27 | 6% | yes | -57% |
| CGPOWER.NS | 2019-12-04 | 2024-10-11 | +6054% | 2023-05-31 | 2% | 2020-11-30 | 29% | yes | -17% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2025-07-31 | 3% | 2024-04-30 | 19% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| GVT&D.NS | 2022-07-17 | 2026-06-19 | +4382% | 2024-08-30 | 4% | 2023-06-30 | 48% | yes | -25% |
| BAJFINANCE.NS | 2013-08-06 | 2020-02-19 | +4053% | 2014-03-31 | 55% | 2017-08-31 | 4% | yes | -57% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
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
| 1548.HK | 2015-12-30 | 2018-01-29 | +2338% | 2016-10-31 | 39% | 2016-10-31 | 39% | yes | -33% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +22.3% | -34.9% | 2026-11-23 | 1.30 | 2614 | 36% | +7.6% | -2.7% | 7% | 0% | 57 / 94 | 45.1 | 81 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.4% | -32.4% | 2026-11-23 | 1.31 | 2614 | 36% | +7.6% | -2.7% | 7% | 0% | 57 / 94 | 45.1 | 81 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -26.9% | 2018-12-24 | 1.36 | 2347 | 37% | +8.0% | -2.5% | 7% | 0% | 69 / 101 | 43.3 | 81 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.3% | -30.4% | 2026-11-20 | 1.34 | 1610 | 41% | +11.7% | -3.4% | 10% | 1% | 98 / 138 | 40.7 | 81 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.3% | -28.0% | 2026-11-20 | 1.35 | 1610 | 41% | +11.7% | -3.4% | 10% | 1% | 98 / 138 | 40.7 | 81 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.0% | -25.5% | 2026-11-23 | 1.30 | 1487 | 41% | +10.0% | -3.7% | 9% | 0% | 98 / 137 | 37.3 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -29.7% | 2026-11-20 | 1.41 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.5% | -27.6% | 2018-12-24 | 1.43 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.6% | -28.5% | 2018-12-24 | 1.43 | 1318 | 46% | +15.2% | -2.0% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -27.0% | 2026-11-25 | 1.35 | 1265 | 44% | +12.0% | -2.8% | 11% | 0% | 113 / 157 | 36.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +23.6% | -27.8% | 2018-12-24 | 1.45 | 1571 | 46% | +14.4% | -2.6% | 11% | 1% | 120 / 167 | 47.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.8% | -28.0% | 2018-12-24 | 1.47 | 1626 | 46% | +14.5% | -2.3% | 11% | 1% | 122 / 168 | 50.1 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.1% | -24.8% | 2026-11-20 | 1.46 | 1326 | 48% | +25.1% | -1.3% | 15% | 4% | 174 / 289 | 70.1 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.5% | -24.5% | 2026-11-20 | 1.44 | 1262 | 46% | +19.2% | -2.1% | 14% | 3% | 149 / 244 | 56.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.9% | -29.1% | 2018-12-24 | 1.44 | 1326 | 45% | +15.8% | -2.5% | 12% | 1% | 123 / 176 | 42.6 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.8% | -29.0% | 2018-12-24 | 1.45 | 1329 | 45% | +15.8% | -2.5% | 12% | 1% | 123 / 174 | 42.3 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.0% | -27.6% | 2026-11-20 | 1.46 | 1338 | 45% | +15.9% | -2.8% | 12% | 2% | 122 / 174 | 42.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -27.2% | 2018-12-24 | 1.45 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -27.9% | 2019-02-21 | 1.37 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.6% | -30.2% | 2022-07-22 | 1.44 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -37.7% | 2022-07-22 | 1.35 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.1% | -28.1% | 2018-12-24 | 1.31 | 1371 | 47% | +9.1% | -1.8% | 9% | 1% | 97 / 138 | 34.7 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +22.1% | -27.6% | 2018-12-24 | 1.36 | 1342 | 45% | +11.9% | -2.7% | 11% | 1% | 110 / 157 | 38.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +24.5% | -27.7% | 2018-12-24 | 1.44 | 1112 | 44% | +13.6% | -3.0% | 10% | 1% | 110 / 156 | 31.7 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.8% | -27.6% | 2018-12-24 | 1.44 | 1286 | 45% | +14.8% | -2.6% | 11% | 1% | 119 / 166 | 39.0 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +24.2% | -27.2% | 2018-12-24 | 1.44 | 1164 | 44% | +15.0% | -3.0% | 11% | 1% | 116 / 165 | 35.1 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.8% | -30.3% | 2018-12-24 | 1.47 | 1041 | 43% | +15.6% | -3.1% | 12% | 1% | 116 / 166 | 31.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +25.8% | -28.0% | 2023-02-24 | 1.48 | 776 | 47% | +16.7% | -2.2% | 12% | 1% | 118 / 166 | 23.6 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.0% | -27.2% | 2018-12-24 | 1.54 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.2% | -28.1% | 2018-12-24 | 1.54 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.4% | -24.0% | 2023-05-24 | 1.37 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +21.7% | -23.7% | 2023-02-21 | 1.40 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.0% | -25.5% | 2022-02-18 | 1.38 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.7% | -25.2% | 2019-01-16 | 1.44 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.4% | -31.5% | 2023-02-24 | 1.53 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +26.1% | -28.8% | 2023-02-24 | 1.45 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +25.7% | -27.7% | 2023-02-24 | 1.45 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +23.6% | -27.6% | 2018-12-24 | 1.41 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +24.7% | -27.6% | 2018-12-24 | 1.45 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +27.7% | -27.6% | 2018-12-24 | 1.52 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +25.8% | -27.6% | 2018-12-24 | 1.48 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +28.8% | -27.6% | 2018-12-24 | 1.54 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +28.7% | -27.6% | 2018-12-24 | 1.54 | 1499 | 44% | +15.2% | -2.8% | 11% | 1% | 111 / 157 | 42.2 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +25.0% | -27.6% | 2018-12-24 | 1.45 | 1528 | 45% | +14.7% | -2.4% | 11% | 1% | 100 / 148 | 41.0 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +28.1% | -27.6% | 2018-12-24 | 1.54 | 1528 | 45% | +14.7% | -2.4% | 11% | 1% | 100 / 148 | 41.0 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +29.3% | -27.6% | 2018-12-24 | 1.56 | 1528 | 45% | +14.7% | -2.4% | 11% | 1% | 100 / 148 | 41.0 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +29.4% | -27.6% | 2018-12-24 | 1.57 | 1528 | 45% | +14.7% | -2.4% | 11% | 1% | 100 / 148 | 41.0 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +24.5% | -27.7% | 2023-02-24 | 1.40 | 1356 | 44% | +14.7% | -2.9% | 12% | 1% | 122 / 167 | 40.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +30.6% | -27.7% | 2023-02-24 | 1.58 | 1356 | 44% | +14.7% | -2.9% | 12% | 1% | 122 / 167 | 40.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +30.6% | -27.6% | 2018-12-24 | 1.61 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.3% | -31.5% | 2023-02-24 | 1.35 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +25.7% | -31.5% | 2023-02-24 | 1.41 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.0% | -31.5% | 2023-02-24 | 1.40 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +24.3% | -31.5% | 2023-02-24 | 1.35 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +25.6% | -31.5% | 2023-02-24 | 1.40 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.7% | -27.6% | 2018-12-24 | 1.39 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +30.8% | -27.6% | 2018-12-24 | 1.57 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.2% | -27.6% | 2018-12-24 | 1.62 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.6% | -27.6% | 2018-12-24 | 1.61 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +30.8% | -27.6% | 2018-12-24 | 1.57 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.1% | -27.6% | 2018-12-24 | 1.62 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.2% | -27.6% | 2018-12-24 | 1.57 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +31.5% | -27.6% | 2018-12-24 | 1.60 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +32.0% | -27.6% | 2018-12-24 | 1.62 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +32.1% | -27.6% | 2018-12-24 | 1.62 | 1318 | 45% | +15.2% | -2.7% | 12% | 1% | 119 / 166 | 39.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +33.2% | -27.2% | 2018-12-24 | 1.71 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.8% | -27.2% | 2018-12-24 | 1.71 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +34.4% | -28.1% | 2018-12-24 | 1.70 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +33.6% | -27.2% | 2018-12-24 | 1.71 | 1527 | 46% | +17.4% | -2.3% | 13% | 1% | 118 / 164 | 45.8 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.2% | -27.2% | 2018-12-24 | 1.72 | 1527 | 46% | +17.4% | -2.3% | 13% | 1% | 118 / 164 | 45.8 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +33.7% | -28.5% | 2018-12-24 | 1.69 | 1492 | 46% | +17.6% | -2.4% | 13% | 1% | 124 / 170 | 46.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.3% | -28.5% | 2018-12-24 | 1.70 | 1492 | 46% | +17.6% | -2.4% | 13% | 1% | 124 / 170 | 46.5 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +33.0% | -29.2% | 2026-11-20 | 1.67 | 1521 | 46% | +17.5% | -2.5% | 13% | 1% | 122 / 169 | 47.1 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.5% | -29.2% | 2026-11-20 | 1.67 | 1521 | 46% | +17.5% | -2.5% | 13% | 1% | 122 / 169 | 47.1 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.3% | -27.2% | 2018-12-24 | 1.68 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +33.1% | -28.1% | 2018-12-24 | 1.67 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.2% | -27.2% | 2018-12-24 | 1.71 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +34.1% | -28.1% | 2018-12-24 | 1.69 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.6% | -27.2% | 2018-12-24 | 1.72 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +34.4% | -28.1% | 2018-12-24 | 1.70 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +34.7% | -27.2% | 2018-12-24 | 1.72 | 1523 | 46% | +16.8% | -2.3% | 12% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.4% | -28.1% | 2018-12-24 | 1.70 | 1523 | 47% | +16.6% | -1.7% | 13% | 1% | 118 / 163 | 45.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.3% | -32.1% | 2026-11-20 | 1.40 | 1510 | 46% | +15.2% | -2.5% | 12% | 1% | 126 / 170 | 46.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.1% | -27.1% | 2018-12-24 | 1.43 | 1510 | 46% | +15.2% | -2.5% | 12% | 1% | 126 / 170 | 46.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -26.5% | 2026-11-25 | 1.40 | 1522 | 45% | +12.9% | -2.6% | 11% | 1% | 118 / 160 | 44.4 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +25.3% | -36.9% | 2022-07-22 | 1.33 | 1510 | 46% | +15.2% | -2.5% | 12% | 1% | 126 / 170 | 46.9 | 81 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.0% | -27.1% | 2018-12-24 | 1.59 | 1510 | 46% | +15.2% | -2.5% | 12% | 1% | 126 / 170 | 46.9 | 81 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -30.7% | 2026-11-20 | 1.33 | 1228 | 43% | +13.1% | -3.3% | 11% | 1% | 116 / 157 | 35.3 | 81 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -27.5% | 2026-11-20 | 1.36 | 1228 | 43% | +13.1% | -3.3% | 11% | 1% | 116 / 157 | 35.3 | 81 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -27.2% | 2026-11-23 | 1.37 | 1150 | 45% | +12.5% | -2.8% | 11% | 1% | 117 / 157 | 33.0 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.7% | -30.6% | 2026-11-20 | 1.41 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.9% | -28.2% | 2026-11-20 | 1.44 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -25.8% | 2026-11-20 | 1.45 | 1327 | 48% | +15.7% | -1.0% | 12% | 1% | 124 / 180 | 43.7 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.5% | -26.1% | 2026-11-20 | 1.43 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -27.9% | 2019-02-21 | 1.33 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.8% | -27.3% | 2022-06-16 | 1.44 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.3% | -34.6% | 2022-06-16 | 1.39 | 1302 | 49% | +17.3% | -0.7% | 12% | 2% | 152 / 194 | 46.1 | 81 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +28.5% | -36.7% | 2026-11-25 | 1.27 | 1171 | 37% | +8.7% | -2.9% | 8% | 0% | 54 / 93 | 19.8 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +27.2% | -34.3% | 2026-11-25 | 1.27 | 1171 | 37% | +8.7% | -2.9% | 8% | 0% | 54 / 93 | 19.8 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -32.6% | 2023-05-02 | 1.29 | 1020 | 39% | +9.5% | -2.4% | 8% | 0% | 73 / 101 | 18.8 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.7% | -35.9% | 2023-05-02 | 1.29 | 698 | 44% | +14.1% | -2.8% | 12% | 0% | 97 / 138 | 17.6 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -35.5% | 2023-05-02 | 1.31 | 698 | 44% | +14.1% | -2.8% | 12% | 0% | 97 / 138 | 17.6 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -34.1% | 2023-05-02 | 1.22 | 629 | 44% | +11.2% | -3.4% | 11% | 0% | 98 / 137 | 15.8 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -34.2% | 2023-05-24 | 1.28 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -33.2% | 2023-05-24 | 1.32 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.2% | -32.3% | 2023-05-02 | 1.32 | 575 | 48% | +17.3% | -1.6% | 13% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.9% | 2023-05-24 | 1.22 | 541 | 45% | +13.6% | -2.6% | 12% | 1% | 117 / 158 | 15.6 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -32.8% | 2023-05-24 | 1.30 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.0% | -32.4% | 2023-05-24 | 1.20 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.2% | -31.0% | 2022-02-22 | 1.34 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.3% | -34.4% | 2022-06-16 | 1.33 | 575 | 47% | +17.4% | -1.8% | 14% | 2% | 123 / 168 | 17.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.1% | -28.7% | 2023-05-24 | 1.47 | 782 | 49% | +19.8% | -0.6% | 15% | 1% | 122 / 164 | 23.4 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.3% | -28.3% | 2025-04-07 | 1.48 | 782 | 49% | +19.2% | -0.3% | 14% | 1% | 122 / 164 | 23.4 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -29.0% | 2023-05-24 | 1.59 | 782 | 49% | +19.8% | -0.6% | 15% | 1% | 122 / 164 | 23.4 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.2% | -28.3% | 2025-04-07 | 1.59 | 782 | 49% | +19.2% | -0.3% | 14% | 1% | 122 / 164 | 23.4 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.0% | -31.9% | 2023-05-24 | 1.33 | 684 | 48% | +18.4% | -1.7% | 14% | 2% | 128 / 171 | 21.3 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -30.4% | 2023-05-24 | 1.36 | 684 | 48% | +18.4% | -1.7% | 14% | 2% | 128 / 171 | 21.3 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -31.3% | 2023-05-24 | 1.31 | 688 | 47% | +14.9% | -1.8% | 12% | 1% | 118 / 157 | 19.8 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.3% | -40.9% | 2023-05-02 | 1.25 | 529 | 47% | +17.2% | -1.8% | 12% | 1% | 116 / 159 | 15.5 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.5% | -40.5% | 2023-05-02 | 1.24 | 529 | 47% | +17.2% | -1.8% | 12% | 1% | 116 / 159 | 15.5 | 33 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -36.8% | 2023-05-02 | 1.20 | 499 | 48% | +15.6% | -0.7% | 13% | 1% | 116 / 156 | 14.3 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +31.0% | -30.6% | 2026-11-20 | 1.34 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +29.5% | -29.6% | 2016-02-09 | 1.35 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -30.5% | 2023-03-13 | 1.33 | 594 | 49% | +18.4% | -0.3% | 13% | 2% | 123 / 178 | 19.3 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -27.1% | 2018-12-24 | 1.34 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -30.5% | 2019-02-20 | 1.24 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +28.4% | -28.2% | 2018-12-24 | 1.37 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +33.4% | -33.6% | 2020-03-18 | 1.36 | 579 | 51% | +21.5% | +0.7% | 15% | 2% | 153 / 196 | 20.7 | 33 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | drift | storm | +27.6% | -37.1% | 2026-11-25 | 1.21 | 1142 | 37% | +8.3% | -3.1% | 7% | 0% | 51 / 90 | 18.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | monthly EW | storm | +26.1% | -34.7% | 2026-11-25 | 1.20 | 1142 | 37% | +8.3% | -3.1% | 7% | 0% | 51 / 90 | 18.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -32.8% | 2023-05-02 | 1.22 | 992 | 39% | +9.1% | -2.5% | 8% | 0% | 68 / 99 | 17.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -36.2% | 2023-05-02 | 1.27 | 674 | 44% | +14.3% | -2.7% | 12% | 0% | 98 / 139 | 17.1 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -36.0% | 2023-05-02 | 1.29 | 674 | 44% | +14.3% | -2.7% | 12% | 0% | 98 / 139 | 17.1 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -34.4% | 2023-05-02 | 1.19 | 606 | 44% | +11.4% | -3.2% | 11% | 0% | 98 / 137 | 15.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.0% | -35.5% | 2023-05-24 | 1.26 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -34.6% | 2023-05-24 | 1.29 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -33.7% | 2023-05-24 | 1.31 | 557 | 47% | +17.3% | -1.8% | 13% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -34.1% | 2023-05-24 | 1.19 | 522 | 45% | +13.6% | -2.6% | 12% | 1% | 118 / 159 | 15.1 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -34.3% | 2023-05-24 | 1.28 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -34.1% | 2023-05-24 | 1.19 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.4% | -29.2% | 2022-02-22 | 1.31 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.4% | -34.5% | 2020-03-23 | 1.30 | 557 | 47% | +17.4% | -1.8% | 14% | 2% | 126 / 169 | 17.2 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.5% | -30.2% | 2023-05-24 | 1.46 | 763 | 49% | +19.9% | -0.7% | 15% | 1% | 123 / 164 | 22.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.1% | -29.4% | 2023-05-24 | 1.48 | 763 | 49% | +19.4% | -0.5% | 15% | 2% | 123 / 164 | 22.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.7% | -32.5% | 2023-05-24 | 1.57 | 763 | 49% | +19.9% | -0.7% | 15% | 1% | 123 / 164 | 22.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.9% | -31.1% | 2023-05-02 | 1.58 | 763 | 49% | +19.4% | -0.5% | 15% | 2% | 123 / 164 | 22.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.8% | -32.4% | 2023-05-24 | 1.25 | 661 | 46% | +17.5% | -2.3% | 14% | 2% | 126 / 169 | 20.4 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.3% | -31.2% | 2023-05-24 | 1.27 | 661 | 46% | +17.5% | -2.3% | 14% | 2% | 126 / 169 | 20.4 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -32.4% | 2023-05-24 | 1.21 | 664 | 46% | +14.4% | -2.4% | 12% | 1% | 116 / 156 | 18.9 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.0% | -39.6% | 2023-05-02 | 1.18 | 507 | 47% | +15.9% | -1.8% | 12% | 1% | 116 / 158 | 14.7 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.0% | -39.1% | 2023-05-02 | 1.16 | 507 | 47% | +15.9% | -1.8% | 12% | 1% | 116 / 158 | 14.7 | 32 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -35.0% | 2023-05-02 | 1.13 | 481 | 48% | +15.1% | -0.7% | 12% | 1% | 115 / 155 | 13.7 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | drift | storm | +30.6% | -33.2% | 2016-02-09 | 1.30 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm | +28.9% | -32.2% | 2016-02-09 | 1.30 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -30.0% | 2023-02-24 | 1.26 | 572 | 49% | +18.3% | -0.4% | 13% | 2% | 123 / 176 | 18.4 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -27.8% | 2018-12-24 | 1.29 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.1% | -30.8% | 2019-02-13 | 1.20 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | trend half | +27.9% | -29.0% | 2022-05-09 | 1.31 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | none | +32.7% | -32.8% | 2020-03-18 | 1.30 | 561 | 51% | +21.0% | +0.5% | 14% | 2% | 153 / 193 | 19.8 | 32 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | drift | storm | +28.2% | -40.6% | 2026-11-20 | 1.26 | 1107 | 37% | +8.9% | -2.8% | 8% | 0% | 55 / 93 | 18.8 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | monthly EW | storm | +26.8% | -38.8% | 2026-11-20 | 1.26 | 1107 | 37% | +8.9% | -2.8% | 8% | 0% | 55 / 93 | 18.8 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -36.7% | 2026-11-20 | 1.28 | 965 | 39% | +9.7% | -2.4% | 8% | 0% | 73 / 102 | 17.9 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -35.2% | 2023-02-21 | 1.31 | 649 | 44% | +14.9% | -2.7% | 12% | 0% | 98 / 140 | 16.7 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -34.0% | 2023-02-21 | 1.34 | 649 | 44% | +14.9% | -2.7% | 12% | 0% | 98 / 140 | 16.7 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.7% | 2023-05-02 | 1.24 | 585 | 44% | +12.0% | -3.1% | 11% | 0% | 99 / 140 | 14.9 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -35.2% | 2023-05-24 | 1.27 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -33.7% | 2023-05-24 | 1.31 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.3% | -33.5% | 2023-05-02 | 1.33 | 532 | 48% | +18.2% | -1.3% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -37.6% | 2023-05-25 | 1.17 | 498 | 46% | +14.1% | -2.7% | 13% | 1% | 118 / 161 | 14.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.2% | -33.3% | 2023-02-22 | 1.31 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.2% | -33.3% | 2023-02-22 | 1.21 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.9% | -31.8% | 2022-02-22 | 1.33 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.5% | -36.0% | 2020-03-23 | 1.30 | 532 | 47% | +18.3% | -1.8% | 14% | 2% | 124 / 170 | 16.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.8% | -29.2% | 2023-05-24 | 1.46 | 743 | 49% | +20.4% | -0.6% | 15% | 1% | 121 / 165 | 22.5 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.2% | -28.9% | 2023-05-02 | 1.47 | 743 | 49% | +19.9% | -0.4% | 15% | 2% | 121 / 165 | 22.5 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.9% | -29.7% | 2023-05-24 | 1.58 | 743 | 49% | +20.4% | -0.6% | 15% | 1% | 121 / 165 | 22.5 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.8% | -29.1% | 2023-05-02 | 1.58 | 743 | 49% | +19.9% | -0.4% | 15% | 2% | 121 / 165 | 22.5 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.2% | -32.5% | 2026-11-20 | 1.30 | 650 | 47% | +18.5% | -2.0% | 14% | 2% | 127 / 171 | 20.3 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.9% | -30.8% | 2023-05-24 | 1.33 | 650 | 47% | +18.5% | -2.0% | 14% | 2% | 127 / 171 | 20.3 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -34.9% | 2023-05-24 | 1.26 | 650 | 46% | +15.1% | -2.2% | 13% | 1% | 118 / 159 | 18.8 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.6% | -40.0% | 2023-05-02 | 1.23 | 495 | 47% | +17.6% | -1.7% | 12% | 1% | 118 / 160 | 14.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.7% | -39.3% | 2023-05-02 | 1.22 | 495 | 47% | +17.6% | -1.7% | 12% | 1% | 118 / 160 | 14.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -35.2% | 2023-05-02 | 1.18 | 466 | 48% | +16.3% | -0.5% | 13% | 1% | 118 / 158 | 13.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | drift | storm | +30.7% | -32.3% | 2026-11-20 | 1.33 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm | +29.3% | -30.6% | 2026-11-20 | 1.35 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -31.6% | 2023-03-20 | 1.31 | 563 | 48% | +17.9% | -0.5% | 13% | 2% | 123 / 177 | 18.2 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.3% | -28.2% | 2026-11-20 | 1.34 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -30.7% | 2019-02-20 | 1.24 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | trend half | +28.2% | -29.3% | 2022-02-23 | 1.36 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | none | +33.0% | -33.3% | 2020-03-18 | 1.34 | 549 | 50% | +21.1% | +0.1% | 15% | 2% | 153 / 196 | 19.6 | 30 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +28.0% | -34.8% | 2026-11-25 | 1.25 | 1142 | 37% | +8.5% | -2.9% | 8% | 0% | 53 / 92 | 19.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +27.0% | -31.4% | 2026-11-25 | 1.26 | 1142 | 37% | +8.5% | -2.9% | 8% | 0% | 53 / 92 | 19.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -32.6% | 2023-05-02 | 1.27 | 997 | 39% | +9.2% | -2.5% | 8% | 0% | 70 / 100 | 18.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.9% | -35.9% | 2023-05-02 | 1.29 | 684 | 44% | +14.5% | -2.8% | 12% | 0% | 98 / 138 | 17.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -35.5% | 2023-05-02 | 1.31 | 684 | 44% | +14.5% | -2.8% | 12% | 0% | 98 / 138 | 17.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -34.1% | 2023-05-02 | 1.22 | 616 | 44% | +11.3% | -3.4% | 11% | 0% | 98 / 136 | 15.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.5% | -34.2% | 2023-05-24 | 1.26 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -33.2% | 2023-05-24 | 1.30 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.6% | -32.3% | 2023-05-02 | 1.33 | 569 | 48% | +17.8% | -1.4% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.9% | 2023-05-24 | 1.21 | 536 | 45% | +13.4% | -2.7% | 12% | 1% | 118 / 156 | 15.3 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.0% | -32.8% | 2023-05-24 | 1.29 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -32.4% | 2023-05-24 | 1.19 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.1% | -31.0% | 2022-02-22 | 1.33 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.2% | -34.4% | 2022-06-16 | 1.32 | 569 | 47% | +17.8% | -1.9% | 14% | 2% | 125 / 167 | 17.4 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.1% | -28.7% | 2023-05-24 | 1.46 | 775 | 49% | +20.2% | -0.6% | 15% | 1% | 123 / 163 | 23.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.9% | -27.9% | 2025-04-07 | 1.49 | 775 | 50% | +19.7% | -0.2% | 15% | 1% | 123 / 163 | 23.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.5% | -29.0% | 2023-05-24 | 1.59 | 775 | 49% | +20.2% | -0.6% | 15% | 1% | 123 / 163 | 23.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.9% | -28.1% | 2023-02-21 | 1.60 | 775 | 50% | +19.7% | -0.2% | 15% | 1% | 123 / 163 | 23.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.7% | -31.8% | 2023-05-24 | 1.27 | 668 | 47% | +18.1% | -1.9% | 14% | 2% | 127 / 170 | 20.7 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -30.4% | 2023-05-24 | 1.30 | 668 | 47% | +18.1% | -1.9% | 14% | 2% | 127 / 170 | 20.7 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -31.3% | 2023-05-24 | 1.26 | 674 | 46% | +14.4% | -2.0% | 12% | 1% | 118 / 156 | 19.2 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.9% | -41.1% | 2023-05-02 | 1.22 | 517 | 47% | +16.5% | -1.8% | 12% | 1% | 116 / 157 | 14.9 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.3% | -40.6% | 2023-05-02 | 1.21 | 517 | 47% | +16.5% | -1.8% | 12% | 1% | 116 / 157 | 14.9 | 32 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -36.8% | 2023-05-02 | 1.17 | 486 | 49% | +14.8% | -0.5% | 12% | 1% | 116 / 154 | 13.8 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +29.4% | -34.2% | 2016-02-09 | 1.28 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -33.2% | 2016-02-09 | 1.29 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -31.5% | 2016-02-09 | 1.24 | 583 | 48% | +17.7% | -0.6% | 13% | 2% | 123 / 176 | 18.7 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.0% | 2023-02-24 | 1.28 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.1% | -30.9% | 2019-02-20 | 1.18 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +27.2% | -28.1% | 2022-05-09 | 1.32 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +32.1% | -33.5% | 2020-03-18 | 1.30 | 570 | 50% | +20.8% | +0.1% | 15% | 2% | 153 / 194 | 20.1 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | drift | storm | +27.4% | -34.9% | 2026-11-20 | 1.23 | 1155 | 36% | +8.1% | -3.1% | 8% | 0% | 54 / 92 | 19.4 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +26.4% | -32.3% | 2026-11-20 | 1.23 | 1155 | 36% | +8.1% | -3.1% | 8% | 0% | 54 / 92 | 19.4 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -32.3% | 2023-05-02 | 1.26 | 1005 | 39% | +9.0% | -2.5% | 8% | 0% | 69 / 101 | 18.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.8% | -36.6% | 2023-05-02 | 1.32 | 683 | 44% | +14.2% | -2.8% | 12% | 0% | 97 / 139 | 17.3 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -36.3% | 2023-05-02 | 1.34 | 683 | 44% | +14.2% | -2.8% | 12% | 0% | 97 / 139 | 17.3 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -34.4% | 2023-05-02 | 1.24 | 616 | 43% | +11.4% | -3.4% | 11% | 0% | 97 / 138 | 15.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.5% | -33.4% | 2023-05-24 | 1.30 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -32.2% | 2023-05-24 | 1.34 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.0% | -32.3% | 2023-05-02 | 1.34 | 567 | 48% | +17.3% | -1.4% | 13% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -31.5% | 2023-05-24 | 1.24 | 534 | 45% | +13.6% | -2.5% | 13% | 1% | 118 / 159 | 15.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.0% | -31.8% | 2023-05-24 | 1.33 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.7% | -31.5% | 2023-05-24 | 1.22 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.3% | -28.7% | 2022-02-22 | 1.37 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.5% | -35.1% | 2020-03-23 | 1.36 | 567 | 47% | +17.3% | -1.9% | 14% | 2% | 125 / 169 | 17.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.1% | -28.2% | 2023-05-24 | 1.50 | 773 | 49% | +19.9% | -0.7% | 15% | 1% | 123 / 164 | 23.2 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.3% | -28.3% | 2025-04-07 | 1.50 | 773 | 49% | +19.4% | -0.3% | 14% | 1% | 123 / 164 | 23.2 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.5% | -28.6% | 2023-05-24 | 1.61 | 773 | 49% | +19.9% | -0.7% | 15% | 1% | 123 / 164 | 23.2 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.2% | -28.3% | 2025-04-07 | 1.60 | 773 | 49% | +19.4% | -0.3% | 14% | 1% | 123 / 164 | 23.2 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.9% | -31.3% | 2023-05-24 | 1.28 | 674 | 47% | +17.2% | -1.9% | 14% | 2% | 127 / 170 | 20.9 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.8% | -29.8% | 2023-05-24 | 1.31 | 674 | 47% | +17.2% | -1.9% | 14% | 2% | 127 / 170 | 20.9 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -30.2% | 2023-05-24 | 1.26 | 677 | 47% | +14.3% | -1.8% | 12% | 1% | 118 / 158 | 19.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.8% | -40.1% | 2023-05-02 | 1.24 | 525 | 46% | +15.9% | -2.1% | 12% | 1% | 112 / 157 | 15.1 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.5% | -39.6% | 2023-05-02 | 1.24 | 525 | 46% | +15.9% | -2.1% | 12% | 1% | 112 / 157 | 15.1 | 32 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -35.7% | 2023-05-02 | 1.21 | 494 | 48% | +14.5% | -0.8% | 13% | 1% | 112 / 155 | 14.1 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | drift | storm | +29.3% | -30.6% | 2026-11-20 | 1.27 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -29.4% | 2016-02-09 | 1.28 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -30.5% | 2023-03-13 | 1.25 | 589 | 49% | +18.0% | -0.4% | 13% | 2% | 124 / 178 | 19.2 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -28.2% | 2018-12-24 | 1.28 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.2% | -31.1% | 2019-02-20 | 1.18 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +27.2% | -29.3% | 2018-12-24 | 1.31 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +31.9% | -34.1% | 2020-03-18 | 1.29 | 579 | 51% | +20.2% | +0.6% | 14% | 2% | 153 / 194 | 20.5 | 32 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +27.3% | -35.5% | 2026-11-25 | 1.23 | 1048 | 37% | +8.0% | -3.0% | 7% | 0% | 56 / 94 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +26.1% | -33.1% | 2026-11-25 | 1.23 | 1048 | 37% | +8.0% | -3.0% | 7% | 0% | 56 / 94 | 17.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -29.8% | 2026-11-25 | 1.22 | 922 | 39% | +8.5% | -2.5% | 7% | 0% | 73 / 101 | 17.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -30.1% | 2023-02-21 | 1.29 | 624 | 43% | +13.0% | -3.1% | 11% | 0% | 97 / 140 | 16.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -29.5% | 2023-02-21 | 1.32 | 624 | 43% | +13.0% | -3.1% | 11% | 0% | 97 / 140 | 16.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -30.1% | 2018-12-24 | 1.20 | 561 | 42% | +10.5% | -3.9% | 10% | 0% | 97 / 137 | 14.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -29.5% | 2023-02-21 | 1.31 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -28.7% | 2023-02-21 | 1.36 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.0% | -27.6% | 2023-02-22 | 1.37 | 522 | 48% | +16.8% | -1.6% | 13% | 2% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -33.4% | 2019-01-03 | 1.17 | 488 | 45% | +12.3% | -2.9% | 12% | 0% | 112 / 156 | 14.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.7% | -28.7% | 2023-02-21 | 1.34 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -32.2% | 2019-02-22 | 1.23 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.4% | -29.3% | 2022-02-22 | 1.36 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.6% | -33.3% | 2022-06-16 | 1.34 | 522 | 48% | +16.9% | -1.4% | 13% | 1% | 122 / 168 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.9% | -26.7% | 2023-02-21 | 1.50 | 725 | 49% | +19.5% | -0.7% | 14% | 1% | 118 / 162 | 21.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.9% | -27.4% | 2025-04-07 | 1.50 | 725 | 49% | +18.9% | -0.5% | 14% | 1% | 118 / 162 | 21.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.3% | -27.6% | 2023-02-21 | 1.62 | 725 | 49% | +19.5% | -0.7% | 14% | 1% | 118 / 162 | 21.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.6% | -27.4% | 2025-04-07 | 1.60 | 725 | 49% | +18.9% | -0.5% | 14% | 1% | 118 / 162 | 21.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.8% | -28.0% | 2023-02-21 | 1.33 | 623 | 48% | +17.8% | -1.3% | 13% | 1% | 130 / 172 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -27.0% | 2023-02-21 | 1.36 | 623 | 48% | +17.8% | -1.3% | 13% | 1% | 130 / 172 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -27.9% | 2023-05-24 | 1.26 | 633 | 47% | +13.5% | -1.8% | 12% | 1% | 117 / 156 | 18.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.1% | -32.7% | 2023-05-02 | 1.21 | 468 | 48% | +15.9% | -1.2% | 11% | 1% | 118 / 159 | 13.7 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.4% | -32.1% | 2023-05-02 | 1.21 | 468 | 48% | +15.9% | -1.2% | 11% | 1% | 118 / 159 | 13.7 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -33.0% | 2018-12-24 | 1.11 | 443 | 49% | +13.8% | -0.5% | 11% | 0% | 118 / 155 | 12.6 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +31.0% | -28.7% | 2016-02-09 | 1.34 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -28.2% | 2016-02-09 | 1.37 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -28.1% | 2023-02-10 | 1.29 | 536 | 50% | +16.6% | +0.0% | 12% | 1% | 123 / 177 | 17.3 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -25.6% | 2023-02-10 | 1.35 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.9% | -30.9% | 2019-02-13 | 1.23 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +28.3% | -28.5% | 2022-05-09 | 1.37 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +33.6% | -32.0% | 2022-06-14 | 1.36 | 521 | 52% | +20.7% | +0.7% | 14% | 2% | 153 / 197 | 18.8 | 29 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +25.8% | -33.7% | 2026-11-25 | 1.19 | 1155 | 36% | +7.7% | -2.9% | 7% | 0% | 57 / 95 | 20.0 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +24.8% | -30.2% | 2026-11-25 | 1.20 | 1155 | 36% | +7.7% | -2.9% | 7% | 0% | 57 / 95 | 20.0 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -27.6% | 2023-02-21 | 1.20 | 1024 | 38% | +8.2% | -2.5% | 7% | 0% | 73 / 102 | 19.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.0% | -30.1% | 2023-02-21 | 1.23 | 690 | 43% | +12.6% | -3.3% | 11% | 0% | 98 / 141 | 17.8 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.5% | -29.4% | 2023-02-21 | 1.26 | 690 | 43% | +12.6% | -3.3% | 11% | 0% | 98 / 141 | 17.8 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -27.4% | 2023-02-21 | 1.15 | 624 | 42% | +10.1% | -4.0% | 10% | 0% | 97 / 139 | 15.8 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.0% | -29.4% | 2023-02-21 | 1.25 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -28.7% | 2023-02-21 | 1.29 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -27.2% | 2023-02-22 | 1.29 | 577 | 48% | +16.0% | -1.7% | 12% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -27.8% | 2023-02-21 | 1.16 | 543 | 45% | +11.9% | -2.9% | 11% | 0% | 110 / 157 | 15.6 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -28.7% | 2023-02-21 | 1.28 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -30.5% | 2019-02-21 | 1.18 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.4% | -29.3% | 2022-02-22 | 1.30 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.1% | -34.4% | 2020-03-23 | 1.27 | 577 | 47% | +16.2% | -1.7% | 13% | 1% | 118 / 167 | 17.7 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.5% | -26.7% | 2023-02-21 | 1.46 | 777 | 49% | +19.1% | -0.8% | 14% | 1% | 118 / 163 | 23.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.4% | -26.6% | 2025-04-07 | 1.45 | 777 | 49% | +18.5% | -0.7% | 14% | 1% | 118 / 163 | 23.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.8% | -27.5% | 2023-02-21 | 1.57 | 777 | 49% | +19.1% | -0.8% | 14% | 1% | 118 / 163 | 23.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.8% | -26.9% | 2023-10-26 | 1.55 | 777 | 49% | +18.5% | -0.7% | 14% | 1% | 118 / 163 | 23.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.7% | -27.3% | 2023-02-21 | 1.27 | 685 | 48% | +16.4% | -1.7% | 13% | 1% | 127 / 172 | 21.6 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -26.2% | 2023-02-21 | 1.31 | 685 | 48% | +16.4% | -1.7% | 13% | 1% | 127 / 172 | 21.6 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -26.1% | 2023-02-21 | 1.24 | 693 | 47% | +12.7% | -1.8% | 12% | 1% | 117 / 158 | 20.0 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.6% | -31.7% | 2023-05-02 | 1.20 | 522 | 47% | +14.4% | -1.6% | 11% | 1% | 118 / 160 | 15.4 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.3% | -31.1% | 2023-05-02 | 1.20 | 522 | 47% | +14.4% | -1.6% | 11% | 1% | 118 / 160 | 15.4 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.7% | 2016-05-05 | 1.15 | 494 | 48% | +12.7% | -0.7% | 12% | 0% | 118 / 157 | 14.3 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +28.4% | -28.1% | 2016-02-09 | 1.28 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +27.6% | -27.6% | 2016-02-09 | 1.31 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -27.1% | 2018-11-20 | 1.22 | 597 | 50% | +15.6% | +0.0% | 12% | 1% | 125 / 180 | 19.6 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -26.2% | 2018-12-24 | 1.30 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -30.8% | 2019-02-13 | 1.19 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +26.4% | -27.6% | 2022-05-09 | 1.31 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +31.2% | -31.5% | 2020-03-18 | 1.29 | 582 | 52% | +19.2% | +0.7% | 14% | 1% | 153 / 199 | 21.1 | 33 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +30.3% | +31.9% | +32.2% | +31.9% | +27.9% | +45.0% | +26.9% | +23.1% | +13.4% |
| 2013 | +42.9% | +58.8% | +60.1% | +58.8% | +60.0% | +56.7% | +54.0% | +51.6% | +29.6% |
| 2014 | +21.1% | +29.1% | +24.0% | +29.1% | +27.6% | +27.5% | +31.5% | +18.6% | +11.4% |
| 2015 | +13.2% | +7.9% | +9.2% | +7.9% | +4.7% | +11.2% | +9.2% | +9.9% | -0.7% |
| 2016 | +1.3% | +8.4% | +8.1% | +8.4% | +8.1% | +8.4% | +6.3% | +2.2% | +9.5% |
| 2017 | +65.8% | +80.0% | +81.5% | +80.0% | +79.6% | +80.1% | +67.6% | +63.2% | +19.4% |
| 2018 | -6.4% | +1.8% | +2.5% | +2.2% | +2.2% | +3.1% | +6.5% | +10.8% | -6.2% |
| 2019 | +40.7% | +43.8% | +43.7% | +40.1% | +43.8% | +42.2% | +31.1% | +30.3% | +28.9% |
| 2020 | +93.7% | +112.3% | +117.2% | +118.0% | +120.6% | +120.7% | +102.8% | +78.3% | +16.3% |
| 2021 | +32.5% | +30.4% | +29.0% | +28.0% | +28.0% | +26.5% | +51.5% | +54.7% | +26.9% |
| 2022 | -15.8% | -18.4% | -17.6% | -19.5% | -18.4% | -16.5% | -17.1% | -17.0% | -19.4% |
| 2023 | +17.9% | +16.4% | +14.5% | +16.6% | +15.5% | +15.8% | +24.9% | +23.4% | +24.2% |
| 2024 | +35.6% | +39.9% | +42.6% | +42.5% | +42.1% | +35.3% | +48.1% | +46.3% | +23.3% |
| 2025 | +34.1% | +17.0% | +20.4% | +13.9% | +17.4% | +16.8% | +15.5% | +20.8% | +16.4% |
| 2026 | +2.1% | +13.9% | +11.8% | +15.8% | +15.4% | +16.6% | +19.3% | +19.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +26.3% | +21.9% | +19.3% | +21.9% | +19.1% | +24.8% | +13.1% | +9.3% | +13.4% |
| 2013 | +46.7% | +59.4% | +52.8% | +59.4% | +60.5% | +53.5% | +58.5% | +59.2% | +29.6% |
| 2014 | +23.3% | +20.9% | +21.0% | +20.9% | +21.2% | +18.9% | +19.9% | +16.5% | +11.4% |
| 2015 | +17.0% | +15.3% | +14.4% | +15.3% | +11.7% | +15.4% | +16.5% | +16.0% | -0.7% |
| 2016 | +1.4% | +5.5% | +5.5% | +5.5% | +0.5% | +5.1% | -1.3% | -2.2% | +9.5% |
| 2017 | +64.1% | +76.5% | +75.9% | +76.5% | +76.2% | +74.7% | +65.8% | +61.7% | +19.4% |
| 2018 | -2.3% | +7.3% | +6.3% | +7.1% | +9.4% | +6.3% | +13.4% | +13.1% | -6.2% |
| 2019 | +42.5% | +44.4% | +44.6% | +46.5% | +44.7% | +46.8% | +40.8% | +38.0% | +28.9% |
| 2020 | +86.1% | +118.4% | +106.3% | +116.1% | +105.3% | +106.2% | +121.6% | +87.8% | +16.3% |
| 2021 | +26.6% | +22.6% | +22.3% | +21.8% | +20.7% | +22.3% | +31.7% | +31.3% | +26.9% |
| 2022 | -14.9% | -17.2% | -17.4% | -17.6% | -17.2% | -16.8% | -16.3% | -15.8% | -19.4% |
| 2023 | +19.2% | +33.4% | +37.6% | +32.4% | +32.1% | +32.5% | +41.5% | +42.2% | +24.2% |
| 2024 | +42.9% | +54.4% | +54.0% | +55.6% | +50.7% | +48.3% | +55.9% | +50.7% | +23.3% |
| 2025 | +34.1% | +27.0% | +30.9% | +21.4% | +28.9% | +23.3% | +27.6% | +30.3% | +16.4% |
| 2026 | -0.6% | +6.6% | +8.9% | +9.9% | +7.9% | +5.4% | +12.4% | +15.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +30.0% | +33.3% | +33.6% | +33.3% | +29.5% | +45.2% | +26.8% | +23.0% | +13.4% |
| 2013 | +48.1% | +66.8% | +69.0% | +66.8% | +68.7% | +64.7% | +60.2% | +57.2% | +29.6% |
| 2014 | +24.1% | +36.6% | +30.1% | +36.6% | +33.7% | +34.4% | +38.8% | +24.2% | +11.4% |
| 2015 | +12.4% | +6.6% | +8.1% | +6.6% | +3.1% | +10.3% | +7.0% | +8.8% | -0.7% |
| 2016 | +0.7% | +8.1% | +7.9% | +8.1% | +7.8% | +8.2% | +6.0% | +2.1% | +9.5% |
| 2017 | +69.4% | +80.8% | +82.3% | +80.8% | +80.7% | +80.9% | +68.1% | +64.5% | +19.4% |
| 2018 | -6.5% | +2.8% | +3.8% | +3.4% | +3.3% | +4.1% | +7.2% | +10.8% | -6.2% |
| 2019 | +40.3% | +41.8% | +42.0% | +38.0% | +41.8% | +39.8% | +30.5% | +29.3% | +28.9% |
| 2020 | +97.6% | +117.6% | +123.2% | +124.3% | +127.6% | +127.9% | +108.5% | +84.1% | +16.3% |
| 2021 | +32.3% | +29.2% | +27.4% | +25.3% | +26.5% | +25.1% | +48.3% | +51.8% | +26.9% |
| 2022 | -16.0% | -19.0% | -18.1% | -20.0% | -19.0% | -17.0% | -17.5% | -17.4% | -19.4% |
| 2023 | +17.3% | +15.2% | +13.5% | +15.6% | +14.3% | +14.3% | +24.4% | +23.3% | +24.2% |
| 2024 | +37.1% | +40.9% | +43.7% | +43.4% | +42.9% | +35.2% | +46.8% | +45.2% | +23.3% |
| 2025 | +36.7% | +12.7% | +16.3% | +9.5% | +13.6% | +12.6% | +11.7% | +17.0% | +16.4% |
| 2026 | +7.4% | +14.1% | +11.9% | +16.1% | +15.3% | +16.8% | +19.2% | +19.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +40.4% | +114.6% | +16.0% | +59.5% |  | +57.6% |
| G15.Q75.G67 | daily | monthly EW | storm | +40.0% | +113.6% | +16.6% | +55.7% |  | +56.5% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +39.3% | +135.4% | +14.5% | +54.9% |  | +61.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +39.8% | +131.3% | +14.4% | +50.5% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +47.3% | +134.4% | +17.4% | +58.1% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +47.5% | +130.8% | +18.1% | +54.0% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +45.2% | +128.0% | +22.3% | +51.1% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +47.3% | +116.1% | +18.9% | +50.5% |  | +58.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +49.2% | +117.2% | +19.6% | +50.5% |  | +59.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +55.8% | +107.5% | +28.3% | +42.4% |  | +58.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +49.1% | +118.4% | +23.2% | +45.9% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +50.3% | +132.2% | +22.0% | +55.4% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +47.3% | +131.2% | +22.0% | +53.9% |  | +63.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +51.0% | +131.1% | +19.8% | +53.4% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.5% | +99.6% | +17.3% | +42.2% |  | +48.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.6% | +72.2% | +16.6% | +31.0% |  | +35.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.4% | +110.3% | +18.7% | +47.1% |  | +53.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +53.9% | +155.6% | +22.2% | +64.5% |  | +74.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +26.7% | +86.4% | +15.0% | +35.0% |  | +40.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +30.1% | +101.8% | +20.5% | +33.1% |  | +46.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +26.7% | +83.7% | +15.3% | +35.0% |  | +40.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +28.3% | +110.1% | +21.9% | +44.5% |  | +51.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +81.7% | +220.3% | +15.6% | +84.8% |  | +100.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +60.2% | +143.1% | +17.5% | +64.1% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +59.2% | +143.0% | +17.3% | +58.8% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +47.3% | +105.2% | +18.1% | +54.3% |  | +56.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +52.3% | +121.1% | +18.1% | +57.4% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +68.5% | +153.1% | +18.1% | +74.0% |  | +78.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +57.3% | +137.7% | +18.1% | +60.8% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +73.8% | +171.4% | +18.1% | +77.6% |  | +85.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +73.6% | +169.2% | +18.1% | +78.1% |  | +84.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +54.6% | +128.4% | +18.1% | +58.5% |  | +64.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +72.8% | +165.6% | +18.1% | +76.6% |  | +83.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +78.3% | +184.7% | +18.1% | +82.1% |  | +90.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +78.4% | +184.7% | +18.1% | +83.9% |  | +91.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +47.5% | +130.8% | +17.9% | +54.0% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +81.7% | +220.3% | +17.9% | +84.8% |  | +101.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +81.7% | +220.3% | +18.1% | +84.8% |  | +101.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +47.5% | +130.8% | +15.6% | +54.0% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +47.5% | +130.8% | +36.4% | +54.0% |  | +67.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +47.5% | +130.8% | +12.0% | +54.0% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +47.5% | +130.8% | +15.6% | +54.0% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +47.5% | +130.8% | +35.0% | +54.0% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +47.5% | +130.8% | +21.1% | +54.0% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +81.7% | +220.3% | +21.1% | +84.8% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +81.7% | +220.3% | +42.4% | +84.8% |  | +107.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +81.7% | +220.3% | +19.0% | +84.8% |  | +101.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +81.7% | +220.3% | +21.1% | +84.8% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +81.7% | +220.3% | +41.0% | +84.8% |  | +106.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +60.4% | +189.5% | +40.9% | +84.8% |  | +93.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +70.4% | +216.7% | +41.0% | +84.8% |  | +103.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +78.3% | +220.3% | +41.0% | +84.8% |  | +106.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +80.6% | +220.3% | +41.0% | +84.8% |  | +106.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +43.5% | +128.0% | +14.8% | +60.9% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +43.6% | +124.8% | +15.7% | +57.1% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +49.0% | +149.4% | +19.4% | +67.2% |  | +71.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +74.0% | +209.2% | +28.8% | +89.6% |  | +100.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.0% | +126.6% | +12.4% | +64.0% |  | +59.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.8% | +125.0% | +12.7% | +61.4% |  | +58.2% |
| G15.Q75.G67 | month-end | drift | storm | +49.5% | +120.3% | +18.3% | +61.6% |  | +62.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +49.5% | +115.5% | +19.2% | +58.4% |  | +60.7% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +34.1% | +87.2% | +18.4% | +45.4% |  | +46.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +20.1% | +62.2% | +17.6% | +33.0% |  | +33.2% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +36.9% | +99.5% | +21.4% | +50.5% |  | +52.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +55.6% | +144.0% | +23.7% | +69.8% |  | +73.3% |
| Db8x4.Q75x50.Dn30x5 | daily | drift | storm | +48.4% | +171.7% | +26.2% | +69.5% |  | +79.0% |
| Db8x4.Q75x50.Dn30x5 | daily | monthly EW | storm | +50.0% | +170.5% | +27.1% | +62.8% |  | +77.6% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +53.8% | +171.4% | +19.5% | +36.2% |  | +70.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +55.3% | +166.7% | +19.2% | +36.7% |  | +69.5% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +50.9% | +158.9% | +15.7% | +49.7% |  | +68.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +52.8% | +153.8% | +16.9% | +49.3% |  | +68.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.6% | +149.9% | +21.2% | +46.1% |  | +66.9% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.6% | +118.6% | +15.0% | +35.5% |  | +51.7% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.7% | +87.5% | +13.1% | +22.5% |  | +36.7% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +41.2% | +129.9% | +13.2% | +39.0% |  | +55.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +60.7% | +180.2% | +17.3% | +57.1% |  | +78.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +47.0% | +175.4% | +18.2% | +68.6% |  | +77.3% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +48.4% | +170.7% | +19.7% | +64.5% |  | +75.8% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +51.6% | +181.2% | +6.8% | +56.9% |  | +74.1% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +53.2% | +179.7% | +6.6% | +50.0% |  | +72.4% |
| Db8x4.Q75x50.Dn30x5 | month-end | drift | storm | +52.7% | +168.2% | +33.8% | +70.0% |  | +81.2% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm | +53.8% | +158.2% | +34.2% | +64.7% |  | +77.7% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +37.1% | +117.2% | +32.3% | +50.3% |  | +59.2% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +21.9% | +82.1% | +30.2% | +36.7% |  | +42.7% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +40.5% | +130.8% | +31.0% | +55.0% |  | +64.4% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | none | +61.4% | +190.5% | +34.4% | +75.2% |  | +90.4% |
| Db8x4.Q75x50.Dn30x3 | daily | drift | storm | +49.1% | +153.7% | +29.8% | +69.7% |  | +75.6% |
| Db8x4.Q75x50.Dn30x3 | daily | monthly EW | storm | +51.1% | +152.7% | +31.6% | +62.3% |  | +74.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | drift | storm | +54.3% | +178.6% | +18.2% | +37.5% |  | +72.1% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | monthly EW | storm | +55.5% | +173.8% | +17.7% | +38.2% |  | +71.3% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | drift | storm | +51.2% | +167.5% | +14.0% | +52.4% |  | +71.3% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm | +52.9% | +161.7% | +15.1% | +52.3% |  | +70.5% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.1% | +157.5% | +19.1% | +49.8% |  | +69.1% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.6% | +125.4% | +13.0% | +37.6% |  | +53.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.5% | +93.4% | +10.8% | +23.9% |  | +37.9% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | trend half | +41.1% | +137.7% | +6.6% | +41.3% |  | +56.7% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | none | +60.7% | +190.2% | +10.4% | +60.4% |  | +80.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | drift | storm | +49.0% | +155.9% | +19.7% | +71.9% |  | +74.1% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | monthly EW | storm | +50.2% | +151.8% | +21.4% | +68.0% |  | +72.9% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.5% | +155.8% | +9.2% | +62.1% |  | +67.2% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +43.3% | +153.8% | +9.3% | +55.1% |  | +65.4% |
| Db8x4.Q75x50.Dn30x3 | month-end | drift | storm | +54.2% | +154.2% | +37.9% | +74.4% |  | +80.2% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm | +55.3% | +143.3% | +38.5% | +69.6% |  | +76.7% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend half | +37.2% | +110.4% | +35.5% | +53.5% |  | +59.2% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend out | +20.9% | +81.3% | +32.5% | +38.5% |  | +43.3% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | trend half | +41.1% | +123.0% | +31.7% | +58.6% |  | +63.6% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | none | +63.9% | +172.5% | +35.4% | +80.8% |  | +88.1% |
| Db8x4.Q75x50.Dn25x5 | daily | drift | storm | +45.8% | +175.3% | +26.8% | +70.4% |  | +79.6% |
| Db8x4.Q75x50.Dn25x5 | daily | monthly EW | storm | +47.5% | +173.1% | +27.7% | +62.9% |  | +77.8% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | drift | storm | +50.4% | +179.7% | +20.1% | +42.1% |  | +73.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | monthly EW | storm | +52.0% | +174.8% | +19.5% | +42.1% |  | +72.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | drift | storm | +46.9% | +167.4% | +16.0% | +54.2% |  | +71.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm | +49.0% | +161.3% | +17.1% | +53.1% |  | +70.2% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +46.8% | +156.8% | +20.8% | +51.7% |  | +69.0% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.8% | +125.0% | +16.0% | +39.6% |  | +53.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.9% | +93.0% | +14.8% | +26.8% |  | +38.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | trend half | +37.3% | +136.0% | +12.0% | +43.0% |  | +57.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | none | +56.7% | +186.6% | +13.6% | +60.6% |  | +79.4% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | drift | storm | +44.8% | +170.3% | +18.5% | +68.7% |  | +75.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | monthly EW | storm | +46.2% | +165.3% | +19.8% | +64.1% |  | +73.8% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.7% | +179.5% | +6.9% | +55.7% |  | +72.5% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.5% | +178.9% | +6.6% | +47.8% |  | +70.7% |
| Db8x4.Q75x50.Dn25x5 | month-end | drift | storm | +54.6% | +167.1% | +33.9% | +68.0% |  | +80.9% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm | +56.3% | +157.5% | +33.2% | +62.7% |  | +77.4% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend half | +39.2% | +115.3% | +31.9% | +49.0% |  | +58.8% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend out | +23.7% | +79.3% | +30.5% | +36.0% |  | +42.4% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | trend half | +42.7% | +128.3% | +29.8% | +53.6% |  | +63.6% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | none | +64.0% | +188.7% | +30.8% | +72.8% |  | +89.1% |
| Db8x2.Q75x50.Dn30x5 | daily | drift | storm | +48.1% | +156.3% | +25.1% | +71.1% |  | +75.1% |
| Db8x2.Q75x50.Dn30x5 | daily | monthly EW | storm | +49.8% | +155.1% | +26.5% | +65.3% |  | +74.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +53.4% | +182.3% | +17.9% | +35.9% |  | +72.4% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +55.0% | +177.3% | +17.7% | +36.4% |  | +71.6% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +50.9% | +171.4% | +14.9% | +50.5% |  | +71.9% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +52.8% | +165.3% | +16.1% | +49.9% |  | +71.0% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.6% | +161.4% | +20.4% | +46.7% |  | +69.8% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.6% | +128.7% | +14.2% | +35.6% |  | +54.0% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.7% | +96.5% | +12.2% | +22.3% |  | +38.6% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +41.2% | +140.6% | +12.3% | +39.2% |  | +58.4% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +60.7% | +193.0% | +16.4% | +57.8% |  | +82.0% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +47.5% | +159.6% | +17.9% | +69.7% |  | +73.7% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +48.9% | +154.4% | +19.6% | +66.2% |  | +72.3% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +51.2% | +166.8% | +7.3% | +62.5% |  | +72.0% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.9% | +165.7% | +7.2% | +56.8% |  | +70.6% |
| Db8x2.Q75x50.Dn30x5 | month-end | drift | storm | +53.3% | +153.7% | +32.0% | +72.1% |  | +77.8% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm | +54.4% | +142.9% | +33.0% | +66.9% |  | +74.3% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +37.6% | +109.8% | +30.7% | +51.5% |  | +57.4% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +22.4% | +80.6% | +28.4% | +37.1% |  | +42.1% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +41.1% | +123.3% | +29.5% | +56.4% |  | +62.6% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | none | +62.1% | +174.1% | +33.2% | +77.8% |  | +86.8% |
| Db8x4.Q75x33.Dn30x5 | daily | drift | storm | +53.3% | +152.4% | +23.4% | +65.3% |  | +73.6% |
| Db8x4.Q75x33.Dn30x5 | daily | monthly EW | storm | +54.9% | +150.9% | +24.6% | +61.1% |  | +72.9% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | drift | storm | +53.0% | +185.2% | +18.3% | +35.6% |  | +73.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +54.9% | +180.5% | +18.2% | +35.8% |  | +72.3% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | drift | storm | +48.9% | +173.1% | +15.0% | +49.4% |  | +71.6% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +51.2% | +166.7% | +16.5% | +48.8% |  | +70.8% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +49.0% | +161.0% | +21.0% | +45.6% |  | +69.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.1% | +126.8% | +14.3% | +35.1% |  | +53.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.2% | +92.0% | +12.0% | +22.1% |  | +37.1% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +39.6% | +138.3% | +12.4% | +38.6% |  | +57.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +59.0% | +193.6% | +16.8% | +56.6% |  | +81.5% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +51.6% | +160.1% | +17.2% | +65.9% |  | +73.7% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +53.1% | +154.8% | +18.9% | +63.3% |  | +72.5% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +50.9% | +166.8% | +6.0% | +56.7% |  | +70.1% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.4% | +165.8% | +6.1% | +54.0% |  | +69.6% |
| Db8x4.Q75x33.Dn30x5 | month-end | drift | storm | +56.4% | +157.2% | +32.5% | +68.6% |  | +78.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm | +57.3% | +145.5% | +33.3% | +64.6% |  | +75.2% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend half | +38.7% | +110.6% | +31.2% | +50.4% |  | +57.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend out | +22.0% | +79.9% | +29.1% | +37.0% |  | +42.0% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | trend half | +42.6% | +122.9% | +30.0% | +55.2% |  | +62.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | none | +66.0% | +174.0% | +33.5% | +75.1% |  | +87.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +45.3% | +174.9% | +30.9% | +67.5% |  | +79.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +45.8% | +170.8% | +30.0% | +59.9% |  | +76.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +39.9% | +158.7% | +26.8% | +34.9% |  | +65.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +39.4% | +152.3% | +24.7% | +35.4% |  | +62.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +38.8% | +152.5% | +25.2% | +48.0% |  | +66.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +39.0% | +148.9% | +25.6% | +47.1% |  | +65.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +37.9% | +143.1% | +30.0% | +46.0% |  | +64.2% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.2% | +115.8% | +23.1% | +33.2% |  | +49.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.5% | +86.3% | +20.6% | +20.1% |  | +34.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +28.5% | +128.1% | +17.3% | +36.4% |  | +52.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +46.1% | +177.2% | +21.1% | +54.2% |  | +74.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +43.4% | +158.6% | +24.8% | +66.5% |  | +73.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +44.0% | +154.7% | +25.4% | +61.8% |  | +71.5% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.7% | +172.0% | +11.5% | +57.8% |  | +71.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.6% | +167.8% | +10.8% | +50.7% |  | +68.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +49.9% | +163.4% | +42.8% | +67.8% |  | +81.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +49.8% | +156.7% | +42.6% | +61.8% |  | +77.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +33.8% | +114.1% | +40.0% | +47.0% |  | +58.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +19.3% | +77.8% | +37.4% | +33.1% |  | +41.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +37.2% | +128.9% | +38.0% | +51.8% |  | +64.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +57.2% | +192.5% | +40.6% | +72.4% |  | +90.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +42.1% | +134.1% | +31.3% | +78.1% |  | +71.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +42.7% | +130.8% | +30.7% | +71.0% |  | +68.8% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +38.7% | +134.4% | +25.1% | +46.0% |  | +61.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +38.8% | +128.6% | +23.0% | +44.8% |  | +58.8% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +38.1% | +131.0% | +24.0% | +54.6% |  | +61.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +38.8% | +126.3% | +24.2% | +53.1% |  | +60.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +37.0% | +122.8% | +28.6% | +52.0% |  | +60.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.6% | +97.0% | +21.3% | +39.0% |  | +45.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.5% | +70.8% | +18.4% | +25.7% |  | +31.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +27.9% | +108.2% | +15.6% | +42.4% |  | +48.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +46.0% | +152.1% | +19.7% | +60.6% |  | +69.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +38.3% | +126.1% | +25.8% | +71.2% |  | +65.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +38.5% | +120.7% | +26.4% | +66.4% |  | +63.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +42.7% | +136.1% | +11.3% | +71.4% |  | +65.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +42.0% | +133.3% | +10.7% | +64.9% |  | +62.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +46.5% | +130.4% | +43.4% | +70.1% |  | +72.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +46.8% | +123.4% | +43.3% | +63.5% |  | +69.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +31.2% | +94.9% | +39.7% | +48.6% |  | +53.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +17.0% | +69.4% | +36.2% | +34.6% |  | +39.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +34.6% | +108.9% | +37.8% | +53.4% |  | +58.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +54.1% | +155.8% | +41.3% | +74.0% |  | +81.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm [executed one close later] | -28.5% | -19.4% | -22.3% | -19.3% | -21.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.8% | -19.8% | -19.7% | -16.4% | -22.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -28.0% | -19.8% | -18.9% | -16.0% | -21.0% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.3% | -21.3% | -20.0% | -14.9% | -23.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.4% | -20.9% | -20.5% | -16.6% | -24.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -29.1% | -19.8% | -21.4% | -16.2% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.0% | -19.8% | -21.4% | -15.9% | -22.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.2% | -19.6% | -21.4% | -15.8% | -23.3% |
| G15.Q75.G67 | storm + trend half | -27.2% | -14.9% | -21.0% | -13.8% | -20.0% |
| G15.Q75.G67 | storm + trend out | -27.2% | -9.7% | -21.0% | -12.4% | -18.1% |
| G15.Q75.G67 | trend half | -28.6% | -21.9% | -30.2% | -15.6% | -20.0% |
| G15.Q75.G67 | none | -30.5% | -32.9% | -37.7% | -19.3% | -22.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.7% | -12.1% | -19.9% | -11.4% | -15.9% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -23.0% | -14.4% | -21.0% | -11.8% | -20.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.7% | -12.1% | -25.5% | -11.4% | -15.9% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -24.9% | -17.6% | -19.0% | -15.8% | -15.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 1x all | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x all | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all | -27.6% | -19.7% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in V windows | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -27.6% | -19.9% | -21.0% | -15.8% | -22.3% |
| Db8x4.Q75x50.Dn30x5 | storm | -25.1% | -21.7% | -26.1% | -23.4% | -24.6% |
| Db8x4.Q75x50.Dn30x5 | storm [executed one close later] | -26.9% | -20.6% | -27.1% | -25.0% | -23.5% |
| Db8x4.Q75x50.Dn30x5 | storm + trend half | -27.6% | -17.6% | -26.1% | -20.3% | -22.2% |
| Db8x4.Q75x50.Dn30x5 | storm + trend out | -30.7% | -13.4% | -26.1% | -17.1% | -19.8% |
| Db8x4.Q75x50.Dn30x5 | trend half | -28.6% | -23.3% | -30.6% | -20.9% | -22.2% |
| Db8x4.Q75x50.Dn30x5 | none | -27.3% | -32.7% | -34.0% | -24.6% | -24.6% |
| Db8x4.Q75x50.Dn30x3 | storm | -25.1% | -22.2% | -25.7% | -24.0% | -25.9% |
| Db8x4.Q75x50.Dn30x3 | storm [executed one close later] | -26.9% | -20.8% | -26.4% | -25.3% | -25.2% |
| Db8x4.Q75x50.Dn30x3 | storm + trend half | -27.5% | -17.7% | -25.7% | -20.9% | -23.5% |
| Db8x4.Q75x50.Dn30x3 | storm + trend out | -30.6% | -13.3% | -25.7% | -17.9% | -21.3% |
| Db8x4.Q75x50.Dn30x3 | trend half | -28.5% | -24.0% | -28.8% | -21.4% | -23.5% |
| Db8x4.Q75x50.Dn30x3 | none | -27.2% | -34.0% | -31.6% | -24.9% | -25.9% |
| Db8x4.Q75x50.Dn25x5 | storm | -25.1% | -21.7% | -27.1% | -23.2% | -23.9% |
| Db8x4.Q75x50.Dn25x5 | storm [executed one close later] | -26.9% | -20.7% | -28.3% | -24.3% | -22.2% |
| Db8x4.Q75x50.Dn25x5 | storm + trend half | -27.6% | -17.5% | -27.1% | -19.6% | -21.3% |
| Db8x4.Q75x50.Dn25x5 | storm + trend out | -30.7% | -13.2% | -27.1% | -16.1% | -20.8% |
| Db8x4.Q75x50.Dn25x5 | trend half | -28.6% | -23.9% | -31.7% | -20.3% | -21.3% |
| Db8x4.Q75x50.Dn25x5 | none | -27.3% | -33.9% | -35.1% | -24.5% | -23.9% |
| Db8x2.Q75x50.Dn30x5 | storm | -25.1% | -22.2% | -26.1% | -23.7% | -23.0% |
| Db8x2.Q75x50.Dn30x5 | storm [executed one close later] | -26.9% | -21.0% | -27.1% | -25.1% | -21.9% |
| Db8x2.Q75x50.Dn30x5 | storm + trend half | -27.6% | -18.0% | -26.1% | -20.5% | -20.7% |
| Db8x2.Q75x50.Dn30x5 | storm + trend out | -30.7% | -13.9% | -26.1% | -17.4% | -18.3% |
| Db8x2.Q75x50.Dn30x5 | trend half | -28.6% | -23.7% | -30.6% | -21.0% | -20.7% |
| Db8x2.Q75x50.Dn30x5 | none | -27.3% | -33.1% | -34.0% | -24.7% | -23.0% |
| Db8x4.Q75x33.Dn30x5 | storm | -25.1% | -22.6% | -25.0% | -23.4% | -24.2% |
| Db8x4.Q75x33.Dn30x5 | storm [executed one close later] | -26.9% | -21.4% | -27.0% | -25.0% | -23.1% |
| Db8x4.Q75x33.Dn30x5 | storm + trend half | -27.6% | -18.3% | -25.0% | -20.3% | -21.9% |
| Db8x4.Q75x33.Dn30x5 | storm + trend out | -30.7% | -14.0% | -25.0% | -17.1% | -19.6% |
| Db8x4.Q75x33.Dn30x5 | trend half | -28.6% | -24.0% | -28.2% | -20.9% | -21.9% |
| Db8x4.Q75x33.Dn30x5 | none | -27.3% | -33.5% | -31.1% | -24.6% | -24.2% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm | -25.4% | -19.1% | -23.6% | -22.9% | -24.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -26.2% | -18.3% | -23.6% | -24.5% | -22.8% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend half | -27.9% | -15.8% | -23.6% | -19.6% | -22.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend out | -31.1% | -12.5% | -23.6% | -16.4% | -20.8% |
| Db8x4.Q100x50.U75x100.Dn30x5 | trend half | -28.9% | -22.3% | -29.2% | -20.3% | -22.0% |
| Db8x4.Q100x50.U75x100.Dn30x5 | none | -27.4% | -31.6% | -33.2% | -24.1% | -24.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm | -22.7% | -21.3% | -23.5% | -21.9% | -22.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -23.8% | -20.5% | -23.2% | -23.7% | -21.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend half | -25.7% | -17.5% | -23.5% | -18.6% | -20.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend out | -29.5% | -13.8% | -23.5% | -15.3% | -19.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | trend half | -27.3% | -23.8% | -29.2% | -19.3% | -20.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | none | -25.9% | -33.2% | -33.2% | -23.4% | -22.6% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 27%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 17% | +13115% | +121% | 16% | -45% | +1% | +118% | +5882% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +88% | 18% | -65% | -14% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 26% | +3131% | +14% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 56% | +1895% | +203% | 37% | -38% | -14% | +69% | +17% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 16% | +1431% | +233% | 44% | -81% | -10% | +284% | +133% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 35% | +1303% | +234% | 46% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 10 | 37% | +1265% | +95% | 26% | -53% | -11% | +59% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 9 | 50% | +1234% | +122% | 31% | -34% | -13% | +97% | +18% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 76; median capture 37%, median share of time held 44%, median round trips 6, median re-buy price vs the previous exit +24.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 3 | 19% | +13115% | +139% | 18% | -45% | +1% | +118% | +1820% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +88% | 18% | -65% | -14% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 31% | +3131% | +56% | 13% | -48% | -16% | +67% | +39% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PERSISTENT.NS | 2013-02-25 → 2026-12-31 | 13.8 | 5 | 22% | +2827% | +93% | 19% | -56% | -10% | +58% | +59% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 37% | +2783% | +79% | 17% | -59% | -18% | +45% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 12 | 64% | +1895% | +308% | 47% | -38% | -14% | +71% | +11% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 8 | 22% | +1739% | +11% | 4% | -58% | -14% | +37% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 30% | +1577% | +72% | 19% | -56% | -13% | +81% | +36% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-12-11 | 5.7 | 4 | 18% | +1397% | +182% | 38% | -81% | -15% | +284% | +42% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 11 | 43% | +1394% | +358% | 56% | -65% | -16% | +78% | +25% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 35% | +1303% | +234% | 46% | -58% | -16% | +88% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 83; median capture 38%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +46.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-12-30 | 10.9 | 3 | 47% | +10289% | +2061% | 66% | -67% | +1% | +780% | +167% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 61% | +9097% | +939% | 52% | -64% | -11% | +310% | +35% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 17% | +5138% | +141% | 22% | -59% | -16% | +81% | +367% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 2 | 74% | +5097% | +2900% | 86% | -85% | +45% | +1963% | +73% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1386% | 72% | -52% | -27% | +574% | +75% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 66% | +3634% | +210% | 31% | -66% | -15% | +296% | +247% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 3 | 65% | +3565% | +1039% | 68% | -30% | +29% | +478% | +100% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 42% | +3341% | +271% | 37% | -48% | +63% | +128% | +827% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 4 | 62% | +3333% | +856% | 64% | -65% | -13% | +1179% | +36% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 60% | +3002% | +88% | 18% | -60% | -44% | +167% | +38% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 34% | +2576% | +214% | 35% | -56% | -10% | +142% | +52% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +449% | 53% | -69% | -23% | +489% | +13% |
| LRCX | 2015-02-25 → 2026-12-31 | 11.8 | 4 | 27% | +2302% | -70% | -38% | -60% | -48% | +1% | +359% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| CDR.WA | 2013-05-02 → 2021-03-31 | 7.9 | 3 | 28% | +1987% | -4% | -2% | -61% | -60% | +102% | +402% |
| TDG | 2012-10-05 → 2025-12-31 | 13.2 | 3 | 58% | +1964% | +256% | 42% | -63% | +7% | +169% | +141% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 5 | 79% | +1895% | +555% | 63% | -38% | -1% | +103% | +33% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 62% | +1718% | +256% | 44% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 33% | +1576% | +132% | 30% | -38% | +23% | +89% | +623% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 7 | 75% | +1497% | +864% | 82% | -51% | -14% | +574% | +10% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 85% | +1437% | +865% | 83% | -64% | -10% | +1008% | +30% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 35% | +1431% | +102% | 26% | -81% | -10% | +133% | +238% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 38% | +1394% | +125% | 30% | -65% | -16% | +167% | +11% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| URI | 2012-12-24 → 2025-04-30 | 12.3 | 3 | 32% | +1340% | +28% | 9% | -64% | -9% | +54% | +308% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 67% | +1303% | +555% | 71% | -58% | -16% | +176% | +24% |
| AMZN | 2012-08-22 → 2021-12-30 | 9.4 | 6 | 69% | +1287% | +279% | 51% | -34% | -8% | +165% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 72; median capture 37%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 61% | +9097% | +939% | 52% | -64% | -11% | +310% | +35% |
| 6920.T | 2012-02-06 → 2022-08-31 | 10.6 | 2 | 27% | +8761% | +198% | 24% | -64% | +1% | +194% | +2872% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 69% | +5097% | +1837% | 75% | -85% | +19% | +286% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 61% | +4069% | +1170% | 68% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 56% | +3634% | +22% | 6% | -66% | -14% | +54% | +512% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 3 | 65% | +3565% | +1039% | 68% | -30% | +29% | +478% | +100% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 3 | 40% | +3341% | +160% | 27% | -48% | +4% | +63% | +435% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 5 | 36% | +3333% | +101% | 20% | -65% | -13% | +146% | +90% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 34% | +2576% | +214% | 35% | -56% | -10% | +142% | +52% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 60% | +2351% | +361% | 48% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 57% | +2082% | +32% | 9% | -60% | -44% | +167% | +38% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| TDG | 2012-10-05 → 2025-12-31 | 13.2 | 2 | 37% | +1964% | +140% | 29% | -63% | -11% | +169% | +760% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 5 | 79% | +1895% | +555% | 63% | -38% | -1% | +103% | +33% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 7 | 73% | +1497% | +703% | 75% | -51% | -14% | +574% | +11% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 59% | +1443% | +235% | 44% | -48% | -23% | +105% | +24% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 69% | +1437% | +523% | 67% | -64% | -10% | +294% | +55% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 35% | +1431% | +102% | 26% | -81% | -10% | +133% | +238% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 6 | 28% | +1394% | +67% | 19% | -65% | -16% | +167% | -3% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 67% | +1303% | +555% | 71% | -58% | -16% | +176% | +24% |
| AMZN | 2012-08-22 → 2021-12-30 | 9.4 | 6 | 69% | +1287% | +279% | 51% | -34% | -8% | +165% | +19% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 7 | 43% | +1265% | +226% | 45% | -53% | -7% | +129% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 50% | +1252% | +71% | 21% | -48% | -14% | +47% | +16% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 19% | +1218% | +22% | 8% | -58% | -9% | +23% | +273% |
| NIBE-B.ST | 2012-09-18 → 2022-01-14 | 9.3 | 3 | 26% | +1159% | +155% | 37% | -40% | -16% | +183% | +128% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 67; median capture 31%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 23% | +13115% | +345% | 31% | -45% | +1% | +339% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 42% | +9097% | +409% | 36% | -64% | -14% | +230% | +135% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 53% | +5097% | +1975% | 77% | -85% | -23% | +436% | +19% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 32% | +3634% | -15% | -4% | -66% | -17% | +13% | +223% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 30% | +3333% | +105% | 20% | -65% | -13% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 28% | +3131% | +42% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 38% | +2783% | +30% | 8% | -59% | -22% | +45% | +17% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 39% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| TSLA | 2014-02-13 → 2022-04-29 | 8.2 | 3 | 36% | +2081% | +419% | 53% | -61% | -5% | +438% | +108% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 20% | +2059% | -40% | -17% | -73% | -34% | +34% | +1106% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 56% | +1895% | +203% | 37% | -38% | -14% | +69% | +17% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +234% | 43% | -51% | -14% | +104% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 73% | +1577% | +397% | 57% | -62% | -45% | +340% | +33% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +712% | 77% | -64% | -10% | +413% | +22% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 32% | +1431% | +114% | 28% | -81% | -10% | +147% | +223% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 57% | +1331% | +25% | 8% | -48% | -14% | +21% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 43% | +1303% | +465% | 66% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 40% | +1265% | +193% | 41% | -53% | -16% | +145% | +13% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 53% | +1234% | +151% | 35% | -34% | -13% | +139% | +19% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 14% | +1218% | +51% | 16% | -58% | -9% | +34% | +255% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 51% | +1178% | +234% | 47% | -48% | -23% | +105% | +25% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 66; median capture 33%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 23% | +13115% | +345% | 31% | -45% | +1% | +339% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 42% | +9097% | +369% | 34% | -64% | -14% | +230% | +135% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 53% | +5097% | +1975% | 77% | -85% | -23% | +436% | +19% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 32% | +3634% | -14% | -4% | -66% | -16% | +13% | +221% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 30% | +3333% | +105% | 20% | -65% | -13% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 28% | +3131% | +42% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 38% | +2783% | +30% | 8% | -59% | -22% | +45% | +17% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 39% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| TSLA | 2014-02-13 → 2022-04-29 | 8.2 | 3 | 36% | +2081% | +419% | 53% | -61% | -5% | +438% | +108% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 56% | +1895% | +203% | 37% | -38% | -14% | +69% | +17% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +234% | 43% | -51% | -14% | +104% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 5 | 67% | +1577% | +291% | 48% | -62% | -45% | +317% | +32% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 21% | +1431% | +164% | 36% | -81% | -10% | +204% | +176% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 57% | +1331% | +25% | 8% | -48% | -14% | +21% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 43% | +1303% | +465% | 66% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 40% | +1265% | +193% | 41% | -53% | -16% | +145% | +13% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 53% | +1234% | +151% | 35% | -34% | -13% | +139% | +19% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 14% | +1218% | +51% | 16% | -58% | -9% | +34% | +255% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 70; median capture 34%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 4 | 34% | +13115% | +932% | 48% | -45% | -4% | +339% | +167% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 40% | +9097% | +448% | 38% | -64% | -11% | +230% | +81% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 47% | +5097% | +1262% | 66% | -85% | -23% | +333% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 9% | +4658% | +15% | 4% | -59% | -19% | +82% | +393% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 36% | +3999% | +22% | 5% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 31% | +3634% | +28% | 7% | -66% | -15% | +25% | +137% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 8 | 49% | +3333% | +408% | 46% | -65% | -13% | +320% | +33% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 26% | +3131% | +14% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 4 | 50% | +2715% | +469% | 52% | -46% | -9% | +210% | +27% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 38% | +2351% | +50% | 13% | -69% | -27% | +75% | +14% |
| TSLA | 2014-02-13 → 2022-02-28 | 8.0 | 3 | 34% | +2080% | +466% | 56% | -61% | -5% | +438% | +101% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 56% | +1895% | +203% | 37% | -38% | -14% | +69% | +17% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +400% | 54% | -69% | -17% | +158% | +114% |
| CDR.WA | 2013-05-02 → 2018-10-31 | 5.5 | 2 | 28% | +1694% | +161% | 33% | -37% | +30% | +102% | +586% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| LRCX | 2017-08-17 → 2026-10-22 | 9.2 | 3 | 8% | +1541% | -22% | -9% | -56% | -30% | +22% | +942% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 21% | +1431% | +164% | 36% | -81% | -10% | +204% | +176% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 71% | +1372% | +355% | 56% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 52% | +1331% | +23% | 8% | -48% | -14% | +20% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 43% | +1303% | +465% | 66% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 10 | 38% | +1265% | +99% | 26% | -53% | -11% | +59% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 35, 2013: 65, 2014: 72, 2015: 92, 2016: 85, 2017: 84, 2018: 98, 2019: 90, 2020: 94, 2021: 107, 2022: 118, 2023: 84, 2024: 107, 2025: 119, 2026: 112. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 91 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 79 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 75 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| TDG | 2012-11-30 | 2025-10-31 | 72 | 2012, 2013, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| MPWR | 2015-01-30 | 2026-12-31 | 69 | 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2026 |
| AVGO | 2014-11-30 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| CSU.TO | 2012-11-30 | 2025-07-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2020, 2024, 2025 |
| NOW | 2014-12-31 | 2025-07-31 | 67 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2017-06-30 | 2025-06-30 | 65 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| 2020.HK | 2014-11-30 | 2021-12-31 | 65 | 2014, 2015, 2016, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2021-11-30 | 63 | 2014, 2015, 2016, 2017, 2020, 2021 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2020, 2021 |
| BAJFINANCE.NS | 2015-04-30 | 2020-05-31 | 62 | 2015, 2016, 2017, 2018, 2019, 2020 |
| 6920.T | 2017-06-30 | 2022-11-30 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-04-30 | 61 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| ADBE | 2016-09-30 | 2021-08-31 | 60 | 2016, 2017, 2018, 2019, 2020, 2021 |
| 2313.HK | 2012-11-30 | 2020-01-31 | 58 | 2012, 2013, 2014, 2016, 2017, 2018, 2019, 2020 |
| NVMI.TA | 2017-12-31 | 2026-12-31 | 58 | 2017, 2018, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 56 | 2017, 2018, 2019, 2020, 2021, 2024 |
| EVO.ST | 2017-06-30 | 2022-06-30 | 56 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SOLARINDS.NS | 2015-06-30 | 2025-12-31 | 55 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 54 | 2014, 2015, 2016, 2017, 2024, 2025 |
| ERF.PA | 2012-11-30 | 2022-01-31 | 54 | 2012, 2013, 2014, 2016, 2017, 2018, 2021, 2022 |
| NEM.DE | 2015-10-30 | 2020-12-31 | 54 | 2015, 2016, 2017, 2018, 2019, 2020 |
| 2331.HK | 2018-07-31 | 2022-12-30 | 54 | 2018, 2019, 2020, 2021, 2022 |
| AMZN | 2012-11-30 | 2021-09-30 | 52 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| LRCX | 2014-12-31 | 2026-12-31 | 50 | 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2026 |
| LOTB.BR | 2015-11-30 | 2025-02-28 | 50 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AOT.BK | 2014-01-31 | 2019-04-30 | 50 | 2014, 2015, 2016, 2017, 2018, 2019 |
| WTC.AX | 2018-07-31 | 2024-12-31 | 49 | 2018, 2019, 2020, 2022, 2023, 2024 |
| REGN | 2012-11-30 | 2023-10-31 | 49 | 2012, 2013, 2014, 2015, 2016, 2023 |
| 2382.HK | 2014-04-30 | 2021-02-28 | 49 | 2014, 2015, 2016, 2017, 2018, 2021 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| VBL.NS | 2019-04-30 | 2025-04-30 | 48 | 2019, 2020, 2022, 2023, 2024, 2025 |
| URI | 2012-11-30 | 2025-03-31 | 47 | 2012, 2013, 2014, 2015, 2024, 2025 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 20, 2013: 33, 2014: 44, 2015: 55, 2016: 57, 2017: 56, 2018: 63, 2019: 60, 2020: 69, 2021: 77, 2022: 73, 2023: 40, 2024: 65, 2025: 78, 2026: 77. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2015-01-30 | 2026-05-31 | 75 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-07-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2020, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 60 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-04-30 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| 2313.HK | 2012-11-30 | 2020-01-31 | 58 | 2012, 2013, 2014, 2016, 2017, 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-04-30 | 57 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MELI | 2017-06-30 | 2025-06-30 | 57 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NOW | 2018-05-31 | 2025-07-31 | 57 | 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| ERF.PA | 2012-11-30 | 2022-01-31 | 54 | 2012, 2013, 2014, 2016, 2017, 2018, 2021, 2022 |
| MPWR | 2015-07-31 | 2022-11-30 | 52 | 2015, 2016, 2017, 2018, 2021, 2022 |
| AMZN | 2012-11-30 | 2021-09-30 | 52 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2021-02-28 | 49 | 2014, 2015, 2016, 2017, 2018, 2021 |
| ASELS.IS | 2017-05-31 | 2026-12-31 | 47 | 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 47 | 2015, 2016, 2017, 2018, 2020, 2021 |
| TSLA | 2013-11-29 | 2022-10-31 | 46 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 003230.KS | 2018-07-31 | 2026-11-30 | 46 | 2018, 2019, 2023, 2024, 2025, 2026 |
| LOTB.BR | 2016-03-31 | 2025-02-28 | 46 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 2020.HK | 2018-04-30 | 2021-12-31 | 45 | 2018, 2019, 2020, 2021 |
| TDG | 2012-11-30 | 2025-10-31 | 45 | 2012, 2013, 2015, 2016, 2017, 2020, 2025 |
| EVO.ST | 2018-06-29 | 2022-06-30 | 44 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-12-31 | 2021-07-30 | 44 | 2017, 2018, 2019, 2020, 2021 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| NTRA | 2021-03-31 | 2026-12-31 | 42 | 2021, 2022, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| VBL.NS | 2019-11-29 | 2025-04-30 | 41 | 2019, 2020, 2022, 2023, 2024, 2025 |
| PANW | 2015-11-30 | 2025-06-30 | 41 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| PME.AX | 2021-06-30 | 2026-03-31 | 40 | 2021, 2022, 2024, 2025, 2026 |
| DELTA.BK | 2021-11-30 | 2026-12-31 | 38 | 2021, 2022, 2023, 2024, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| TRENT.NS | 2022-12-30 | 2025-10-31 | 35 | 2022, 2023, 2024, 2025 |
| HTHT | 2016-10-31 | 2019-07-31 | 34 | 2016, 2017, 2018, 2019 |
| 6920.T | 2019-10-31 | 2022-06-30 | 33 | 2019, 2020, 2021, 2022 |
| CCL-B.TO | 2015-01-30 | 2017-09-29 | 33 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 16, 2014: 19, 2015: 20, 2016: 23, 2017: 21, 2018: 26, 2019: 21, 2020: 20, 2021: 18, 2022: 22, 2023: 22, 2024: 24, 2025: 21, 2026: 24. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-07-31 | 37 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-03-31 | 31 | 2013, 2014, 2020, 2021, 2022 |
| 2382.HK | 2015-10-30 | 2018-07-31 | 30 | 2015, 2016, 2017, 2018 |
| NFLX | 2013-12-31 | 2019-03-31 | 30 | 2013, 2014, 2015, 2016, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| 6920.T | 2019-10-31 | 2021-12-31 | 25 | 2019, 2020, 2021 |
| HTHT | 2016-10-31 | 2018-11-30 | 25 | 2016, 2017, 2018 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 25 | 2018, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2016-02-29 | 25 | 2012, 2013, 2014, 2015, 2016 |
| SHOP.TO | 2018-10-31 | 2021-02-28 | 25 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 22 | 2017, 2018, 2024, 2025 |
| VBL.NS | 2022-08-31 | 2024-06-30 | 21 | 2022, 2023, 2024 |
| PLTR | 2024-07-31 | 2026-03-31 | 21 | 2024, 2025, 2026 |
| 003230.KS | 2023-09-29 | 2025-11-30 | 21 | 2023, 2024, 2025 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| DELTA.BK | 2021-11-30 | 2024-01-31 | 19 | 2021, 2022, 2023, 2024 |
| INCY | 2014-03-31 | 2015-12-31 | 18 | 2014, 2015 |
| ASELS.IS | 2017-05-31 | 2026-09-30 | 18 | 2017, 2018, 2024, 2026 |
| 2313.HK | 2012-11-30 | 2018-11-30 | 18 | 2012, 2013, 2016, 2018 |
| 0027.HK | 2012-11-30 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| ILMN | 2014-02-28 | 2015-06-30 | 17 | 2014, 2015 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 17 | 2022, 2023 |
| 068270.KS | 2016-01-31 | 2019-01-31 | 16 | 2016, 2018, 2019 |
| 0175.HK | 2017-04-30 | 2018-07-31 | 16 | 2017, 2018 |
| ANET | 2017-08-31 | 2024-08-30 | 16 | 2017, 2018, 2024 |
| AXON | 2015-01-30 | 2024-04-30 | 16 | 2015, 2018, 2019, 2023, 2024 |
| FTAI | 2023-12-31 | 2025-03-31 | 16 | 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2014-10-31 | 15 | 2012, 2013, 2014 |
| TRENT.NS | 2022-12-30 | 2024-12-31 | 15 | 2022, 2023, 2024 |
| AVGO | 2015-04-30 | 2017-03-31 | 15 | 2015, 2016, 2017 |
| 2018.HK | 2013-01-31 | 2017-11-30 | 14 | 2013, 2017 |
| REA.AX | 2013-04-30 | 2014-08-31 | 14 | 2013, 2014 |
| ERF.PA | 2012-11-30 | 2013-12-31 | 14 | 2012, 2013 |
| CRDO | 2025-05-30 | 2026-10-30 | 14 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-06-30 | 14 | 2025, 2026 |
| SMCI | 2015-01-30 | 2024-09-30 | 13 | 2015, 2024 |
| SRF.NS | 2022-01-31 | 2023-01-31 | 13 | 2022, 2023 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 13 | 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-03-31 | 12 | 2017, 2018, 2019, 2020 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 16, 2014: 19, 2015: 20, 2016: 23, 2017: 21, 2018: 26, 2019: 21, 2020: 20, 2021: 18, 2022: 22, 2023: 22, 2024: 24, 2025: 21, 2026: 24. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-07-31 | 37 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-03-31 | 31 | 2013, 2014, 2020, 2021, 2022 |
| 2382.HK | 2015-10-30 | 2018-07-31 | 30 | 2015, 2016, 2017, 2018 |
| NFLX | 2013-12-31 | 2019-03-31 | 30 | 2013, 2014, 2015, 2016, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| 6920.T | 2019-10-31 | 2021-12-31 | 25 | 2019, 2020, 2021 |
| HTHT | 2016-10-31 | 2018-11-30 | 25 | 2016, 2017, 2018 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 25 | 2018, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2016-02-29 | 25 | 2012, 2013, 2014, 2015, 2016 |
| SHOP.TO | 2018-10-31 | 2021-02-28 | 25 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 22 | 2017, 2018, 2024, 2025 |
| VBL.NS | 2022-08-31 | 2024-06-30 | 21 | 2022, 2023, 2024 |
| PLTR | 2024-07-31 | 2026-03-31 | 21 | 2024, 2025, 2026 |
| 003230.KS | 2023-09-29 | 2025-11-30 | 21 | 2023, 2024, 2025 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| DELTA.BK | 2021-11-30 | 2024-01-31 | 19 | 2021, 2022, 2023, 2024 |
| INCY | 2014-03-31 | 2015-12-31 | 18 | 2014, 2015 |
| ASELS.IS | 2017-05-31 | 2026-09-30 | 18 | 2017, 2018, 2024, 2026 |
| 2313.HK | 2012-11-30 | 2018-11-30 | 18 | 2012, 2013, 2016, 2018 |
| 0027.HK | 2012-11-30 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| ILMN | 2014-02-28 | 2015-06-30 | 17 | 2014, 2015 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 17 | 2022, 2023 |
| 068270.KS | 2016-01-31 | 2019-01-31 | 16 | 2016, 2018, 2019 |
| 0175.HK | 2017-04-30 | 2018-07-31 | 16 | 2017, 2018 |
| ANET | 2017-08-31 | 2024-08-30 | 16 | 2017, 2018, 2024 |
| AXON | 2015-01-30 | 2024-04-30 | 16 | 2015, 2018, 2019, 2023, 2024 |
| FTAI | 2023-12-31 | 2025-03-31 | 16 | 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2014-10-31 | 15 | 2012, 2013, 2014 |
| TRENT.NS | 2022-12-30 | 2024-12-31 | 15 | 2022, 2023, 2024 |
| AVGO | 2015-04-30 | 2017-03-31 | 15 | 2015, 2016, 2017 |
| 2018.HK | 2013-01-31 | 2017-11-30 | 14 | 2013, 2017 |
| REA.AX | 2013-04-30 | 2014-08-31 | 14 | 2013, 2014 |
| ERF.PA | 2012-11-30 | 2013-12-31 | 14 | 2012, 2013 |
| CRDO | 2025-05-30 | 2026-10-30 | 14 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-06-30 | 14 | 2025, 2026 |
| SMCI | 2015-01-30 | 2024-09-30 | 13 | 2015, 2024 |
| SRF.NS | 2022-01-31 | 2023-01-31 | 13 | 2022, 2023 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 13 | 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-03-31 | 12 | 2017, 2018, 2019, 2020 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 23, 2014: 22, 2015: 22, 2016: 22, 2017: 18, 2018: 21, 2019: 21, 2020: 21, 2021: 22, 2022: 28, 2023: 25, 2024: 23, 2025: 18, 2026: 24. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2021-09-30 | 37 | 2017, 2018, 2019, 2020, 2021 |
| SHOP.TO | 2017-08-31 | 2020-12-31 | 30 | 2017, 2018, 2019, 2020 |
| BAJFINANCE.NS | 2015-04-30 | 2019-10-31 | 29 | 2015, 2016, 2017, 2018, 2019 |
| 2382.HK | 2016-03-31 | 2018-07-31 | 29 | 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-03-31 | 29 | 2013, 2014, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2024-10-31 | 25 | 2017, 2018, 2023, 2024 |
| EVO.ST | 2018-07-31 | 2021-10-31 | 23 | 2018, 2020, 2021 |
| SUZLON.NS | 2022-04-29 | 2024-12-31 | 22 | 2022, 2023, 2024 |
| CDR.WA | 2016-11-30 | 2018-09-30 | 22 | 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-03-31 | 22 | 2014, 2015, 2016, 2017 |
| 196170.KQ | 2020-04-30 | 2025-01-31 | 21 | 2020, 2021, 2024, 2025 |
| DXCM | 2014-03-31 | 2020-07-31 | 21 | 2014, 2015, 2019, 2020 |
| HTHT | 2016-10-31 | 2018-07-31 | 20 | 2016, 2017, 2018 |
| VBL.NS | 2022-08-31 | 2024-03-31 | 20 | 2022, 2023, 2024 |
| PLTR | 2024-07-31 | 2026-03-31 | 19 | 2024, 2025, 2026 |
| 2331.HK | 2019-06-30 | 2022-02-28 | 18 | 2019, 2020, 2021, 2022 |
| SOLARINDS.NS | 2015-06-30 | 2023-03-31 | 17 | 2015, 2022, 2023 |
| APP | 2024-11-29 | 2026-03-31 | 17 | 2024, 2025, 2026 |
| CGPOWER.NS | 2022-07-31 | 2023-10-31 | 16 | 2022, 2023 |
| NEM.DE | 2015-10-30 | 2018-10-31 | 16 | 2015, 2016, 2018 |
| 1548.HK | 2018-04-30 | 2022-08-31 | 16 | 2018, 2019, 2022 |
| NFLX | 2013-12-31 | 2019-01-31 | 16 | 2013, 2014, 2015, 2016, 2018, 2019 |
| AXON | 2013-09-30 | 2024-01-31 | 15 | 2013, 2014, 2015, 2019, 2024 |
| 003230.KS | 2024-05-31 | 2025-10-31 | 15 | 2024, 2025 |
| TEAM | 2018-08-31 | 2019-12-31 | 15 | 2018, 2019 |
| LPP.WA | 2012-11-30 | 2014-01-31 | 15 | 2012, 2013, 2014 |
| TIINDIA.NS | 2022-01-31 | 2023-05-31 | 15 | 2022, 2023 |
| 9992.HK | 2025-01-31 | 2026-02-27 | 14 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-06-30 | 14 | 2025, 2026 |
| WTC.AX | 2018-08-31 | 2023-02-28 | 14 | 2018, 2019, 2022, 2023 |
| 068270.KS | 2016-01-31 | 2018-12-31 | 14 | 2016, 2018 |
| DELTA.BK | 2021-11-30 | 2023-12-31 | 14 | 2021, 2022, 2023 |
| FTAI | 2023-12-31 | 2025-02-28 | 14 | 2023, 2024, 2025 |
| 0027.HK | 2012-11-30 | 2014-02-28 | 13 | 2012, 2013, 2014 |
| OKTA | 2019-07-31 | 2020-07-31 | 12 | 2019, 2020 |
| REGN | 2012-11-30 | 2013-10-31 | 12 | 2012, 2013 |
| 0175.HK | 2017-04-30 | 2018-03-30 | 12 | 2017, 2018 |
| SE | 2020-12-31 | 2021-11-30 | 12 | 2020, 2021 |
| TRENT.NS | 2022-08-31 | 2024-10-31 | 12 | 2022, 2023, 2024 |
| INCY | 2014-05-30 | 2015-12-31 | 12 | 2014, 2015 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 44 | 33 / 11 | 39% | 6.3% | 55% | +12.0% | +12.8% | 20 | 22 | 16 | 10 | 65 |
| 2020-02-19 | 66 | 52 / 14 | 40% | 5.8% | 61% | +19.7% | +23.2% | 26 | 37 | 21 | 17 | 24 |
| 2025-02-19 | 58 | 41 / 17 | 38% | 5.2% | 48% | +16.6% | -1.5% | 30 | 27 | 21 | 12 | 38 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | SHREECEM.NS | 296.26 (2018-01-10) | 178.04 (2018-10-30) | 40% | third | 2019-01-04, 230.83 | 5.8% | 2019-01-14, 213.50 | stop | -7.5% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | ICICIBANK.NS | 5.41 (2018-01-26) | 3.96 (2018-10-05) | 27% | third | 2019-01-04, 4.97 | 10.6% | 2019-03-15, 5.45 | peak | +9.7% |  | 1x |
| 2018-08-29 | BAJFINANCE.NS | 4.10 (2018-08-29) | 2.60 (2018-10-08) | 37% | third | 2019-01-04, 3.55 | 12.8% | 2019-03-18, 4.12 | peak | +15.9% |  | 1x |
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
| 2018-08-29 | SRF.NS | 6.96 (2018-05-01) | 4.38 (2018-10-08) | 37% | third | 2019-01-18, 5.67 | 7.5% | 2019-03-26, 6.97 | peak | +23.0% |  | 1x |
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
| 2020-02-19 | TRENT.NS | 10.76 (2020-02-19) | 5.25 (2020-03-24) | 51% | db | 2020-06-01, 6.69 | 20.7% | 2021-02-19, 10.88 | peak | +62.8% |  | 1x |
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
| 2025-02-19 | TRENT.NS | 97.90 (2024-10-11) | 53.34 (2025-04-09) | 46% | third | 2025-06-24, 70.14 | 2.8% | 2025-07-07, 64.22 | stop | -8.4% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-11-30 | 2014-11-30 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2014-02-28 | +2004% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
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
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-11-30 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2012-05-31 | 2025-05-30 | +9% |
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
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 1905; with income statements: 1904; with ≥ 40 quarters (10y): 1659; median first quarter: 2008-03-31; median earnings rows: 68
- Tickers with usable quarters: 1904; median quarters per ticker: 71; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
