# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:28 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 759 tickers with prices · 779 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8706 | +0.4% | +1.4% | +3.2% | +7.4% | 51% | +20.6% | +0.7% |
| 2 | 8921 | +0.2% | +0.7% | +1.7% | +3.7% | 49% | +17.0% | -2.9% |
| 3 | 8975 | +0.3% | +0.6% | +1.0% | +2.8% | 50% | +16.1% | -3.9% |
| 4 | 9017 | +0.2% | +0.8% | +1.5% | +3.3% | 50% | +16.6% | -3.3% |
| 5 | 8993 | +0.5% | +1.3% | +2.5% | +5.1% | 53% | +18.5% | -1.5% |
| 6 | 8909 | +0.5% | +1.5% | +3.1% | +6.5% | 54% | +19.8% | -0.2% |
| 7 | 8955 | +0.5% | +1.6% | +3.7% | +8.2% | 56% | +21.5% | +1.5% |
| 8 | 8864 | +0.6% | +2.0% | +4.1% | +8.1% | 55% | +21.4% | +1.4% |
| 9 | 8792 | +0.8% | +2.0% | +4.5% | +9.3% | 56% | +22.6% | +2.6% |
| 10 | 8561 | +0.9% | +2.9% | +6.0% | +12.7% | 56% | +26.1% | +6.1% |

Top decile minus bottom decile, 12M excess return: **+5.4 pp**; rank correlation of decile vs 12M excess: **0.77**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 82202 | 14.1% | 3.3% | 4.2% |
| Score decile 10 | 7916 | 21.4% | 6.0% | 6.6% |
| Score decile 1 | 8076 | 15.7% | 4.2% | 4.6% |
| Score top quintile ∩ buy state | 6422 | 19.2% | 5.4% | 5.8% |
| Score top decile ∩ buy state | 3345 | 20.7% | 6.5% | 6.9% |
| Financials lane top decile ∩ buy state | 460 | 10.9% | 0.9% | 4.1% |
| Current gates proxy | 9315 | 17.5% | 5.3% | 8.5% |
| Inflection (buy state + accelerating growth) | 10794 | 16.4% | 4.5% | 5.0% |
| Score top quintile ∩ buy state OR Inflection | 13659 | 16.4% | 4.3% | 4.9% |
| Buy state, any score (all tickers) | 31767 | 13.5% | 3.5% | 4.2% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +14.9% / 61% (n=4246)
- 2020–22: +4.2% / 48% (n=1747)
- 2023–26: +15.6% / 53% (n=1923)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 38412 | +0.6% / +0.2% | 51% | +1.7% / +0.6% | 52% | +7.4% / +1.8% | 53% | +0.1% | +1.2% |
| Caution | 21331 | +0.3% / +0.1% | 51% | +0.9% / +0.1% | 51% | +4.0% / -0.1% | 50% | -0.1% | -1.5% |
| Ignition | 9 | +2.4% / -2.4% | 44% | +16.0% / -2.9% | 44% | +33.0% / +7.9% | 67% | +2.1% | +28.1% |
| Pullback-buy | 190 | +0.3% / -0.6% | 48% | +1.2% / -0.0% | 49% | +9.1% / +1.5% | 52% | +0.0% | +3.4% |
| Breakout | 4109 | +0.4% / +0.1% | 51% | +1.2% / +0.2% | 50% | +7.7% / +1.7% | 53% | +0.0% | +2.6% |
| Confirmed trend | 30014 | +0.5% / +0.1% | 51% | +1.3% / +0.2% | 51% | +6.6% / +1.4% | 52% | +0.1% | +1.7% |
| Base | 32459 | +0.2% / +0.0% | 50% | +0.7% / +0.1% | 51% | +2.9% / +0.1% | 50% | -0.2% | -2.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4370 | +1.0% | +2.8% | +13.0% | 59% |
| Caution | 2760 | +0.6% | +2.6% | +10.6% | 56% |
| Pullback-buy | 45 | +2.5% | +2.3% | +12.4% | 62% |
| Breakout | 842 | +0.7% | +1.2% | +10.0% | 53% |
| Confirmed trend | 5926 | +0.9% | +2.6% | +11.3% | 56% |
| Base | 3442 | +0.8% | +1.9% | +8.5% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.0% | +24.7% | 0.64 | -40.4% | 53% | 3 |
| Financials lane: top quintile ∩ Buy state | +14.0% | +18.1% | 0.82 | -31.7% | 62% | 5 |
| Score top decile | +24.4% | +18.6% | 1.28 | -34.1% | 68% | 47 |
| Score top quintile ∩ Buy state | +24.6% | +18.7% | 1.28 | -31.5% | 67% | 38 |
| Score top decile ∩ Buy state | +25.4% | +19.7% | 1.25 | -25.3% | 66% | 20 |
| Score top decile ∩ Confirmed trend | +26.1% | +20.1% | 1.26 | -23.1% | 65% | 17 |
| Buy state only (all tickers) | +18.7% | +14.2% | 1.29 | -19.0% | 68% | 190 |
| Inflection (buy state + accelerating growth) | +21.9% | +16.4% | 1.30 | -26.8% | 66% | 64 |
| Score top quintile ∩ Buy state OR Inflection | +21.7% | +16.1% | 1.30 | -26.6% | 66% | 81 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.6% | +18.5% | 1.42 | -21.4% | 68% | 58 |
| 12-1 momentum top decile (all) | +26.6% | +20.0% | 1.29 | -29.0% | 69% | 70 |
| Scored universe (equal weight) | +19.1% | +14.5% | 1.29 | -24.4% | 69% | 490 |
| All tickers (equal weight) | +17.8% | +14.1% | 1.24 | -23.0% | 70% | 699 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.6% | +19.5% | 1.23 | -21.5% | 61% | 20 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.8% | +19.8% | 1.22 | -22.8% | 61% | 17 |
| Score top decile + NDX storm-warning regime | +23.9% | +17.3% | 1.33 | -18.3% | 65% | 47 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.8% | +15.7% | 1.34 | -18.3% | 62% | 64 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.7% | +13.2% | 1.38 | -17.9% | 66% | 490 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.9% | +19.6% | 1.24 | -19.4% | 62% | 20 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.1% | +19.9% | 1.23 | -20.8% | 61% | 17 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.3% | +17.3% | 1.35 | -18.6% | 65% | 47 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.8% | +15.9% | 1.33 | -21.1% | 63% | 64 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.8% | +13.4% | 1.36 | -22.0% | 66% | 490 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1055** across 544 tickers (861 episodes in names with fundamentals). Median gain 175%, median length 604 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1055 | 94% | **81%** | 48% | 49% |
| Technical buy state (any) | with fundamentals | 861 | 96% | **82%** | 49% | 50% |
| Score top quintile | with fundamentals | 861 | 55% | **44%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 861 | 48% | **34%** | 20% | 35% |
| Current gates proxy | with fundamentals | 861 | 45% | **29%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 861 | 80% | **61%** | 33% | 40% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 861 | 83% | **65%** | 36% | 43% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1017): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 4%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 70 | 40% | 60% | 66% | 94% |
| 2013 | 21 | 67% | 67% | 76% | 100% |
| 2014 | 13 | 38% | 46% | 62% | 100% |
| 2015 | 17 | 59% | 88% | 88% | 94% |
| 2016 | 63 | 41% | 75% | 78% | 92% |
| 2017 | 25 | 60% | 72% | 84% | 92% |
| 2018 | 24 | 71% | 96% | 96% | 100% |
| 2019 | 40 | 57% | 70% | 78% | 90% |
| 2020 | 260 | 17% | 52% | 55% | 75% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 85 | 53% | 62% | 68% | 75% |
| 2023 | 68 | 35% | 71% | 74% | 88% |
| 2024 | 58 | 43% | 66% | 74% | 88% |
| 2025 | 98 | 18% | 55% | 59% | 83% |
| 2026 | 13 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-08-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| 5801.T | 2023-11-23 | 2026-05-26 | +2367% | – |  | – |  | no | -48% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| 6920.T | 2018-10-05 | 2021-12-28 | +1976% | 2019-03-29 | 71% | 2019-08-30 | 50% | yes | -29% |
| PWR | 2020-01-31 | 2026-05-06 | +1934% | – |  | 2020-10-30 | 61% | yes | -15% |
| TSLA | 2019-02-12 | 2021-11-04 | +1872% | 2020-10-30 | 12% | 2020-04-30 | 37% | yes | -24% |
| FUTU | 2019-06-17 | 2021-02-16 | +1835% | 2020-05-29 | 60% | 2020-05-29 | 60% | yes | -26% |
| LPLA | 2016-02-12 | 2022-11-08 | +1728% | 2018-07-31 | 19% | 2016-11-30 | 35% | yes | -20% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.9% | -42.6% | 2026-11-20 | 1.20 | 1327 | 37% | +7.8% | -2.6% | 7% | 0% | 54 / 95 | 23.1 | 39 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.0% | -41.1% | 2026-11-20 | 1.20 | 1327 | 37% | +7.8% | -2.6% | 7% | 0% | 54 / 95 | 23.1 | 39 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -36.4% | 2026-11-20 | 1.22 | 1158 | 39% | +8.4% | -2.2% | 7% | 0% | 70 / 104 | 22.0 | 39 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -36.9% | 2026-11-20 | 1.22 | 790 | 44% | +12.0% | -2.4% | 11% | 1% | 100 / 145 | 21.0 | 39 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -34.9% | 2026-11-20 | 1.23 | 790 | 44% | +12.0% | -2.4% | 11% | 1% | 100 / 145 | 21.0 | 39 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.6% | 2026-11-23 | 1.19 | 713 | 44% | +10.3% | -2.8% | 10% | 0% | 101 / 145 | 18.9 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.2% | -33.5% | 2026-11-20 | 1.21 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -30.9% | 2026-11-20 | 1.23 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.7% | -30.3% | 2026-11-20 | 1.24 | 644 | 47% | +14.8% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.2% | 2026-11-23 | 1.16 | 612 | 46% | +12.1% | -2.2% | 10% | 1% | 119 / 164 | 18.4 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.9% | -26.9% | 2018-12-24 | 1.28 | 781 | 48% | +14.5% | -1.4% | 12% | 1% | 132 / 178 | 25.5 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.5% | -26.1% | 2026-11-20 | 1.27 | 808 | 47% | +14.1% | -1.5% | 12% | 1% | 132 / 177 | 26.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +25.7% | -27.3% | 2025-04-04 | 1.25 | 608 | 51% | +29.8% | +1.2% | 17% | 4% | 197 / 342 | 38.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.1% | -29.3% | 2026-11-20 | 1.23 | 582 | 49% | +24.7% | -0.8% | 15% | 4% | 167 / 298 | 31.8 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.6% | -35.6% | 2026-11-20 | 1.21 | 645 | 48% | +16.9% | -1.6% | 13% | 2% | 137 / 200 | 23.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.1% | -33.3% | 2026-11-20 | 1.21 | 652 | 48% | +16.9% | -1.6% | 13% | 2% | 133 / 194 | 23.1 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +28.7% | -33.3% | 2026-11-20 | 1.27 | 661 | 48% | +19.2% | -1.6% | 13% | 2% | 134 / 196 | 23.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -28.7% | 2026-11-20 | 1.21 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.1% | -32.9% | 2019-10-02 | 1.10 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.6% | -30.2% | 2018-12-24 | 1.21 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.7% | -35.6% | 2022-06-13 | 1.19 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.6% | -31.4% | 2026-11-20 | 1.08 | 669 | 49% | +9.4% | -0.6% | 9% | 1% | 94 / 145 | 17.7 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.7% | -28.8% | 2026-11-20 | 1.20 | 657 | 47% | +12.2% | -1.7% | 12% | 2% | 113 / 165 | 19.9 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +27.1% | -30.4% | 2026-11-20 | 1.21 | 544 | 44% | +13.2% | -2.7% | 11% | 1% | 112 / 162 | 16.1 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +25.7% | -27.5% | 2026-11-20 | 1.19 | 622 | 47% | +13.7% | -1.7% | 11% | 1% | 125 / 175 | 19.9 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +27.8% | -27.2% | 2026-11-20 | 1.27 | 582 | 48% | +15.5% | -1.6% | 12% | 1% | 128 / 178 | 18.9 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +27.3% | -27.4% | 2018-12-24 | 1.26 | 523 | 47% | +16.0% | -1.6% | 13% | 1% | 129 / 180 | 17.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +26.4% | -29.6% | 2026-11-25 | 1.21 | 481 | 48% | +14.4% | -1.6% | 12% | 1% | 123 / 172 | 15.1 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.5% | -29.1% | 2026-11-20 | 1.42 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.9% | -30.2% | 2025-04-07 | 1.43 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.6% | -27.5% | 2026-11-05 | 1.12 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.8% | -28.9% | 2026-11-20 | 1.17 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.7% | -27.5% | 2026-11-05 | 1.11 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.3% | -26.0% | 2019-01-11 | 1.18 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +34.6% | -30.9% | 2026-11-20 | 1.31 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.3% | -30.9% | 2026-11-20 | 1.24 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +28.3% | -30.9% | 2026-11-20 | 1.22 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.7% | -30.9% | 2026-11-20 | 1.22 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.7% | -30.9% | 2026-11-20 | 1.25 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.9% | -30.9% | 2026-11-20 | 1.33 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.8% | -30.9% | 2026-11-20 | 1.27 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.9% | -30.9% | 2026-11-20 | 1.34 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.7% | -30.9% | 2026-11-20 | 1.34 | 753 | 47% | +14.4% | -1.6% | 12% | 1% | 113 / 164 | 22.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.6% | -30.9% | 2026-11-20 | 1.23 | 766 | 48% | +14.4% | -1.4% | 11% | 1% | 103 / 155 | 21.4 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +31.2% | -32.9% | 2020-04-03 | 1.31 | 766 | 48% | +14.4% | -1.4% | 11% | 1% | 103 / 155 | 21.4 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.7% | -33.9% | 2020-04-03 | 1.30 | 766 | 48% | +14.4% | -1.4% | 11% | 1% | 103 / 155 | 21.4 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.0% | -34.0% | 2020-04-03 | 1.31 | 766 | 48% | +14.4% | -1.4% | 11% | 1% | 103 / 155 | 21.4 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.3% | -30.9% | 2026-11-20 | 1.23 | 660 | 46% | +14.6% | -1.8% | 12% | 2% | 127 / 175 | 20.8 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.1% | -30.9% | 2026-11-20 | 1.36 | 660 | 46% | +14.6% | -1.8% | 12% | 2% | 127 / 175 | 20.8 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +34.3% | -30.9% | 2026-11-20 | 1.36 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +27.8% | -30.9% | 2026-11-20 | 1.18 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +29.4% | -31.3% | 2023-10-27 | 1.22 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.4% | -30.9% | 2026-11-20 | 1.22 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +27.8% | -30.9% | 2026-11-20 | 1.18 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +29.2% | -30.9% | 2026-11-20 | 1.22 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +28.2% | -30.9% | 2026-11-20 | 1.20 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.0% | -30.9% | 2026-11-20 | 1.34 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +36.7% | -31.0% | 2023-10-27 | 1.38 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +34.4% | -30.9% | 2026-11-20 | 1.36 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.0% | -30.9% | 2026-11-20 | 1.34 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.5% | -30.9% | 2026-11-20 | 1.37 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.0% | -30.9% | 2026-11-20 | 1.25 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +32.7% | -30.9% | 2026-11-20 | 1.31 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.6% | -30.9% | 2026-11-20 | 1.34 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.8% | -30.9% | 2026-11-20 | 1.36 | 644 | 47% | +14.7% | -1.7% | 12% | 2% | 127 / 175 | 20.6 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +39.6% | -29.1% | 2026-11-20 | 1.53 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.6% | -30.0% | 2023-10-27 | 1.53 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +41.2% | -30.2% | 2025-04-07 | 1.53 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +39.1% | -29.7% | 2026-11-20 | 1.52 | 802 | 50% | +20.1% | -0.3% | 14% | 1% | 128 / 176 | 25.8 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.2% | -29.8% | 2023-10-27 | 1.52 | 802 | 50% | +20.1% | -0.3% | 14% | 1% | 128 / 176 | 25.8 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +38.9% | -32.4% | 2026-11-20 | 1.50 | 780 | 49% | +20.1% | -0.6% | 14% | 1% | 135 / 184 | 26.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.0% | -32.4% | 2026-11-20 | 1.50 | 780 | 49% | +20.1% | -0.6% | 14% | 1% | 135 / 184 | 26.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +37.3% | -34.6% | 2026-11-20 | 1.46 | 815 | 48% | +19.6% | -1.4% | 14% | 1% | 132 / 181 | 27.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.4% | -34.6% | 2026-11-20 | 1.46 | 815 | 48% | +19.6% | -1.4% | 14% | 1% | 132 / 181 | 27.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.9% | -29.9% | 2023-10-27 | 1.43 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +35.2% | -30.2% | 2025-04-07 | 1.44 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.3% | -30.0% | 2023-10-27 | 1.47 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +37.5% | -30.2% | 2025-04-07 | 1.47 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +39.2% | -30.0% | 2023-10-27 | 1.50 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +39.2% | -30.2% | 2025-04-07 | 1.50 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -30.0% | 2023-10-27 | 1.52 | 810 | 49% | +18.1% | -0.5% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.4% | -30.2% | 2025-04-07 | 1.52 | 810 | 49% | +17.8% | -0.7% | 13% | 1% | 121 / 169 | 25.0 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.1% | -35.5% | 2026-11-20 | 1.22 | 740 | 48% | +15.5% | -0.8% | 12% | 2% | 134 / 179 | 24.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -32.3% | 2026-11-20 | 1.22 | 740 | 48% | +15.5% | -0.8% | 12% | 2% | 134 / 179 | 24.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.1% | 2026-11-20 | 1.20 | 754 | 47% | +13.1% | -1.2% | 10% | 1% | 121 / 165 | 22.7 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +29.1% | -36.0% | 2022-06-13 | 1.19 | 740 | 48% | +15.5% | -0.8% | 12% | 2% | 134 / 179 | 24.2 | 39 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.1% | -32.3% | 2026-11-20 | 1.35 | 740 | 48% | +15.5% | -0.8% | 12% | 2% | 134 / 179 | 24.2 | 39 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.5% | -41.9% | 2026-11-20 | 1.15 | 603 | 45% | +13.2% | -2.3% | 11% | 1% | 119 / 164 | 18.1 | 39 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.7% | -39.8% | 2026-11-20 | 1.16 | 603 | 45% | +13.2% | -2.3% | 11% | 1% | 119 / 164 | 18.1 | 39 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -38.0% | 2026-12-22 | 1.20 | 566 | 48% | +13.0% | -0.9% | 12% | 1% | 118 / 162 | 16.7 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.8% | -29.6% | 2026-11-20 | 1.26 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.5% | -27.3% | 2026-11-20 | 1.25 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -27.9% | 2023-02-24 | 1.24 | 660 | 49% | +16.9% | +0.0% | 13% | 1% | 150 / 185 | 22.3 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.1% | 2018-12-24 | 1.22 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -30.2% | 2019-03-06 | 1.10 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.3% | -28.5% | 2018-12-24 | 1.22 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +30.7% | -34.1% | 2020-03-18 | 1.22 | 648 | 50% | +19.0% | +0.3% | 14% | 2% | 153 / 201 | 23.8 | 39 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +29.4% | -41.3% | 2026-11-25 | 1.18 | 872 | 36% | +7.6% | -2.8% | 7% | 0% | 56 / 94 | 14.9 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.5% | -39.9% | 2026-11-25 | 1.18 | 872 | 36% | +7.6% | -2.8% | 7% | 0% | 56 / 94 | 14.9 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -36.8% | 2026-11-25 | 1.17 | 759 | 39% | +8.1% | -2.4% | 7% | 0% | 74 / 102 | 14.1 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -31.9% | 2026-11-20 | 1.16 | 510 | 43% | +11.6% | -2.6% | 12% | 0% | 99 / 140 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.3% | -31.0% | 2020-03-12 | 1.19 | 510 | 43% | +11.6% | -2.6% | 12% | 0% | 99 / 140 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -31.8% | 2020-04-09 | 1.06 | 450 | 43% | +9.8% | -3.2% | 11% | 0% | 99 / 140 | 11.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.9% | -34.6% | 2020-03-12 | 1.19 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.5% | -34.1% | 2020-03-12 | 1.23 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.2% | -31.8% | 2020-03-12 | 1.21 | 419 | 49% | +15.5% | -0.4% | 12% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -32.5% | 2020-04-09 | 1.08 | 389 | 46% | +11.7% | -2.1% | 11% | 0% | 117 / 158 | 11.3 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.2% | -30.8% | 2020-03-12 | 1.19 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.6% | -37.3% | 2020-05-28 | 1.09 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.7% | -35.3% | 2020-03-20 | 1.18 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.8% | -42.7% | 2020-03-20 | 1.17 | 419 | 49% | +15.6% | -0.4% | 13% | 1% | 123 / 171 | 13.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.4% | -27.3% | 2025-04-07 | 1.44 | 586 | 51% | +20.2% | +0.7% | 15% | 1% | 120 / 165 | 17.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.1% | -29.1% | 2025-04-07 | 1.43 | 586 | 51% | +19.6% | +1.1% | 14% | 1% | 120 / 165 | 17.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.3% | -29.9% | 2023-10-27 | 1.52 | 586 | 51% | +20.2% | +0.7% | 15% | 1% | 120 / 165 | 17.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.3% | -30.9% | 2023-10-27 | 1.50 | 586 | 51% | +19.6% | +1.1% | 14% | 1% | 120 / 165 | 17.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.8% | -30.2% | 2026-11-20 | 1.26 | 497 | 50% | +16.0% | -0.3% | 12% | 1% | 137 / 175 | 15.9 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.4% | -27.4% | 2025-04-07 | 1.27 | 497 | 50% | +16.0% | -0.3% | 12% | 1% | 137 / 175 | 15.9 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -29.3% | 2025-04-07 | 1.19 | 503 | 48% | +12.4% | -1.2% | 11% | 0% | 121 / 159 | 14.6 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.3% | -35.0% | 2026-11-23 | 1.16 | 393 | 48% | +13.1% | -1.0% | 11% | 1% | 126 / 160 | 11.5 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.6% | -31.6% | 2026-11-23 | 1.16 | 393 | 48% | +13.1% | -1.0% | 11% | 1% | 126 / 160 | 11.5 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -33.5% | 2016-05-13 | 1.10 | 369 | 50% | +11.8% | -0.4% | 11% | 1% | 126 / 156 | 10.6 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +32.5% | -28.8% | 2026-11-20 | 1.25 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.9% | -27.5% | 2016-02-09 | 1.25 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -28.1% | 2025-04-07 | 1.20 | 438 | 50% | +15.8% | +0.0% | 13% | 1% | 151 / 179 | 14.3 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.4% | -27.3% | 2018-12-24 | 1.21 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.6% | -32.6% | 2019-03-06 | 1.10 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.4% | -28.6% | 2022-03-08 | 1.22 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +32.6% | -30.5% | 2022-06-13 | 1.22 | 432 | 51% | +19.3% | +0.6% | 14% | 1% | 153 / 199 | 15.7 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +30.4% | -42.5% | 2026-11-25 | 1.22 | 885 | 36% | +7.6% | -3.0% | 7% | 0% | 56 / 93 | 15.0 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +29.5% | -41.0% | 2026-11-25 | 1.22 | 885 | 36% | +7.6% | -3.0% | 7% | 0% | 56 / 93 | 15.0 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -39.2% | 2026-11-25 | 1.22 | 773 | 38% | +8.0% | -2.6% | 7% | 0% | 73 / 100 | 14.2 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.5% | -34.4% | 2020-03-12 | 1.17 | 519 | 42% | +11.7% | -3.0% | 12% | 0% | 98 / 138 | 13.1 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -33.9% | 2020-03-12 | 1.20 | 519 | 42% | +11.7% | -3.0% | 12% | 0% | 98 / 138 | 13.1 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -35.8% | 2020-04-09 | 1.04 | 459 | 40% | +9.7% | -4.1% | 11% | 0% | 97 / 137 | 11.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.6% | -34.6% | 2020-03-12 | 1.22 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.2% | -34.1% | 2020-03-12 | 1.25 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.7% | -31.8% | 2020-03-12 | 1.23 | 427 | 49% | +15.9% | -0.8% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -32.5% | 2020-04-09 | 1.08 | 396 | 44% | +11.8% | -2.6% | 12% | 1% | 110 / 156 | 11.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.6% | -30.8% | 2020-03-12 | 1.22 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.8% | -38.6% | 2020-05-28 | 1.10 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.1% | -35.3% | 2020-03-20 | 1.20 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.6% | -42.7% | 2020-03-20 | 1.20 | 427 | 48% | +15.9% | -0.7% | 13% | 1% | 118 / 169 | 13.2 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.9% | -27.7% | 2026-11-20 | 1.44 | 598 | 51% | +20.0% | +0.5% | 14% | 1% | 117 / 163 | 17.9 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.6% | -28.9% | 2025-04-07 | 1.43 | 598 | 50% | +19.5% | +0.7% | 14% | 1% | 117 / 163 | 17.9 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.6% | -30.9% | 2023-10-27 | 1.52 | 598 | 51% | +20.0% | +0.5% | 14% | 1% | 117 / 163 | 17.9 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.6% | -32.0% | 2023-10-27 | 1.49 | 598 | 50% | +19.5% | +0.7% | 14% | 1% | 117 / 163 | 17.9 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.3% | -30.5% | 2026-11-20 | 1.28 | 504 | 50% | +15.7% | -0.3% | 12% | 1% | 134 / 173 | 16.0 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.5% | -27.5% | 2025-04-07 | 1.31 | 504 | 50% | +15.7% | -0.3% | 12% | 1% | 134 / 173 | 16.0 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -30.5% | 2026-11-23 | 1.21 | 511 | 47% | +12.3% | -1.8% | 11% | 0% | 118 / 157 | 14.7 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.3% | -41.2% | 2026-12-14 | 1.13 | 404 | 46% | +12.1% | -2.3% | 11% | 1% | 118 / 157 | 11.7 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -38.9% | 2026-12-14 | 1.15 | 404 | 46% | +12.1% | -2.3% | 11% | 1% | 118 / 157 | 11.7 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -36.3% | 2026-12-21 | 1.13 | 378 | 48% | +11.5% | -1.4% | 11% | 1% | 118 / 154 | 10.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +32.9% | -30.5% | 2026-11-20 | 1.28 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +31.7% | -28.4% | 2026-11-20 | 1.29 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.7% | -28.5% | 2018-12-24 | 1.23 | 445 | 50% | +15.6% | +0.0% | 13% | 1% | 150 / 178 | 14.4 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.0% | -27.8% | 2018-12-24 | 1.25 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.0% | -33.0% | 2019-03-06 | 1.13 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +28.8% | -28.8% | 2018-12-24 | 1.24 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +33.2% | -30.5% | 2022-06-13 | 1.24 | 437 | 51% | +19.2% | +0.5% | 14% | 1% | 153 / 197 | 15.7 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.8% | -41.0% | 2026-11-25 | 1.15 | 863 | 36% | +7.7% | -2.8% | 7% | 0% | 56 / 93 | 14.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.8% | -39.7% | 2026-11-25 | 1.15 | 863 | 36% | +7.7% | -2.8% | 7% | 0% | 56 / 93 | 14.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -36.6% | 2026-11-25 | 1.14 | 753 | 39% | +8.1% | -2.4% | 7% | 0% | 74 / 101 | 13.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.1% | -34.0% | 2026-11-20 | 1.15 | 503 | 43% | +11.6% | -2.7% | 12% | 0% | 99 / 140 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -32.5% | 2020-03-12 | 1.18 | 503 | 43% | +11.6% | -2.7% | 12% | 0% | 99 / 140 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -33.7% | 2020-04-09 | 1.05 | 443 | 42% | +9.7% | -3.5% | 11% | 0% | 99 / 140 | 11.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.6% | -34.6% | 2020-03-12 | 1.18 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.3% | -34.1% | 2020-03-12 | 1.21 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.9% | -31.8% | 2020-03-12 | 1.20 | 417 | 49% | +15.3% | -0.4% | 12% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.5% | 2020-04-09 | 1.07 | 386 | 45% | +11.5% | -2.1% | 11% | 0% | 114 / 157 | 11.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.0% | -30.8% | 2020-03-12 | 1.18 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.4% | -37.3% | 2020-05-28 | 1.08 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.5% | -35.3% | 2020-03-20 | 1.17 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.5% | -42.7% | 2020-03-20 | 1.16 | 417 | 49% | +15.5% | -0.5% | 13% | 1% | 121 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.0% | -27.4% | 2026-11-20 | 1.43 | 581 | 51% | +20.1% | +0.7% | 14% | 1% | 119 / 165 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.9% | -29.1% | 2025-04-07 | 1.42 | 581 | 51% | +19.5% | +1.1% | 14% | 1% | 119 / 165 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.9% | -29.9% | 2023-10-27 | 1.51 | 581 | 51% | +20.1% | +0.7% | 14% | 1% | 119 / 165 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.1% | -30.9% | 2023-10-27 | 1.49 | 581 | 51% | +19.5% | +1.1% | 14% | 1% | 119 / 165 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.9% | -30.5% | 2026-11-20 | 1.22 | 493 | 50% | +15.7% | -0.3% | 12% | 1% | 137 / 174 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.7% | -29.0% | 2020-03-12 | 1.23 | 493 | 50% | +15.7% | -0.3% | 12% | 1% | 137 / 174 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -29.3% | 2025-04-07 | 1.16 | 500 | 47% | +12.2% | -1.2% | 11% | 0% | 120 / 158 | 14.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.8% | -35.1% | 2026-11-23 | 1.13 | 388 | 48% | +12.9% | -1.4% | 11% | 1% | 126 / 159 | 11.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -32.9% | 2020-04-09 | 1.13 | 388 | 48% | +12.9% | -1.4% | 11% | 1% | 126 / 159 | 11.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -33.5% | 2016-05-13 | 1.08 | 366 | 49% | +11.7% | -0.5% | 11% | 1% | 125 / 155 | 10.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.3% | -29.1% | 2025-04-07 | 1.21 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -27.5% | 2016-02-09 | 1.21 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -28.5% | 2025-04-07 | 1.17 | 436 | 50% | +15.7% | +0.0% | 13% | 1% | 151 / 179 | 14.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -27.3% | 2018-12-24 | 1.18 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.9% | -32.6% | 2019-03-06 | 1.07 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.5% | -28.6% | 2022-03-08 | 1.18 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.5% | -32.2% | 2020-03-16 | 1.18 | 430 | 51% | +18.9% | +0.6% | 14% | 1% | 153 / 198 | 15.5 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +28.5% | -41.0% | 2026-11-25 | 1.14 | 866 | 36% | +7.5% | -2.9% | 7% | 0% | 55 / 93 | 14.7 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.5% | -39.7% | 2026-11-25 | 1.14 | 866 | 36% | +7.5% | -2.9% | 7% | 0% | 55 / 93 | 14.7 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -36.6% | 2026-11-25 | 1.13 | 756 | 38% | +7.9% | -2.4% | 7% | 0% | 74 / 101 | 13.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.6% | -34.0% | 2026-11-20 | 1.13 | 505 | 43% | +11.3% | -2.7% | 12% | 0% | 99 / 139 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -32.5% | 2020-03-12 | 1.16 | 505 | 43% | +11.3% | -2.7% | 12% | 0% | 99 / 139 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -33.7% | 2020-04-09 | 1.03 | 445 | 42% | +9.4% | -3.7% | 11% | 0% | 99 / 139 | 11.3 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.2% | -34.6% | 2020-03-12 | 1.17 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -34.1% | 2020-03-12 | 1.20 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.5% | -31.8% | 2020-03-12 | 1.19 | 419 | 48% | +15.0% | -0.8% | 12% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -32.5% | 2020-04-09 | 1.05 | 388 | 45% | +11.2% | -2.2% | 11% | 0% | 112 / 156 | 11.1 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.5% | -30.8% | 2020-03-12 | 1.17 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.0% | -37.3% | 2020-05-28 | 1.06 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.0% | -35.3% | 2020-03-20 | 1.15 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.0% | -42.7% | 2020-03-20 | 1.15 | 419 | 48% | +15.1% | -0.7% | 13% | 1% | 119 / 169 | 12.9 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.8% | -27.4% | 2026-11-20 | 1.42 | 585 | 51% | +19.8% | +0.5% | 14% | 1% | 119 / 164 | 17.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.6% | -29.1% | 2025-04-07 | 1.42 | 585 | 50% | +19.3% | +0.8% | 14% | 1% | 119 / 164 | 17.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.7% | -29.9% | 2023-10-27 | 1.51 | 585 | 51% | +19.8% | +0.5% | 14% | 1% | 119 / 164 | 17.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.9% | -30.9% | 2023-10-27 | 1.49 | 585 | 50% | +19.3% | +0.8% | 14% | 1% | 119 / 164 | 17.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.5% | -30.5% | 2026-11-20 | 1.21 | 496 | 49% | +15.3% | -0.5% | 12% | 1% | 136 / 173 | 15.7 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.2% | -29.0% | 2020-03-12 | 1.22 | 496 | 49% | +15.3% | -0.5% | 12% | 1% | 136 / 173 | 15.7 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -29.3% | 2025-04-07 | 1.15 | 502 | 47% | +12.0% | -1.6% | 11% | 0% | 120 / 157 | 14.4 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.5% | -35.0% | 2026-11-23 | 1.12 | 389 | 48% | +12.6% | -1.5% | 11% | 1% | 124 / 158 | 11.3 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.7% | -32.9% | 2020-04-09 | 1.13 | 389 | 48% | +12.6% | -1.5% | 11% | 1% | 124 / 158 | 11.3 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -33.5% | 2016-05-13 | 1.07 | 367 | 49% | +11.5% | -0.6% | 11% | 1% | 119 / 155 | 10.4 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +31.2% | -29.1% | 2025-04-07 | 1.21 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.7% | -27.5% | 2016-02-09 | 1.21 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -28.5% | 2025-04-07 | 1.17 | 438 | 49% | +15.5% | +0.0% | 13% | 1% | 151 / 178 | 14.3 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.4% | -27.3% | 2018-12-24 | 1.17 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -32.6% | 2019-03-06 | 1.07 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.3% | -28.6% | 2022-03-08 | 1.18 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.4% | -32.2% | 2020-03-16 | 1.17 | 432 | 51% | +18.7% | +0.5% | 14% | 1% | 153 / 198 | 15.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +28.2% | -41.0% | 2026-11-25 | 1.13 | 866 | 36% | +7.3% | -2.9% | 6% | 0% | 54 / 92 | 14.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.2% | -39.7% | 2026-11-25 | 1.12 | 866 | 36% | +7.3% | -2.9% | 6% | 0% | 54 / 92 | 14.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -36.6% | 2026-11-25 | 1.11 | 756 | 38% | +7.7% | -2.5% | 7% | 0% | 74 / 100 | 13.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.1% | -34.0% | 2026-11-20 | 1.11 | 506 | 43% | +11.0% | -2.8% | 11% | 0% | 99 / 138 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -32.5% | 2020-03-12 | 1.14 | 506 | 43% | +11.0% | -2.8% | 11% | 0% | 99 / 138 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -33.7% | 2020-04-09 | 1.00 | 446 | 42% | +9.1% | -3.9% | 10% | 0% | 99 / 138 | 11.2 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.6% | -34.6% | 2020-03-12 | 1.14 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -34.1% | 2020-03-12 | 1.17 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -31.8% | 2020-03-12 | 1.16 | 419 | 48% | +14.8% | -0.8% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.5% | 2020-04-09 | 1.03 | 388 | 45% | +10.9% | -2.3% | 11% | 0% | 112 / 156 | 11.1 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.8% | -30.8% | 2020-03-12 | 1.14 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -37.3% | 2020-05-28 | 1.04 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.4% | -35.3% | 2020-03-20 | 1.13 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.5% | -42.7% | 2020-03-20 | 1.13 | 419 | 48% | +14.8% | -0.7% | 12% | 1% | 119 / 168 | 12.9 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.5% | -27.4% | 2026-11-20 | 1.41 | 588 | 51% | +19.5% | +0.5% | 14% | 1% | 118 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.4% | -29.0% | 2025-04-07 | 1.41 | 588 | 50% | +19.0% | +0.3% | 14% | 1% | 118 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.3% | -29.9% | 2023-10-27 | 1.50 | 588 | 51% | +19.5% | +0.5% | 14% | 1% | 118 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.6% | -30.9% | 2023-10-27 | 1.48 | 588 | 50% | +19.0% | +0.3% | 14% | 1% | 118 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.2% | -30.5% | 2026-11-20 | 1.20 | 495 | 49% | +15.0% | -0.6% | 12% | 1% | 134 / 173 | 15.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.9% | -29.0% | 2020-03-12 | 1.20 | 495 | 49% | +15.0% | -0.6% | 12% | 1% | 134 / 173 | 15.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -29.3% | 2025-04-07 | 1.13 | 501 | 47% | +11.7% | -1.7% | 10% | 0% | 119 / 157 | 14.3 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.1% | -35.0% | 2026-11-23 | 1.11 | 390 | 47% | +12.2% | -1.5% | 10% | 1% | 122 / 157 | 11.3 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.2% | -32.9% | 2020-04-09 | 1.11 | 390 | 47% | +12.2% | -1.5% | 10% | 1% | 122 / 157 | 11.3 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -33.5% | 2016-05-13 | 1.05 | 368 | 49% | +11.1% | -0.6% | 11% | 1% | 119 / 153 | 10.4 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +31.1% | -29.1% | 2025-04-07 | 1.20 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.5% | -27.5% | 2016-02-09 | 1.20 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -28.5% | 2025-04-07 | 1.15 | 436 | 49% | +15.3% | +0.0% | 12% | 1% | 151 / 178 | 14.1 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -27.3% | 2018-12-24 | 1.16 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -32.6% | 2019-03-06 | 1.05 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.1% | -28.7% | 2022-03-08 | 1.16 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.2% | -32.2% | 2020-03-16 | 1.16 | 430 | 51% | +18.5% | +0.5% | 13% | 1% | 153 / 197 | 15.5 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +32.3% | -43.2% | 2026-11-25 | 1.25 | 862 | 37% | +8.3% | -3.0% | 8% | 0% | 51 / 91 | 14.3 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +30.7% | -41.7% | 2026-11-25 | 1.24 | 862 | 37% | +8.3% | -3.0% | 8% | 0% | 51 / 91 | 14.3 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -39.8% | 2026-11-25 | 1.23 | 743 | 39% | +9.0% | -2.5% | 8% | 0% | 70 / 99 | 13.5 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.5% | -34.5% | 2026-11-20 | 1.34 | 511 | 43% | +13.3% | -2.9% | 13% | 1% | 97 / 136 | 12.7 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +34.2% | -32.0% | 2026-11-20 | 1.34 | 511 | 43% | +13.3% | -2.9% | 13% | 1% | 97 / 136 | 12.7 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -30.0% | 2026-03-30 | 1.24 | 447 | 43% | +10.6% | -3.1% | 11% | 0% | 99 / 137 | 11.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.0% | -31.4% | 2026-11-20 | 1.29 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.9% | -28.5% | 2026-11-20 | 1.31 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.1% | -27.7% | 2026-11-20 | 1.32 | 414 | 47% | +16.8% | -1.8% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -32.6% | 2026-11-23 | 1.18 | 383 | 45% | +13.1% | -2.6% | 12% | 1% | 119 / 159 | 11.1 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.5% | -28.3% | 2018-12-24 | 1.29 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.9% | -32.8% | 2019-03-06 | 1.19 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.6% | -29.6% | 2018-12-24 | 1.29 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.1% | -36.8% | 2020-03-20 | 1.28 | 414 | 48% | +16.8% | -1.5% | 14% | 2% | 128 / 170 | 12.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.3% | -26.8% | 2025-04-07 | 1.49 | 596 | 50% | +20.6% | +0.1% | 15% | 1% | 123 / 164 | 17.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +38.1% | -28.4% | 2025-04-07 | 1.52 | 596 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 17.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.4% | -28.0% | 2023-10-26 | 1.58 | 596 | 50% | +20.6% | +0.1% | 15% | 1% | 123 / 164 | 17.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.9% | -28.4% | 2025-04-07 | 1.59 | 596 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 17.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.5% | -33.4% | 2026-11-20 | 1.29 | 490 | 47% | +16.7% | -1.7% | 14% | 2% | 127 / 171 | 15.3 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.5% | -29.6% | 2026-11-20 | 1.28 | 490 | 47% | +16.7% | -1.7% | 14% | 2% | 127 / 171 | 15.3 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -30.4% | 2026-11-23 | 1.20 | 494 | 46% | +13.7% | -2.4% | 12% | 1% | 118 / 156 | 14.1 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +34.0% | -38.1% | 2026-11-23 | 1.23 | 387 | 46% | +14.8% | -2.2% | 12% | 1% | 117 / 155 | 11.1 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +32.5% | -35.1% | 2026-11-23 | 1.22 | 387 | 46% | +14.8% | -2.2% | 12% | 1% | 117 / 155 | 11.1 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.7% | -34.4% | 2026-12-21 | 1.21 | 363 | 48% | +13.8% | -1.8% | 13% | 1% | 113 / 152 | 10.2 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +34.7% | -30.1% | 2016-02-09 | 1.31 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +32.4% | -30.0% | 2016-02-09 | 1.29 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.3% | -29.1% | 2023-04-26 | 1.25 | 424 | 49% | +18.6% | -0.5% | 14% | 1% | 124 / 176 | 13.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +29.2% | -28.4% | 2018-12-24 | 1.27 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +25.7% | -31.8% | 2019-03-06 | 1.17 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +30.2% | -29.6% | 2018-12-24 | 1.27 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +34.3% | -34.4% | 2020-03-18 | 1.25 | 417 | 50% | +20.7% | +0.0% | 15% | 2% | 152 / 193 | 14.7 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +31.8% | -43.2% | 2026-11-25 | 1.23 | 847 | 37% | +8.3% | -2.8% | 8% | 0% | 52 / 91 | 14.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +30.1% | -41.7% | 2026-11-25 | 1.21 | 847 | 37% | +8.3% | -2.8% | 8% | 0% | 52 / 91 | 14.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -39.8% | 2026-11-25 | 1.20 | 729 | 39% | +8.9% | -2.4% | 8% | 0% | 70 / 100 | 13.2 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.5% | -34.5% | 2026-11-20 | 1.29 | 501 | 43% | +13.2% | -2.9% | 13% | 1% | 97 / 136 | 12.5 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.0% | -32.0% | 2026-11-20 | 1.29 | 501 | 43% | +13.2% | -2.9% | 13% | 1% | 97 / 136 | 12.5 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -30.0% | 2026-03-30 | 1.18 | 438 | 42% | +10.3% | -3.3% | 11% | 0% | 99 / 137 | 11.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.4% | -31.4% | 2026-11-20 | 1.26 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.1% | -28.5% | 2026-11-20 | 1.28 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.2% | -28.5% | 2021-05-13 | 1.28 | 408 | 47% | +16.4% | -1.9% | 13% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -32.6% | 2026-11-23 | 1.16 | 377 | 45% | +12.6% | -2.6% | 12% | 1% | 119 / 157 | 10.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.6% | -27.9% | 2018-12-24 | 1.24 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.7% | -32.8% | 2019-03-06 | 1.13 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.8% | -29.2% | 2018-12-24 | 1.25 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.5% | -36.8% | 2020-03-20 | 1.25 | 408 | 47% | +16.4% | -1.6% | 14% | 2% | 127 / 168 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.8% | -26.8% | 2025-04-07 | 1.47 | 587 | 50% | +20.4% | +0.1% | 15% | 1% | 123 / 164 | 17.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.5% | -28.4% | 2025-04-07 | 1.49 | 587 | 50% | +19.9% | -0.3% | 15% | 1% | 123 / 164 | 17.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.9% | -28.0% | 2023-10-26 | 1.55 | 587 | 50% | +20.4% | +0.1% | 15% | 1% | 123 / 164 | 17.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.3% | -28.4% | 2025-04-07 | 1.56 | 587 | 50% | +19.9% | -0.3% | 15% | 1% | 123 / 164 | 17.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.2% | -33.4% | 2026-11-20 | 1.26 | 481 | 47% | +16.4% | -1.8% | 13% | 2% | 127 / 170 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.9% | -29.6% | 2026-11-20 | 1.25 | 481 | 47% | +16.4% | -1.8% | 13% | 2% | 127 / 170 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -30.4% | 2026-11-23 | 1.18 | 485 | 45% | +13.4% | -2.4% | 12% | 1% | 118 / 155 | 13.7 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +33.3% | -38.1% | 2026-11-23 | 1.21 | 383 | 46% | +14.7% | -2.2% | 12% | 1% | 117 / 154 | 10.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +31.6% | -35.1% | 2026-11-23 | 1.19 | 383 | 46% | +14.7% | -2.2% | 12% | 1% | 117 / 154 | 10.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +31.8% | -34.4% | 2026-12-21 | 1.18 | 359 | 48% | +13.7% | -1.8% | 13% | 1% | 113 / 152 | 10.0 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +34.6% | -30.1% | 2016-02-09 | 1.29 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +32.1% | -30.0% | 2016-02-09 | 1.27 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.1% | -29.6% | 2023-04-26 | 1.24 | 417 | 48% | +18.5% | -0.5% | 14% | 1% | 124 / 176 | 13.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.8% | -28.4% | 2018-12-24 | 1.24 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +25.2% | -31.8% | 2019-03-06 | 1.14 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.8% | -29.6% | 2018-12-24 | 1.24 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +34.0% | -34.4% | 2020-03-18 | 1.24 | 410 | 49% | +20.7% | -0.2% | 15% | 2% | 152 / 193 | 14.4 | 24 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +25.9% | +18.2% | +18.2% | +18.2% | +18.2% | +18.2% | +38.2% | +32.8% | +13.4% |
| 2013 | +53.6% | +56.6% | +56.6% | +56.6% | +56.6% | +56.6% | +72.5% | +72.5% | +29.6% |
| 2014 | +15.7% | +14.5% | +14.8% | +14.5% | +14.5% | +14.5% | +22.5% | +22.5% | +11.4% |
| 2015 | +13.7% | +20.7% | +21.1% | +20.7% | +20.7% | +20.7% | +23.9% | +23.9% | -0.7% |
| 2016 | +7.8% | +3.6% | +13.2% | +2.5% | +2.5% | +2.5% | +10.6% | +9.6% | +9.5% |
| 2017 | +66.6% | +61.7% | +66.7% | +59.8% | +58.1% | +59.8% | +79.0% | +78.7% | +19.4% |
| 2018 | +10.2% | +23.9% | +24.1% | +26.3% | +26.3% | +26.3% | +17.3% | +20.9% | -6.2% |
| 2019 | +42.0% | +16.0% | +16.0% | +16.0% | +16.0% | +16.0% | +43.3% | +46.1% | +28.9% |
| 2020 | +88.9% | +72.6% | +73.8% | +72.6% | +72.6% | +71.5% | +119.0% | +118.7% | +16.3% |
| 2021 | +38.8% | +71.3% | +71.7% | +71.3% | +71.3% | +56.7% | +36.0% | +24.2% | +26.9% |
| 2022 | -15.4% | -15.6% | -15.6% | -15.6% | -15.6% | -15.0% | -15.9% | -15.2% | -19.4% |
| 2023 | +29.7% | +49.8% | +45.6% | +49.8% | +49.8% | +49.8% | +44.2% | +44.2% | +24.2% |
| 2024 | +39.9% | +50.6% | +50.2% | +50.6% | +50.6% | +51.1% | +24.2% | +24.2% | +23.3% |
| 2025 | +26.4% | +24.5% | +26.8% | +25.9% | +20.5% | +19.9% | +21.4% | +21.4% | +16.4% |
| 2026 | +5.5% | +25.4% | +20.0% | +21.6% | +21.1% | +21.1% | +8.7% | +8.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +18.5% | +8.3% | +8.3% | +8.3% | +8.3% | +8.3% | +30.0% | +26.8% | +13.4% |
| 2013 | +56.0% | +65.4% | +65.4% | +65.4% | +65.4% | +65.4% | +63.5% | +65.5% | +29.6% |
| 2014 | +19.4% | +15.6% | +15.6% | +15.6% | +15.6% | +15.6% | +20.5% | +20.5% | +11.4% |
| 2015 | +16.8% | +17.4% | +19.9% | +17.4% | +17.4% | +17.4% | +16.8% | +16.8% | -0.7% |
| 2016 | +7.6% | +6.7% | +14.8% | +6.7% | +6.7% | +6.7% | +14.0% | +16.0% | +9.5% |
| 2017 | +61.6% | +59.0% | +62.0% | +59.0% | +57.7% | +59.0% | +78.3% | +78.3% | +19.4% |
| 2018 | +11.8% | +24.7% | +25.4% | +25.8% | +25.8% | +25.8% | +17.4% | +18.1% | -6.2% |
| 2019 | +49.0% | +48.2% | +47.6% | +32.5% | +32.5% | +32.5% | +52.1% | +52.1% | +28.9% |
| 2020 | +83.9% | +83.8% | +84.6% | +81.5% | +81.5% | +81.5% | +104.2% | +103.8% | +16.3% |
| 2021 | +34.9% | +42.8% | +41.6% | +43.2% | +43.2% | +36.2% | +31.5% | +25.4% | +26.9% |
| 2022 | -15.1% | -15.6% | -15.6% | -15.6% | -15.6% | -15.2% | -16.5% | -16.1% | -19.4% |
| 2023 | +30.2% | +49.0% | +47.3% | +49.0% | +49.0% | +49.0% | +41.7% | +41.7% | +24.2% |
| 2024 | +43.9% | +47.7% | +47.8% | +47.7% | +47.7% | +49.0% | +51.4% | +51.4% | +23.3% |
| 2025 | +28.8% | +29.8% | +30.8% | +28.2% | +27.4% | +27.4% | +23.4% | +23.0% | +16.4% |
| 2026 | +13.2% | +18.4% | +15.5% | +18.4% | +18.4% | +18.4% | +4.6% | +4.6% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +26.6% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% | +39.5% | +34.7% | +13.4% |
| 2013 | +55.8% | +57.1% | +57.1% | +57.1% | +57.1% | +57.1% | +76.5% | +77.8% | +29.6% |
| 2014 | +20.3% | +22.7% | +23.2% | +22.7% | +22.7% | +22.7% | +33.4% | +33.5% | +11.4% |
| 2015 | +15.3% | +22.7% | +22.5% | +22.7% | +22.7% | +22.7% | +27.4% | +27.4% | -0.7% |
| 2016 | +6.1% | +1.3% | +10.8% | +0.2% | +0.2% | +0.2% | +7.4% | +6.6% | +9.5% |
| 2017 | +68.5% | +62.6% | +69.5% | +61.0% | +59.3% | +61.0% | +79.4% | +79.1% | +19.4% |
| 2018 | +10.5% | +25.4% | +24.8% | +27.7% | +27.7% | +27.7% | +19.6% | +23.2% | -6.2% |
| 2019 | +40.7% | +15.3% | +15.3% | +15.3% | +15.3% | +15.3% | +42.6% | +44.8% | +28.9% |
| 2020 | +96.0% | +78.2% | +79.2% | +78.2% | +78.2% | +77.2% | +125.4% | +125.2% | +16.3% |
| 2021 | +38.9% | +70.0% | +70.4% | +70.0% | +70.0% | +57.3% | +35.8% | +25.2% | +26.9% |
| 2022 | -15.8% | -15.8% | -15.8% | -15.8% | -15.8% | -15.2% | -16.2% | -15.5% | -19.4% |
| 2023 | +28.3% | +49.0% | +44.9% | +49.0% | +49.0% | +49.0% | +42.7% | +42.7% | +24.2% |
| 2024 | +40.0% | +46.2% | +46.2% | +46.2% | +46.2% | +46.8% | +23.1% | +23.1% | +23.3% |
| 2025 | +25.7% | +22.3% | +24.6% | +23.9% | +18.7% | +18.2% | +20.0% | +20.0% | +16.4% |
| 2026 | +5.6% | +24.8% | +18.9% | +20.1% | +20.1% | +20.1% | +8.6% | +8.6% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +57.3% | +129.9% | +28.9% | +71.4% |  | +71.8% |
| G15.Q75.G67 | daily | monthly EW | storm | +58.1% | +126.7% | +29.9% | +68.5% |  | +70.8% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +51.3% | +144.1% | +32.8% | +60.1% |  | +72.1% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +53.2% | +137.6% | +33.3% | +58.0% |  | +70.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +52.1% | +139.8% | +29.3% | +59.6% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +53.3% | +132.5% | +30.8% | +58.3% |  | +68.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.2% | +128.1% | +30.6% | +57.4% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +61.6% | +125.3% | +29.1% | +55.7% |  | +67.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +62.3% | +124.0% | +28.2% | +53.2% |  | +66.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +63.6% | +107.6% | +27.5% | +55.8% |  | +63.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +57.1% | +118.0% | +32.9% | +62.5% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +53.7% | +134.9% | +29.9% | +65.6% |  | +71.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +53.1% | +130.5% | +29.3% | +59.3% |  | +68.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +59.7% | +134.9% | +28.4% | +61.4% |  | +71.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.4% | +96.6% | +26.9% | +43.0% |  | +50.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.4% | +65.5% | +23.1% | +28.5% |  | +33.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +38.7% | +106.4% | +26.0% | +46.5% |  | +54.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +62.8% | +155.3% | +36.8% | +66.0% |  | +80.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +24.2% | +77.0% | +22.7% | +35.3% |  | +39.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +30.8% | +95.8% | +32.1% | +32.7% |  | +47.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +24.2% | +70.6% | +21.4% | +35.3% |  | +37.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +27.1% | +97.7% | +22.7% | +29.9% |  | +44.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +91.6% | +226.4% | +35.2% | +96.0% |  | +112.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +65.0% | +151.2% | +26.5% | +74.1% |  | +79.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +65.7% | +144.2% | +23.4% | +62.5% |  | +73.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +55.4% | +107.1% | +30.8% | +54.1% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +62.4% | +119.4% | +30.8% | +57.1% |  | +67.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +86.2% | +159.1% | +30.8% | +82.5% |  | +89.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +70.0% | +132.5% | +30.8% | +60.2% |  | +73.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +94.6% | +173.9% | +30.8% | +85.9% |  | +96.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +88.4% | +172.0% | +30.8% | +89.7% |  | +95.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +61.0% | +129.4% | +30.8% | +54.1% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +88.8% | +165.8% | +30.8% | +73.5% |  | +89.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +90.4% | +178.7% | +30.8% | +73.9% |  | +93.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +90.7% | +178.0% | +30.8% | +79.6% |  | +94.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +53.3% | +132.5% | +41.9% | +58.3% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +91.6% | +226.4% | +41.9% | +96.0% |  | +114.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +91.6% | +226.4% | +30.8% | +96.0% |  | +111.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +53.3% | +132.5% | +35.2% | +58.3% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +53.3% | +132.5% | +63.5% | +58.3% |  | +76.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +53.3% | +132.5% | +28.8% | +58.3% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +53.3% | +132.5% | +35.2% | +58.3% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +53.3% | +132.5% | +59.8% | +58.3% |  | +76.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +53.3% | +132.5% | +41.8% | +58.3% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +91.6% | +226.4% | +41.8% | +96.0% |  | +114.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +91.6% | +226.4% | +71.5% | +96.0% |  | +121.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +91.6% | +226.4% | +32.0% | +96.0% |  | +111.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +91.6% | +226.4% | +41.8% | +96.0% |  | +114.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +91.6% | +226.4% | +67.6% | +96.0% |  | +120.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +52.1% | +149.5% | +44.8% | +78.9% |  | +81.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +55.2% | +176.6% | +62.1% | +93.2% |  | +96.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +68.5% | +199.4% | +67.2% | +95.9% |  | +107.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +79.5% | +221.9% | +67.7% | +96.0% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +52.1% | +133.8% | +27.4% | +71.4% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +51.5% | +128.2% | +28.1% | +67.6% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +60.9% | +154.7% | +33.9% | +77.3% |  | +81.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +87.0% | +218.4% | +52.2% | +106.9% |  | +116.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +44.9% | +123.3% | +26.0% | +68.3% |  | +65.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.6% | +119.2% | +26.9% | +63.8% |  | +63.9% |
| G15.Q75.G67 | month-end | drift | storm | +59.0% | +140.8% | +31.3% | +64.3% |  | +73.8% |
| G15.Q75.G67 | month-end | monthly EW | storm | +58.5% | +129.4% | +31.1% | +59.3% |  | +69.6% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +37.2% | +95.1% | +26.4% | +45.4% |  | +51.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +18.4% | +65.3% | +21.8% | +32.2% |  | +34.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +40.9% | +107.3% | +29.5% | +49.5% |  | +56.8% |
| G15.Q75.G67 | month-end | monthly EW | none | +66.6% | +157.8% | +37.9% | +68.4% |  | +82.7% |
| Db10.U75.Dn30 | daily | drift | storm | +60.3% | +131.6% | +43.3% | +69.3% |  | +76.1% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +60.3% | +125.8% | +43.5% | +65.2% |  | +73.7% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +24.2% | +130.2% | +46.5% | +55.2% |  | +64.0% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.2% | +123.2% | +45.1% | +52.5% |  | +61.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +24.3% | +130.9% | +50.6% | +55.2% |  | +65.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +24.9% | +125.2% | +51.3% | +54.7% |  | +64.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +21.8% | +123.1% | +51.4% | +54.2% |  | +62.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.1% | +93.6% | +44.7% | +40.1% |  | +46.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +65.5% | +38.1% | +26.3% |  | +31.2% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.5% | +109.5% | +41.2% | +43.3% |  | +51.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +32.4% | +162.2% | +55.2% | +61.8% |  | +77.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +50.1% | +124.7% | +48.9% | +74.0% |  | +74.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +47.4% | +118.6% | +49.9% | +69.3% |  | +71.3% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.9% | +132.2% | +36.7% | +63.4% |  | +69.6% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.1% | +128.3% | +37.1% | +57.7% |  | +67.1% |
| Db10.U75.Dn30 | month-end | drift | storm | +60.1% | +138.1% | +50.4% | +69.8% |  | +79.6% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +57.2% | +125.6% | +50.3% | +63.2% |  | +74.1% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +37.4% | +92.4% | +43.0% | +48.4% |  | +55.3% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +19.5% | +63.4% | +35.9% | +34.4% |  | +38.3% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +41.0% | +104.5% | +47.7% | +52.4% |  | +61.4% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +65.3% | +153.7% | +57.9% | +72.0% |  | +87.2% |
| Ab10.U75.An30 | daily | drift | storm | +59.2% | +129.9% | +42.7% | +70.0% |  | +75.4% |
| Ab10.U75.An30 | daily | monthly EW | storm | +58.8% | +123.6% | +41.9% | +67.6% |  | +73.0% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +22.4% | +128.0% | +44.1% | +59.8% |  | +63.6% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +23.6% | +121.1% | +41.9% | +57.0% |  | +60.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +24.6% | +128.1% | +46.4% | +60.2% |  | +64.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +25.3% | +122.7% | +47.0% | +59.5% |  | +63.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.3% | +121.0% | +47.4% | +56.8% |  | +61.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.3% | +91.4% | +40.4% | +44.7% |  | +46.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +63.7% | +33.9% | +30.6% |  | +30.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +12.9% | +107.1% | +36.3% | +48.0% |  | +51.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +33.2% | +159.2% | +50.0% | +66.8% |  | +77.3% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +51.5% | +122.1% | +49.0% | +71.6% |  | +73.5% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +49.0% | +116.3% | +49.8% | +71.0% |  | +71.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.2% | +128.9% | +34.5% | +59.2% |  | +67.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +46.8% | +125.2% | +34.4% | +58.0% |  | +66.1% |
| Ab10.U75.An30 | month-end | drift | storm | +59.3% | +135.7% | +49.1% | +67.0% |  | +77.8% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +56.5% | +123.8% | +48.7% | +63.3% |  | +73.1% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +36.7% | +90.8% | +42.1% | +49.3% |  | +54.8% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +18.9% | +62.0% | +35.7% | +36.0% |  | +38.2% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +40.4% | +103.1% | +45.2% | +53.3% |  | +60.5% |
| Ab10.U75.An30 | month-end | monthly EW | none | +64.5% | +152.4% | +54.4% | +72.0% |  | +85.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +48.7% | +131.6% | +41.8% | +71.0% |  | +73.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +49.8% | +125.8% | +41.9% | +66.4% |  | +71.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +24.2% | +130.2% | +46.8% | +59.0% |  | +65.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.2% | +123.2% | +45.2% | +56.3% |  | +62.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +24.3% | +130.9% | +50.6% | +58.9% |  | +66.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +24.9% | +125.2% | +51.3% | +58.4% |  | +65.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +21.8% | +123.1% | +51.4% | +57.3% |  | +63.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.1% | +93.6% | +44.7% | +43.4% |  | +47.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +65.5% | +38.1% | +29.0% |  | +31.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.5% | +109.5% | +41.2% | +46.6% |  | +52.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +32.4% | +162.2% | +55.2% | +65.6% |  | +78.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +36.0% | +123.8% | +48.9% | +76.8% |  | +71.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +35.3% | +116.8% | +49.9% | +72.2% |  | +68.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.1% | +130.6% | +33.5% | +66.9% |  | +67.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.8% | +124.0% | +34.0% | +61.4% |  | +64.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +41.8% | +134.7% | +50.4% | +69.0% |  | +74.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +40.9% | +122.0% | +50.3% | +62.0% |  | +68.8% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +23.1% | +92.5% | +43.0% | +47.3% |  | +51.5% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +7.1% | +66.1% | +35.9% | +33.4% |  | +35.6% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +26.4% | +104.1% | +47.7% | +51.3% |  | +57.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +48.1% | +148.3% | +57.9% | +70.7% |  | +81.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | drift | storm | +48.7% | +131.6% | +41.8% | +66.5% |  | +72.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +49.8% | +125.8% | +41.9% | +62.1% |  | +69.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +24.2% | +130.2% | +46.8% | +50.6% |  | +63.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.2% | +123.2% | +45.2% | +47.4% |  | +60.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +24.3% | +130.9% | +50.6% | +50.7% |  | +64.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +24.9% | +125.2% | +51.3% | +49.6% |  | +62.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +21.8% | +123.1% | +51.4% | +50.2% |  | +61.6% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.1% | +93.6% | +44.7% | +35.5% |  | +45.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +65.5% | +38.1% | +22.1% |  | +30.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.5% | +109.5% | +41.2% | +38.6% |  | +50.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +32.4% | +162.2% | +55.2% | +56.4% |  | +76.5% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +36.0% | +123.8% | +48.9% | +70.0% |  | +69.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +35.3% | +116.8% | +49.9% | +64.9% |  | +66.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.1% | +130.6% | +33.5% | +62.0% |  | +66.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.8% | +124.0% | +34.0% | +56.2% |  | +63.0% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | drift | storm | +41.8% | +134.7% | +50.4% | +68.0% |  | +73.7% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +40.9% | +122.0% | +50.3% | +61.0% |  | +68.6% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +23.1% | +92.5% | +43.0% | +46.4% |  | +51.3% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +7.1% | +66.1% | +35.9% | +32.5% |  | +35.4% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +26.4% | +104.1% | +47.7% | +50.3% |  | +57.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +48.1% | +148.3% | +57.9% | +69.7% |  | +81.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | drift | storm | +48.7% | +129.4% | +41.8% | +66.4% |  | +71.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | monthly EW | storm | +49.8% | +123.7% | +41.9% | +62.1% |  | +69.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +24.2% | +127.9% | +46.8% | +50.6% |  | +62.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.2% | +120.7% | +45.2% | +47.4% |  | +59.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +24.3% | +129.2% | +50.6% | +50.8% |  | +63.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +24.9% | +123.4% | +51.3% | +49.6% |  | +62.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +21.8% | +121.7% | +51.4% | +50.2% |  | +61.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.1% | +92.1% | +44.7% | +35.5% |  | +45.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +64.2% | +38.1% | +22.1% |  | +29.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.5% | +107.8% | +41.2% | +38.6% |  | +50.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +32.4% | +160.0% | +55.2% | +56.4% |  | +76.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +36.0% | +122.7% | +48.9% | +69.8% |  | +69.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +35.3% | +115.7% | +49.9% | +64.9% |  | +66.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.1% | +128.8% | +33.5% | +61.6% |  | +65.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.8% | +122.0% | +34.0% | +56.2% |  | +62.5% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | drift | storm | +41.8% | +135.4% | +50.4% | +67.8% |  | +73.9% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm | +40.9% | +122.1% | +50.3% | +61.0% |  | +68.6% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +23.1% | +92.6% | +43.0% | +46.4% |  | +51.3% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +7.1% | +66.2% | +35.9% | +32.5% |  | +35.4% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | trend half | +26.4% | +104.2% | +47.7% | +50.3% |  | +57.1% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | none | +48.1% | +148.5% | +57.9% | +69.7% |  | +81.0% |
| Db8.Q75.Dn30 | daily | drift | storm | +54.0% | +151.7% | +38.0% | +53.6% |  | +74.3% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +55.9% | +149.3% | +39.7% | +51.2% |  | +74.0% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +54.5% | +173.7% | +43.7% | +36.9% |  | +77.2% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +56.5% | +169.2% | +43.6% | +35.8% |  | +76.3% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +54.1% | +165.3% | +44.0% | +39.5% |  | +75.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +54.8% | +159.2% | +45.6% | +40.2% |  | +75.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.3% | +155.3% | +46.0% | +41.0% |  | +73.4% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.2% | +119.5% | +41.2% | +26.7% |  | +56.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +85.0% | +36.7% | +14.0% |  | +39.2% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +41.4% | +130.0% | +39.2% | +29.9% |  | +60.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +64.2% | +183.4% | +51.1% | +47.2% |  | +86.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +52.9% | +154.8% | +41.5% | +62.2% |  | +77.9% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +53.3% | +148.4% | +42.9% | +57.3% |  | +75.5% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.5% | +149.6% | +34.3% | +52.4% |  | +71.5% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.5% | +146.5% | +34.2% | +47.2% |  | +69.8% |
| Db8.Q75.Dn30 | month-end | drift | storm | +62.3% | +161.7% | +42.1% | +54.9% |  | +80.3% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +62.8% | +147.4% | +42.8% | +48.9% |  | +75.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +40.8% | +110.9% | +37.8% | +36.8% |  | +56.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +21.3% | +79.0% | +32.7% | +25.0% |  | +39.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +44.8% | +123.7% | +40.8% | +40.3% |  | +62.4% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +71.6% | +177.2% | +50.0% | +56.7% |  | +88.9% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +56.2% | +150.1% | +38.2% | +53.1% |  | +74.4% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +58.1% | +147.8% | +39.9% | +50.6% |  | +74.1% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +55.3% | +172.6% | +44.0% | +36.9% |  | +77.2% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +57.4% | +167.9% | +43.7% | +35.8% |  | +76.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +56.8% | +164.5% | +44.0% | +39.5% |  | +76.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +58.1% | +158.1% | +45.6% | +40.2% |  | +75.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.7% | +154.1% | +46.0% | +41.0% |  | +74.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.6% | +118.5% | +41.2% | +26.7% |  | +56.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +84.2% | +36.7% | +14.0% |  | +39.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +43.4% | +129.0% | +39.2% | +29.9% |  | +60.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +68.6% | +182.2% | +51.1% | +47.2% |  | +87.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +55.6% | +154.0% | +41.5% | +61.7% |  | +78.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +56.5% | +147.4% | +42.9% | +56.7% |  | +75.9% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.5% | +148.8% | +34.3% | +53.3% |  | +71.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.5% | +145.5% | +34.2% | +48.0% |  | +69.8% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +62.3% | +161.4% | +42.1% | +54.6% |  | +80.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +62.8% | +146.7% | +42.8% | +48.4% |  | +75.2% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +40.8% | +110.3% | +37.8% | +36.3% |  | +56.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +21.3% | +78.5% | +32.7% | +24.6% |  | +39.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +44.8% | +123.1% | +40.8% | +39.9% |  | +62.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +71.6% | +176.5% | +50.0% | +56.2% |  | +88.6% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm [executed one close later] | -27.9% | -22.0% | -21.1% | -28.0% | -26.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -26.9% | -23.1% | -20.0% | -24.3% | -24.5% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.9% | -23.3% | -19.3% | -24.4% | -22.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.7% | -21.8% | -23.7% | -26.7% | -26.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.7% | -22.4% | -24.4% | -26.8% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.1% | -23.7% | -22.7% | -27.1% | -34.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -28.4% | -23.7% | -22.1% | -26.5% | -28.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.6% | -23.2% | -22.1% | -27.0% | -28.5% |
| G15.Q75.G67 | storm + trend half | -28.3% | -19.2% | -20.9% | -23.8% | -25.4% |
| G15.Q75.G67 | storm + trend out | -29.9% | -14.9% | -20.9% | -21.3% | -23.7% |
| G15.Q75.G67 | trend half | -30.2% | -24.6% | -28.5% | -24.3% | -25.4% |
| G15.Q75.G67 | none | -31.2% | -34.0% | -35.6% | -27.4% | -27.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -21.5% | -15.1% | -19.8% | -20.3% | -20.1% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -22.8% | -17.4% | -20.9% | -22.7% | -25.7% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -21.5% | -15.1% | -25.3% | -20.3% | -20.1% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -25.7% | -21.4% | -18.3% | -20.7% | -14.4% |
| G15.Q75.G67 | storm, V-shape 2x all | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 1x all | -27.3% | -22.9% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -27.3% | -22.9% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x all | -27.3% | -23.4% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -27.3% | -22.9% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -27.3% | -23.4% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V stop-sized all | -27.3% | -23.4% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in V windows | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -27.3% | -23.5% | -20.9% | -26.3% | -27.8% |
| Db10.U75.Dn30 | storm | -24.0% | -23.7% | -21.5% | -25.1% | -26.2% |
| Db10.U75.Dn30 | storm [executed one close later] | -25.1% | -22.1% | -21.6% | -27.0% | -24.9% |
| Db10.U75.Dn30 | storm + trend half | -25.8% | -20.0% | -21.5% | -22.6% | -23.8% |
| Db10.U75.Dn30 | storm + trend out | -28.3% | -16.4% | -21.5% | -20.2% | -23.2% |
| Db10.U75.Dn30 | trend half | -27.6% | -25.2% | -29.4% | -23.2% | -23.8% |
| Db10.U75.Dn30 | none | -27.6% | -33.7% | -35.2% | -26.3% | -26.2% |
| Ab10.U75.An30 | storm | -24.9% | -23.7% | -21.5% | -24.9% | -27.0% |
| Ab10.U75.An30 | storm [executed one close later] | -26.5% | -22.1% | -21.6% | -26.8% | -25.5% |
| Ab10.U75.An30 | storm + trend half | -27.0% | -20.0% | -21.5% | -22.4% | -24.3% |
| Ab10.U75.An30 | storm + trend out | -29.8% | -16.4% | -21.5% | -19.9% | -23.4% |
| Ab10.U75.An30 | trend half | -28.2% | -25.2% | -29.4% | -23.0% | -24.3% |
| Ab10.U75.An30 | none | -27.5% | -33.7% | -35.2% | -26.1% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -24.0% | -23.7% | -21.5% | -25.1% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -25.1% | -22.1% | -21.6% | -27.0% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -25.8% | -20.0% | -21.5% | -22.6% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | -28.3% | -16.4% | -21.5% | -20.2% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -27.6% | -25.2% | -29.4% | -23.2% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -27.6% | -33.7% | -35.2% | -26.3% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm | -24.0% | -23.7% | -21.5% | -25.1% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm [executed one close later] | -25.1% | -22.1% | -21.6% | -27.0% | -25.5% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend half | -25.8% | -20.0% | -21.5% | -22.6% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend out | -28.3% | -16.4% | -21.5% | -20.2% | -23.4% |
| Db10x5.Q100x50.U75x100.Dn30 | trend half | -27.6% | -25.2% | -29.4% | -23.2% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | none | -27.6% | -33.7% | -35.2% | -26.3% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm | -24.0% | -23.7% | -21.8% | -25.0% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm [executed one close later] | -25.1% | -22.1% | -21.9% | -26.9% | -25.5% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend half | -25.8% | -20.0% | -21.8% | -22.5% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend out | -28.3% | -16.4% | -21.8% | -20.1% | -23.4% |
| Db10x3.Q100x33.U75x100.Dn30 | trend half | -27.6% | -25.2% | -29.0% | -23.2% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | none | -27.6% | -33.7% | -34.6% | -26.3% | -27.0% |
| Db8.Q75.Dn30 | storm | -26.4% | -23.6% | -22.6% | -24.5% | -28.5% |
| Db8.Q75.Dn30 | storm [executed one close later] | -27.4% | -21.6% | -23.3% | -26.3% | -27.4% |
| Db8.Q75.Dn30 | storm + trend half | -28.3% | -19.1% | -22.6% | -22.0% | -26.1% |
| Db8.Q75.Dn30 | storm + trend out | -31.0% | -14.6% | -22.6% | -19.7% | -24.6% |
| Db8.Q75.Dn30 | trend half | -29.6% | -26.1% | -28.4% | -22.5% | -26.1% |
| Db8.Q75.Dn30 | none | -29.0% | -36.8% | -32.2% | -25.4% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm | -25.6% | -23.6% | -22.9% | -24.5% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -27.3% | -21.6% | -23.7% | -26.3% | -27.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -27.9% | -19.1% | -22.9% | -22.0% | -26.1% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -31.0% | -14.6% | -22.9% | -19.7% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -29.2% | -26.1% | -28.0% | -22.5% | -26.1% |
| Db8x4.Q75x50.Dn30 | none | -28.1% | -36.8% | -31.6% | -25.4% | -28.5% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 31%, median share of time held 38%, median round trips 6, median re-buy price vs the previous exit +30.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 22% | +14479% | +492% | 36% | -76% | +1% | +118% | +39% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 31% | +6859% | +22% | 5% | -66% | -15% | +40% | +64% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 8 | 39% | +5097% | +533% | 47% | -85% | -23% | +191% | +26% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 12 | 37% | +2860% | -1% | -0% | -59% | -27% | +45% | +25% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 48% | +1456% | +181% | 38% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 8 | 51% | +1184% | +149% | 36% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 5 | 21% | +1090% | +14% | 5% | -45% | -13% | +25% | +70% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| TTWO | 2013-06-04 → 2020-11-13 | 7.4 | 2 | 11% | +906% | +16% | 6% | -39% | +5% | +10% | +771% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 36%, median share of time held 45%, median round trips 7, median re-buy price vs the previous exit +24.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 22% | +14479% | +492% | 36% | -76% | +1% | +118% | +39% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 38% | +6859% | +76% | 13% | -66% | -15% | +80% | +34% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 7 | 51% | +2997% | +238% | 35% | -63% | -13% | +215% | +30% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 13 | 37% | +2860% | -13% | -4% | -59% | -27% | +45% | +27% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 6 | 31% | +2385% | -7% | -2% | -65% | -16% | +19% | +68% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 31% | +2059% | +52% | 14% | -73% | -34% | +71% | +410% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 8 | 51% | +1184% | +149% | 36% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 8 | 43% | +1090% | +43% | 14% | -45% | -17% | +46% | +12% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 45%, median share of time held 54%, median round trips 3, median re-buy price vs the previous exit +89.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -10%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 43% | +14479% | +3558% | 72% | -76% | +1% | +780% | +32% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| NVDA | 2017-03-17 → 2026-12-31 | 9.8 | 3 | 71% | +5052% | +311% | 36% | -66% | -9% | +210% | +255% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 9 | 65% | +4755% | +178% | 26% | -60% | -44% | +67% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 3 | 49% | +3132% | +214% | 33% | -63% | -18% | +251% | +221% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 34% | +2893% | +311% | 42% | -54% | -19% | +313% | +220% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 67% | +2405% | +123% | 25% | -54% | -10% | +139% | +236% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| MELI | 2012-03-23 → 2025-10-31 | 13.6 | 10 | 67% | +2359% | +346% | 47% | -69% | -23% | +325% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 40% | +2226% | +417% | 52% | -85% | +16% | +158% | +141% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 6 | 34% | +2035% | +96% | 22% | -58% | -9% | +63% | +83% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-03-06 → 2024-04-30 | 12.2 | 4 | 39% | +1789% | +99% | 23% | -38% | -10% | +101% | +178% |
| URI | 2012-12-24 → 2025-12-31 | 13.0 | 3 | 45% | +1758% | +186% | 36% | -64% | -10% | +113% | +157% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 4 | 65% | +1250% | +47% | 15% | -46% | -31% | +183% | +93% |
| MU | 2018-07-11 → 2026-12-31 | 8.5 | 2 | 10% | +1185% | +45% | 15% | -58% | -13% | +67% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 6857.T | 2020-06-25 → 2026-12-31 | 6.5 | 3 | 54% | +1172% | +274% | 52% | -55% | +43% | +81% | +118% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 25% | +1130% | -24% | -11% | -56% | -25% | +7% | +237% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 43%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +56.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 27% | +14479% | +419% | 33% | -76% | +1% | +203% | +50% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| NVDA | 2017-03-17 → 2026-12-31 | 9.8 | 4 | 53% | +5052% | -26% | -8% | -66% | -21% | +14% | +315% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 3 | 40% | +3132% | +200% | 32% | -63% | -9% | +251% | +386% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 34% | +2893% | +311% | 42% | -54% | -19% | +313% | +220% |
| AXON | 2014-01-14 → 2026-07-31 | 12.5 | 10 | 58% | +2821% | -14% | -4% | -60% | -44% | +67% | +34% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| MELI | 2012-03-23 → 2025-10-31 | 13.6 | 10 | 67% | +2359% | +346% | 47% | -69% | -23% | +325% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 40% | +2226% | +417% | 52% | -85% | +16% | +158% | +141% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 6 | 25% | +2035% | +31% | 9% | -58% | -9% | +23% | +83% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 4 | 37% | +1885% | +109% | 25% | -38% | -10% | +101% | +178% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 28% | +1625% | +122% | 28% | -64% | -10% | +64% | +17% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 8 | 62% | +1591% | +316% | 50% | -48% | -23% | +130% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| MU | 2018-07-11 → 2026-12-31 | 8.5 | 2 | 10% | +1185% | +45% | 15% | -58% | -13% | +67% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 24% | +1130% | -11% | -5% | -56% | -13% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 5 | 38% | +1112% | +160% | 38% | -57% | -11% | +90% | +46% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 4 | 38% | +1090% | -15% | -7% | -45% | -13% | +17% | +149% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 28%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +35.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 25% | +14479% | +396% | 32% | -76% | +1% | +189% | +50% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 42% | +6859% | -13% | -3% | -66% | -15% | +13% | +92% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 50% | +5097% | +2303% | 80% | -85% | -23% | +680% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 44% | +3999% | +36% | 8% | -59% | -27% | +45% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 4 | 29% | +1885% | +116% | 26% | -38% | -6% | +136% | +26% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 6 | 24% | +1365% | +89% | 24% | -64% | -10% | +55% | +17% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 43% | +1363% | +286% | 50% | -61% | -5% | +261% | +100% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +319% | 54% | -58% | -16% | +108% | +27% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 3 | 25% | +1228% | +82% | 23% | -54% | -19% | +84% | +220% |
| MU | 2018-07-11 → 2026-12-31 | 8.5 | 2 | 10% | +1185% | +45% | 15% | -58% | -13% | +67% | +785% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 26% | +1185% | +222% | 46% | -75% | -4% | +158% | +121% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 54% | +1184% | +182% | 41% | -34% | -13% | +139% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 5 | 21% | +1090% | +7% | 3% | -45% | -14% | +25% | +70% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 28%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +35.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 24% | +14479% | +541% | 37% | -76% | +1% | +274% | +50% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 40% | +6859% | +12% | 3% | -66% | -15% | +23% | +92% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 50% | +5097% | +2303% | 80% | -85% | -23% | +680% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 43% | +3999% | -4% | -1% | -59% | -27% | +45% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 4 | 29% | +1885% | +116% | 26% | -38% | -6% | +136% | +26% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 63% | +1381% | +52% | 16% | -62% | -45% | +317% | +32% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 6 | 24% | +1365% | +89% | 24% | -64% | -10% | +55% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +245% | 47% | -58% | -16% | +108% | +27% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 3 | 25% | +1228% | +82% | 23% | -54% | -19% | +84% | +220% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 54% | +1184% | +182% | 41% | -34% | -13% | +139% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 5 | 21% | +1090% | +7% | 3% | -45% | -14% | +25% | +70% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 32%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +35.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 6 | 36% | +14479% | +2925% | 68% | -76% | -4% | +660% | +31% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 56% | +6859% | +422% | 39% | -66% | -15% | +151% | +50% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 55% | +5097% | +3058% | 87% | -85% | -23% | +1115% | +18% |
| AXON | 2013-08-20 → 2025-03-05 | 11.5 | 13 | 43% | +4821% | +31% | 7% | -59% | -22% | +45% | +29% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 48% | +4069% | +362% | 41% | -52% | -27% | +201% | +33% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 56% | +1456% | +130% | 30% | -48% | -23% | +54% | +26% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 25% | +1303% | +119% | 30% | -64% | -10% | +101% | +67% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 4 | 22% | +1228% | +56% | 17% | -54% | -19% | +45% | +48% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 54% | +1184% | +182% | 41% | -34% | -13% | +139% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +313% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 5 | 21% | +1090% | +14% | 5% | -45% | -13% | +25% | +70% |
| DHR | 2012-01-27 → 2022-01-20 | 10.0 | 2 | 10% | +1063% | +10% | 4% | -28% | -2% | +13% | +955% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 33, 2013: 41, 2014: 43, 2015: 55, 2016: 48, 2017: 41, 2018: 49, 2019: 54, 2020: 50, 2021: 54, 2022: 61, 2023: 42, 2024: 58, 2025: 62, 2026: 60. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 85 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-11-30 | 82 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 79 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 79 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| URI | 2012-11-30 | 2025-11-28 | 73 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2025-09-30 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AMZN | 2012-11-30 | 2021-06-30 | 70 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 64 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| CPRT | 2017-05-31 | 2025-01-31 | 63 | 2017, 2018, 2019, 2020, 2021, 2023, 2024, 2025 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| NVMI.TA | 2017-10-31 | 2026-11-30 | 62 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| PANW | 2015-06-30 | 2025-07-31 | 61 | 2015, 2016, 2022, 2023, 2024, 2025 |
| 6920.T | 2017-06-30 | 2022-11-30 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| ADBE | 2017-02-28 | 2021-12-31 | 59 | 2017, 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2014-12-31 | 2026-03-31 | 56 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-10-31 | 54 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| 7453.T | 2015-01-30 | 2026-12-31 | 53 | 2015, 2016, 2017, 2025, 2026 |
| NFLX | 2014-04-30 | 2020-01-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| REGN | 2012-11-30 | 2024-03-29 | 51 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| KLAC | 2012-11-30 | 2023-09-29 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| ODFL | 2012-11-30 | 2024-01-31 | 49 | 2012, 2013, 2015, 2019, 2022, 2023, 2024 |
| PWR | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2022-05-31 | 45 | 2018, 2019, 2020, 2021, 2022 |
| ISRG | 2012-11-30 | 2025-08-29 | 44 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| WAB | 2012-11-30 | 2024-12-31 | 43 | 2012, 2013, 2014, 2015, 2024 |
| APO | 2014-01-31 | 2025-10-31 | 43 | 2014, 2020, 2021, 2023, 2024, 2025 |
| 8136.T | 2023-03-31 | 2026-08-31 | 42 | 2023, 2024, 2025, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 42 | 2018, 2023, 2024, 2025, 2026 |
| 6857.T | 2020-01-31 | 2026-12-31 | 42 | 2020, 2021, 2022, 2025, 2026 |
| BX | 2014-03-31 | 2025-09-30 | 41 | 2014, 2015, 2021, 2022, 2023, 2025 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 22, 2013: 28, 2014: 30, 2015: 47, 2016: 39, 2017: 31, 2018: 37, 2019: 39, 2020: 35, 2021: 45, 2022: 42, 2023: 16, 2024: 26, 2025: 44, 2026: 47. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| MELI | 2017-07-31 | 2025-09-30 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2012-11-30 | 2021-06-30 | 70 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 66 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| MPWR | 2015-06-30 | 2022-11-30 | 54 | 2015, 2016, 2017, 2018, 2021, 2022 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| NFLX | 2014-04-30 | 2020-01-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ADBE | 2017-10-31 | 2021-09-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2015-11-30 | 2023-10-31 | 47 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| PWR | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-07-31 | 43 | 2012, 2013, 2015, 2019, 2022, 2023 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| CPRT | 2017-06-30 | 2020-10-30 | 41 | 2017, 2018, 2019, 2020 |
| PANW | 2015-11-30 | 2025-07-31 | 41 | 2015, 2016, 2022, 2023, 2024, 2025 |
| PYPL | 2018-10-31 | 2022-01-31 | 40 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 37 | 2014, 2015, 2016, 2017, 2026 |
| CNC | 2012-11-30 | 2016-12-30 | 35 | 2012, 2013, 2014, 2015, 2016 |
| SMCI | 2015-02-27 | 2025-08-29 | 35 | 2015, 2016, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-09-30 | 34 | 2016, 2017, 2018, 2019 |
| GMAB.CO | 2015-01-30 | 2021-10-29 | 33 | 2015, 2016, 2017, 2018, 2021 |
| 6920.T | 2019-10-31 | 2022-06-30 | 33 | 2019, 2020, 2021, 2022 |
| VRT | 2024-05-31 | 2026-12-31 | 32 | 2024, 2025, 2026 |
| ILMN | 2014-04-30 | 2019-09-30 | 31 | 2014, 2015, 2016, 2019 |
| SE | 2020-12-31 | 2026-05-29 | 30 | 2020, 2021, 2022, 2025, 2026 |
| KLAC | 2020-10-30 | 2023-03-31 | 30 | 2020, 2021, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 24, 2014: 22, 2015: 21, 2016: 19, 2017: 19, 2018: 21, 2019: 16, 2020: 19, 2021: 17, 2022: 17, 2023: 15, 2024: 20, 2025: 19, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-02-28 | 2020-09-30 | 44 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 41 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| NVDA | 2017-07-31 | 2025-03-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| 6920.T | 2019-10-31 | 2022-03-31 | 30 | 2019, 2020, 2021, 2022 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| NFLX | 2014-04-30 | 2019-04-30 | 26 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTNT | 2019-11-29 | 2023-10-31 | 25 | 2019, 2020, 2021, 2022, 2023 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 22 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2023-02-28 | 20 | 2015, 2016, 2022, 2023 |
| MPWR | 2015-11-30 | 2022-11-30 | 20 | 2015, 2016, 2017, 2022 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| INCY | 2014-08-29 | 2016-08-31 | 19 | 2014, 2015, 2016 |
| ULTA | 2012-11-30 | 2017-05-31 | 19 | 2012, 2013, 2016, 2017 |
| TDG | 2012-11-30 | 2020-02-28 | 19 | 2012, 2013, 2014, 2020 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 18 | 2013, 2021, 2022, 2023 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| ODFL | 2013-01-31 | 2023-07-31 | 16 | 2013, 2022, 2023 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 16 | 2020, 2021, 2022, 2025 |
| VRT | 2024-05-31 | 2025-10-31 | 15 | 2024, 2025 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| CVNA | 2020-07-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| CNC | 2012-11-30 | 2016-07-29 | 15 | 2012, 2013, 2015, 2016 |
| PWR | 2023-02-28 | 2024-04-30 | 15 | 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 24, 2014: 22, 2015: 21, 2016: 19, 2017: 19, 2018: 21, 2019: 16, 2020: 19, 2021: 17, 2022: 17, 2023: 15, 2024: 20, 2025: 19, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-02-28 | 2020-09-30 | 44 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 41 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| NVDA | 2017-07-31 | 2025-03-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| 6920.T | 2019-10-31 | 2022-03-31 | 30 | 2019, 2020, 2021, 2022 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| NFLX | 2014-04-30 | 2019-04-30 | 26 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTNT | 2019-11-29 | 2023-10-31 | 25 | 2019, 2020, 2021, 2022, 2023 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 22 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2023-02-28 | 20 | 2015, 2016, 2022, 2023 |
| MPWR | 2015-11-30 | 2022-11-30 | 20 | 2015, 2016, 2017, 2022 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| INCY | 2014-08-29 | 2016-08-31 | 19 | 2014, 2015, 2016 |
| ULTA | 2012-11-30 | 2017-05-31 | 19 | 2012, 2013, 2016, 2017 |
| TDG | 2012-11-30 | 2020-02-28 | 19 | 2012, 2013, 2014, 2020 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 18 | 2013, 2021, 2022, 2023 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| ODFL | 2013-01-31 | 2023-07-31 | 16 | 2013, 2022, 2023 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 16 | 2020, 2021, 2022, 2025 |
| VRT | 2024-05-31 | 2025-10-31 | 15 | 2024, 2025 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| CVNA | 2020-07-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| CNC | 2012-11-30 | 2016-07-29 | 15 | 2012, 2013, 2015, 2016 |
| PWR | 2023-02-28 | 2024-04-30 | 15 | 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 21, 2014: 19, 2015: 18, 2016: 22, 2017: 20, 2018: 19, 2019: 18, 2020: 19, 2021: 18, 2022: 24, 2023: 22, 2024: 18, 2025: 17, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2022-02-28 | 51 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2025-03-31 | 47 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ANET | 2017-08-31 | 2024-07-31 | 35 | 2017, 2018, 2022, 2023, 2024 |
| PANW | 2015-06-30 | 2023-11-30 | 26 | 2015, 2016, 2022, 2023 |
| FIX | 2023-03-31 | 2026-11-30 | 26 | 2023, 2024, 2025, 2026 |
| AVGO | 2014-11-28 | 2017-03-31 | 26 | 2014, 2015, 2016, 2017 |
| AXON | 2013-07-31 | 2020-01-31 | 25 | 2013, 2014, 2015, 2019, 2020 |
| HTHT | 2016-12-30 | 2019-03-29 | 25 | 2016, 2017, 2018, 2019 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2021-10-29 | 21 | 2018, 2019, 2020, 2021 |
| NFLX | 2014-04-30 | 2019-03-29 | 21 | 2014, 2016, 2017, 2018, 2019 |
| GILD | 2013-02-28 | 2014-10-31 | 21 | 2013, 2014 |
| CRDO | 2025-02-28 | 2026-10-30 | 20 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| ULTA | 2012-11-30 | 2023-04-28 | 20 | 2012, 2013, 2016, 2017, 2022, 2023 |
| MELI | 2017-07-31 | 2021-02-26 | 19 | 2017, 2018, 2019, 2020, 2021 |
| APP | 2024-11-29 | 2026-06-30 | 19 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-09-30 | 18 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| URI | 2013-03-29 | 2024-03-29 | 17 | 2013, 2014, 2023, 2024 |
| REGN | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2020, 2021 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |
| TFII.TO | 2021-12-31 | 2023-02-28 | 15 | 2021, 2022, 2023 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| 8136.T | 2023-03-31 | 2024-04-30 | 14 | 2023, 2024 |
| INSM | 2025-02-28 | 2026-04-30 | 14 | 2025, 2026 |
| CVNA | 2020-08-31 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |
| ZS | 2020-10-30 | 2022-04-29 | 13 | 2020, 2021, 2022 |
| 6857.T | 2020-01-31 | 2026-12-31 | 13 | 2020, 2021, 2025, 2026 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 26 | 13 / 13 | 42% | 7.8% | 54% | +16.0% | +11.1% | 12 | 12 | 9 | 4 | 76 |
| 2020-02-19 | 34 | 26 / 8 | 39% | 7.8% | 65% | +20.1% | +23.4% | 12 | 21 | 11 | 8 | 22 |
| 2025-02-19 | 34 | 22 / 12 | 42% | 5.3% | 50% | +20.1% | +9.6% | 17 | 16 | 12 | 7 | 42 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | KKR | 25.21 (2018-07-26) | 17.10 (2018-12-24) | 32% | db | 2019-01-08, 19.35 | 11.5% | 2019-07-24, 25.26 | peak | +30.5% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | FTAI | 10.90 (2018-01-04) | 7.61 (2018-12-24) | 30% | third | 2019-01-10, 8.73 | 0.2% | 2019-01-23, 8.64 | stop | -1.0% |  | 1x |
| 2018-08-29 | CNC | 73.44 (2018-08-29) | 54.54 (2018-12-24) | 26% | db | 2019-01-11, 59.99 | 8.4% | 2019-03-26, 54.85 | stop | -8.6% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | 6920.T | 19.91 (2018-03-08) | 10.87 (2018-10-29) | 45% | db | 2019-01-18, 13.43 | 18.2% | 2019-03-22, 20.68 | peak | +54.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% | yes | 2x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | NVMI.TA | 3185.82 (2018-06-06) | 2131.70 (2018-12-24) | 33% | db | 2019-01-24, 2403.40 | 7.7% | 2019-09-26, 3210.01 | peak | +33.6% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | AXON | 74.89 (2018-07-23) | 39.74 (2018-12-24) | 47% | third | 2019-02-05, 52.50 | 2.0% | 2019-02-08, 51.43 | stop | -2.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | MU | 61.04 (2018-05-29) | 28.29 (2018-12-24) | 54% | third | 2019-02-13, 40.63 | 3.5% | 2019-03-05, 38.98 | stop | -4.1% | yes | 2x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 7974.T | 36.46 (2018-03-22) | 20.36 (2018-12-26) | 44% | db | 2019-04-12, 24.60 | 14.0% | 2020-04-14, 35.43 | time | +44.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | AXON | 88.90 (2020-02-19) | 52.61 (2020-03-18) | 41% | third | 2020-03-25, 71.15 | 9.1% | 2020-04-02, 62.64 | stop | -12.0% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | 6920.T | 52.50 (2020-02-13) | 37.61 (2020-03-16) | 28% | db | 2020-03-25, 45.09 | 16.5% | 2020-04-17, 53.16 | peak | +17.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | ISRG | 205.00 (2020-01-23) | 122.58 (2020-03-23) | 40% | third | 2020-03-26, 167.16 | 10.2% | 2020-07-17, 216.91 | peak | +29.8% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | 7936.T | 24.10 (2025-02-18) | 18.06 (2025-04-07) | 25% | db | 2025-04-11, 19.98 | 7.6% | 2025-06-02, 24.31 | peak | +21.7% | yes | 2x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2013-04-30 | 2014-11-28 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-29 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-08-31 | 2023-08-31 | +858% |
| FIX | 2023 | 2015-07-31 | 2015-07-31 | +7928% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-29 | 2020-05-29 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | not in universe/prices | | |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2011-12-30 | 2011-12-30 | +1923% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2011-12-30 | 2013-04-30 | +1981% |

## 6. Data coverage

- FMP symbols requested: 780; with income statements: 779; with ≥ 40 quarters (10y): 708; median first quarter: 1999-03-31; median earnings rows: 108
- Tickers with usable quarters: 779; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
