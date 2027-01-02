# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:51 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 619 tickers with prices · 639 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6680 | +0.6% | +2.0% | +4.4% | +9.2% | 52% | +22.5% | +1.3% |
| 2 | 6916 | +0.3% | +0.9% | +1.9% | +4.5% | 53% | +17.8% | -3.4% |
| 3 | 6986 | +0.3% | +0.8% | +1.6% | +4.0% | 52% | +17.3% | -3.9% |
| 4 | 7037 | +0.3% | +1.1% | +2.2% | +5.0% | 54% | +18.3% | -2.8% |
| 5 | 6986 | +0.7% | +1.8% | +3.0% | +6.4% | 55% | +19.7% | -1.4% |
| 6 | 6914 | +0.6% | +1.9% | +3.8% | +7.8% | 56% | +21.2% | -0.1% |
| 7 | 6955 | +0.6% | +1.9% | +4.1% | +9.3% | 58% | +22.6% | +1.4% |
| 8 | 6883 | +0.8% | +2.5% | +4.8% | +9.0% | 55% | +22.3% | +1.1% |
| 9 | 6806 | +0.7% | +1.9% | +4.6% | +10.2% | 57% | +23.5% | +2.3% |
| 10 | 6603 | +1.0% | +3.2% | +6.7% | +13.7% | 57% | +27.2% | +5.9% |

Top decile minus bottom decile, 12M excess return: **+4.6 pp**; rank correlation of decile vs 12M excess: **0.71**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 63631 | 14.6% | 3.5% | 4.2% |
| Score decile 10 | 6097 | 22.7% | 6.2% | 7.0% |
| Score decile 1 | 6183 | 16.0% | 4.9% | 4.9% |
| Score top quintile ∩ buy state | 5097 | 20.3% | 5.4% | 6.0% |
| Score top decile ∩ buy state | 2664 | 21.3% | 6.5% | 7.1% |
| Financials lane top decile ∩ buy state | 385 | 11.9% | 1.0% | 3.6% |
| Current gates proxy | 8253 | 18.4% | 5.5% | 8.4% |
| Inflection (buy state + accelerating growth) | 9217 | 17.1% | 4.6% | 4.8% |
| Score top quintile ∩ buy state OR Inflection | 11354 | 17.0% | 4.3% | 4.8% |
| Buy state, any score (all tickers) | 26490 | 13.7% | 3.4% | 4.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.5% / 63% (n=3211)
- 2020–22: +2.8% / 47% (n=1362)
- 2023–26: +17.7% / 56% (n=1524)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 29781 | +0.7% / +0.3% | 52% | +1.9% / +0.9% | 53% | +8.4% / +2.8% | 54% | +0.1% | +1.4% |
| Caution | 16942 | +0.4% / +0.2% | 51% | +1.1% / +0.4% | 51% | +4.8% / +0.8% | 51% | -0.1% | -1.5% |
| Ignition | 6 | +4.9% / -1.2% | 50% | +25.8% / +8.4% | 50% | +42.3% / +8.9% | 67% | +4.2% | +36.9% |
| Pullback-buy | 136 | +0.6% / -0.4% | 49% | +0.3% / -0.2% | 49% | +6.5% / +1.5% | 53% | +0.4% | +0.3% |
| Breakout | 3356 | +0.4% / +0.1% | 51% | +1.4% / +0.3% | 51% | +8.2% / +2.5% | 54% | -0.0% | +2.4% |
| Confirmed trend | 25015 | +0.5% / +0.1% | 51% | +1.5% / +0.4% | 51% | +7.4% / +2.5% | 54% | +0.1% | +1.7% |
| Base | 26674 | +0.2% / +0.1% | 51% | +0.9% / +0.4% | 52% | +3.5% / +0.9% | 52% | -0.2% | -2.4% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3394 | +1.0% | +3.0% | +13.8% | 59% |
| Caution | 2092 | +0.8% | +2.5% | +11.7% | 57% |
| Pullback-buy | 30 | +4.2% | +3.3% | +13.1% | 76% |
| Breakout | 665 | +0.8% | +1.1% | +10.3% | 53% |
| Confirmed trend | 4697 | +0.9% | +2.8% | +12.3% | 58% |
| Base | 2578 | +0.7% | +2.0% | +9.2% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +12.9% | +28.4% | 0.55 | -48.8% | 51% | 3 |
| Financials lane: top quintile ∩ Buy state | +17.0% | +19.0% | 0.93 | -34.4% | 61% | 5 |
| Score top decile | +25.8% | +19.6% | 1.28 | -33.8% | 67% | 37 |
| Score top quintile ∩ Buy state | +24.9% | +19.8% | 1.23 | -28.9% | 66% | 30 |
| Score top decile ∩ Buy state | +26.7% | +20.8% | 1.25 | -24.8% | 66% | 16 |
| Score top decile ∩ Confirmed trend | +27.8% | +21.6% | 1.25 | -25.3% | 66% | 14 |
| Buy state only (all tickers) | +19.6% | +14.6% | 1.31 | -19.6% | 67% | 158 |
| Inflection (buy state + accelerating growth) | +23.1% | +17.2% | 1.31 | -25.9% | 63% | 55 |
| Score top quintile ∩ Buy state OR Inflection | +22.8% | +16.8% | 1.32 | -24.7% | 62% | 67 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.4% | +19.1% | 1.42 | -21.5% | 68% | 51 |
| 12-1 momentum top decile (all) | +28.4% | +20.6% | 1.32 | -25.9% | 69% | 57 |
| Scored universe (equal weight) | +20.4% | +15.3% | 1.29 | -25.2% | 68% | 380 |
| All tickers (equal weight) | +18.6% | +14.8% | 1.24 | -24.0% | 68% | 563 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +25.6% | +20.6% | 1.21 | -26.9% | 61% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.1% | +21.4% | 1.19 | -27.8% | 61% | 14 |
| Score top decile + NDX storm-warning regime | +25.2% | +18.5% | 1.32 | -19.7% | 63% | 37 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.8% | +16.5% | 1.34 | -19.8% | 61% | 55 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.8% | +13.9% | 1.38 | -18.2% | 65% | 380 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.1% | +20.6% | 1.24 | -24.4% | 62% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.6% | +21.4% | 1.22 | -25.3% | 62% | 14 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.7% | +18.4% | 1.35 | -18.4% | 63% | 37 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.9% | +16.7% | 1.33 | -20.4% | 61% | 55 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.9% | +14.2% | 1.36 | -22.8% | 66% | 380 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **853** across 443 tickers (680 episodes in names with fundamentals). Median gain 183%, median length 628 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 853 | 93% | **79%** | 46% | 48% |
| Technical buy state (any) | with fundamentals | 680 | 95% | **81%** | 48% | 48% |
| Score top quintile | with fundamentals | 680 | 55% | **45%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 680 | 49% | **35%** | 20% | 35% |
| Current gates proxy | with fundamentals | 680 | 51% | **34%** | 24% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 680 | 84% | **64%** | 35% | 41% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 680 | 86% | **67%** | 38% | 43% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=823): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 4%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 45 | 42% | 78% | 78% | 93% |
| 2013 | 17 | 76% | 82% | 88% | 100% |
| 2014 | 10 | 40% | 60% | 70% | 100% |
| 2015 | 11 | 73% | 100% | 100% | 100% |
| 2016 | 51 | 45% | 78% | 80% | 92% |
| 2017 | 20 | 60% | 75% | 80% | 90% |
| 2018 | 21 | 71% | 100% | 100% | 100% |
| 2019 | 33 | 61% | 76% | 85% | 91% |
| 2020 | 218 | 17% | 55% | 57% | 76% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 73 | 52% | 62% | 68% | 74% |
| 2023 | 54 | 37% | 74% | 76% | 87% |
| 2024 | 41 | 46% | 63% | 73% | 83% |
| 2025 | 69 | 17% | 49% | 52% | 78% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | – |  | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| PWR | 2020-01-31 | 2026-05-06 | +1934% | – |  | 2020-10-30 | 61% | yes | -15% |
| TSLA | 2019-02-12 | 2021-11-04 | +1872% | 2020-10-30 | 12% | 2020-04-30 | 37% | yes | -24% |
| FUTU | 2019-06-17 | 2021-02-16 | +1835% | 2020-05-29 | 60% | 2020-05-29 | 60% | yes | -26% |
| LPLA | 2016-02-12 | 2022-11-08 | +1728% | 2018-07-31 | 19% | 2016-11-30 | 35% | yes | -20% |
| MDB | 2017-10-19 | 2021-11-16 | +1724% | 2019-04-30 | 18% | 2018-10-31 | 36% | yes | -31% |
| 6857.T | 2022-06-10 | 2026-10-06 | +1692% | 2023-02-28 | 75% | 2024-01-31 | 34% | yes | -33% |
| TWLO | 2017-05-22 | 2021-02-18 | +1677% | 2019-07-31 | 13% | 2018-03-30 | 63% | yes | -17% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +29.0% | -41.3% | 2026-11-23 | 1.19 | 1056 | 39% | +8.3% | -2.5% | 7% | 0% | 58 / 97 | 18.6 | 31 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.9% | -40.1% | 2026-11-23 | 1.18 | 1056 | 39% | +8.3% | -2.5% | 7% | 0% | 58 / 97 | 18.6 | 31 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -38.0% | 2026-11-23 | 1.20 | 927 | 41% | +9.1% | -1.9% | 8% | 0% | 77 / 105 | 17.8 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.6% | -34.7% | 2026-11-20 | 1.23 | 634 | 45% | +13.4% | -1.9% | 12% | 1% | 106 / 146 | 16.9 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -32.5% | 2026-11-20 | 1.24 | 634 | 45% | +13.4% | -1.9% | 12% | 1% | 106 / 146 | 16.9 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -29.0% | 2025-04-07 | 1.15 | 572 | 45% | +11.2% | -2.1% | 11% | 0% | 104 / 146 | 15.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.7% | -31.8% | 2026-11-20 | 1.23 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.2% | -29.2% | 2026-11-20 | 1.25 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.3% | -29.5% | 2025-04-07 | 1.26 | 514 | 49% | +17.1% | -0.5% | 13% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -28.3% | 2026-11-23 | 1.17 | 490 | 47% | +13.7% | -1.2% | 12% | 1% | 122 / 168 | 15.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +29.5% | -27.8% | 2025-04-07 | 1.30 | 630 | 48% | +16.3% | -1.0% | 13% | 2% | 134 / 181 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +29.2% | -27.8% | 2025-04-07 | 1.29 | 640 | 49% | +16.3% | -0.7% | 13% | 2% | 134 / 181 | 21.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +27.3% | -27.9% | 2023-05-04 | 1.24 | 494 | 52% | +32.1% | +1.8% | 18% | 4% | 192 / 342 | 30.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +28.1% | -30.3% | 2023-05-02 | 1.22 | 468 | 50% | +26.6% | -0.1% | 17% | 4% | 166 / 298 | 25.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +29.6% | -33.8% | 2026-11-20 | 1.22 | 511 | 51% | +19.2% | +1.3% | 15% | 3% | 150 / 212 | 19.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +29.3% | -31.9% | 2026-11-20 | 1.22 | 517 | 51% | +19.2% | +1.3% | 15% | 3% | 148 / 205 | 19.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +30.5% | -31.9% | 2026-11-20 | 1.26 | 529 | 51% | +20.8% | +0.3% | 15% | 3% | 147 / 206 | 19.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.7% | -27.1% | 2018-12-24 | 1.22 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.0% | -31.8% | 2019-10-08 | 1.11 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -29.0% | 2018-12-24 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.1% | -37.0% | 2020-03-20 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.9% | -35.1% | 2026-11-20 | 1.08 | 532 | 51% | +10.3% | +0.6% | 9% | 2% | 96 / 147 | 14.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +27.9% | -28.0% | 2026-11-20 | 1.22 | 526 | 49% | +13.8% | -0.4% | 13% | 2% | 116 / 167 | 16.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +28.1% | -29.2% | 2026-11-20 | 1.18 | 432 | 45% | +14.9% | -2.0% | 12% | 2% | 114 / 169 | 13.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +28.1% | -28.2% | 2026-11-20 | 1.22 | 491 | 49% | +15.8% | -0.3% | 13% | 2% | 131 / 180 | 16.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +30.8% | -27.4% | 2025-04-07 | 1.29 | 468 | 49% | +17.7% | -0.2% | 14% | 1% | 132 / 181 | 15.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +29.5% | -28.8% | 2021-05-13 | 1.25 | 419 | 50% | +18.1% | -0.2% | 14% | 1% | 132 / 183 | 14.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +30.0% | -29.2% | 2026-11-25 | 1.25 | 402 | 51% | +18.1% | +0.5% | 13% | 1% | 132 / 180 | 13.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.8% | -28.6% | 2025-04-07 | 1.44 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.6% | -30.0% | 2025-04-07 | 1.46 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +23.7% | -27.4% | 2021-05-12 | 1.13 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +26.1% | -27.2% | 2026-11-20 | 1.19 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +23.7% | -27.4% | 2022-08-26 | 1.12 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +25.3% | -24.8% | 2026-12-14 | 1.19 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.8% | -29.4% | 2023-02-22 | 1.33 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.4% | -29.2% | 2026-11-20 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.8% | -29.2% | 2026-11-20 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +28.8% | -29.2% | 2026-11-20 | 1.22 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.9% | -29.9% | 2020-04-03 | 1.24 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +33.4% | -33.5% | 2020-04-03 | 1.30 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +30.9% | -31.2% | 2020-04-03 | 1.26 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +34.3% | -34.8% | 2020-04-03 | 1.31 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +34.4% | -35.0% | 2020-04-03 | 1.31 | 591 | 49% | +16.2% | -0.8% | 13% | 2% | 121 / 168 | 17.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +30.4% | -30.3% | 2020-04-03 | 1.25 | 598 | 50% | +16.6% | -0.2% | 13% | 2% | 112 / 161 | 17.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +34.0% | -33.9% | 2020-04-03 | 1.32 | 598 | 50% | +16.6% | -0.2% | 13% | 2% | 112 / 161 | 17.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +34.5% | -35.2% | 2020-04-03 | 1.32 | 598 | 50% | +16.6% | -0.2% | 13% | 2% | 112 / 161 | 17.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +34.9% | -35.3% | 2020-04-03 | 1.33 | 598 | 50% | +16.6% | -0.2% | 13% | 2% | 112 / 161 | 17.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +30.2% | -29.2% | 2026-11-20 | 1.23 | 528 | 48% | +16.7% | -0.8% | 14% | 2% | 132 / 180 | 17.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +37.1% | -29.2% | 2026-11-20 | 1.35 | 528 | 48% | +16.7% | -0.8% | 14% | 2% | 132 / 180 | 17.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +37.1% | -29.2% | 2026-11-20 | 1.38 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.8% | -29.4% | 2023-02-22 | 1.20 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.5% | -29.6% | 2023-10-27 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +30.1% | -29.4% | 2023-02-22 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.8% | -29.4% | 2023-02-22 | 1.20 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.3% | -29.4% | 2023-02-22 | 1.24 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.4% | -29.2% | 2026-11-20 | 1.23 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +38.4% | -29.2% | 2026-11-20 | 1.36 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.2% | -29.6% | 2023-10-27 | 1.40 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +37.3% | -29.2% | 2026-11-20 | 1.38 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +38.4% | -29.2% | 2026-11-20 | 1.36 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.0% | -29.2% | 2026-11-20 | 1.39 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.7% | -29.2% | 2026-11-20 | 1.25 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.8% | -29.2% | 2026-11-20 | 1.31 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +36.8% | -29.2% | 2026-11-20 | 1.34 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -29.2% | 2026-11-20 | 1.36 | 514 | 49% | +17.0% | -0.3% | 14% | 2% | 132 / 179 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +41.8% | -28.6% | 2025-04-07 | 1.55 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.4% | -28.6% | 2025-04-07 | 1.56 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +44.4% | -30.0% | 2025-04-07 | 1.56 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +42.2% | -29.8% | 2025-04-07 | 1.55 | 690 | 51% | +22.2% | +0.7% | 15% | 1% | 132 / 177 | 22.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.8% | -29.8% | 2025-04-07 | 1.55 | 690 | 51% | +22.2% | +0.7% | 15% | 1% | 132 / 177 | 22.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +42.2% | -33.6% | 2026-11-20 | 1.54 | 668 | 51% | +22.2% | +0.4% | 16% | 1% | 141 / 186 | 22.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.8% | -33.6% | 2026-11-20 | 1.54 | 668 | 51% | +22.2% | +0.4% | 16% | 1% | 141 / 186 | 22.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +40.2% | -34.2% | 2026-11-20 | 1.48 | 699 | 49% | +21.6% | -0.4% | 15% | 2% | 134 / 183 | 23.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.8% | -34.2% | 2026-11-20 | 1.49 | 699 | 49% | +21.6% | -0.4% | 15% | 2% | 134 / 183 | 23.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +37.3% | -28.6% | 2025-04-07 | 1.45 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +37.7% | -30.0% | 2025-04-07 | 1.46 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +40.7% | -28.6% | 2025-04-07 | 1.51 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +40.9% | -30.0% | 2025-04-07 | 1.51 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +42.5% | -28.6% | 2025-04-07 | 1.53 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +42.8% | -30.0% | 2025-04-07 | 1.54 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.6% | -28.6% | 2025-04-07 | 1.55 | 697 | 51% | +20.0% | +0.5% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.9% | -30.0% | 2025-04-07 | 1.56 | 697 | 51% | +19.7% | +0.6% | 14% | 1% | 128 / 171 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.8% | -34.4% | 2026-11-20 | 1.23 | 591 | 49% | +17.2% | -0.5% | 13% | 2% | 137 / 182 | 19.6 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.5% | -31.3% | 2026-11-20 | 1.24 | 591 | 49% | +17.2% | -0.5% | 13% | 2% | 137 / 182 | 19.6 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -32.5% | 2026-11-23 | 1.20 | 604 | 48% | +14.5% | -0.7% | 11% | 1% | 123 / 167 | 18.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +31.9% | -34.3% | 2020-03-23 | 1.22 | 591 | 49% | +17.2% | -0.5% | 13% | 2% | 137 / 182 | 19.6 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.2% | -31.3% | 2026-11-20 | 1.36 | 591 | 49% | +17.2% | -0.5% | 13% | 2% | 137 / 182 | 19.6 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.4% | -39.1% | 2026-11-23 | 1.14 | 494 | 47% | +13.9% | -1.4% | 11% | 1% | 119 / 162 | 14.7 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.2% | -36.7% | 2026-11-23 | 1.13 | 494 | 47% | +13.9% | -1.4% | 11% | 1% | 119 / 162 | 14.7 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -34.5% | 2026-11-06 | 1.16 | 467 | 49% | +13.3% | -0.4% | 11% | 1% | 118 / 160 | 13.6 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.3% | -32.1% | 2026-11-20 | 1.23 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -30.3% | 2026-11-20 | 1.22 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -30.2% | 2026-11-20 | 1.19 | 535 | 49% | +17.9% | -0.3% | 13% | 1% | 124 / 185 | 18.0 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -29.2% | 2018-12-24 | 1.18 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.6% | 2019-10-02 | 1.06 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.3% | -30.3% | 2018-12-24 | 1.18 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.8% | -34.1% | 2020-03-18 | 1.19 | 522 | 50% | +20.0% | -0.1% | 14% | 1% | 153 / 201 | 19.2 | 31 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +32.2% | -42.7% | 2026-11-25 | 1.23 | 828 | 36% | +8.4% | -3.0% | 8% | 0% | 53 / 90 | 13.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +30.4% | -41.4% | 2026-11-25 | 1.20 | 828 | 36% | +8.4% | -3.0% | 8% | 0% | 53 / 90 | 13.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.4% | -39.6% | 2026-11-25 | 1.20 | 712 | 39% | +9.1% | -2.4% | 8% | 0% | 73 / 100 | 13.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.3% | -34.5% | 2026-11-20 | 1.30 | 495 | 43% | +13.6% | -2.9% | 13% | 1% | 98 / 136 | 12.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +34.0% | -32.2% | 2026-11-20 | 1.30 | 495 | 43% | +13.6% | -2.9% | 13% | 1% | 98 / 136 | 12.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.6% | 2023-05-02 | 1.20 | 434 | 43% | +10.9% | -3.1% | 12% | 0% | 99 / 137 | 10.9 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.3% | -31.4% | 2026-11-20 | 1.28 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.1% | -28.6% | 2026-11-20 | 1.29 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.2% | -28.7% | 2025-04-07 | 1.29 | 404 | 47% | +16.9% | -2.0% | 13% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -32.9% | 2026-11-23 | 1.18 | 374 | 45% | +13.2% | -2.7% | 12% | 1% | 120 / 158 | 10.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.4% | -27.9% | 2018-12-24 | 1.25 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.4% | -32.8% | 2019-03-06 | 1.14 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.7% | -29.2% | 2018-12-24 | 1.26 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.5% | -36.8% | 2020-03-20 | 1.27 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.0% | -28.3% | 2025-04-07 | 1.47 | 593 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.9% | -29.5% | 2025-04-07 | 1.49 | 593 | 50% | +20.4% | +0.0% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.9% | -28.3% | 2025-04-07 | 1.57 | 593 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.4% | -29.5% | 2025-04-07 | 1.58 | 593 | 50% | +20.4% | +0.0% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.8% | -33.4% | 2026-11-20 | 1.27 | 470 | 46% | +16.8% | -2.3% | 14% | 3% | 131 / 170 | 14.6 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.5% | -30.0% | 2026-11-20 | 1.25 | 470 | 46% | +16.8% | -2.3% | 14% | 3% | 131 / 170 | 14.6 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -30.4% | 2026-11-23 | 1.19 | 474 | 45% | +13.8% | -2.5% | 12% | 1% | 119 / 156 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +34.4% | -38.1% | 2026-11-23 | 1.23 | 376 | 47% | +15.3% | -1.8% | 12% | 1% | 118 / 156 | 10.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +32.5% | -35.1% | 2026-11-23 | 1.20 | 376 | 47% | +15.3% | -1.8% | 12% | 1% | 118 / 156 | 10.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.3% | -34.4% | 2026-12-21 | 1.18 | 354 | 49% | +14.1% | -0.4% | 12% | 1% | 116 / 152 | 9.9 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +35.4% | -30.4% | 2016-02-09 | 1.30 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +33.0% | -30.0% | 2016-02-09 | 1.28 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.2% | -29.6% | 2023-04-26 | 1.24 | 409 | 48% | +18.5% | -0.6% | 15% | 1% | 124 / 177 | 13.2 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +29.8% | -27.6% | 2018-12-24 | 1.26 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +26.2% | -30.9% | 2019-03-06 | 1.16 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +30.8% | -29.2% | 2022-06-13 | 1.26 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +35.1% | -34.4% | 2020-03-18 | 1.25 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +30.4% | -43.0% | 2026-11-25 | 1.14 | 703 | 36% | +7.9% | -3.2% | 8% | 0% | 51 / 89 | 11.4 | 18 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.4% | -41.7% | 2026-11-25 | 1.11 | 703 | 36% | +7.9% | -3.2% | 8% | 0% | 51 / 89 | 11.4 | 18 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -38.9% | 2026-11-25 | 1.13 | 591 | 39% | +9.1% | -2.4% | 8% | 0% | 75 / 101 | 10.9 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +37.5% | -34.4% | 2026-11-20 | 1.32 | 396 | 45% | +14.2% | -1.6% | 13% | 1% | 99 / 139 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +35.8% | -32.8% | 2023-02-21 | 1.31 | 396 | 45% | +14.2% | -1.6% | 13% | 1% | 99 / 139 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +32.6% | -31.2% | 2023-05-02 | 1.24 | 343 | 46% | +12.0% | -1.6% | 12% | 0% | 103 / 143 | 9.0 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +35.4% | -31.3% | 2026-11-20 | 1.26 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +34.0% | -29.8% | 2023-02-21 | 1.28 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +34.3% | -30.7% | 2023-02-22 | 1.28 | 323 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -31.9% | 2026-11-23 | 1.15 | 294 | 47% | +13.0% | -2.0% | 13% | 1% | 126 / 161 | 8.7 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +30.0% | -29.8% | 2023-02-21 | 1.24 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.8% | -33.0% | 2019-03-06 | 1.12 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +32.0% | -29.1% | 2021-05-13 | 1.27 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.9% | -37.0% | 2020-03-20 | 1.28 | 323 | 48% | +16.6% | -1.4% | 15% | 3% | 128 / 170 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.9% | -27.8% | 2025-04-07 | 1.46 | 513 | 51% | +20.9% | +0.2% | 16% | 1% | 126 / 162 | 15.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +39.1% | -29.5% | 2025-04-07 | 1.49 | 513 | 51% | +20.4% | +0.7% | 15% | 1% | 126 / 162 | 15.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.1% | -27.8% | 2025-04-07 | 1.54 | 513 | 51% | +20.9% | +0.2% | 16% | 1% | 126 / 162 | 15.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.7% | -29.5% | 2025-04-07 | 1.56 | 513 | 51% | +20.4% | +0.7% | 15% | 1% | 126 / 162 | 15.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.6% | -33.0% | 2026-11-20 | 1.20 | 394 | 47% | +15.5% | -1.8% | 14% | 3% | 128 / 171 | 12.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.9% | -30.4% | 2026-11-20 | 1.19 | 394 | 47% | +15.5% | -1.8% | 14% | 3% | 128 / 171 | 12.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -30.9% | 2023-05-03 | 1.10 | 392 | 46% | +13.2% | -2.2% | 12% | 1% | 120 / 159 | 11.4 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +32.1% | -36.1% | 2026-11-23 | 1.14 | 315 | 48% | +13.7% | -0.9% | 12% | 1% | 120 / 157 | 9.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.9% | -34.0% | 2026-11-23 | 1.13 | 315 | 48% | +13.7% | -0.9% | 12% | 1% | 120 / 157 | 9.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.0% | -33.8% | 2023-05-02 | 1.16 | 299 | 51% | +13.8% | +0.2% | 12% | 1% | 125 / 155 | 8.6 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +34.0% | -32.5% | 2016-02-09 | 1.22 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +31.8% | -32.2% | 2016-02-09 | 1.21 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -32.8% | 2023-05-04 | 1.13 | 343 | 48% | +16.5% | -0.6% | 13% | 1% | 124 / 176 | 11.0 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.4% | -28.6% | 2018-12-24 | 1.18 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.7% | -32.3% | 2019-03-04 | 1.07 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.4% | -30.2% | 2022-06-13 | 1.18 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.8% | -32.5% | 2022-06-13 | 1.19 | 340 | 47% | +19.5% | -0.8% | 14% | 1% | 152 / 190 | 11.8 | 18 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +31.6% | -43.0% | 2026-11-25 | 1.18 | 772 | 35% | +7.9% | -3.2% | 8% | 0% | 51 / 88 | 12.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +29.3% | -41.7% | 2026-11-25 | 1.14 | 772 | 35% | +7.9% | -3.2% | 8% | 0% | 51 / 88 | 12.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -38.9% | 2026-11-25 | 1.14 | 654 | 39% | +8.7% | -2.5% | 8% | 0% | 75 / 99 | 11.8 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +38.5% | -34.4% | 2026-11-20 | 1.36 | 446 | 43% | +13.5% | -2.5% | 13% | 1% | 98 / 134 | 10.9 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +36.9% | -32.2% | 2026-11-20 | 1.35 | 446 | 43% | +13.5% | -2.5% | 13% | 1% | 98 / 134 | 10.9 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +32.6% | -31.5% | 2023-05-02 | 1.24 | 388 | 43% | +10.7% | -2.9% | 11% | 0% | 99 / 136 | 9.7 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +36.2% | -31.3% | 2026-11-20 | 1.30 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +35.0% | -28.6% | 2026-11-20 | 1.32 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +35.1% | -28.9% | 2023-02-22 | 1.32 | 361 | 46% | +16.9% | -2.0% | 14% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -32.7% | 2026-11-23 | 1.16 | 331 | 45% | +12.5% | -2.3% | 13% | 1% | 122 / 157 | 9.5 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +31.0% | -28.5% | 2023-02-21 | 1.29 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.7% | -33.0% | 2019-03-06 | 1.17 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +32.5% | -29.7% | 2022-02-22 | 1.30 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +37.6% | -36.9% | 2020-03-20 | 1.30 | 361 | 47% | +16.9% | -1.7% | 15% | 2% | 128 / 167 | 11.1 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +38.8% | -28.0% | 2025-04-07 | 1.49 | 548 | 50% | +21.1% | +0.1% | 16% | 1% | 126 / 163 | 16.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +39.7% | -29.2% | 2025-04-07 | 1.51 | 548 | 50% | +20.6% | +0.0% | 16% | 1% | 126 / 163 | 16.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.3% | -28.0% | 2025-04-07 | 1.58 | 548 | 50% | +21.1% | +0.1% | 16% | 1% | 126 / 163 | 16.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +47.6% | -29.2% | 2025-04-07 | 1.59 | 548 | 50% | +20.6% | +0.0% | 16% | 1% | 126 / 163 | 16.4 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.7% | -33.0% | 2026-11-20 | 1.24 | 428 | 45% | +15.8% | -2.6% | 14% | 3% | 129 / 169 | 13.2 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.9% | -30.4% | 2026-11-20 | 1.23 | 428 | 45% | +15.8% | -2.6% | 14% | 3% | 129 / 169 | 13.2 | 21 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -30.2% | 2026-11-23 | 1.13 | 430 | 44% | +13.2% | -2.6% | 12% | 1% | 119 / 156 | 12.2 | 21 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +32.9% | -36.1% | 2026-11-23 | 1.17 | 353 | 45% | +13.5% | -2.3% | 11% | 1% | 113 / 152 | 9.9 | 21 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +31.3% | -34.0% | 2026-11-23 | 1.15 | 353 | 45% | +13.5% | -2.3% | 11% | 1% | 113 / 152 | 9.9 | 21 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +31.9% | -32.8% | 2016-04-05 | 1.16 | 332 | 47% | +12.9% | -2.1% | 12% | 1% | 113 / 149 | 9.1 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +34.2% | -33.5% | 2016-02-09 | 1.24 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +31.5% | -33.2% | 2016-02-09 | 1.21 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -32.2% | 2023-05-04 | 1.13 | 375 | 47% | +16.1% | -1.2% | 13% | 1% | 123 / 172 | 11.8 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.3% | -28.7% | 2018-12-24 | 1.18 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.7% | -32.6% | 2019-03-06 | 1.09 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.6% | -29.9% | 2018-12-24 | 1.20 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.7% | -34.2% | 2020-03-18 | 1.19 | 373 | 47% | +18.6% | -1.2% | 14% | 2% | 151 / 187 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | drift | storm | +32.3% | -41.2% | 2026-11-25 | 1.23 | 799 | 37% | +8.7% | -2.9% | 8% | 0% | 53 / 91 | 13.3 | 22 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | monthly EW | storm | +30.4% | -39.7% | 2026-11-25 | 1.20 | 799 | 37% | +8.7% | -2.9% | 8% | 0% | 53 / 91 | 13.3 | 22 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.7% | -38.3% | 2026-11-25 | 1.21 | 686 | 40% | +9.6% | -2.3% | 8% | 0% | 75 / 101 | 12.6 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.8% | -32.8% | 2026-11-20 | 1.31 | 468 | 44% | +14.7% | -2.3% | 13% | 1% | 99 / 139 | 11.9 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +34.6% | -31.9% | 2023-02-21 | 1.31 | 468 | 44% | +14.7% | -2.3% | 13% | 1% | 99 / 139 | 11.9 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -31.2% | 2023-05-02 | 1.21 | 408 | 44% | +12.1% | -2.7% | 12% | 0% | 99 / 141 | 10.5 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.4% | -31.6% | 2026-11-20 | 1.28 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.3% | -29.6% | 2026-11-20 | 1.30 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.6% | -28.9% | 2023-02-22 | 1.30 | 384 | 48% | +18.0% | -1.5% | 14% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -38.5% | 2026-11-20 | 1.17 | 355 | 46% | +14.4% | -2.2% | 13% | 1% | 122 / 162 | 10.5 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.6% | -29.0% | 2023-02-21 | 1.26 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.7% | -32.5% | 2019-03-06 | 1.16 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.4% | -28.9% | 2018-12-24 | 1.29 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.2% | -36.8% | 2020-03-20 | 1.29 | 384 | 48% | +17.9% | -1.6% | 15% | 2% | 132 / 172 | 12.1 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.0% | -29.0% | 2026-11-20 | 1.46 | 575 | 51% | +21.5% | +0.2% | 16% | 1% | 127 / 166 | 17.4 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +38.1% | -29.5% | 2025-04-07 | 1.50 | 575 | 51% | +21.0% | +0.6% | 15% | 1% | 127 / 166 | 17.4 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.9% | -29.0% | 2026-11-20 | 1.56 | 575 | 51% | +21.5% | +0.2% | 16% | 1% | 127 / 166 | 17.4 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.6% | -29.5% | 2025-04-07 | 1.58 | 575 | 51% | +21.0% | +0.6% | 15% | 1% | 127 / 166 | 17.4 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +34.2% | -32.3% | 2026-11-20 | 1.28 | 451 | 46% | +17.6% | -2.3% | 14% | 3% | 132 / 173 | 14.3 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.9% | -28.6% | 2025-04-07 | 1.26 | 451 | 46% | +17.6% | -2.3% | 14% | 3% | 132 / 173 | 14.3 | 22 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -31.1% | 2026-11-23 | 1.20 | 457 | 46% | +14.6% | -2.1% | 12% | 1% | 119 / 158 | 13.2 | 22 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +34.6% | -36.7% | 2026-11-23 | 1.23 | 361 | 48% | +16.1% | -1.5% | 12% | 1% | 118 / 158 | 10.5 | 22 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +32.8% | -33.8% | 2026-11-23 | 1.21 | 361 | 48% | +16.1% | -1.5% | 12% | 1% | 118 / 158 | 10.5 | 22 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.5% | -34.1% | 2023-05-02 | 1.19 | 340 | 50% | +15.0% | +0.1% | 12% | 1% | 118 / 155 | 9.7 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | drift | storm | +35.8% | -31.1% | 2026-11-20 | 1.30 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm | +33.2% | -30.0% | 2016-02-09 | 1.28 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.3% | -29.8% | 2023-05-02 | 1.23 | 396 | 48% | +18.9% | -0.6% | 15% | 2% | 124 / 178 | 12.9 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend half | +30.0% | -28.1% | 2018-12-24 | 1.26 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend out | +26.4% | -31.5% | 2019-03-06 | 1.16 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | trend half | +31.2% | -29.3% | 2018-12-24 | 1.27 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | none | +35.4% | -34.4% | 2020-03-18 | 1.25 | 389 | 49% | +21.2% | -0.4% | 15% | 2% | 153 / 194 | 13.8 | 22 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | drift | storm | +33.4% | -38.7% | 2026-11-25 | 1.25 | 765 | 37% | +9.2% | -2.8% | 8% | 0% | 53 / 92 | 12.8 | 21 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | monthly EW | storm | +31.4% | -37.4% | 2026-11-25 | 1.22 | 765 | 37% | +9.2% | -2.8% | 8% | 0% | 53 / 92 | 12.8 | 21 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +32.1% | -35.4% | 2026-11-25 | 1.24 | 654 | 41% | +10.2% | -2.0% | 9% | 0% | 77 / 102 | 12.2 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | drift | storm | +36.3% | -33.8% | 2023-02-21 | 1.32 | 445 | 44% | +14.8% | -2.2% | 14% | 0% | 99 / 140 | 11.4 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +35.1% | -32.8% | 2023-02-21 | 1.32 | 445 | 44% | +14.8% | -2.2% | 14% | 0% | 99 / 140 | 11.4 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.4% | -32.4% | 2023-05-02 | 1.20 | 388 | 45% | +12.5% | -2.3% | 12% | 1% | 101 / 143 | 10.1 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.5% | -30.5% | 2023-02-22 | 1.27 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.4% | -29.3% | 2023-02-22 | 1.29 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.5% | -31.1% | 2023-05-02 | 1.29 | 365 | 48% | +18.2% | -1.1% | 14% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -37.9% | 2026-11-20 | 1.12 | 335 | 47% | +14.6% | -1.9% | 13% | 1% | 126 / 164 | 10.1 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.6% | -29.3% | 2023-02-22 | 1.26 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.6% | -33.6% | 2019-10-08 | 1.14 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.3% | -28.9% | 2018-12-24 | 1.28 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.2% | -36.6% | 2020-03-20 | 1.28 | 365 | 48% | +18.1% | -1.4% | 15% | 2% | 132 / 174 | 11.6 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.9% | -28.3% | 2025-04-07 | 1.48 | 556 | 51% | +21.7% | +0.7% | 16% | 1% | 128 / 167 | 17.0 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +38.7% | -29.5% | 2025-04-07 | 1.50 | 556 | 51% | +21.2% | +1.2% | 15% | 1% | 128 / 167 | 17.0 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.7% | -28.3% | 2025-04-07 | 1.57 | 556 | 51% | +21.7% | +0.7% | 16% | 1% | 128 / 167 | 17.0 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.8% | -29.5% | 2025-04-07 | 1.57 | 556 | 51% | +21.2% | +1.2% | 15% | 1% | 128 / 167 | 17.0 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +35.0% | -30.3% | 2025-04-07 | 1.29 | 432 | 47% | +18.5% | -2.0% | 15% | 2% | 133 / 175 | 13.8 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +32.4% | -28.6% | 2025-04-07 | 1.27 | 432 | 47% | +18.5% | -2.0% | 15% | 2% | 133 / 175 | 13.8 | 21 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.4% | 2025-04-07 | 1.21 | 433 | 46% | +15.5% | -1.9% | 13% | 1% | 123 / 161 | 12.7 | 21 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +34.6% | -33.2% | 2026-11-23 | 1.22 | 347 | 49% | +16.1% | -0.5% | 12% | 1% | 121 / 161 | 10.3 | 21 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +33.2% | -32.1% | 2023-05-02 | 1.21 | 347 | 49% | +16.1% | -0.5% | 12% | 1% | 121 / 161 | 10.3 | 21 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +33.7% | -33.2% | 2023-05-02 | 1.21 | 325 | 51% | +15.7% | +0.5% | 13% | 1% | 123 / 158 | 9.5 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | drift | storm | +35.7% | -30.4% | 2016-02-09 | 1.29 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm | +32.9% | -30.0% | 2016-02-09 | 1.26 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.9% | -32.0% | 2023-05-02 | 1.22 | 381 | 48% | +18.9% | -0.7% | 14% | 2% | 125 / 178 | 12.4 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend half | +29.7% | -28.5% | 2023-05-02 | 1.24 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend out | +26.2% | -31.9% | 2019-03-06 | 1.15 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | trend half | +31.0% | -29.6% | 2022-06-13 | 1.25 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | none | +35.2% | -34.4% | 2020-03-18 | 1.24 | 375 | 49% | +21.3% | -0.6% | 15% | 2% | 153 / 193 | 13.2 | 21 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +32.2% | -42.7% | 2026-11-25 | 1.23 | 828 | 36% | +8.4% | -3.0% | 8% | 0% | 53 / 90 | 13.7 | 23 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +30.4% | -41.4% | 2026-11-25 | 1.20 | 828 | 36% | +8.4% | -3.0% | 8% | 0% | 53 / 90 | 13.7 | 23 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.4% | -39.6% | 2026-11-25 | 1.20 | 712 | 39% | +9.1% | -2.4% | 8% | 0% | 73 / 100 | 13.0 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.3% | -34.5% | 2026-11-20 | 1.30 | 495 | 43% | +13.6% | -2.9% | 13% | 1% | 98 / 136 | 12.3 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +34.0% | -32.2% | 2026-11-20 | 1.30 | 495 | 43% | +13.6% | -2.9% | 13% | 1% | 98 / 136 | 12.3 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.6% | 2023-05-02 | 1.20 | 434 | 43% | +10.9% | -3.1% | 12% | 0% | 99 / 137 | 10.9 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.3% | -31.4% | 2026-11-20 | 1.28 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.1% | -28.6% | 2026-11-20 | 1.29 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.2% | -28.7% | 2025-04-07 | 1.29 | 404 | 47% | +16.9% | -2.0% | 13% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -32.9% | 2026-11-23 | 1.18 | 374 | 45% | +13.2% | -2.7% | 12% | 1% | 120 / 158 | 10.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.4% | -27.9% | 2018-12-24 | 1.25 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.4% | -32.8% | 2019-03-06 | 1.14 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.7% | -29.2% | 2018-12-24 | 1.26 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.5% | -36.8% | 2020-03-20 | 1.27 | 404 | 47% | +16.8% | -1.7% | 14% | 2% | 128 / 168 | 12.4 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.0% | -28.3% | 2025-04-07 | 1.47 | 593 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.9% | -29.5% | 2025-04-07 | 1.49 | 593 | 50% | +20.4% | +0.0% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.9% | -28.3% | 2025-04-07 | 1.57 | 593 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.4% | -29.5% | 2025-04-07 | 1.58 | 593 | 50% | +20.4% | +0.0% | 15% | 1% | 126 / 164 | 17.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.8% | -33.4% | 2026-11-20 | 1.27 | 470 | 46% | +16.8% | -2.3% | 14% | 3% | 131 / 170 | 14.6 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.5% | -30.0% | 2026-11-20 | 1.25 | 470 | 46% | +16.8% | -2.3% | 14% | 3% | 131 / 170 | 14.6 | 23 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -30.4% | 2026-11-23 | 1.19 | 474 | 45% | +13.8% | -2.5% | 12% | 1% | 119 / 156 | 13.5 | 23 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +34.4% | -38.1% | 2026-11-23 | 1.23 | 376 | 47% | +15.3% | -1.8% | 12% | 1% | 118 / 156 | 10.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +32.5% | -35.1% | 2026-11-23 | 1.20 | 376 | 47% | +15.3% | -1.8% | 12% | 1% | 118 / 156 | 10.8 | 23 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.3% | -34.4% | 2026-12-21 | 1.18 | 354 | 49% | +14.1% | -0.4% | 12% | 1% | 116 / 152 | 9.9 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +35.4% | -30.4% | 2016-02-09 | 1.30 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +33.0% | -30.0% | 2016-02-09 | 1.28 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.2% | -29.6% | 2023-04-26 | 1.24 | 409 | 48% | +18.5% | -0.6% | 15% | 1% | 124 / 177 | 13.2 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +29.8% | -27.6% | 2018-12-24 | 1.26 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +26.2% | -30.9% | 2019-03-06 | 1.16 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +30.8% | -29.2% | 2022-06-13 | 1.26 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +35.1% | -34.4% | 2020-03-18 | 1.25 | 401 | 49% | +20.9% | -0.3% | 15% | 2% | 153 / 193 | 14.1 | 23 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +30.0% | -41.4% | 2026-11-25 | 1.14 | 718 | 35% | +7.2% | -3.2% | 7% | 0% | 52 / 89 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +29.0% | -39.9% | 2026-11-25 | 1.14 | 718 | 35% | +7.2% | -3.2% | 7% | 0% | 52 / 89 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -36.8% | 2026-11-25 | 1.12 | 618 | 39% | +7.8% | -2.5% | 7% | 0% | 70 / 98 | 11.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.1% | -31.9% | 2026-11-20 | 1.21 | 417 | 42% | +11.5% | -3.0% | 12% | 0% | 97 / 135 | 10.3 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.0% | -29.9% | 2020-03-12 | 1.24 | 417 | 42% | +11.5% | -3.0% | 12% | 0% | 97 / 135 | 10.3 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -32.6% | 2020-04-09 | 1.11 | 364 | 41% | +9.8% | -3.7% | 11% | 0% | 97 / 135 | 9.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.5% | -29.3% | 2025-04-07 | 1.25 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.9% | -27.3% | 2025-04-07 | 1.28 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.7% | -28.7% | 2025-04-07 | 1.27 | 343 | 50% | +16.0% | -0.3% | 13% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -32.1% | 2026-03-30 | 1.14 | 313 | 46% | +12.1% | -2.2% | 12% | 0% | 119 / 157 | 9.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.9% | -27.4% | 2018-12-24 | 1.24 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.5% | -34.2% | 2019-11-20 | 1.12 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.9% | -29.2% | 2022-06-13 | 1.24 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.0% | -36.6% | 2020-03-20 | 1.25 | 343 | 50% | +16.0% | +0.0% | 14% | 1% | 127 / 168 | 10.6 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +38.4% | -28.2% | 2025-04-07 | 1.47 | 521 | 52% | +20.7% | +1.3% | 15% | 1% | 121 / 161 | 15.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +39.0% | -29.5% | 2025-04-07 | 1.48 | 521 | 52% | +20.3% | +1.4% | 15% | 1% | 121 / 161 | 15.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +48.0% | -29.0% | 2023-10-27 | 1.58 | 521 | 52% | +20.7% | +1.3% | 15% | 1% | 121 / 161 | 15.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +47.8% | -29.5% | 2025-04-07 | 1.57 | 521 | 52% | +20.3% | +1.4% | 15% | 1% | 121 / 161 | 15.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.0% | -30.0% | 2026-11-20 | 1.24 | 402 | 50% | +16.3% | -0.1% | 13% | 2% | 136 / 173 | 12.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.2% | -27.1% | 2025-04-07 | 1.23 | 402 | 50% | +16.3% | -0.1% | 13% | 2% | 136 / 173 | 12.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -29.7% | 2025-04-07 | 1.14 | 411 | 48% | +12.6% | -1.2% | 12% | 0% | 121 / 156 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.5% | -34.9% | 2026-11-23 | 1.09 | 309 | 48% | +13.1% | -1.5% | 9% | 1% | 118 / 154 | 8.8 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.5% | -31.6% | 2026-11-23 | 1.09 | 309 | 48% | +13.1% | -1.5% | 9% | 1% | 118 / 154 | 8.8 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -36.1% | 2019-01-14 | 1.04 | 290 | 50% | +11.7% | -0.3% | 10% | 1% | 118 / 150 | 8.1 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +34.1% | -29.1% | 2025-04-07 | 1.24 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +32.1% | -28.6% | 2016-02-09 | 1.23 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -28.3% | 2025-04-07 | 1.17 | 354 | 49% | +15.8% | +0.0% | 13% | 1% | 124 / 175 | 11.3 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.6% | -26.0% | 2018-12-24 | 1.20 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.8% | -33.1% | 2019-03-06 | 1.09 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.5% | -30.3% | 2022-06-13 | 1.19 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.6% | -34.8% | 2022-06-13 | 1.19 | 348 | 51% | +19.9% | +0.5% | 14% | 1% | 153 / 195 | 12.4 | 19 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +29.0% | -41.2% | 2026-11-25 | 1.13 | 785 | 35% | +7.1% | -3.0% | 6% | 0% | 53 / 90 | 12.9 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.3% | -39.6% | 2026-11-25 | 1.13 | 785 | 35% | +7.1% | -3.0% | 6% | 0% | 53 / 90 | 12.9 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -36.8% | 2026-11-25 | 1.14 | 680 | 38% | +7.6% | -2.4% | 7% | 0% | 73 / 98 | 12.2 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.9% | -31.9% | 2026-11-20 | 1.17 | 456 | 43% | +11.7% | -2.2% | 12% | 0% | 99 / 138 | 11.5 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -30.8% | 2020-03-12 | 1.20 | 456 | 43% | +11.7% | -2.2% | 12% | 0% | 99 / 138 | 11.5 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -32.5% | 2020-04-09 | 1.07 | 400 | 42% | +9.7% | -3.0% | 11% | 0% | 99 / 137 | 10.0 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.9% | -33.3% | 2020-03-12 | 1.21 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.5% | -32.7% | 2020-03-12 | 1.24 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.3% | -30.8% | 2020-03-12 | 1.24 | 378 | 50% | +15.6% | +0.2% | 12% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -31.6% | 2020-04-09 | 1.08 | 348 | 46% | +11.3% | -2.0% | 11% | 0% | 117 / 154 | 9.8 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.8% | -29.5% | 2020-03-12 | 1.21 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.8% | -36.8% | 2020-05-28 | 1.10 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.6% | -34.3% | 2020-03-20 | 1.20 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.2% | -42.0% | 2020-03-20 | 1.21 | 378 | 50% | +15.6% | -0.1% | 13% | 1% | 126 / 168 | 11.6 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.8% | -28.4% | 2025-04-07 | 1.43 | 556 | 52% | +20.0% | +0.7% | 14% | 1% | 118 / 161 | 16.4 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.2% | -29.6% | 2025-04-07 | 1.44 | 556 | 51% | +19.5% | +1.3% | 14% | 1% | 118 / 161 | 16.4 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.0% | -29.4% | 2023-10-27 | 1.53 | 556 | 52% | +20.0% | +0.7% | 14% | 1% | 118 / 161 | 16.4 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.5% | -30.7% | 2023-10-27 | 1.52 | 556 | 51% | +19.5% | +1.3% | 14% | 1% | 118 / 161 | 16.4 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.5% | -30.1% | 2026-11-20 | 1.23 | 439 | 50% | +15.9% | -0.2% | 12% | 1% | 139 / 173 | 13.9 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.1% | -27.4% | 2020-03-12 | 1.24 | 439 | 50% | +15.9% | -0.2% | 12% | 1% | 139 / 173 | 13.9 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.2% | 2025-04-07 | 1.14 | 447 | 48% | +12.1% | -1.1% | 11% | 0% | 121 / 156 | 12.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.4% | -35.2% | 2026-11-23 | 1.08 | 343 | 48% | +13.1% | -0.9% | 10% | 1% | 125 / 158 | 10.0 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.5% | -32.6% | 2020-04-09 | 1.08 | 343 | 48% | +13.1% | -0.9% | 10% | 1% | 125 / 158 | 10.0 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.2% | 2016-05-05 | 1.04 | 322 | 49% | +11.7% | -0.4% | 11% | 1% | 124 / 154 | 9.2 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +32.9% | -29.5% | 2016-02-09 | 1.23 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +31.2% | -29.0% | 2016-02-09 | 1.22 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -28.5% | 2025-04-07 | 1.16 | 390 | 49% | +15.2% | +0.0% | 13% | 1% | 150 / 175 | 12.5 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.8% | -27.2% | 2018-12-24 | 1.19 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.2% | -33.0% | 2019-03-06 | 1.08 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.8% | -28.6% | 2022-03-08 | 1.19 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.0% | -32.4% | 2022-06-13 | 1.19 | 385 | 51% | +18.7% | +0.4% | 14% | 1% | 153 / 195 | 13.7 | 22 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +21.8% | +32.0% | +33.4% | +35.5% | +32.0% | +32.0% | +32.0% | +25.8% | +19.0% | +13.4% |
| 2013 | +59.2% | +72.1% | +71.0% | +76.4% | +72.1% | +72.1% | +72.1% | +62.6% | +56.7% | +29.6% |
| 2014 | +17.7% | +21.9% | +26.7% | +26.5% | +21.9% | +21.9% | +21.9% | +25.8% | +21.0% | +11.4% |
| 2015 | +22.5% | +23.9% | +25.3% | +23.9% | +23.9% | +23.9% | +23.9% | +24.4% | +22.7% | -0.7% |
| 2016 | +12.2% | +9.6% | +11.0% | +7.1% | +9.6% | +9.6% | +9.6% | +7.9% | +6.8% | +9.5% |
| 2017 | +70.8% | +82.1% | +76.1% | +87.0% | +82.1% | +82.1% | +82.1% | +65.0% | +64.3% | +19.4% |
| 2018 | +19.9% | +22.8% | +21.0% | +23.4% | +23.9% | +23.9% | +22.8% | +30.6% | +29.9% | -6.2% |
| 2019 | +40.0% | +46.1% | +49.3% | +48.6% | +46.1% | +48.9% | +46.1% | +25.4% | +21.0% | +28.9% |
| 2020 | +97.1% | +122.5% | +126.2% | +122.6% | +122.5% | +114.5% | +122.5% | +101.8% | +85.4% | +16.3% |
| 2021 | +31.5% | +24.2% | +28.9% | +26.8% | +28.6% | +26.3% | +24.2% | +57.8% | +58.6% | +26.9% |
| 2022 | -15.3% | -15.2% | -15.6% | -15.2% | -15.6% | -15.6% | -15.2% | -14.9% | -15.0% | -19.4% |
| 2023 | +36.6% | +42.7% | +45.6% | +44.5% | +42.0% | +43.6% | +42.7% | +56.1% | +53.2% | +24.2% |
| 2024 | +35.8% | +33.6% | +27.2% | +39.9% | +34.9% | +32.6% | +33.6% | +37.3% | +50.5% | +23.3% |
| 2025 | +26.7% | +20.2% | +20.4% | +18.1% | +18.0% | +15.3% | +20.2% | +18.7% | +21.6% | +16.4% |
| 2026 | +12.8% | +10.5% | +15.0% | +15.0% | +9.9% | +18.8% | +10.5% | +24.2% | +26.6% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +16.3% | +25.9% | +19.6% | +19.5% | +25.9% | +25.9% | +25.9% | +13.3% | +10.3% | +13.4% |
| 2013 | +56.0% | +64.7% | +67.1% | +66.5% | +64.7% | +64.7% | +64.7% | +57.6% | +53.4% | +29.6% |
| 2014 | +22.8% | +23.2% | +24.9% | +22.3% | +23.2% | +23.2% | +23.2% | +16.7% | +17.0% | +11.4% |
| 2015 | +17.6% | +18.3% | +15.0% | +12.3% | +18.3% | +18.3% | +18.3% | +19.9% | +20.5% | -0.7% |
| 2016 | +9.1% | +15.0% | +19.3% | +15.0% | +15.0% | +15.0% | +15.0% | +9.8% | +10.1% | +9.5% |
| 2017 | +63.7% | +79.4% | +77.1% | +81.6% | +79.4% | +79.4% | +79.4% | +65.1% | +65.1% | +19.4% |
| 2018 | +14.0% | +19.8% | +20.3% | +20.0% | +21.5% | +22.4% | +19.8% | +29.1% | +27.9% | -6.2% |
| 2019 | +44.0% | +52.1% | +51.3% | +59.6% | +52.1% | +53.0% | +52.1% | +42.8% | +35.2% | +28.9% |
| 2020 | +90.0% | +108.2% | +108.7% | +92.9% | +108.2% | +106.4% | +108.2% | +97.3% | +89.9% | +16.3% |
| 2021 | +27.9% | +24.6% | +29.1% | +27.2% | +26.4% | +20.1% | +24.6% | +35.8% | +36.5% | +26.9% |
| 2022 | -14.8% | -16.1% | -16.3% | -16.4% | -15.8% | -16.4% | -16.1% | -15.7% | -15.2% | -19.4% |
| 2023 | +41.4% | +40.1% | +48.4% | +46.5% | +42.0% | +38.4% | +40.1% | +54.0% | +52.9% | +24.2% |
| 2024 | +50.8% | +53.2% | +34.1% | +49.7% | +50.1% | +47.7% | +53.2% | +53.2% | +48.1% | +23.3% |
| 2025 | +31.4% | +25.3% | +17.7% | +14.8% | +26.5% | +25.2% | +25.3% | +24.0% | +27.1% | +16.4% |
| 2026 | +13.0% | +8.8% | +8.0% | +8.0% | +7.5% | +15.1% | +8.8% | +17.7% | +23.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +22.9% | +33.9% | +36.1% | +37.5% | +33.9% | +33.9% | +33.9% | +25.8% | +19.2% | +13.4% |
| 2013 | +62.6% | +79.2% | +78.1% | +84.8% | +79.2% | +79.2% | +79.2% | +63.4% | +57.6% | +29.6% |
| 2014 | +23.5% | +32.6% | +40.6% | +38.8% | +32.6% | +32.6% | +32.6% | +37.1% | +31.3% | +11.4% |
| 2015 | +23.9% | +27.8% | +29.7% | +28.5% | +27.8% | +27.8% | +27.8% | +27.7% | +24.8% | -0.7% |
| 2016 | +9.9% | +6.4% | +5.6% | +2.4% | +6.4% | +6.4% | +6.4% | +4.0% | +3.9% | +9.5% |
| 2017 | +72.8% | +82.2% | +77.3% | +86.3% | +82.2% | +82.2% | +82.2% | +65.4% | +65.0% | +19.4% |
| 2018 | +19.7% | +24.4% | +21.6% | +24.9% | +25.5% | +25.5% | +24.4% | +31.9% | +31.4% | -6.2% |
| 2019 | +38.8% | +44.8% | +48.7% | +47.4% | +44.8% | +47.3% | +44.8% | +24.5% | +20.0% | +28.9% |
| 2020 | +103.9% | +128.7% | +131.9% | +127.4% | +128.7% | +118.4% | +128.7% | +107.7% | +91.2% | +16.3% |
| 2021 | +31.4% | +25.2% | +29.9% | +27.1% | +29.3% | +26.2% | +25.2% | +58.6% | +58.9% | +26.9% |
| 2022 | -15.7% | -15.5% | -16.1% | -15.5% | -16.1% | -16.0% | -15.5% | -15.2% | -15.2% | -19.4% |
| 2023 | +35.3% | +41.2% | +45.1% | +43.1% | +40.6% | +42.5% | +41.2% | +56.1% | +52.4% | +24.2% |
| 2024 | +34.3% | +32.9% | +24.6% | +38.3% | +33.5% | +30.9% | +32.9% | +34.2% | +46.2% | +23.3% |
| 2025 | +25.0% | +17.6% | +19.2% | +15.9% | +15.6% | +12.8% | +17.6% | +16.5% | +19.8% | +16.4% |
| 2026 | +12.8% | +10.0% | +15.9% | +15.9% | +9.6% | +19.8% | +10.0% | +22.6% | +24.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +49.3% | +132.0% | +37.4% | +70.0% |  | +72.2% |
| G15.Q75.G67 | daily | monthly EW | storm | +51.0% | +128.2% | +39.6% | +64.0% |  | +70.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +46.6% | +148.9% | +39.0% | +62.9% |  | +74.4% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +48.3% | +143.1% | +38.8% | +60.1% |  | +72.6% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +50.0% | +148.1% | +36.4% | +61.7% |  | +74.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +51.2% | +141.6% | +37.8% | +59.5% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +47.4% | +140.3% | +38.9% | +55.9% |  | +70.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +61.8% | +135.7% | +35.9% | +59.6% |  | +73.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +60.2% | +136.2% | +35.9% | +58.6% |  | +72.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +59.2% | +115.6% | +32.7% | +53.8% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +55.7% | +132.6% | +33.8% | +58.1% |  | +70.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +55.5% | +139.9% | +33.8% | +66.0% |  | +73.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +54.5% | +132.8% | +33.2% | +63.4% |  | +71.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +55.7% | +142.0% | +34.7% | +58.8% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.8% | +105.6% | +33.8% | +42.5% |  | +53.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.3% | +74.1% | +29.7% | +26.5% |  | +36.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +37.1% | +115.4% | +31.9% | +46.6% |  | +57.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +60.6% | +164.2% | +43.0% | +68.4% |  | +84.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +22.1% | +82.9% | +29.0% | +33.5% |  | +41.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +29.0% | +104.5% | +38.1% | +30.3% |  | +50.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +22.1% | +74.0% | +26.9% | +33.5% |  | +39.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +23.2% | +105.4% | +28.8% | +28.3% |  | +46.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +87.1% | +235.6% | +48.4% | +101.4% |  | +118.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +61.5% | +156.4% | +30.9% | +70.8% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +63.2% | +148.5% | +31.2% | +61.6% |  | +76.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +46.4% | +118.5% | +37.8% | +55.2% |  | +64.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +49.5% | +132.2% | +37.8% | +60.0% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +63.8% | +168.2% | +37.8% | +87.3% |  | +89.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +52.3% | +146.7% | +37.8% | +64.8% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +66.8% | +184.0% | +37.8% | +92.6% |  | +95.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +67.2% | +179.8% | +37.8% | +97.5% |  | +95.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +64.4% | +140.4% | +37.8% | +52.0% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +91.7% | +174.0% | +37.8% | +70.8% |  | +93.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +92.8% | +188.2% | +37.8% | +71.1% |  | +97.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +95.0% | +185.8% | +37.8% | +79.2% |  | +99.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +51.2% | +141.6% | +37.6% | +59.5% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +87.1% | +235.6% | +37.6% | +101.4% |  | +115.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +87.1% | +235.6% | +37.8% | +101.4% |  | +115.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +51.2% | +141.6% | +48.4% | +59.5% |  | +75.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +51.2% | +141.6% | +80.0% | +59.5% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +51.2% | +141.6% | +37.0% | +59.5% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +51.2% | +141.6% | +48.4% | +59.5% |  | +75.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +51.2% | +141.6% | +75.9% | +59.5% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +51.2% | +141.6% | +58.7% | +59.5% |  | +77.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +87.1% | +235.6% | +58.7% | +101.4% |  | +120.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +87.1% | +235.6% | +92.5% | +101.4% |  | +129.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +87.1% | +235.6% | +41.4% | +101.4% |  | +116.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +87.1% | +235.6% | +58.7% | +101.4% |  | +120.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +87.1% | +235.6% | +88.2% | +101.4% |  | +128.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +50.9% | +150.2% | +49.1% | +69.7% |  | +80.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +53.6% | +170.5% | +70.2% | +92.3% |  | +96.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +64.5% | +187.6% | +79.9% | +99.4% |  | +107.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +75.5% | +201.7% | +83.8% | +101.3% |  | +115.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +45.7% | +143.8% | +40.2% | +76.9% |  | +76.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +46.3% | +137.1% | +42.6% | +71.4% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +55.3% | +160.1% | +47.6% | +81.1% |  | +86.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +78.3% | +225.6% | +78.5% | +116.9% |  | +124.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +46.4% | +136.7% | +32.3% | +70.5% |  | +71.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +47.4% | +132.8% | +32.9% | +64.1% |  | +69.3% |
| G15.Q75.G67 | month-end | drift | storm | +53.4% | +148.6% | +41.0% | +76.0% |  | +79.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +53.7% | +135.7% | +42.5% | +68.6% |  | +75.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +33.1% | +102.8% | +37.1% | +51.3% |  | +56.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +14.8% | +73.7% | +31.8% | +35.1% |  | +38.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +36.7% | +115.2% | +40.2% | +55.6% |  | +61.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +61.7% | +164.3% | +49.6% | +78.0% |  | +88.4% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +54.5% | +153.5% | +36.4% | +55.4% |  | +75.0% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +56.5% | +151.8% | +38.1% | +50.4% |  | +74.2% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +55.3% | +178.4% | +42.3% | +42.1% |  | +79.5% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +57.4% | +174.4% | +41.9% | +40.4% |  | +78.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +56.8% | +170.2% | +42.5% | +42.7% |  | +78.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +58.1% | +163.9% | +44.0% | +42.2% |  | +77.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.7% | +160.6% | +45.5% | +41.0% |  | +75.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.6% | +123.4% | +39.7% | +26.9% |  | +57.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +88.2% | +35.3% | +12.7% |  | +39.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +43.4% | +134.0% | +37.7% | +30.4% |  | +61.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +68.6% | +188.6% | +49.5% | +49.8% |  | +89.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +55.6% | +160.7% | +40.1% | +67.6% |  | +81.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +56.5% | +154.8% | +41.5% | +61.1% |  | +78.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.5% | +154.3% | +32.9% | +61.8% |  | +74.6% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.5% | +151.8% | +32.9% | +56.0% |  | +73.0% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +62.3% | +164.4% | +40.4% | +61.3% |  | +82.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +62.8% | +149.9% | +41.2% | +53.0% |  | +76.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +40.8% | +113.0% | +36.2% | +39.9% |  | +57.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +21.3% | +80.8% | +31.2% | +27.2% |  | +40.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +44.8% | +126.0% | +39.2% | +43.8% |  | +63.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +71.6% | +180.1% | +48.3% | +61.5% |  | +90.4% |
| Db6x3.Q75x50.Dn30 | daily | drift | storm | +59.7% | +153.5% | +36.2% | +39.4% |  | +72.2% |
| Db6x3.Q75x50.Dn30 | daily | monthly EW | storm | +62.2% | +150.0% | +37.8% | +33.0% |  | +70.8% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +57.0% | +183.5% | +45.6% | +46.5% |  | +83.1% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +59.8% | +177.2% | +44.4% | +42.3% |  | +80.9% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +60.6% | +170.7% | +46.5% | +41.6% |  | +79.9% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +61.1% | +163.8% | +47.1% | +39.4% |  | +77.9% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +57.5% | +162.7% | +50.0% | +37.7% |  | +77.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +39.9% | +119.6% | +43.5% | +25.1% |  | +57.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.8% | +81.9% | +39.9% | +11.6% |  | +38.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +44.6% | +131.2% | +46.9% | +28.5% |  | +62.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +71.8% | +190.8% | +57.6% | +46.8% |  | +91.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +55.6% | +151.8% | +46.1% | +48.8% |  | +75.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +55.7% | +145.3% | +47.2% | +46.1% |  | +73.6% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +57.3% | +144.8% | +30.3% | +46.8% |  | +69.8% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +59.5% | +141.5% | +29.9% | +44.4% |  | +68.8% |
| Db6x3.Q75x50.Dn30 | month-end | drift | storm | +61.5% | +164.7% | +49.2% | +47.2% |  | +80.7% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm | +61.5% | +149.2% | +49.6% | +39.9% |  | +75.1% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +39.1% | +109.5% | +45.6% | +29.7% |  | +56.0% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +19.2% | +75.4% | +41.6% | +19.7% |  | +39.0% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +42.9% | +119.0% | +50.8% | +32.8% |  | +61.4% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | none | +70.3% | +171.3% | +59.2% | +46.4% |  | +86.8% |
| Db7x3.Q75x50.Dn30 | daily | drift | storm | +59.8% | +150.4% | +41.3% | +36.1% |  | +71.9% |
| Db7x3.Q75x50.Dn30 | daily | monthly EW | storm | +62.1% | +147.5% | +43.1% | +29.8% |  | +70.6% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +60.4% | +178.4% | +46.0% | +41.0% |  | +81.5% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +62.8% | +174.0% | +45.7% | +37.1% |  | +79.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +59.6% | +169.1% | +44.5% | +40.4% |  | +78.4% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +60.9% | +163.7% | +46.0% | +37.9% |  | +77.1% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +56.7% | +162.7% | +48.2% | +36.2% |  | +75.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.1% | +118.9% | +41.5% | +23.2% |  | +55.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.4% | +80.8% | +37.1% | +9.3% |  | +37.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +44.8% | +128.6% | +44.9% | +26.5% |  | +61.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +71.5% | +186.2% | +56.5% | +45.3% |  | +89.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +59.4% | +155.2% | +44.5% | +49.0% |  | +77.0% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +60.4% | +149.3% | +45.9% | +46.2% |  | +75.5% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.9% | +143.9% | +36.1% | +41.1% |  | +68.5% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +54.8% | +140.9% | +35.8% | +38.4% |  | +67.5% |
| Db7x3.Q75x50.Dn30 | month-end | drift | storm | +71.0% | +150.8% | +47.3% | +45.7% |  | +78.7% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm | +70.8% | +135.2% | +47.7% | +38.7% |  | +73.1% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +47.4% | +100.1% | +43.4% | +26.9% |  | +54.4% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +26.7% | +69.5% | +39.1% | +15.4% |  | +37.7% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +51.5% | +111.1% | +48.6% | +30.5% |  | +60.4% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | none | +80.1% | +160.6% | +57.2% | +46.5% |  | +86.1% |
| Db8x4.Q75x50.Dn25 | daily | drift | storm | +55.7% | +153.5% | +38.1% | +49.3% |  | +74.2% |
| Db8x4.Q75x50.Dn25 | daily | monthly EW | storm | +57.6% | +151.8% | +39.9% | +43.0% |  | +73.1% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | drift | storm | +56.6% | +178.4% | +41.4% | +38.5% |  | +78.7% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | monthly EW | storm | +58.8% | +174.4% | +40.8% | +35.8% |  | +77.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | drift | storm | +56.8% | +170.2% | +41.9% | +38.8% |  | +76.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm | +58.1% | +163.9% | +43.3% | +37.6% |  | +75.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.7% | +160.6% | +45.7% | +35.8% |  | +74.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.6% | +123.4% | +39.0% | +22.8% |  | +56.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +88.2% | +34.6% | +9.0% |  | +38.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | trend half | +43.4% | +134.0% | +42.3% | +26.2% |  | +61.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | none | +68.6% | +188.6% | +53.6% | +44.9% |  | +88.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | drift | storm | +55.5% | +160.7% | +41.9% | +64.4% |  | +80.6% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | monthly EW | storm | +56.5% | +154.8% | +43.3% | +57.5% |  | +78.0% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | drift | storm | +50.5% | +154.3% | +32.5% | +62.3% |  | +74.9% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.6% | +151.8% | +32.3% | +56.2% |  | +73.2% |
| Db8x4.Q75x50.Dn25 | month-end | drift | storm | +62.3% | +164.4% | +42.7% | +63.0% |  | +83.1% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm | +62.8% | +149.9% | +43.2% | +54.6% |  | +77.6% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend half | +40.8% | +113.0% | +38.6% | +41.4% |  | +58.5% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend out | +21.3% | +80.8% | +34.0% | +28.6% |  | +41.2% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | trend half | +44.8% | +126.0% | +43.6% | +45.4% |  | +64.9% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | none | +71.6% | +180.1% | +52.4% | +63.2% |  | +91.8% |
| Db8x4.Q75x50.Dn22 | daily | drift | storm | +57.3% | +157.3% | +40.1% | +53.9% |  | +77.2% |
| Db8x4.Q75x50.Dn22 | daily | monthly EW | storm | +59.5% | +154.7% | +41.4% | +47.8% |  | +75.9% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | drift | storm | +60.0% | +168.7% | +42.0% | +40.1% |  | +77.7% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | monthly EW | storm | +62.4% | +165.6% | +41.3% | +36.0% |  | +76.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | drift | storm | +59.6% | +156.8% | +43.8% | +41.2% |  | +75.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm | +61.2% | +152.4% | +44.9% | +39.1% |  | +74.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +56.8% | +149.8% | +44.9% | +36.2% |  | +71.9% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.3% | +113.0% | +40.5% | +24.2% |  | +54.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.6% | +78.8% | +36.1% | +10.3% |  | +36.7% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | trend half | +45.1% | +123.1% | +41.9% | +27.6% |  | +59.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | none | +71.9% | +176.1% | +52.3% | +46.6% |  | +86.7% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | drift | storm | +55.8% | +164.2% | +41.0% | +73.3% |  | +83.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | monthly EW | storm | +57.0% | +156.7% | +41.8% | +65.0% |  | +80.1% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.8% | +157.8% | +32.5% | +41.4% |  | +71.9% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +58.2% | +155.5% | +32.2% | +39.6% |  | +71.4% |
| Db8x4.Q75x50.Dn22 | month-end | drift | storm | +62.5% | +162.4% | +40.2% | +69.7% |  | +83.7% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm | +63.7% | +146.1% | +39.5% | +59.3% |  | +77.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend half | +41.4% | +110.2% | +35.4% | +45.7% |  | +58.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend out | +21.7% | +78.7% | +31.3% | +32.6% |  | +41.1% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | trend half | +45.4% | +123.0% | +38.4% | +49.8% |  | +64.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | none | +72.6% | +175.7% | +45.4% | +68.2% |  | +90.5% |
| Db8x2.Q75x50.Dn30 | daily | drift | storm | +54.5% | +153.5% | +36.4% | +55.4% |  | +75.0% |
| Db8x2.Q75x50.Dn30 | daily | monthly EW | storm | +56.5% | +151.8% | +38.1% | +50.4% |  | +74.2% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +55.3% | +178.4% | +42.3% | +42.1% |  | +79.5% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +57.4% | +174.4% | +41.9% | +40.4% |  | +78.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +56.8% | +170.2% | +42.5% | +42.7% |  | +78.0% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +58.1% | +163.9% | +44.0% | +42.2% |  | +77.1% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.7% | +160.6% | +45.5% | +41.0% |  | +75.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.6% | +123.4% | +39.7% | +26.9% |  | +57.2% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +88.2% | +35.3% | +12.7% |  | +39.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +43.4% | +134.0% | +37.7% | +30.4% |  | +61.4% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +68.6% | +188.6% | +49.5% | +49.8% |  | +89.1% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +55.6% | +160.7% | +40.1% | +67.6% |  | +81.0% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +56.5% | +154.8% | +41.5% | +61.1% |  | +78.5% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.5% | +154.3% | +32.9% | +61.8% |  | +74.6% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.5% | +151.8% | +32.9% | +56.0% |  | +73.0% |
| Db8x2.Q75x50.Dn30 | month-end | drift | storm | +62.3% | +164.4% | +40.4% | +61.3% |  | +82.1% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm | +62.8% | +149.9% | +41.2% | +53.0% |  | +76.7% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +40.8% | +113.0% | +36.2% | +39.9% |  | +57.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +21.3% | +80.8% | +31.2% | +27.2% |  | +40.1% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | trend half | +44.8% | +126.0% | +39.2% | +43.8% |  | +63.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | none | +71.6% | +180.1% | +48.3% | +61.5% |  | +90.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +52.3% | +159.2% | +46.6% | +58.0% |  | +79.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +53.1% | +154.0% | +45.5% | +51.8% |  | +76.1% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +26.6% | +162.1% | +55.9% | +37.1% |  | +70.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +27.5% | +155.3% | +52.3% | +34.9% |  | +67.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +33.7% | +156.8% | +57.9% | +42.3% |  | +72.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +34.5% | +152.6% | +57.8% | +41.7% |  | +71.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +31.2% | +148.9% | +60.8% | +41.6% |  | +70.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.3% | +115.6% | +51.6% | +27.4% |  | +53.2% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +3.6% | +82.9% | +45.3% | +14.0% |  | +36.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +22.2% | +133.2% | +47.6% | +30.6% |  | +58.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +43.0% | +194.0% | +61.3% | +48.7% |  | +86.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +46.5% | +138.7% | +54.4% | +68.0% |  | +76.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +46.0% | +131.9% | +53.2% | +60.6% |  | +72.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +40.1% | +151.3% | +36.5% | +53.4% |  | +70.3% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +41.0% | +143.8% | +35.8% | +47.9% |  | +67.1% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +52.6% | +142.0% | +56.7% | +59.8% |  | +77.8% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +51.4% | +128.4% | +55.7% | +50.9% |  | +71.6% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +32.1% | +96.7% | +49.8% | +37.6% |  | +54.0% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +14.7% | +68.7% | +43.9% | +24.8% |  | +38.0% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +35.7% | +108.8% | +53.0% | +41.4% |  | +59.7% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +59.5% | +156.1% | +61.4% | +59.1% |  | +84.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +51.5% | +145.5% | +43.5% | +69.9% |  | +77.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +52.6% | +140.7% | +43.2% | +65.3% |  | +75.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +29.6% | +145.7% | +49.1% | +55.1% |  | +69.9% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +30.7% | +139.9% | +46.8% | +52.9% |  | +67.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +29.7% | +146.1% | +54.0% | +55.8% |  | +71.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +30.7% | +142.7% | +54.7% | +55.3% |  | +70.8% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +27.3% | +138.8% | +57.1% | +55.1% |  | +69.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.5% | +108.9% | +48.3% | +40.0% |  | +52.9% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -0.2% | +78.9% | +42.0% | +25.5% |  | +36.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +18.2% | +126.0% | +44.5% | +43.5% |  | +58.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +38.9% | +182.5% | +58.1% | +63.0% |  | +85.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +41.0% | +132.5% | +52.6% | +77.0% |  | +75.8% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +40.7% | +125.9% | +53.6% | +71.8% |  | +73.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +44.1% | +144.9% | +33.4% | +66.5% |  | +72.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.7% | +138.2% | +33.7% | +62.4% |  | +69.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +45.3% | +141.1% | +54.6% | +70.6% |  | +77.9% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +44.1% | +128.2% | +54.4% | +62.8% |  | +72.4% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +25.8% | +97.1% | +47.5% | +47.4% |  | +54.4% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +9.3% | +69.4% | +40.7% | +32.9% |  | +38.1% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +29.2% | +109.4% | +52.3% | +51.5% |  | +60.6% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +51.7% | +156.6% | +62.2% | +71.6% |  | +85.5% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm [executed one close later] | -26.5% | -22.6% | -23.1% | -28.3% | -27.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.7% | -23.5% | -22.3% | -26.2% | -25.1% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -26.1% | -23.5% | -22.3% | -26.2% | -25.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.6% | -23.3% | -25.9% | -27.2% | -25.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.3% | -23.6% | -27.3% | -26.6% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.1% | -24.1% | -26.5% | -26.9% | -33.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -28.2% | -24.1% | -25.5% | -26.8% | -30.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.4% | -24.5% | -25.0% | -27.6% | -30.5% |
| G15.Q75.G67 | storm + trend half | -27.1% | -19.7% | -22.6% | -23.9% | -26.2% |
| G15.Q75.G67 | storm + trend out | -29.3% | -15.2% | -22.6% | -21.1% | -24.6% |
| G15.Q75.G67 | trend half | -29.0% | -26.5% | -28.2% | -24.2% | -26.2% |
| G15.Q75.G67 | none | -29.5% | -37.0% | -31.4% | -27.5% | -28.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.2% | -15.5% | -21.5% | -20.0% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.0% | -17.7% | -22.6% | -22.9% | -26.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.2% | -15.5% | -27.4% | -20.0% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.6% | -20.1% | -17.9% | -20.5% | -20.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 1x all | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x all | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V stop-sized all | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in V windows | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| Db8x4.Q75x50.Dn30 | storm | -25.6% | -23.6% | -22.9% | -26.0% | -28.6% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -27.3% | -21.6% | -23.7% | -27.4% | -27.5% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -27.9% | -19.1% | -22.9% | -23.5% | -26.2% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -31.0% | -14.6% | -22.9% | -21.1% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -29.2% | -26.1% | -28.0% | -23.8% | -26.2% |
| Db8x4.Q75x50.Dn30 | none | -28.1% | -36.8% | -31.6% | -26.6% | -28.6% |
| Db6x3.Q75x50.Dn30 | storm | -25.6% | -21.8% | -25.0% | -25.2% | -28.6% |
| Db6x3.Q75x50.Dn30 | storm [executed one close later] | -27.3% | -19.7% | -26.4% | -27.0% | -27.5% |
| Db6x3.Q75x50.Dn30 | storm + trend half | -27.7% | -17.5% | -25.0% | -22.7% | -26.2% |
| Db6x3.Q75x50.Dn30 | storm + trend out | -30.5% | -13.2% | -25.0% | -20.4% | -24.6% |
| Db6x3.Q75x50.Dn30 | trend half | -28.9% | -25.6% | -28.0% | -23.1% | -26.2% |
| Db6x3.Q75x50.Dn30 | none | -28.2% | -37.0% | -30.0% | -25.9% | -28.6% |
| Db7x3.Q75x50.Dn30 | storm | -25.3% | -23.8% | -23.6% | -25.5% | -28.6% |
| Db7x3.Q75x50.Dn30 | storm [executed one close later] | -27.2% | -21.8% | -24.6% | -26.9% | -27.5% |
| Db7x3.Q75x50.Dn30 | storm + trend half | -27.7% | -19.2% | -23.6% | -22.9% | -26.2% |
| Db7x3.Q75x50.Dn30 | storm + trend out | -30.7% | -14.6% | -23.6% | -20.5% | -24.6% |
| Db7x3.Q75x50.Dn30 | trend half | -28.9% | -26.1% | -29.0% | -23.2% | -26.2% |
| Db7x3.Q75x50.Dn30 | none | -27.9% | -36.9% | -33.0% | -26.1% | -28.6% |
| Db8x4.Q75x50.Dn25 | storm | -25.3% | -23.6% | -23.9% | -26.0% | -29.6% |
| Db8x4.Q75x50.Dn25 | storm [executed one close later] | -27.2% | -21.6% | -24.7% | -27.4% | -28.4% |
| Db8x4.Q75x50.Dn25 | storm + trend half | -27.7% | -19.1% | -23.9% | -23.5% | -26.8% |
| Db8x4.Q75x50.Dn25 | storm + trend out | -30.7% | -14.6% | -23.9% | -21.1% | -24.8% |
| Db8x4.Q75x50.Dn25 | trend half | -28.9% | -26.1% | -27.1% | -23.8% | -26.8% |
| Db8x4.Q75x50.Dn25 | none | -27.9% | -36.8% | -29.7% | -26.6% | -29.6% |
| Db8x4.Q75x50.Dn22 | storm | -25.3% | -23.4% | -24.1% | -25.9% | -25.5% |
| Db8x4.Q75x50.Dn22 | storm [executed one close later] | -27.2% | -21.5% | -25.2% | -27.3% | -24.0% |
| Db8x4.Q75x50.Dn22 | storm + trend half | -27.7% | -19.1% | -24.1% | -23.3% | -22.5% |
| Db8x4.Q75x50.Dn22 | storm + trend out | -30.7% | -14.8% | -24.1% | -20.9% | -22.5% |
| Db8x4.Q75x50.Dn22 | trend half | -28.9% | -26.1% | -27.4% | -23.6% | -22.5% |
| Db8x4.Q75x50.Dn22 | none | -27.9% | -36.6% | -30.2% | -26.4% | -25.5% |
| Db8x2.Q75x50.Dn30 | storm | -25.6% | -23.6% | -22.9% | -26.0% | -28.6% |
| Db8x2.Q75x50.Dn30 | storm [executed one close later] | -27.3% | -21.6% | -23.7% | -27.4% | -27.5% |
| Db8x2.Q75x50.Dn30 | storm + trend half | -27.9% | -19.1% | -22.9% | -23.5% | -26.2% |
| Db8x2.Q75x50.Dn30 | storm + trend out | -31.0% | -14.6% | -22.9% | -21.1% | -24.6% |
| Db8x2.Q75x50.Dn30 | trend half | -29.2% | -26.1% | -28.0% | -23.8% | -26.2% |
| Db8x2.Q75x50.Dn30 | none | -28.1% | -36.8% | -31.6% | -26.6% | -28.6% |
| Db8x4.Q100x50.U75x100.Dn30 | storm | -23.7% | -21.6% | -22.3% | -25.0% | -26.2% |
| Db8x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -25.2% | -19.6% | -22.7% | -26.5% | -25.0% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend half | -27.4% | -18.5% | -22.3% | -22.1% | -23.8% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend out | -31.7% | -15.5% | -22.3% | -19.3% | -23.3% |
| Db8x4.Q100x50.U75x100.Dn30 | trend half | -28.6% | -23.8% | -29.0% | -22.5% | -23.8% |
| Db8x4.Q100x50.U75x100.Dn30 | none | -26.3% | -31.8% | -34.9% | -25.8% | -26.2% |
| Db9x4.Q100x50.U75x100.Dn30 | storm | -23.7% | -23.3% | -21.8% | -25.2% | -26.2% |
| Db9x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -25.3% | -21.6% | -21.9% | -26.8% | -25.0% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend half | -27.4% | -19.6% | -21.8% | -22.4% | -23.8% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend out | -31.7% | -16.0% | -21.8% | -19.6% | -23.3% |
| Db9x4.Q100x50.U75x100.Dn30 | trend half | -28.6% | -25.1% | -29.0% | -22.8% | -23.8% |
| Db9x4.Q100x50.U75x100.Dn30 | none | -26.4% | -33.8% | -34.6% | -26.1% | -26.2% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 30%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | +57% | 13% | -59% | -27% | +45% | +20% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 7 | 46% | +2658% | +447% | 51% | -85% | -23% | +191% | +22% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 26% | +1281% | +173% | 38% | -99% | -21% | +136% | +73% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 40% | +1234% | +116% | 30% | -34% | -13% | +97% | +16% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 46% | +986% | +101% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 26% | +819% | +95% | 30% | -57% | -11% | +44% | +26% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 8 | 42% | +694% | +108% | 35% | -48% | -21% | +98% | +17% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 36%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +22.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +670% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | +57% | 13% | -59% | -27% | +45% | +20% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +154% | 33% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 26% | +1281% | +173% | 38% | -99% | -21% | +136% | +73% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 6 | 71% | +845% | +214% | 51% | -35% | -8% | +138% | +8% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 5 | 30% | +819% | +109% | 33% | -57% | -11% | +44% | +18% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 41%, median share of time held 61%, median round trips 3, median re-buy price vs the previous exit +72.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -10%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 8 | 64% | +4755% | +220% | 30% | -60% | -44% | +67% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 66% | +3206% | +195% | 31% | -52% | -10% | +139% | +236% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 3 | 49% | +3132% | +214% | 33% | -63% | -18% | +251% | +221% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 66% | +2351% | +205% | 35% | -69% | -23% | +233% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 40% | +2226% | +417% | 52% | -85% | +16% | +158% | +141% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 12% | +2062% | -5% | -2% | -32% | -12% | +7% | +2184% |
| ODFL | 2012-03-06 → 2024-01-31 | 11.9 | 3 | 33% | +1930% | +124% | 27% | -38% | -6% | +89% | +324% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 42% | +1771% | +220% | 40% | -64% | +49% | +115% | +485% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 31% | +1370% | +87% | 23% | -58% | -9% | +63% | +96% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 41% | +1281% | -69% | -45% | -99% | -74% | +74% | +73% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 4 | 62% | +1250% | +45% | 14% | -46% | -31% | +178% | +93% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| 6857.T | 2020-06-25 → 2026-12-31 | 6.5 | 2 | 36% | +1172% | +184% | 41% | -55% | +57% | +81% | +348% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +22% | 8% | -56% | -4% | +9% | +210% |
| APO | 2013-06-21 → 2025-11-28 | 12.4 | 4 | 39% | +1099% | +88% | 25% | -57% | -30% | +88% | +59% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 38%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 2 | 39% | +3132% | +220% | 33% | -63% | -9% | +251% | +910% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| AXON | 2014-01-14 → 2026-07-31 | 12.5 | 9 | 58% | +2821% | -1% | -0% | -60% | -44% | +67% | +37% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 51% | +2664% | -41% | -16% | -66% | -35% | +14% | +608% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 66% | +2351% | +205% | 35% | -69% | -23% | +233% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 40% | +2226% | +417% | 52% | -85% | +16% | +158% | +141% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 32% | +1885% | +119% | 26% | -38% | -6% | +89% | +324% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 22% | +1503% | +36% | 11% | -64% | -9% | +42% | +48% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 43% | +1443% | +136% | 31% | -48% | -23% | +105% | +28% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 41% | +1281% | -69% | -45% | -99% | -74% | +74% | +73% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +22% | 8% | -56% | -4% | +9% | +210% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 33% | +1112% | +141% | 35% | -57% | -11% | +90% | +26% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 6 | 35% | +832% | +188% | 47% | -48% | -13% | +61% | +20% |
| VRTX | 2012-07-02 → 2024-10-28 | 12.3 | 7 | 27% | +757% | +56% | 21% | -49% | -13% | +27% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 34%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +31.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 42% | +3999% | +126% | 22% | -59% | -27% | +69% | +34% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -36% | -12% | -66% | -17% | +13% | +230% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 4 | 61% | +2658% | +1360% | 81% | -85% | -23% | +449% | +22% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 26% | +1885% | +104% | 24% | -38% | -6% | +76% | +308% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 51% | +1303% | +329% | 55% | -58% | -16% | +113% | +27% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 44% | +1202% | +244% | 48% | -74% | -5% | +221% | +100% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| SMCI | 2014-06-11 → 2025-01-31 | 10.6 | 3 | 28% | +1159% | +215% | 45% | -85% | -6% | +158% | +121% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 3 | 70% | +1048% | +50% | 17% | -62% | -45% | +340% | +255% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +411% | 70% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 70% | +856% | +149% | 40% | -37% | -21% | +180% | +26% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 28% | +819% | +82% | 27% | -57% | -11% | +44% | +26% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 34%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +32.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 41% | +3999% | +62% | 13% | -59% | -27% | +69% | +36% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 4 | 60% | +2658% | +1248% | 78% | -85% | -23% | +407% | +31% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 26% | +1885% | +104% | 24% | -38% | -6% | +76% | +308% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 51% | +1303% | +254% | 48% | -58% | -16% | +113% | +27% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 4 | 63% | +1079% | +21% | 8% | -62% | -45% | +317% | +32% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +411% | 70% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 70% | +856% | +149% | 40% | -37% | -21% | +180% | +26% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 28% | +819% | +82% | 27% | -57% | -11% | +44% | +26% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 33%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +31.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 54% | +5296% | +359% | 38% | -66% | -15% | +151% | +86% |
| AXON | 2013-08-20 → 2025-03-05 | 11.5 | 10 | 42% | +4821% | +111% | 19% | -59% | -20% | +45% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 3 | 66% | +2658% | +1672% | 87% | -85% | -23% | +690% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 18% | +1516% | +41% | 12% | -38% | -6% | +59% | +337% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 24% | +1365% | +156% | 35% | -64% | -9% | +121% | +188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 53% | +1178% | +125% | 32% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 48% | +986% | +117% | 32% | -51% | -19% | +97% | +15% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +411% | 70% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 65% | +856% | +89% | 28% | -37% | -21% | +45% | +29% |
| 6857.T | 2020-11-19 → 2026-11-20 | 6.0 | 2 | 30% | +845% | +111% | 33% | -55% | +29% | +64% | +348% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 27% | +819% | +92% | 29% | -57% | -11% | +44% | +26% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 24, 2013: 32, 2014: 32, 2015: 44, 2016: 38, 2017: 34, 2018: 39, 2019: 40, 2020: 40, 2021: 45, 2022: 51, 2023: 30, 2024: 44, 2025: 51, 2026: 49. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 79 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 78 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 75 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| URI | 2012-12-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-04-30 | 64 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| MELI | 2017-07-31 | 2024-12-31 | 63 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| CPRT | 2017-05-31 | 2024-12-31 | 61 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-02-28 | 2021-11-30 | 58 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2015-01-30 | 2026-03-31 | 55 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NVMI.TA | 2017-12-29 | 2026-08-31 | 54 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-10-31 | 52 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-11-30 | 2024-03-29 | 51 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| KLAC | 2012-11-30 | 2023-08-31 | 46 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| PWR | 2023-04-28 | 2026-12-31 | 45 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-12-29 | 42 | 2012, 2013, 2014, 2015, 2022, 2023 |
| TEAM | 2018-09-28 | 2022-02-28 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| BX | 2014-03-31 | 2023-03-31 | 39 | 2014, 2015, 2021, 2022, 2023 |
| APO | 2014-01-31 | 2025-10-31 | 38 | 2014, 2020, 2023, 2024, 2025 |
| ISRG | 2012-12-31 | 2025-07-31 | 38 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| INCY | 2014-04-30 | 2026-12-31 | 37 | 2014, 2015, 2016, 2017, 2026 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| ULTA | 2012-11-30 | 2023-07-31 | 37 | 2012, 2013, 2016, 2017, 2022, 2023 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| STZ | 2014-09-30 | 2017-07-31 | 35 | 2014, 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 22, 2014: 24, 2015: 37, 2016: 30, 2017: 23, 2018: 31, 2019: 27, 2020: 23, 2021: 35, 2022: 33, 2023: 12, 2024: 25, 2025: 37, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-04-30 | 64 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2017-07-31 | 2024-12-31 | 63 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NVDA | 2017-07-31 | 2026-11-30 | 63 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 59 | 2012, 2013, 2014, 2015, 2016, 2020, 2025 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| MPWR | 2015-06-30 | 2022-11-30 | 50 | 2015, 2016, 2017, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| PWR | 2023-04-28 | 2026-12-31 | 45 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| CPRT | 2017-07-31 | 2020-10-30 | 40 | 2017, 2018, 2019, 2020 |
| ADBE | 2018-05-31 | 2021-07-30 | 39 | 2018, 2019, 2020, 2021 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 37 | 2014, 2015, 2016, 2017, 2026 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| SMCI | 2015-02-27 | 2025-08-29 | 35 | 2015, 2016, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-08-30 | 33 | 2016, 2017, 2018, 2019 |
| GMAB.CO | 2015-01-30 | 2021-10-29 | 33 | 2015, 2016, 2017, 2018, 2021 |
| ILMN | 2014-04-30 | 2019-09-30 | 31 | 2014, 2015, 2016, 2019 |
| SE | 2020-12-31 | 2026-05-29 | 30 | 2020, 2021, 2022, 2025, 2026 |
| FTNT | 2015-11-30 | 2023-10-31 | 30 | 2015, 2016, 2021, 2022, 2023 |
| META | 2015-09-30 | 2018-01-31 | 29 | 2015, 2016, 2017, 2018 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| CNC | 2012-11-30 | 2016-12-30 | 29 | 2012, 2013, 2015, 2016 |
| ODFL | 2012-11-30 | 2023-06-30 | 28 | 2012, 2013, 2014, 2015, 2022, 2023 |
| ULTA | 2012-11-30 | 2017-09-29 | 28 | 2012, 2013, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 27 | 2024, 2025, 2026 |
| APO | 2014-01-31 | 2025-01-31 | 25 | 2014, 2023, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 17, 2014: 18, 2015: 22, 2016: 19, 2017: 18, 2018: 20, 2019: 15, 2020: 17, 2021: 17, 2022: 17, 2023: 12, 2024: 19, 2025: 18, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2021-06-30 | 47 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-12-30 | 41 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-11-30 | 36 | 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 24 | 2014, 2016, 2017, 2018, 2019 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2021-03-31 | 23 | 2017, 2018, 2019, 2020, 2021 |
| MPWR | 2015-09-30 | 2022-11-30 | 23 | 2015, 2016, 2017, 2021, 2022 |
| ULTA | 2012-11-30 | 2017-05-31 | 22 | 2012, 2013, 2016, 2017 |
| NOW | 2018-09-28 | 2020-10-30 | 21 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| TDG | 2012-11-30 | 2020-02-28 | 20 | 2012, 2013, 2014, 2016, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 20 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| AMZN | 2016-04-29 | 2018-09-28 | 19 | 2016, 2017, 2018 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-12-31 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| TFII.TO | 2012-12-31 | 2023-04-28 | 17 | 2012, 2013, 2022, 2023 |
| URI | 2013-09-30 | 2024-08-30 | 16 | 2013, 2014, 2024 |
| APO | 2014-01-31 | 2024-05-31 | 16 | 2014, 2023, 2024 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| ODFL | 2013-01-31 | 2023-06-30 | 16 | 2013, 2022, 2023 |
| ILMN | 2014-04-30 | 2015-08-31 | 15 | 2014, 2015 |
| CNC | 2012-11-30 | 2016-07-29 | 14 | 2012, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 17, 2014: 18, 2015: 22, 2016: 19, 2017: 18, 2018: 20, 2019: 15, 2020: 17, 2021: 17, 2022: 17, 2023: 12, 2024: 19, 2025: 18, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2021-06-30 | 47 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-12-30 | 41 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-11-30 | 36 | 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 24 | 2014, 2016, 2017, 2018, 2019 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2021-03-31 | 23 | 2017, 2018, 2019, 2020, 2021 |
| MPWR | 2015-09-30 | 2022-11-30 | 23 | 2015, 2016, 2017, 2021, 2022 |
| ULTA | 2012-11-30 | 2017-05-31 | 22 | 2012, 2013, 2016, 2017 |
| NOW | 2018-09-28 | 2020-10-30 | 21 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| TDG | 2012-11-30 | 2020-02-28 | 20 | 2012, 2013, 2014, 2016, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 20 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| AMZN | 2016-04-29 | 2018-09-28 | 19 | 2016, 2017, 2018 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-12-31 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| TFII.TO | 2012-12-31 | 2023-04-28 | 17 | 2012, 2013, 2022, 2023 |
| URI | 2013-09-30 | 2024-08-30 | 16 | 2013, 2014, 2024 |
| APO | 2014-01-31 | 2024-05-31 | 16 | 2014, 2023, 2024 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| ODFL | 2013-01-31 | 2023-06-30 | 16 | 2013, 2022, 2023 |
| ILMN | 2014-04-30 | 2015-08-31 | 15 | 2014, 2015 |
| CNC | 2012-11-30 | 2016-07-29 | 14 | 2012, 2015, 2016 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 20, 2015: 18, 2016: 18, 2017: 20, 2018: 21, 2019: 18, 2020: 17, 2021: 19, 2022: 24, 2023: 20, 2024: 19, 2025: 17, 2026: 14. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-09-30 | 51 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-12-31 | 49 | 2017, 2018, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-03-31 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 41 | 2014, 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2020-09-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2013-07-31 | 2025-06-30 | 31 | 2013, 2014, 2015, 2019, 2020, 2024, 2025 |
| AVGO | 2014-11-28 | 2017-10-31 | 29 | 2014, 2015, 2016, 2017 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| PANW | 2015-07-31 | 2023-12-29 | 26 | 2015, 2016, 2022, 2023 |
| URI | 2012-12-31 | 2024-05-31 | 25 | 2012, 2013, 2014, 2023, 2024 |
| 6857.T | 2020-02-28 | 2026-12-31 | 24 | 2020, 2021, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2021-10-29 | 22 | 2018, 2019, 2020, 2021 |
| FTAI | 2024-01-31 | 2026-02-27 | 22 | 2024, 2025, 2026 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 21 | 2014, 2016, 2017, 2018, 2019 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2019-04-30 | 2023-05-31 | 20 | 2019, 2020, 2021, 2022, 2023 |
| GILD | 2013-03-29 | 2014-10-31 | 20 | 2013, 2014 |
| CRDO | 2025-02-28 | 2026-10-30 | 20 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| ULTA | 2012-11-30 | 2023-04-28 | 19 | 2012, 2013, 2016, 2017, 2022, 2023 |
| REGN | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 16 | 2020, 2021, 2022, 2025 |
| VRT | 2024-04-30 | 2025-10-31 | 16 | 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| INSM | 2025-02-28 | 2026-12-31 | 16 | 2025, 2026 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2021-10-29 | 15 | 2018, 2019, 2021 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 14 | 2013, 2022, 2023 |
| NOVO-B.CO | 2023-04-28 | 2024-07-31 | 14 | 2023, 2024 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| SMCI | 2015-02-27 | 2024-09-30 | 13 | 2015, 2016, 2024 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |
| ZS | 2020-10-30 | 2022-04-29 | 13 | 2020, 2021, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 16 | 9 / 7 | 42% | 7.1% | 56% | +13.5% | +11.1% | 7 | 8 | 5 | 1 | 85 |
| 2020-02-19 | 27 | 21 / 6 | 37% | 7.3% | 63% | +20.5% | +22.4% | 10 | 17 | 9 | 7 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.7% | +20.6% | 13 | 14 | 11 | 7 | 42 |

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
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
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
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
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
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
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
| NVDA | 2016 | 2014-11-28 | 2014-11-28 | +47558% |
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
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2015-04-30 | 2015-04-30 | +2597% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-09-30 | 2015-09-30 | +8021% |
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
| CVNA | 2024 | 2018-11-30 | – |  |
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

- FMP symbols requested: 640; with income statements: 639; with ≥ 40 quarters (10y): 572; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 639; median quarters per ticker: 120; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
