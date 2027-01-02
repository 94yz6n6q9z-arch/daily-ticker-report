# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:12 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 701 tickers with prices · 721 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7315 | +0.5% | +1.9% | +4.1% | +8.7% | 52% | +22.0% | +1.3% |
| 2 | 7547 | +0.3% | +0.8% | +1.8% | +4.5% | 53% | +17.8% | -2.9% |
| 3 | 7596 | +0.3% | +0.7% | +1.4% | +3.0% | 51% | +16.4% | -4.4% |
| 4 | 7671 | +0.3% | +0.9% | +1.8% | +4.2% | 52% | +17.6% | -3.2% |
| 5 | 7613 | +0.6% | +1.7% | +2.8% | +5.9% | 55% | +19.2% | -1.5% |
| 6 | 7536 | +0.6% | +1.7% | +3.6% | +7.5% | 56% | +20.8% | +0.0% |
| 7 | 7578 | +0.6% | +1.8% | +3.9% | +9.0% | 58% | +22.3% | +1.5% |
| 8 | 7496 | +0.8% | +2.4% | +4.7% | +8.7% | 55% | +21.9% | +1.2% |
| 9 | 7419 | +0.7% | +2.0% | +4.7% | +10.2% | 58% | +23.6% | +2.8% |
| 10 | 7221 | +1.0% | +3.1% | +6.5% | +13.1% | 58% | +26.6% | +5.8% |

Top decile minus bottom decile, 12M excess return: **+4.4 pp**; rank correlation of decile vs 12M excess: **0.68**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 69401 | 14.2% | 3.4% | 4.1% |
| Score decile 10 | 6669 | 22.5% | 6.2% | 7.1% |
| Score decile 1 | 6775 | 16.1% | 4.8% | 4.9% |
| Score top quintile ∩ buy state | 5532 | 20.2% | 5.5% | 5.8% |
| Score top decile ∩ buy state | 2895 | 21.3% | 6.7% | 7.0% |
| Financials lane top decile ∩ buy state | 444 | 11.9% | 0.9% | 3.6% |
| Current gates proxy | 8782 | 18.0% | 5.3% | 8.3% |
| Inflection (buy state + accelerating growth) | 9948 | 16.9% | 4.6% | 4.7% |
| Score top quintile ∩ buy state OR Inflection | 12281 | 16.8% | 4.2% | 4.6% |
| Buy state, any score (all tickers) | 29676 | 13.7% | 3.4% | 4.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.1% / 63% (n=3511)
- 2020–22: +3.0% / 48% (n=1498)
- 2023–26: +16.0% / 55% (n=1660)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 34265 | +0.7% / +0.3% | 52% | +1.9% / +0.9% | 53% | +8.1% / +2.6% | 54% | +0.1% | +1.2% |
| Caution | 19344 | +0.4% / +0.2% | 51% | +1.0% / +0.3% | 51% | +4.5% / +0.5% | 51% | -0.0% | -1.5% |
| Ignition | 8 | +3.5% / -1.2% | 50% | +19.4% / +0.8% | 50% | +36.2% / +8.9% | 62% | +3.1% | +31.5% |
| Pullback-buy | 156 | +0.6% / -0.4% | 49% | +0.8% / -0.1% | 50% | +7.3% / +1.3% | 53% | +0.3% | +1.1% |
| Breakout | 3848 | +0.3% / +0.0% | 50% | +1.2% / +0.2% | 51% | +7.5% / +2.1% | 53% | -0.1% | +2.2% |
| Confirmed trend | 27962 | +0.5% / +0.1% | 51% | +1.4% / +0.4% | 51% | +7.2% / +2.2% | 54% | +0.1% | +1.8% |
| Base | 30422 | +0.2% / +0.0% | 50% | +0.8% / +0.3% | 51% | +3.1% / +0.4% | 51% | -0.2% | -2.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3670 | +1.0% | +3.1% | +13.5% | 60% |
| Caution | 2299 | +0.7% | +2.5% | +11.1% | 56% |
| Pullback-buy | 35 | +3.9% | +3.9% | +13.2% | 73% |
| Breakout | 720 | +0.7% | +1.1% | +10.8% | 53% |
| Confirmed trend | 5088 | +0.9% | +2.7% | +12.2% | 58% |
| Base | 2870 | +0.8% | +2.0% | +9.1% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +15.3% | +25.1% | 0.68 | -37.0% | 54% | 3 |
| Financials lane: top quintile ∩ Buy state | +15.1% | +17.8% | 0.88 | -24.4% | 59% | 5 |
| Score top decile | +25.6% | +19.6% | 1.27 | -33.6% | 68% | 40 |
| Score top quintile ∩ Buy state | +25.0% | +19.5% | 1.25 | -29.8% | 66% | 32 |
| Score top decile ∩ Buy state | +27.4% | +20.8% | 1.28 | -26.7% | 68% | 17 |
| Score top decile ∩ Confirmed trend | +29.1% | +21.5% | 1.31 | -26.2% | 68% | 15 |
| Buy state only (all tickers) | +19.1% | +14.4% | 1.30 | -19.9% | 69% | 177 |
| Inflection (buy state + accelerating growth) | +22.6% | +16.9% | 1.30 | -25.6% | 64% | 59 |
| Score top quintile ∩ Buy state OR Inflection | +22.3% | +16.5% | 1.31 | -24.6% | 64% | 72 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.6% | +18.6% | 1.41 | -20.9% | 68% | 55 |
| 12-1 momentum top decile (all) | +28.5% | +20.1% | 1.36 | -24.3% | 71% | 64 |
| Scored universe (equal weight) | +20.1% | +15.1% | 1.29 | -24.4% | 70% | 414 |
| All tickers (equal weight) | +18.3% | +14.8% | 1.21 | -24.9% | 71% | 641 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +26.2% | +20.6% | 1.24 | -27.8% | 64% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +27.3% | +21.2% | 1.25 | -28.9% | 64% | 15 |
| Score top decile + NDX storm-warning regime | +24.9% | +18.4% | 1.31 | -20.3% | 64% | 40 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.3% | +16.2% | 1.33 | -18.6% | 61% | 59 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.5% | +13.6% | 1.38 | -18.2% | 67% | 414 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.9% | +20.6% | 1.27 | -25.1% | 64% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +28.0% | +21.2% | 1.28 | -26.2% | 64% | 15 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.5% | +18.4% | 1.34 | -19.9% | 64% | 40 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.3% | +16.3% | 1.33 | -20.5% | 61% | 59 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.5% | +13.9% | 1.36 | -22.8% | 67% | 414 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **969** across 501 tickers (730 episodes in names with fundamentals). Median gain 183%, median length 622 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 969 | 93% | **79%** | 46% | 47% |
| Technical buy state (any) | with fundamentals | 730 | 95% | **81%** | 47% | 48% |
| Score top quintile | with fundamentals | 730 | 54% | **44%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 730 | 48% | **35%** | 20% | 35% |
| Current gates proxy | with fundamentals | 730 | 49% | **32%** | 23% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 730 | 83% | **62%** | 34% | 40% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 730 | 86% | **65%** | 37% | 43% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=936): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 49 | 41% | 78% | 78% | 92% |
| 2013 | 17 | 76% | 82% | 88% | 100% |
| 2014 | 10 | 40% | 60% | 70% | 100% |
| 2015 | 14 | 64% | 93% | 93% | 100% |
| 2016 | 53 | 45% | 77% | 79% | 92% |
| 2017 | 20 | 60% | 75% | 80% | 90% |
| 2018 | 21 | 71% | 100% | 100% | 100% |
| 2019 | 35 | 66% | 71% | 83% | 89% |
| 2020 | 245 | 17% | 52% | 54% | 75% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 76 | 53% | 62% | 68% | 75% |
| 2023 | 59 | 39% | 75% | 76% | 88% |
| 2024 | 41 | 44% | 63% | 73% | 83% |
| 2025 | 70 | 17% | 49% | 51% | 79% |
| 2026 | 14 | 0% | 0% | 0% | 0% |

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
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.7% | -40.0% | 2026-11-23 | 1.21 | 1147 | 39% | +8.4% | -2.3% | 7% | 0% | 57 / 97 | 20.3 | 33 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -38.7% | 2026-11-23 | 1.21 | 1147 | 39% | +8.4% | -2.3% | 7% | 0% | 57 / 97 | 20.3 | 33 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -35.6% | 2026-11-23 | 1.24 | 1003 | 40% | +9.1% | -1.9% | 8% | 0% | 76 / 106 | 19.4 | 33 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.2% | -34.8% | 2026-11-20 | 1.28 | 681 | 47% | +13.8% | -1.2% | 12% | 1% | 108 / 148 | 18.5 | 33 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.5% | -32.4% | 2026-11-20 | 1.30 | 681 | 47% | +13.8% | -1.2% | 12% | 1% | 108 / 148 | 18.5 | 33 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -29.4% | 2025-04-07 | 1.20 | 605 | 46% | +11.8% | -1.8% | 11% | 0% | 108 / 149 | 16.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.2% | -32.0% | 2026-11-20 | 1.27 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.6% | -29.4% | 2026-11-20 | 1.31 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.8% | -29.1% | 2025-04-07 | 1.31 | 560 | 50% | +17.4% | -0.0% | 14% | 1% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -28.5% | 2026-12-16 | 1.22 | 523 | 48% | +14.5% | -0.6% | 12% | 1% | 125 / 172 | 16.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +28.3% | -27.3% | 2025-04-07 | 1.33 | 682 | 49% | +16.2% | -0.2% | 13% | 1% | 135 / 183 | 22.8 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +28.2% | -27.3% | 2025-04-07 | 1.33 | 692 | 49% | +16.2% | -0.2% | 13% | 1% | 135 / 183 | 23.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +26.8% | -27.2% | 2023-05-04 | 1.29 | 537 | 53% | +33.7% | +2.6% | 19% | 4% | 201 / 349 | 34.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +27.7% | -29.6% | 2023-02-22 | 1.29 | 511 | 51% | +28.7% | +0.9% | 18% | 4% | 170 / 303 | 28.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +29.9% | -33.8% | 2026-11-20 | 1.29 | 556 | 53% | +20.2% | +1.8% | 15% | 2% | 150 / 212 | 21.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +29.0% | -32.0% | 2026-11-20 | 1.28 | 562 | 52% | +19.8% | +1.6% | 15% | 3% | 148 / 206 | 21.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +29.5% | -32.0% | 2026-11-20 | 1.30 | 572 | 51% | +21.1% | +0.8% | 15% | 2% | 144 / 205 | 21.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.5% | -28.1% | 2018-12-24 | 1.29 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.1% | -32.5% | 2019-03-04 | 1.19 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -31.1% | 2022-06-13 | 1.31 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.9% | -36.9% | 2022-06-13 | 1.30 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +24.2% | -29.1% | 2026-11-20 | 1.19 | 579 | 52% | +11.5% | +1.3% | 10% | 1% | 99 / 151 | 15.9 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +27.6% | -27.9% | 2026-11-20 | 1.28 | 573 | 50% | +14.4% | -0.1% | 13% | 2% | 121 / 171 | 17.9 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +27.9% | -30.5% | 2026-11-20 | 1.23 | 469 | 47% | +15.6% | -1.6% | 13% | 1% | 118 / 171 | 14.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.7% | -28.1% | 2026-11-20 | 1.27 | 537 | 50% | +16.2% | +0.0% | 13% | 1% | 132 / 182 | 17.8 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +30.6% | -27.1% | 2025-04-07 | 1.37 | 500 | 50% | +18.3% | +0.1% | 15% | 1% | 132 / 183 | 16.8 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +29.9% | -28.8% | 2023-02-22 | 1.34 | 450 | 50% | +18.4% | -0.1% | 15% | 1% | 132 / 183 | 15.1 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +27.4% | -28.6% | 2026-11-25 | 1.26 | 433 | 50% | +17.1% | +0.1% | 13% | 1% | 132 / 181 | 14.3 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.2% | -28.9% | 2026-11-20 | 1.49 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.7% | -29.1% | 2025-04-07 | 1.51 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +23.8% | -26.3% | 2021-05-12 | 1.21 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.7% | -27.4% | 2026-11-20 | 1.25 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +24.0% | -28.7% | 2022-08-26 | 1.21 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +25.7% | -25.5% | 2026-11-05 | 1.28 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.4% | -30.7% | 2023-02-22 | 1.38 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.6% | -29.5% | 2023-02-21 | 1.29 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.3% | -29.4% | 2026-11-20 | 1.30 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +28.9% | -29.4% | 2026-11-20 | 1.29 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +30.5% | -29.4% | 2026-11-20 | 1.34 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +33.5% | -29.4% | 2026-11-20 | 1.38 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +32.1% | -29.4% | 2026-11-20 | 1.37 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +35.1% | -29.4% | 2026-11-20 | 1.41 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +34.6% | -29.9% | 2020-04-03 | 1.40 | 640 | 50% | +16.6% | -0.2% | 13% | 1% | 125 / 170 | 19.5 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +30.9% | -29.4% | 2026-11-20 | 1.34 | 649 | 51% | +16.8% | +0.3% | 13% | 1% | 114 / 163 | 19.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +33.8% | -29.4% | 2026-11-20 | 1.40 | 649 | 51% | +16.8% | +0.3% | 13% | 1% | 114 / 163 | 19.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +34.9% | -29.4% | 2026-11-20 | 1.41 | 649 | 51% | +16.8% | +0.3% | 13% | 1% | 114 / 163 | 19.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +34.8% | -30.2% | 2020-04-03 | 1.41 | 649 | 51% | +16.8% | +0.3% | 13% | 1% | 114 / 163 | 19.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.6% | -29.4% | 2026-11-20 | 1.28 | 575 | 48% | +17.0% | -0.6% | 14% | 2% | 133 / 182 | 18.8 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.9% | -29.4% | 2026-11-20 | 1.40 | 575 | 48% | +17.0% | -0.6% | 14% | 2% | 133 / 182 | 18.8 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.9% | -29.4% | 2026-11-20 | 1.43 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.2% | -30.7% | 2023-02-22 | 1.26 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.9% | -30.7% | 2023-02-22 | 1.31 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.3% | -30.7% | 2023-02-22 | 1.29 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.2% | -30.7% | 2023-02-22 | 1.26 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.7% | -30.7% | 2023-02-22 | 1.30 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.7% | -29.4% | 2026-11-20 | 1.29 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.0% | -29.4% | 2026-11-20 | 1.41 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.7% | -29.4% | 2026-11-20 | 1.45 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.9% | -29.4% | 2026-11-20 | 1.42 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +37.0% | -29.4% | 2026-11-20 | 1.41 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.6% | -29.4% | 2026-11-20 | 1.45 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.3% | -29.4% | 2026-11-20 | 1.33 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +35.5% | -29.4% | 2026-11-20 | 1.39 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +37.1% | -29.4% | 2026-11-20 | 1.42 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -29.4% | 2026-11-20 | 1.44 | 560 | 50% | +17.3% | -0.1% | 14% | 2% | 132 / 181 | 18.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +40.7% | -28.9% | 2026-11-20 | 1.60 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.3% | -28.9% | 2026-11-20 | 1.61 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +43.0% | -29.1% | 2025-04-07 | 1.60 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +40.7% | -29.9% | 2026-11-20 | 1.58 | 738 | 52% | +22.1% | +1.3% | 16% | 1% | 134 / 179 | 24.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.3% | -29.9% | 2026-11-20 | 1.60 | 738 | 52% | +22.1% | +1.3% | 16% | 1% | 134 / 179 | 24.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +40.5% | -34.4% | 2026-11-20 | 1.56 | 715 | 51% | +22.2% | +1.3% | 16% | 1% | 145 / 188 | 24.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.1% | -34.4% | 2026-11-20 | 1.58 | 715 | 51% | +22.2% | +1.3% | 16% | 1% | 145 / 188 | 24.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +39.0% | -34.6% | 2026-11-20 | 1.52 | 747 | 50% | +21.6% | +0.1% | 16% | 1% | 137 / 185 | 25.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.6% | -34.6% | 2026-11-20 | 1.54 | 747 | 50% | +21.6% | +0.1% | 16% | 1% | 137 / 185 | 25.2 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +37.9% | -28.9% | 2026-11-20 | 1.52 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +38.0% | -29.1% | 2025-04-07 | 1.53 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +40.9% | -28.9% | 2026-11-20 | 1.57 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +40.8% | -29.1% | 2025-04-07 | 1.57 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +42.2% | -28.9% | 2026-11-20 | 1.60 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +42.2% | -29.1% | 2025-04-07 | 1.60 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.7% | -28.9% | 2026-11-20 | 1.61 | 747 | 52% | +20.2% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.9% | -29.1% | 2025-04-07 | 1.61 | 747 | 51% | +19.9% | +1.1% | 15% | 1% | 129 / 173 | 23.6 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.6% | -33.7% | 2026-11-20 | 1.29 | 640 | 50% | +17.5% | -0.2% | 13% | 2% | 137 / 183 | 21.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.4% | -30.2% | 2026-11-20 | 1.30 | 640 | 50% | +17.5% | -0.2% | 13% | 2% | 137 / 183 | 21.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -31.0% | 2026-12-16 | 1.28 | 647 | 49% | +15.0% | -0.6% | 12% | 0% | 125 / 169 | 20.0 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +31.8% | -36.8% | 2022-06-13 | 1.27 | 640 | 50% | +17.5% | -0.2% | 13% | 2% | 137 / 183 | 21.4 | 33 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.7% | -30.2% | 2026-11-20 | 1.43 | 640 | 50% | +17.5% | -0.2% | 13% | 2% | 137 / 183 | 21.4 | 33 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -38.7% | 2026-11-23 | 1.12 | 531 | 48% | +13.7% | -0.9% | 11% | 1% | 121 / 165 | 16.1 | 33 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.4% | -36.7% | 2026-11-23 | 1.13 | 531 | 48% | +13.7% | -0.9% | 11% | 1% | 121 / 165 | 16.1 | 33 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -34.5% | 2026-11-06 | 1.16 | 498 | 49% | +13.6% | -0.3% | 11% | 1% | 118 / 164 | 14.9 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.4% | -31.7% | 2025-04-07 | 1.30 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.2% | -29.8% | 2025-04-07 | 1.31 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -30.2% | 2025-04-07 | 1.25 | 572 | 50% | +18.7% | +0.2% | 13% | 1% | 150 / 189 | 19.7 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.8% | -28.4% | 2018-12-24 | 1.28 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.1% | -31.5% | 2019-02-13 | 1.17 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.8% | -29.5% | 2018-12-24 | 1.28 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.1% | -34.4% | 2022-06-13 | 1.26 | 561 | 52% | +20.8% | +0.7% | 14% | 1% | 153 / 205 | 21.0 | 33 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +26.0% | -39.1% | 2026-11-23 | 1.09 | 887 | 37% | +7.1% | -2.9% | 6% | 0% | 56 / 94 | 15.2 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.5% | -37.7% | 2026-11-23 | 1.09 | 887 | 37% | +7.1% | -2.9% | 6% | 0% | 56 / 94 | 15.2 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -35.7% | 2026-11-25 | 1.09 | 777 | 39% | +7.4% | -2.5% | 6% | 0% | 75 / 102 | 14.4 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.6% | -37.4% | 2020-03-12 | 1.12 | 513 | 43% | +11.6% | -2.6% | 11% | 0% | 100 / 143 | 13.4 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -37.4% | 2020-03-12 | 1.14 | 513 | 43% | +11.6% | -2.6% | 11% | 0% | 100 / 143 | 13.4 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -36.2% | 2020-04-09 | 1.01 | 453 | 42% | +9.9% | -3.3% | 10% | 0% | 99 / 143 | 11.8 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -36.3% | 2020-03-12 | 1.11 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -36.3% | 2020-03-12 | 1.15 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.4% | -33.0% | 2020-03-12 | 1.15 | 428 | 48% | +14.1% | -1.5% | 12% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -31.9% | 2025-04-07 | 1.05 | 396 | 45% | +11.6% | -2.5% | 11% | 0% | 111 / 160 | 11.6 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -32.9% | 2020-03-12 | 1.11 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.0% | -38.9% | 2020-03-05 | 1.01 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.4% | -37.3% | 2020-03-20 | 1.12 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.2% | -44.9% | 2020-03-20 | 1.11 | 428 | 48% | +14.1% | -1.0% | 13% | 1% | 120 / 172 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.2% | -30.6% | 2025-04-07 | 1.36 | 602 | 50% | +18.6% | -0.4% | 14% | 1% | 117 / 163 | 18.0 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.7% | -30.9% | 2025-04-07 | 1.37 | 602 | 49% | +18.2% | -0.7% | 14% | 1% | 117 / 163 | 18.0 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.6% | -30.8% | 2023-10-27 | 1.47 | 602 | 50% | +18.6% | -0.4% | 14% | 1% | 117 / 163 | 18.0 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.0% | -32.6% | 2023-10-27 | 1.46 | 602 | 49% | +18.2% | -0.7% | 14% | 1% | 117 / 163 | 18.0 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.0% | -32.1% | 2025-04-07 | 1.18 | 511 | 49% | +14.8% | -0.7% | 13% | 1% | 135 / 178 | 16.6 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -30.3% | 2025-04-07 | 1.19 | 511 | 49% | +14.8% | -0.7% | 13% | 1% | 135 / 178 | 16.6 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -31.8% | 2025-04-08 | 1.15 | 518 | 47% | +12.1% | -1.2% | 11% | 0% | 119 / 162 | 15.4 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.4% | -36.0% | 2020-04-09 | 1.08 | 397 | 48% | +12.5% | -1.0% | 10% | 1% | 126 / 163 | 11.9 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.7% | -35.4% | 2020-04-09 | 1.08 | 397 | 48% | +12.5% | -1.0% | 10% | 1% | 126 / 163 | 11.9 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -37.0% | 2016-05-13 | 1.05 | 373 | 49% | +11.5% | -0.5% | 10% | 1% | 125 / 159 | 10.9 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +30.5% | -31.6% | 2025-04-07 | 1.21 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.4% | -29.1% | 2025-04-07 | 1.22 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -30.6% | 2025-04-07 | 1.18 | 449 | 50% | +16.5% | +0.2% | 14% | 1% | 151 / 188 | 15.4 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -27.1% | 2018-12-24 | 1.18 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -31.9% | 2019-03-06 | 1.07 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.1% | -28.2% | 2018-12-24 | 1.18 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.1% | -34.1% | 2020-03-18 | 1.18 | 444 | 51% | +19.1% | +0.6% | 15% | 1% | 153 / 206 | 16.7 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +28.9% | -39.1% | 2026-11-25 | 1.17 | 876 | 36% | +7.6% | -2.9% | 7% | 0% | 56 / 94 | 15.0 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +28.0% | -37.5% | 2026-11-25 | 1.17 | 876 | 36% | +7.6% | -2.9% | 7% | 0% | 56 / 94 | 15.0 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -35.3% | 2026-11-25 | 1.19 | 762 | 38% | +8.0% | -2.4% | 7% | 0% | 74 / 102 | 14.2 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.1% | -33.0% | 2020-03-12 | 1.18 | 510 | 43% | +12.5% | -2.6% | 12% | 0% | 99 / 142 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.9% | -32.5% | 2020-03-12 | 1.21 | 510 | 43% | +12.5% | -2.6% | 12% | 0% | 99 / 142 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -33.7% | 2020-04-09 | 1.09 | 451 | 42% | +10.8% | -3.3% | 11% | 0% | 99 / 142 | 11.7 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.6% | -34.6% | 2020-03-12 | 1.22 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.1% | -34.1% | 2020-03-12 | 1.25 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.7% | -31.8% | 2020-03-12 | 1.24 | 423 | 49% | +16.7% | -0.3% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -32.5% | 2020-04-09 | 1.13 | 390 | 46% | +12.8% | -1.9% | 12% | 1% | 118 / 161 | 11.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.5% | -30.8% | 2020-03-12 | 1.22 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.7% | -40.1% | 2020-05-28 | 1.11 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -35.3% | 2020-03-20 | 1.21 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.7% | -42.7% | 2020-03-20 | 1.21 | 423 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 173 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.4% | -28.9% | 2025-04-07 | 1.46 | 609 | 51% | +20.5% | +0.7% | 14% | 0% | 119 / 165 | 18.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.5% | -30.4% | 2025-04-07 | 1.46 | 609 | 51% | +20.1% | +0.8% | 15% | 0% | 119 / 165 | 18.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.6% | -28.9% | 2025-04-07 | 1.57 | 609 | 51% | +20.5% | +0.7% | 14% | 0% | 119 / 165 | 18.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.8% | -30.4% | 2023-10-27 | 1.55 | 609 | 51% | +20.1% | +0.8% | 15% | 0% | 119 / 165 | 18.4 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.4% | -31.5% | 2025-04-07 | 1.25 | 495 | 50% | +16.2% | -0.3% | 13% | 1% | 135 / 178 | 16.1 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.4% | -29.4% | 2025-04-07 | 1.27 | 495 | 50% | +16.2% | -0.3% | 13% | 1% | 135 / 178 | 16.1 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -31.2% | 2025-04-08 | 1.21 | 500 | 48% | +13.3% | -1.2% | 11% | 0% | 120 / 163 | 14.9 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.1% | -34.3% | 2026-11-23 | 1.09 | 401 | 47% | +12.5% | -1.5% | 10% | 1% | 119 / 160 | 11.8 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.5% | -32.0% | 2020-04-09 | 1.11 | 401 | 47% | +12.5% | -1.5% | 10% | 1% | 119 / 160 | 11.8 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -31.3% | 2026-12-21 | 1.10 | 375 | 49% | +12.0% | -0.5% | 10% | 1% | 124 / 158 | 10.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +32.6% | -31.3% | 2025-04-07 | 1.26 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +31.3% | -29.0% | 2025-04-07 | 1.28 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -30.8% | 2025-04-07 | 1.22 | 435 | 50% | +17.1% | +0.4% | 13% | 1% | 151 / 185 | 14.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.8% | -27.3% | 2018-12-24 | 1.24 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.0% | -32.6% | 2019-03-06 | 1.13 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +28.8% | -28.4% | 2018-12-24 | 1.24 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +33.0% | -32.1% | 2020-03-16 | 1.23 | 430 | 51% | +20.5% | +0.5% | 14% | 1% | 153 / 203 | 15.9 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.8% | -42.8% | 2026-11-25 | 1.09 | 859 | 36% | +7.2% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.3% | -41.2% | 2026-11-25 | 1.09 | 859 | 36% | +7.2% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -38.6% | 2026-11-25 | 1.07 | 751 | 38% | +7.5% | -2.6% | 7% | 0% | 74 / 101 | 13.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.5% | -42.1% | 2020-03-12 | 1.09 | 501 | 43% | +11.5% | -2.8% | 12% | 0% | 102 / 143 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -42.5% | 2020-03-12 | 1.10 | 501 | 43% | +11.5% | -2.8% | 12% | 0% | 102 / 143 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -42.2% | 2020-04-09 | 0.99 | 442 | 42% | +9.6% | -3.4% | 10% | 0% | 100 / 141 | 11.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -42.7% | 2020-03-12 | 1.07 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -43.2% | 2020-03-12 | 1.10 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.3% | -38.2% | 2020-03-12 | 1.11 | 419 | 49% | +14.0% | -0.8% | 12% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -39.1% | 2020-04-09 | 1.02 | 388 | 45% | +11.2% | -2.2% | 11% | 0% | 116 / 158 | 11.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -40.1% | 2020-03-12 | 1.05 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.7% | -47.2% | 2020-03-05 | 0.93 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -44.1% | 2020-03-20 | 1.07 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.7% | -50.8% | 2020-03-20 | 1.08 | 419 | 49% | +14.0% | -0.5% | 13% | 1% | 125 / 171 | 13.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.1% | -29.3% | 2025-04-07 | 1.34 | 587 | 50% | +18.6% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.7% | -29.6% | 2025-04-07 | 1.35 | 587 | 50% | +18.1% | -0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.7% | -29.7% | 2023-10-27 | 1.45 | 587 | 50% | +18.6% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.3% | -31.1% | 2023-10-27 | 1.44 | 587 | 50% | +18.1% | -0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.9% | -32.1% | 2026-11-20 | 1.15 | 495 | 49% | +14.5% | -0.7% | 13% | 1% | 133 / 175 | 15.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.9% | -32.0% | 2020-03-12 | 1.16 | 495 | 49% | +14.5% | -0.7% | 13% | 1% | 133 / 175 | 15.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -32.4% | 2025-04-08 | 1.10 | 505 | 47% | +11.4% | -1.8% | 11% | 0% | 118 / 158 | 14.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -39.7% | 2026-12-14 | 1.03 | 385 | 48% | +12.0% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -37.5% | 2020-04-09 | 1.02 | 385 | 48% | +12.0% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -36.6% | 2016-05-13 | 0.97 | 363 | 49% | +10.6% | -0.5% | 10% | 1% | 119 / 154 | 10.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.8% | -31.5% | 2025-04-07 | 1.16 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -28.9% | 2025-04-07 | 1.16 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -30.4% | 2025-04-07 | 1.13 | 434 | 50% | +15.1% | +0.0% | 13% | 1% | 150 / 181 | 14.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.1% | -27.5% | 2018-12-24 | 1.12 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.3% | -32.7% | 2019-03-06 | 1.00 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.3% | -28.5% | 2018-12-24 | 1.13 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.6% | -35.1% | 2020-03-18 | 1.14 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.3% | -41.0% | 2026-11-25 | 1.10 | 856 | 36% | +7.3% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.8% | -39.7% | 2026-11-25 | 1.10 | 856 | 36% | +7.3% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.6% | 2026-11-25 | 1.08 | 750 | 38% | +7.5% | -2.6% | 7% | 0% | 74 / 101 | 13.8 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.7% | -42.1% | 2020-03-12 | 1.09 | 498 | 43% | +11.6% | -2.8% | 12% | 0% | 102 / 143 | 13.0 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -42.5% | 2020-03-12 | 1.10 | 498 | 43% | +11.6% | -2.8% | 12% | 0% | 102 / 143 | 13.0 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -42.2% | 2020-04-09 | 0.99 | 441 | 42% | +9.6% | -3.4% | 10% | 0% | 100 / 142 | 11.4 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -42.7% | 2020-03-12 | 1.07 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -43.2% | 2020-03-12 | 1.10 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -38.2% | 2020-03-12 | 1.11 | 417 | 49% | +14.1% | -0.8% | 12% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -39.1% | 2020-04-09 | 1.02 | 387 | 45% | +11.2% | -2.2% | 11% | 0% | 117 / 158 | 11.2 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -40.1% | 2020-03-12 | 1.05 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.9% | -47.2% | 2020-03-05 | 0.94 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.8% | -44.1% | 2020-03-20 | 1.07 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.9% | -50.8% | 2020-03-20 | 1.08 | 417 | 49% | +14.1% | -0.5% | 13% | 1% | 125 / 172 | 13.1 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.3% | -29.3% | 2025-04-07 | 1.34 | 585 | 50% | +18.7% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.9% | -29.6% | 2025-04-07 | 1.35 | 585 | 50% | +18.2% | -0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.9% | -29.7% | 2023-10-27 | 1.45 | 585 | 50% | +18.7% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.4% | -31.1% | 2023-10-27 | 1.44 | 585 | 50% | +18.2% | -0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -31.6% | 2020-03-12 | 1.16 | 494 | 49% | +14.6% | -0.7% | 13% | 1% | 134 / 175 | 15.8 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.1% | -32.0% | 2020-03-12 | 1.17 | 494 | 49% | +14.6% | -0.7% | 13% | 1% | 134 / 175 | 15.8 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.4% | 2025-04-08 | 1.11 | 503 | 47% | +11.5% | -1.7% | 11% | 0% | 119 / 158 | 14.5 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.6% | -37.5% | 2020-04-09 | 1.05 | 385 | 48% | +12.0% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.6% | -37.5% | 2020-04-09 | 1.05 | 385 | 48% | +12.0% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -36.6% | 2016-05-13 | 0.98 | 364 | 48% | +10.5% | -0.6% | 10% | 1% | 118 / 154 | 10.3 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +30.1% | -31.5% | 2025-04-07 | 1.17 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -28.9% | 2025-04-07 | 1.17 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -30.4% | 2025-04-07 | 1.14 | 433 | 50% | +15.1% | +0.0% | 13% | 1% | 151 / 182 | 14.4 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.5% | 2018-12-24 | 1.12 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -32.7% | 2019-03-06 | 1.01 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.5% | -28.5% | 2018-12-24 | 1.13 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.8% | -35.1% | 2020-03-18 | 1.14 | 427 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | drift | storm | +27.3% | -41.0% | 2026-11-25 | 1.10 | 856 | 36% | +7.3% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.8% | -39.7% | 2026-11-25 | 1.10 | 856 | 36% | +7.3% | -3.0% | 7% | 0% | 54 / 93 | 14.6 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.6% | 2026-11-25 | 1.08 | 750 | 38% | +7.5% | -2.6% | 7% | 0% | 74 / 101 | 13.8 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.7% | -42.1% | 2020-03-12 | 1.09 | 498 | 43% | +11.6% | -2.7% | 12% | 0% | 102 / 143 | 13.0 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -42.5% | 2020-03-12 | 1.10 | 498 | 43% | +11.6% | -2.7% | 12% | 0% | 102 / 143 | 13.0 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -42.2% | 2020-04-09 | 1.00 | 441 | 42% | +9.7% | -3.3% | 10% | 0% | 100 / 142 | 11.4 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -42.7% | 2020-03-12 | 1.07 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -43.2% | 2020-03-12 | 1.11 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -38.2% | 2020-03-12 | 1.11 | 416 | 49% | +14.2% | -0.5% | 12% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -39.1% | 2020-04-09 | 1.03 | 386 | 46% | +11.3% | -2.0% | 11% | 0% | 118 / 159 | 11.2 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -40.1% | 2020-03-12 | 1.06 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.9% | -47.2% | 2020-03-05 | 0.94 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.9% | -44.1% | 2020-03-20 | 1.07 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.9% | -50.8% | 2020-03-20 | 1.08 | 416 | 49% | +14.2% | -0.4% | 13% | 1% | 126 / 172 | 13.1 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.3% | -29.2% | 2025-04-07 | 1.34 | 584 | 51% | +18.7% | +0.2% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.9% | -29.5% | 2025-04-07 | 1.36 | 584 | 50% | +18.3% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.9% | -29.7% | 2023-10-27 | 1.45 | 584 | 51% | +18.7% | +0.2% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.5% | -31.1% | 2023-10-27 | 1.44 | 584 | 50% | +18.3% | +0.0% | 14% | 1% | 119 / 163 | 17.5 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.2% | -31.6% | 2020-03-12 | 1.16 | 493 | 49% | +14.6% | -0.6% | 13% | 1% | 135 / 176 | 15.8 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.1% | -32.0% | 2020-03-12 | 1.17 | 493 | 49% | +14.6% | -0.6% | 13% | 1% | 135 / 176 | 15.8 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -32.4% | 2025-04-08 | 1.11 | 502 | 47% | +11.6% | -1.2% | 11% | 0% | 119 / 159 | 14.5 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.7% | -37.5% | 2020-04-09 | 1.06 | 384 | 48% | +12.1% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.8% | -37.5% | 2020-04-09 | 1.05 | 384 | 48% | +12.1% | -1.4% | 10% | 1% | 126 / 159 | 11.3 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -36.6% | 2016-05-13 | 0.99 | 363 | 48% | +10.6% | -0.6% | 10% | 1% | 119 / 154 | 10.3 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | drift | storm | +30.1% | -31.5% | 2025-04-07 | 1.16 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -28.9% | 2025-04-07 | 1.17 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -30.4% | 2025-04-07 | 1.14 | 434 | 50% | +15.1% | +0.0% | 13% | 1% | 150 / 181 | 14.4 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.5% | 2018-12-24 | 1.12 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -32.7% | 2019-03-06 | 1.01 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.3% | -28.5% | 2018-12-24 | 1.13 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.4% | -35.1% | 2020-03-18 | 1.13 | 428 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 15.7 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +25.4% | -42.3% | 2026-11-23 | 1.07 | 867 | 36% | +7.3% | -3.0% | 7% | 0% | 53 / 93 | 14.7 | 25 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.3% | -40.9% | 2026-11-23 | 1.09 | 867 | 36% | +7.3% | -3.0% | 7% | 0% | 53 / 93 | 14.7 | 25 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -38.3% | 2026-11-25 | 1.11 | 752 | 38% | +8.0% | -2.4% | 7% | 0% | 70 / 101 | 13.9 | 25 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -33.0% | 2026-11-20 | 1.16 | 502 | 44% | +12.0% | -2.5% | 11% | 1% | 99 / 141 | 13.0 | 25 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -30.6% | 2025-04-07 | 1.19 | 502 | 44% | +12.0% | -2.5% | 11% | 1% | 99 / 141 | 13.0 | 25 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -30.3% | 2025-04-07 | 1.10 | 439 | 44% | +10.3% | -2.9% | 10% | 0% | 99 / 142 | 11.4 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -30.8% | 2025-04-07 | 1.16 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -28.8% | 2025-04-07 | 1.20 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.3% | -28.9% | 2025-04-07 | 1.20 | 415 | 48% | +14.9% | -1.1% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -33.8% | 2026-12-16 | 1.10 | 382 | 46% | +12.6% | -2.0% | 12% | 1% | 121 / 163 | 11.4 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -28.2% | 2023-02-21 | 1.17 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.9% | 2019-03-04 | 1.06 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.8% | -30.3% | 2022-02-22 | 1.20 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.2% | -35.5% | 2020-03-20 | 1.19 | 415 | 48% | +14.9% | -1.2% | 13% | 2% | 128 / 174 | 13.2 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.5% | -29.6% | 2025-04-07 | 1.44 | 595 | 51% | +19.7% | +0.3% | 15% | 1% | 127 / 168 | 18.3 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.4% | -29.6% | 2025-04-07 | 1.46 | 595 | 51% | +19.3% | +1.3% | 15% | 1% | 127 / 168 | 18.3 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.5% | -29.6% | 2025-04-07 | 1.56 | 595 | 51% | +19.7% | +0.3% | 15% | 1% | 127 / 168 | 18.3 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.9% | -29.6% | 2025-04-07 | 1.57 | 595 | 51% | +19.3% | +1.3% | 15% | 1% | 127 / 168 | 18.3 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.9% | -33.0% | 2026-11-20 | 1.18 | 495 | 46% | +15.5% | -1.9% | 13% | 3% | 131 / 176 | 16.0 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -30.0% | 2025-04-07 | 1.18 | 495 | 46% | +15.5% | -1.9% | 13% | 3% | 131 / 176 | 16.0 | 25 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -30.5% | 2025-04-08 | 1.15 | 499 | 45% | +13.1% | -2.1% | 11% | 1% | 119 / 161 | 14.7 | 25 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.0% | -35.6% | 2026-11-23 | 1.07 | 391 | 46% | +13.2% | -2.6% | 11% | 1% | 118 / 159 | 11.6 | 25 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.3% | -32.8% | 2025-04-07 | 1.07 | 391 | 46% | +13.2% | -2.6% | 11% | 1% | 118 / 159 | 11.6 | 25 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.5% | 2025-04-07 | 1.05 | 365 | 47% | +12.4% | -2.3% | 12% | 1% | 118 / 157 | 10.6 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +30.8% | -32.4% | 2025-04-07 | 1.23 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.4% | -30.2% | 2016-02-09 | 1.23 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -30.4% | 2025-04-07 | 1.17 | 439 | 49% | +18.0% | +0.0% | 13% | 1% | 125 / 182 | 14.6 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.4% | -27.8% | 2018-12-24 | 1.21 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.1% | -30.8% | 2019-02-13 | 1.12 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.8% | -28.9% | 2018-12-24 | 1.22 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.7% | -34.7% | 2020-03-18 | 1.20 | 432 | 50% | +20.0% | +0.5% | 14% | 2% | 153 / 200 | 15.8 | 25 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +24.8% | -42.3% | 2026-11-23 | 1.02 | 843 | 35% | +6.9% | -3.3% | 7% | 0% | 52 / 91 | 14.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.7% | -40.9% | 2026-11-23 | 1.04 | 843 | 35% | +6.9% | -3.3% | 7% | 0% | 52 / 91 | 14.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -38.3% | 2026-11-25 | 1.04 | 730 | 37% | +7.7% | -2.6% | 7% | 0% | 70 / 99 | 13.2 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.9% | -33.0% | 2026-11-20 | 1.14 | 490 | 44% | +12.2% | -2.8% | 12% | 1% | 99 / 141 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -30.9% | 2025-04-07 | 1.17 | 490 | 44% | +12.2% | -2.8% | 12% | 1% | 99 / 141 | 12.6 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -30.5% | 2025-04-07 | 1.05 | 431 | 44% | +10.4% | -2.9% | 10% | 0% | 99 / 141 | 11.1 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.5% | -31.8% | 2025-04-07 | 1.14 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -29.7% | 2025-04-07 | 1.18 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -29.7% | 2025-04-07 | 1.18 | 410 | 48% | +15.0% | -1.3% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -33.7% | 2026-11-23 | 1.05 | 377 | 45% | +12.5% | -2.7% | 12% | 1% | 119 / 160 | 11.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.3% | -28.5% | 2018-12-24 | 1.14 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -33.2% | 2019-03-04 | 1.04 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.0% | -29.9% | 2022-02-23 | 1.17 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.5% | -35.6% | 2020-03-20 | 1.18 | 410 | 48% | +14.9% | -1.4% | 13% | 2% | 128 / 171 | 12.8 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.1% | -30.5% | 2025-04-07 | 1.39 | 591 | 51% | +19.7% | +0.3% | 15% | 1% | 125 / 165 | 17.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.0% | -30.4% | 2025-04-07 | 1.42 | 591 | 51% | +19.3% | +1.1% | 15% | 1% | 125 / 165 | 17.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.0% | -31.0% | 2023-10-26 | 1.51 | 591 | 51% | +19.7% | +0.3% | 15% | 1% | 125 / 165 | 17.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.5% | -31.3% | 2023-10-26 | 1.52 | 591 | 51% | +19.3% | +1.1% | 15% | 1% | 125 / 165 | 17.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -33.0% | 2026-11-20 | 1.14 | 485 | 46% | +15.1% | -2.4% | 13% | 3% | 128 / 173 | 15.3 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.2% | -30.9% | 2025-04-07 | 1.14 | 485 | 46% | +15.1% | -2.4% | 13% | 3% | 128 / 173 | 15.3 | 24 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.2% | 2025-04-08 | 1.09 | 487 | 45% | +12.6% | -2.9% | 11% | 1% | 119 / 158 | 14.0 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.8% | -35.6% | 2026-11-23 | 1.06 | 377 | 45% | +13.7% | -3.3% | 11% | 1% | 117 / 158 | 11.1 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.0% | -32.8% | 2025-04-07 | 1.06 | 377 | 45% | +13.7% | -3.3% | 11% | 1% | 117 / 158 | 11.1 | 24 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -32.5% | 2025-04-07 | 1.03 | 354 | 47% | +12.8% | -2.1% | 12% | 1% | 115 / 154 | 10.2 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.8% | -32.7% | 2025-04-07 | 1.17 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.2% | -30.6% | 2025-04-07 | 1.16 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -30.8% | 2025-04-07 | 1.09 | 425 | 48% | +17.0% | -0.5% | 13% | 1% | 123 / 177 | 13.7 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.0% | -27.8% | 2018-12-24 | 1.13 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -30.9% | 2019-02-13 | 1.02 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.4% | -28.9% | 2018-12-24 | 1.14 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.6% | -35.0% | 2020-03-18 | 1.15 | 415 | 49% | +19.2% | -0.3% | 14% | 2% | 153 / 197 | 14.9 | 24 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +26.7% | +17.7% | +20.9% | +12.4% | +12.4% | +12.4% | +20.2% | +15.3% | +13.4% |
| 2013 | +56.4% | +43.4% | +53.3% | +43.9% | +43.9% | +43.9% | +42.9% | +45.6% | +29.6% |
| 2014 | +17.6% | +15.1% | +16.9% | +13.7% | +13.7% | +13.7% | +9.8% | +11.2% | +11.4% |
| 2015 | +21.4% | +19.6% | +22.4% | +20.3% | +20.3% | +20.3% | +21.4% | +21.4% | -0.7% |
| 2016 | +10.6% | +4.9% | +13.0% | +4.9% | +4.9% | +4.9% | +8.0% | +8.0% | +9.5% |
| 2017 | +77.2% | +56.6% | +64.0% | +56.7% | +56.7% | +56.7% | +83.3% | +83.3% | +19.4% |
| 2018 | +14.6% | +24.1% | +29.1% | +26.7% | +26.7% | +26.7% | +19.5% | +19.6% | -6.2% |
| 2019 | +49.0% | +13.7% | +16.0% | +1.5% | +1.5% | +1.5% | +36.1% | +33.0% | +28.9% |
| 2020 | +85.8% | +65.0% | +72.5% | +72.7% | +72.7% | +72.7% | +106.5% | +114.9% | +16.3% |
| 2021 | +28.3% | +58.1% | +51.8% | +60.3% | +60.3% | +60.3% | +28.4% | +28.7% | +26.9% |
| 2022 | -16.0% | -15.2% | -15.0% | -15.2% | -15.2% | -15.2% | -16.3% | -16.4% | -19.4% |
| 2023 | +33.7% | +43.8% | +48.6% | +42.5% | +42.5% | +42.5% | +42.7% | +41.5% | +24.2% |
| 2024 | +37.1% | +50.1% | +49.1% | +51.1% | +51.6% | +53.0% | +40.1% | +41.8% | +23.3% |
| 2025 | +28.3% | +19.3% | +25.3% | +29.7% | +29.7% | +29.4% | +16.0% | +17.4% | +16.4% |
| 2026 | +10.1% | +23.7% | +27.5% | +19.9% | +21.6% | +21.6% | +10.9% | +11.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.6% | +8.1% | +10.8% | +3.8% | +3.8% | +3.8% | +12.8% | +7.8% | +13.4% |
| 2013 | +57.2% | +57.0% | +63.7% | +56.2% | +56.2% | +56.2% | +51.2% | +46.3% | +29.6% |
| 2014 | +21.1% | +18.5% | +19.4% | +15.3% | +15.3% | +15.3% | +11.4% | +8.5% | +11.4% |
| 2015 | +21.4% | +20.1% | +20.7% | +18.9% | +18.9% | +18.9% | +21.8% | +19.4% | -0.7% |
| 2016 | +7.6% | +7.1% | +15.1% | +7.4% | +7.4% | +7.4% | +10.9% | +8.1% | +9.5% |
| 2017 | +64.7% | +54.7% | +58.9% | +54.7% | +54.7% | +54.7% | +75.7% | +76.6% | +19.4% |
| 2018 | +14.0% | +22.9% | +27.2% | +23.9% | +23.9% | +23.9% | +15.9% | +18.5% | -6.2% |
| 2019 | +53.2% | +34.8% | +32.5% | +33.3% | +33.3% | +33.3% | +48.2% | +41.9% | +28.9% |
| 2020 | +84.3% | +81.4% | +81.8% | +83.7% | +83.7% | +83.7% | +92.1% | +95.6% | +16.3% |
| 2021 | +31.8% | +38.4% | +35.4% | +36.6% | +36.6% | +36.6% | +31.6% | +27.7% | +26.9% |
| 2022 | -15.3% | -15.3% | -14.9% | -14.8% | -14.8% | -14.8% | -16.4% | -16.1% | -19.4% |
| 2023 | +39.0% | +47.9% | +56.2% | +45.1% | +45.1% | +45.1% | +41.9% | +45.3% | +24.2% |
| 2024 | +49.7% | +52.6% | +49.3% | +51.6% | +51.6% | +51.5% | +56.7% | +57.4% | +23.3% |
| 2025 | +27.9% | +25.9% | +26.4% | +30.7% | +30.7% | +30.7% | +24.8% | +24.3% | +16.4% |
| 2026 | +11.9% | +19.0% | +19.8% | +16.5% | +19.1% | +19.1% | +5.0% | +5.8% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +27.1% | +17.3% | +20.6% | +12.8% | +12.8% | +12.8% | +19.4% | +15.3% | +13.4% |
| 2013 | +59.4% | +42.9% | +53.9% | +43.6% | +43.6% | +43.6% | +42.4% | +45.4% | +29.6% |
| 2014 | +23.2% | +14.5% | +24.6% | +12.8% | +12.8% | +12.8% | +8.3% | +9.7% | +11.4% |
| 2015 | +22.7% | +20.5% | +24.0% | +21.2% | +21.2% | +21.2% | +22.8% | +22.8% | -0.7% |
| 2016 | +9.0% | +3.1% | +10.5% | +3.1% | +3.1% | +3.1% | +5.6% | +5.5% | +9.5% |
| 2017 | +79.7% | +57.6% | +67.3% | +57.5% | +57.5% | +57.5% | +86.1% | +86.1% | +19.4% |
| 2018 | +14.2% | +25.4% | +29.5% | +28.1% | +28.1% | +28.1% | +19.7% | +19.7% | -6.2% |
| 2019 | +47.3% | +14.6% | +15.3% | +3.1% | +3.1% | +3.1% | +34.1% | +31.3% | +28.9% |
| 2020 | +92.4% | +71.9% | +79.0% | +79.1% | +79.1% | +79.1% | +115.3% | +123.9% | +16.3% |
| 2021 | +28.3% | +58.6% | +52.5% | +60.7% | +60.7% | +60.7% | +29.1% | +29.7% | +26.9% |
| 2022 | -16.3% | -15.5% | -15.2% | -15.5% | -15.5% | -15.5% | -16.5% | -16.6% | -19.4% |
| 2023 | +32.2% | +43.5% | +47.9% | +42.0% | +42.0% | +42.0% | +41.8% | +40.3% | +24.2% |
| 2024 | +37.6% | +48.2% | +46.9% | +49.2% | +49.4% | +50.7% | +41.7% | +42.0% | +23.3% |
| 2025 | +25.4% | +16.9% | +22.6% | +27.8% | +27.8% | +27.4% | +13.3% | +14.8% | +16.4% |
| 2026 | +9.8% | +22.6% | +26.6% | +18.5% | +20.1% | +20.1% | +11.6% | +12.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +57.1% | +111.8% | +34.8% | +69.3% |  | +68.2% |
| G15.Q75.G67 | daily | monthly EW | storm | +59.4% | +108.7% | +36.7% | +66.0% |  | +67.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +60.5% | +134.2% | +32.4% | +63.4% |  | +72.6% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +62.8% | +129.1% | +32.8% | +61.5% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +60.1% | +129.0% | +33.3% | +64.6% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +61.9% | +122.2% | +34.8% | +63.7% |  | +70.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.7% | +119.5% | +36.7% | +62.8% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +65.8% | +119.1% | +34.4% | +56.8% |  | +69.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +64.9% | +121.9% | +34.4% | +56.7% |  | +69.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +59.3% | +111.1% | +30.1% | +48.1% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +57.6% | +120.3% | +30.8% | +53.6% |  | +65.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +64.2% | +125.5% | +32.0% | +60.0% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +62.8% | +119.1% | +31.4% | +57.3% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +63.3% | +125.4% | +30.5% | +59.4% |  | +69.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.7% | +93.6% | +31.0% | +46.0% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.3% | +68.1% | +27.2% | +29.5% |  | +37.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +47.6% | +103.7% | +32.5% | +50.7% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +72.6% | +145.1% | +43.7% | +74.0% |  | +83.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +31.0% | +73.9% | +28.5% | +36.8% |  | +42.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +37.5% | +92.1% | +35.5% | +34.3% |  | +49.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +31.0% | +68.2% | +27.7% | +36.8% |  | +40.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +41.3% | +91.5% | +26.4% | +31.7% |  | +47.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +99.2% | +193.8% | +43.3% | +104.1% |  | +110.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +73.0% | +128.8% | +28.8% | +74.6% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +74.5% | +128.2% | +30.3% | +65.9% |  | +74.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +58.0% | +108.9% | +34.8% | +63.0% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +66.3% | +127.6% | +34.8% | +70.6% |  | +74.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +80.6% | +153.3% | +34.8% | +97.3% |  | +91.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +74.9% | +147.6% | +34.8% | +78.5% |  | +84.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +89.7% | +175.1% | +34.8% | +106.2% |  | +101.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +83.5% | +165.6% | +34.8% | +110.5% |  | +98.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +79.9% | +135.8% | +34.8% | +60.9% |  | +77.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +103.0% | +160.2% | +34.8% | +79.4% |  | +94.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +110.3% | +179.6% | +34.8% | +82.2% |  | +101.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +105.7% | +172.0% | +34.8% | +90.5% |  | +100.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +61.9% | +122.2% | +33.9% | +63.7% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +99.2% | +193.8% | +33.9% | +104.1% |  | +107.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +99.2% | +193.8% | +34.8% | +104.1% |  | +108.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +61.9% | +122.2% | +43.3% | +63.7% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +61.9% | +122.2% | +73.8% | +63.7% |  | +80.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +61.9% | +122.2% | +30.3% | +63.7% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +61.9% | +122.2% | +43.3% | +63.7% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +61.9% | +122.2% | +71.3% | +63.7% |  | +79.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +61.9% | +122.2% | +51.8% | +63.7% |  | +74.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +99.2% | +193.8% | +51.8% | +104.1% |  | +112.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +99.2% | +193.8% | +84.1% | +104.1% |  | +120.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +99.2% | +193.8% | +34.8% | +104.1% |  | +108.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +99.2% | +193.8% | +51.8% | +104.1% |  | +112.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +99.2% | +193.8% | +81.4% | +104.1% |  | +119.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +62.1% | +136.9% | +57.1% | +78.4% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +68.6% | +160.2% | +75.1% | +100.6% |  | +101.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +80.2% | +177.2% | +79.8% | +104.0% |  | +110.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +88.4% | +191.1% | +81.5% | +104.1% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +56.3% | +126.2% | +36.8% | +76.3% |  | +73.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +57.7% | +120.0% | +39.2% | +72.3% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +68.2% | +142.3% | +47.8% | +82.8% |  | +85.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +94.0% | +189.4% | +75.2% | +115.1% |  | +118.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.7% | +116.9% | +24.8% | +61.8% |  | +63.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.7% | +114.7% | +25.4% | +59.6% |  | +63.1% |
| G15.Q75.G67 | month-end | drift | storm | +63.0% | +133.5% | +38.6% | +73.5% |  | +77.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +64.0% | +123.3% | +40.1% | +66.5% |  | +73.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +42.9% | +93.9% | +35.5% | +48.1% |  | +55.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +24.0% | +67.8% | +31.0% | +31.2% |  | +38.5% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +46.9% | +105.4% | +41.2% | +52.9% |  | +61.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +72.9% | +149.6% | +50.5% | +77.2% |  | +87.5% |
| Db10.U75.Dn30 | daily | drift | storm | +36.5% | +133.9% | +38.1% | +72.3% |  | +70.2% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +36.1% | +126.7% | +37.4% | +67.9% |  | +67.0% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +18.4% | +128.1% | +41.6% | +60.5% |  | +62.1% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +18.2% | +117.4% | +39.6% | +56.9% |  | +58.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +23.6% | +130.2% | +45.1% | +60.1% |  | +64.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +22.4% | +120.8% | +45.3% | +58.2% |  | +61.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.1% | +118.0% | +47.4% | +58.4% |  | +61.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +7.0% | +93.2% | +39.4% | +41.2% |  | +45.2% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -6.9% | +68.2% | +33.5% | +25.4% |  | +30.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +10.3% | +109.0% | +43.1% | +45.8% |  | +52.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +29.8% | +157.0% | +55.5% | +68.3% |  | +77.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +34.2% | +121.7% | +45.4% | +78.5% |  | +70.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +32.6% | +112.6% | +45.4% | +72.4% |  | +65.7% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.1% | +132.5% | +27.4% | +70.4% |  | +64.9% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.7% | +124.7% | +27.4% | +62.3% |  | +60.8% |
| Db10.U75.Dn30 | month-end | drift | storm | +44.1% | +138.6% | +49.9% | +75.9% |  | +77.1% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +43.5% | +125.8% | +49.3% | +66.2% |  | +71.2% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +25.4% | +95.4% | +42.3% | +49.2% |  | +53.1% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +9.1% | +68.3% | +35.5% | +33.3% |  | +36.5% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +28.7% | +108.4% | +48.0% | +54.2% |  | +59.8% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +50.8% | +155.4% | +58.0% | +77.5% |  | +85.4% |
| Ab10.U75.An30 | daily | drift | storm | +45.1% | +127.6% | +44.3% | +71.1% |  | +72.0% |
| Ab10.U75.An30 | daily | monthly EW | storm | +45.4% | +121.5% | +43.4% | +67.2% |  | +69.4% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +25.0% | +128.6% | +46.4% | +63.2% |  | +65.8% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +26.2% | +120.7% | +44.6% | +60.3% |  | +63.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +24.6% | +122.2% | +49.4% | +64.1% |  | +65.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +25.3% | +116.0% | +50.0% | +62.6% |  | +63.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.3% | +114.5% | +52.2% | +61.4% |  | +62.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.3% | +89.1% | +45.1% | +45.2% |  | +47.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +64.8% | +40.2% | +29.0% |  | +32.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +12.8% | +104.6% | +40.9% | +49.3% |  | +51.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +33.2% | +151.4% | +53.1% | +71.5% |  | +77.3% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +36.4% | +115.3% | +53.9% | +75.0% |  | +70.1% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +35.7% | +107.9% | +54.4% | +72.1% |  | +67.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.1% | +123.5% | +32.1% | +66.0% |  | +64.2% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.8% | +117.2% | +32.3% | +62.6% |  | +62.0% |
| Ab10.U75.An30 | month-end | drift | storm | +41.8% | +128.6% | +57.6% | +74.8% |  | +75.7% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +40.9% | +117.2% | +57.7% | +67.7% |  | +70.9% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +23.1% | +88.7% | +50.5% | +51.0% |  | +53.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +7.1% | +63.2% | +43.5% | +35.3% |  | +37.3% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +26.4% | +101.1% | +53.8% | +55.9% |  | +59.3% |
| Ab10.U75.An30 | month-end | monthly EW | none | +48.1% | +145.5% | +63.5% | +78.6% |  | +83.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +39.9% | +146.3% | +37.0% | +75.4% |  | +74.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +40.2% | +139.9% | +36.9% | +71.1% |  | +72.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +9.9% | +135.7% | +41.4% | +71.5% |  | +64.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.8% | +125.7% | +39.6% | +68.3% |  | +60.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +139.6% | +43.6% | +70.6% |  | +66.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +131.1% | +44.0% | +69.2% |  | +63.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +127.0% | +44.3% | +68.6% |  | +63.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +97.8% | +37.4% | +50.7% |  | +45.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +68.2% | +30.9% | +33.5% |  | +28.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +113.9% | +43.8% | +55.6% |  | +52.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +169.0% | +56.9% | +80.1% |  | +80.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +133.1% | +44.0% | +88.7% |  | +74.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +123.8% | +44.6% | +83.0% |  | +70.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.0% | +134.1% | +28.0% | +71.0% |  | +66.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.9% | +125.4% | +28.0% | +63.1% |  | +61.6% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +43.0% | +147.2% | +46.2% | +83.7% |  | +80.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +41.9% | +132.7% | +46.5% | +73.7% |  | +73.7% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +99.8% | +39.8% | +55.2% |  | +54.7% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +70.8% | +33.3% | +38.1% |  | +37.5% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +27.3% | +112.8% | +47.4% | +60.5% |  | +62.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +49.2% | +162.4% | +57.2% | +85.4% |  | +88.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | drift | storm | +39.9% | +146.3% | +37.0% | +76.7% |  | +75.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | monthly EW | storm | +40.2% | +139.9% | +36.9% | +72.3% |  | +72.3% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +9.9% | +135.7% | +41.4% | +71.5% |  | +64.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.8% | +125.7% | +39.6% | +68.3% |  | +60.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +139.6% | +43.6% | +70.6% |  | +66.2% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +131.1% | +44.0% | +69.2% |  | +63.4% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +127.0% | +44.3% | +68.6% |  | +63.2% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +97.8% | +37.4% | +50.7% |  | +45.3% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +68.2% | +30.9% | +33.5% |  | +28.9% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +113.9% | +43.8% | +55.6% |  | +52.9% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +169.0% | +56.9% | +80.1% |  | +80.5% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +133.1% | +44.0% | +88.7% |  | +74.2% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +123.8% | +44.6% | +83.0% |  | +70.1% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.0% | +134.1% | +28.0% | +71.0% |  | +66.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.9% | +125.4% | +28.0% | +63.1% |  | +61.6% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | drift | storm | +43.0% | +147.2% | +46.2% | +83.7% |  | +80.0% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm | +41.9% | +132.7% | +46.5% | +73.7% |  | +73.7% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +99.8% | +39.8% | +55.2% |  | +54.7% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +70.8% | +33.3% | +38.1% |  | +37.5% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | trend half | +27.3% | +112.8% | +47.4% | +60.5% |  | +62.0% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | none | +49.2% | +162.4% | +57.2% | +85.4% |  | +88.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | drift | storm | +39.9% | +146.3% | +37.0% | +76.7% |  | +75.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | monthly EW | storm | +40.2% | +139.9% | +36.9% | +72.3% |  | +72.3% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | drift | storm | +9.9% | +135.7% | +41.4% | +71.5% |  | +64.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.8% | +125.7% | +39.6% | +68.3% |  | +60.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +139.6% | +43.6% | +70.6% |  | +66.2% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +131.1% | +44.0% | +69.2% |  | +63.4% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +127.0% | +44.3% | +68.6% |  | +63.2% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +97.8% | +37.4% | +50.7% |  | +45.3% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +68.2% | +30.9% | +33.5% |  | +28.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +113.9% | +43.8% | +55.6% |  | +52.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +169.0% | +56.9% | +80.1% |  | +80.5% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +133.1% | +44.0% | +88.6% |  | +74.2% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +123.8% | +44.6% | +83.0% |  | +70.1% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.0% | +134.1% | +28.0% | +71.0% |  | +66.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.9% | +125.4% | +28.0% | +63.1% |  | +61.6% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | drift | storm | +43.0% | +147.2% | +46.2% | +83.7% |  | +80.0% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm | +41.9% | +132.7% | +46.5% | +73.7% |  | +73.7% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +99.8% | +39.8% | +55.2% |  | +54.7% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +70.8% | +33.3% | +38.1% |  | +37.5% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | trend half | +27.3% | +112.8% | +47.4% | +60.5% |  | +62.0% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | none | +49.2% | +162.4% | +57.2% | +85.4% |  | +88.6% |
| Db8.Q75.Dn30 | daily | drift | storm | +44.9% | +144.6% | +35.8% | +50.4% |  | +68.9% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +47.9% | +140.7% | +36.9% | +47.3% |  | +68.2% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +45.1% | +167.8% | +41.1% | +44.0% |  | +74.5% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +48.3% | +162.0% | +40.6% | +42.5% |  | +73.4% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +45.3% | +167.6% | +43.1% | +40.7% |  | +74.2% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +47.5% | +156.7% | +44.0% | +40.0% |  | +72.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +43.5% | +149.5% | +46.9% | +38.7% |  | +69.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.2% | +120.7% | +39.2% | +23.8% |  | +53.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.4% | +88.8% | +34.5% | +8.9% |  | +36.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +34.6% | +131.1% | +45.4% | +28.0% |  | +59.8% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +57.3% | +180.6% | +56.1% | +49.4% |  | +85.9% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +44.2% | +152.8% | +41.3% | +63.0% |  | +75.3% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +46.0% | +142.8% | +42.6% | +56.6% |  | +72.0% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.7% | +144.1% | +28.3% | +61.6% |  | +68.9% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.5% | +139.8% | +28.9% | +52.8% |  | +66.5% |
| Db8.Q75.Dn30 | month-end | drift | storm | +56.4% | +149.3% | +41.6% | +66.2% |  | +78.4% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +58.4% | +133.5% | +43.1% | +57.5% |  | +73.2% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +38.0% | +101.3% | +37.5% | +41.6% |  | +54.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +19.8% | +72.8% | +31.9% | +26.7% |  | +37.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +41.9% | +114.1% | +45.1% | +46.4% |  | +61.9% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +67.0% | +162.7% | +54.3% | +68.1% |  | +88.0% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +39.3% | +157.0% | +36.5% | +52.1% |  | +71.2% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +42.0% | +153.6% | +38.1% | +49.6% |  | +70.8% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +43.0% | +177.0% | +42.1% | +44.2% |  | +76.6% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +46.6% | +171.9% | +41.7% | +42.6% |  | +75.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +42.0% | +174.8% | +41.7% | +44.9% |  | +75.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +43.8% | +164.4% | +42.8% | +44.4% |  | +73.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +39.2% | +157.0% | +46.0% | +44.1% |  | +71.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.0% | +123.2% | +38.0% | +28.7% |  | +54.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.5% | +87.3% | +33.2% | +14.0% |  | +37.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +32.0% | +133.8% | +44.1% | +33.0% |  | +60.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +52.5% | +189.1% | +54.8% | +54.1% |  | +87.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +41.2% | +159.6% | +43.2% | +67.3% |  | +77.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +42.6% | +150.1% | +44.9% | +61.0% |  | +74.7% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.6% | +149.3% | +31.6% | +58.2% |  | +70.2% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.6% | +145.3% | +32.5% | +50.8% |  | +68.3% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +50.6% | +155.8% | +44.7% | +67.2% |  | +79.6% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +51.7% | +138.2% | +46.6% | +58.8% |  | +73.8% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +31.7% | +104.3% | +40.3% | +42.8% |  | +54.8% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +13.9% | +74.3% | +34.2% | +27.7% |  | +37.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +35.4% | +117.1% | +48.2% | +47.6% |  | +62.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +60.0% | +167.6% | +58.0% | +69.5% |  | +88.8% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm [executed one close later] | -27.7% | -21.6% | -23.6% | -28.2% | -27.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -26.5% | -22.6% | -22.3% | -26.2% | -25.6% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -26.5% | -22.6% | -22.3% | -26.2% | -25.6% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -24.4% | -22.9% | -25.4% | -26.3% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -25.3% | -22.8% | -26.8% | -25.6% | -27.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.9% | -23.1% | -27.1% | -27.0% | -33.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.0% | -23.1% | -26.2% | -26.9% | -30.4% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.1% | -23.3% | -25.8% | -27.6% | -30.4% |
| G15.Q75.G67 | storm + trend half | -28.1% | -18.5% | -23.6% | -23.2% | -26.1% |
| G15.Q75.G67 | storm + trend out | -30.6% | -13.9% | -23.6% | -19.5% | -24.6% |
| G15.Q75.G67 | trend half | -29.3% | -23.7% | -31.1% | -23.6% | -26.1% |
| G15.Q75.G67 | none | -28.8% | -33.1% | -36.9% | -27.6% | -28.5% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -21.5% | -14.5% | -22.5% | -19.7% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -22.2% | -16.8% | -23.6% | -22.3% | -26.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -21.5% | -14.5% | -28.7% | -19.7% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.2% | -20.9% | -18.2% | -20.6% | -20.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 1x all | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x all | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x all, index exit | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in V windows | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| Db10.U75.Dn30 | storm | -24.4% | -25.5% | -21.5% | -28.8% | -27.0% |
| Db10.U75.Dn30 | storm [executed one close later] | -25.5% | -23.9% | -21.9% | -29.4% | -25.5% |
| Db10.U75.Dn30 | storm + trend half | -25.6% | -21.4% | -21.5% | -25.2% | -24.3% |
| Db10.U75.Dn30 | storm + trend out | -27.5% | -17.4% | -21.5% | -21.6% | -23.4% |
| Db10.U75.Dn30 | trend half | -27.4% | -26.6% | -28.7% | -25.6% | -24.3% |
| Db10.U75.Dn30 | none | -28.0% | -35.5% | -35.8% | -29.5% | -27.0% |
| Ab10.U75.An30 | storm | -24.0% | -23.7% | -21.8% | -26.4% | -26.2% |
| Ab10.U75.An30 | storm [executed one close later] | -25.4% | -22.1% | -22.0% | -28.2% | -24.9% |
| Ab10.U75.An30 | storm + trend half | -27.4% | -20.0% | -21.8% | -23.0% | -23.8% |
| Ab10.U75.An30 | storm + trend out | -31.5% | -16.4% | -21.8% | -19.7% | -23.2% |
| Ab10.U75.An30 | trend half | -28.6% | -25.2% | -29.0% | -23.5% | -23.8% |
| Ab10.U75.An30 | none | -26.7% | -33.7% | -34.6% | -27.3% | -26.2% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -23.5% | -25.5% | -21.7% | -26.4% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -22.1% | -26.9% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -26.3% | -21.4% | -21.7% | -23.9% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | -29.7% | -17.4% | -21.7% | -21.6% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -27.2% | -35.5% | -34.2% | -27.1% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm | -23.5% | -25.5% | -21.7% | -26.4% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -22.1% | -26.9% | -25.5% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend half | -26.3% | -21.4% | -21.7% | -23.9% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend out | -29.7% | -17.4% | -21.7% | -21.6% | -23.4% |
| Db10x3.Q100x33.U75x50.Dn30 | trend half | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | none | -27.2% | -35.5% | -34.2% | -27.1% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm | -23.5% | -25.5% | -21.7% | -26.4% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -22.1% | -26.9% | -25.5% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend half | -26.3% | -21.4% | -21.7% | -23.9% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend out | -29.7% | -17.4% | -21.7% | -21.6% | -23.4% |
| Db10x2.Q100x25.U75x33.Dn30 | trend half | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | none | -27.2% | -35.5% | -34.2% | -27.1% | -27.0% |
| Db8.Q75.Dn30 | storm | -26.0% | -26.4% | -24.5% | -27.7% | -28.5% |
| Db8.Q75.Dn30 | storm [executed one close later] | -27.7% | -24.5% | -24.5% | -27.9% | -27.4% |
| Db8.Q75.Dn30 | storm + trend half | -28.2% | -21.4% | -24.5% | -24.3% | -26.1% |
| Db8.Q75.Dn30 | storm + trend out | -31.0% | -16.3% | -24.5% | -21.0% | -24.6% |
| Db8.Q75.Dn30 | trend half | -29.4% | -26.0% | -29.9% | -24.5% | -26.1% |
| Db8.Q75.Dn30 | none | -28.5% | -35.5% | -33.9% | -28.2% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm | -26.7% | -26.6% | -24.0% | -28.6% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -27.9% | -24.7% | -23.9% | -28.7% | -27.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -28.5% | -21.6% | -24.0% | -25.1% | -26.1% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -31.0% | -16.6% | -24.0% | -21.7% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -29.8% | -26.2% | -29.5% | -25.4% | -26.1% |
| Db8x4.Q75x50.Dn30 | none | -29.3% | -35.6% | -32.7% | -29.1% | -28.5% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 29%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +26.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 8 | 39% | +5097% | +533% | 47% | -85% | -23% | +191% | +26% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 30% | +1982% | +72% | 18% | -59% | -18% | +45% | +11% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 42% | +1265% | +104% | 27% | -53% | -11% | +59% | +20% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 40% | +1234% | +116% | 30% | -34% | -13% | +97% | +16% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +18% | 7% | -56% | -4% | +14% | +516% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 46% | +986% | +63% | 20% | -51% | -19% | +83% | +17% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| PME.AX | 2020-10-13 → 2026-12-31 | 6.2 | 8 | 55% | +790% | +333% | 67% | -65% | -21% | +170% | +14% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 43% | +784% | +103% | 32% | -44% | -19% | +136% | +31% |
| WTC.AX | 2017-05-10 → 2026-12-31 | 9.6 | 10 | 36% | +758% | +3% | 1% | -79% | -26% | +74% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 33%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +20.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 32% | +2783% | +73% | 16% | -59% | -18% | +45% | +15% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 4 | 17% | +1577% | +19% | 6% | -56% | -4% | +14% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 13 | 49% | +1265% | +157% | 36% | -53% | -11% | +59% | +15% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| TDG | 2012-01-12 → 2021-08-18 | 9.6 | 5 | 69% | +1091% | +313% | 57% | -63% | -5% | +215% | +25% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 7 | 45% | +892% | +76% | 25% | -44% | -21% | +136% | +30% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 6 | 71% | +845% | +214% | 51% | -35% | -8% | +138% | +8% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 41%, median share of time held 61%, median round trips 3, median re-buy price vs the previous exit +50.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -9%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 7 | 61% | +4755% | +156% | 24% | -60% | -44% | +67% | +54% |
| CSU.TO | 2012-01-24 → 2025-08-29 | 13.6 | 2 | 67% | +4366% | +1611% | 75% | -30% | +86% | +819% | +161% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 62% | +3206% | +183% | 30% | -52% | -10% | +139% | +243% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 3 | 49% | +3132% | +214% | 33% | -63% | -18% | +251% | +221% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 4 | 29% | +2226% | +590% | 61% | -85% | -11% | +159% | +27% |
| HEI | 2013-01-30 → 2026-05-29 | 13.3 | 5 | 29% | +1814% | +69% | 18% | -58% | -9% | +63% | +90% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 42% | +1771% | +220% | 40% | -64% | +49% | +115% | +485% |
| ODFL | 2013-01-08 → 2024-01-31 | 11.1 | 2 | 33% | +1614% | +137% | 30% | -38% | +25% | +89% | +623% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 6 | 73% | +1591% | +535% | 65% | -48% | -14% | +204% | +25% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 3 | 62% | +1250% | +73% | 21% | -46% | -31% | +167% | +181% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| 6857.T | 2020-06-25 → 2026-12-31 | 6.5 | 2 | 36% | +1172% | +184% | 41% | -55% | +57% | +81% | +348% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +12% | 4% | -56% | -4% | +8% | +519% |
| APO | 2013-06-21 → 2025-11-28 | 12.4 | 4 | 32% | +1099% | +80% | 24% | -57% | -11% | +42% | +60% |
| DOL.TO | 2013-04-26 → 2026-05-29 | 13.1 | 4 | 37% | +1029% | +125% | 34% | -50% | -12% | +63% | +73% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 41%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +36.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -9%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| CSU.TO | 2012-01-24 → 2025-08-29 | 13.6 | 2 | 67% | +4366% | +1611% | 75% | -30% | +86% | +819% | +161% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 2 | 39% | +3132% | +220% | 33% | -63% | -9% | +251% | +910% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 51% | +2664% | -41% | -16% | -66% | -35% | +14% | +608% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 4 | 29% | +2226% | +590% | 61% | -85% | -11% | +159% | +27% |
| AXON | 2015-01-05 → 2026-07-31 | 11.6 | 7 | 56% | +1954% | +8% | 3% | -60% | -44% | +67% | +54% |
| HEI | 2013-01-30 → 2026-05-29 | 13.3 | 4 | 10% | +1814% | +4% | 1% | -58% | -9% | +23% | +83% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 33% | +1576% | +132% | 30% | -38% | +23% | +89% | +623% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 22% | +1503% | +36% | 11% | -64% | -9% | +42% | +48% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 41% | +1443% | +208% | 41% | -48% | -16% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +12% | 4% | -56% | -4% | +8% | +519% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 28% | +1112% | +82% | 24% | -57% | -11% | +44% | +60% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| PME.AX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 92% | +790% | +504% | 82% | -65% | +26% | +381% | +47% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 33%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +30.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 51% | +5097% | +1591% | 72% | -85% | -23% | +449% | +27% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 51% | +4705% | +878% | 59% | -30% | +5% | +421% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -46% | -17% | -66% | -27% | +13% | +230% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +148% | 27% | -59% | -18% | +69% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +48% | 12% | -69% | -28% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +73% | 20% | -64% | -9% | +75% | +48% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +215% | 43% | -58% | -16% | +108% | +28% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 24% | +1205% | +95% | 26% | -38% | +23% | +59% | +571% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +18% | 7% | -56% | -4% | +14% | +516% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 3 | 70% | +1048% | +50% | 17% | -62% | -45% | +340% | +255% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 65% | +856% | +168% | 44% | -37% | -21% | +180% | +26% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 22% | +819% | +38% | 15% | -57% | -11% | +27% | +60% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 33%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +32.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 51% | +5097% | +1462% | 70% | -85% | -23% | +407% | +32% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 51% | +4705% | +878% | 59% | -30% | +5% | +421% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 38% | +2783% | +78% | 17% | -59% | -20% | +69% | +26% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +48% | 12% | -69% | -28% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +73% | 20% | -64% | -9% | +75% | +48% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +160% | 36% | -58% | -16% | +108% | +28% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 24% | +1205% | +95% | 26% | -38% | +23% | +59% | +571% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +18% | 7% | -56% | -4% | +14% | +516% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 4 | 63% | +1079% | +21% | 8% | -62% | -45% | +317% | +32% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 65% | +856% | +168% | 44% | -37% | -21% | +180% | +26% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 57% | +843% | +111% | 33% | -51% | -19% | +77% | +17% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 22% | +819% | +38% | 15% | -57% | -11% | +27% | +60% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 33%, median share of time held 48%, median round trips 5, median re-buy price vs the previous exit +32.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 54% | +5296% | +359% | 38% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 55% | +5097% | +1953% | 76% | -85% | -23% | +690% | +32% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 36% | +2860% | +1% | 0% | -59% | -27% | +45% | +20% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 19% | +1365% | +70% | 20% | -64% | -9% | +101% | +234% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +236% | 46% | -53% | -11% | +153% | +15% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 51% | +1178% | +193% | 42% | -48% | -14% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +18% | 7% | -56% | -4% | +14% | +516% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 50% | +986% | +87% | 26% | -51% | -19% | +97% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 60% | +856% | +93% | 29% | -37% | -21% | +50% | +30% |
| 6857.T | 2020-11-19 → 2026-11-20 | 6.0 | 2 | 30% | +845% | +111% | 33% | -55% | +29% | +64% | +348% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 25, 2013: 37, 2014: 38, 2015: 47, 2016: 42, 2017: 39, 2018: 42, 2019: 43, 2020: 40, 2021: 47, 2022: 53, 2023: 35, 2024: 50, 2025: 56, 2026: 53. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-12-31 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 76 | 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 74 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| URI | 2012-12-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-07-31 | 68 | 2012, 2013, 2014, 2015, 2016, 2017, 2024, 2025 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| CPRT | 2017-05-31 | 2025-01-31 | 63 | 2017, 2018, 2019, 2020, 2021, 2023, 2024, 2025 |
| AMZN | 2016-03-31 | 2021-04-30 | 62 | 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| DOL.TO | 2012-11-30 | 2026-04-30 | 60 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| ADBE | 2017-02-28 | 2021-12-31 | 59 | 2017, 2018, 2019, 2020, 2021 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2015-01-30 | 2026-03-31 | 55 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-10-31 | 54 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2017-12-29 | 2026-08-31 | 52 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 51 | 2021, 2022, 2023, 2024, 2025, 2026 |
| REGN | 2012-11-30 | 2024-03-29 | 51 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| KLAC | 2012-11-30 | 2023-08-31 | 46 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| PWR | 2023-04-28 | 2026-12-31 | 45 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| WTC.AX | 2018-11-30 | 2025-03-31 | 43 | 2018, 2019, 2020, 2022, 2023, 2024, 2025 |
| TEAM | 2018-09-28 | 2022-02-28 | 42 | 2018, 2019, 2020, 2021, 2022 |
| ODFL | 2012-11-30 | 2023-12-29 | 42 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FTAI | 2018-06-29 | 2026-10-30 | 42 | 2018, 2023, 2024, 2025, 2026 |
| BX | 2014-03-31 | 2023-04-28 | 40 | 2014, 2015, 2021, 2022, 2023 |
| ISRG | 2012-12-31 | 2025-07-31 | 39 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| STZ | 2014-06-30 | 2017-07-31 | 38 | 2014, 2015, 2016, 2017 |
| INCY | 2014-04-30 | 2026-12-31 | 38 | 2014, 2015, 2016, 2017, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 27, 2014: 29, 2015: 38, 2016: 33, 2017: 28, 2018: 34, 2019: 30, 2020: 24, 2021: 36, 2022: 35, 2023: 16, 2024: 28, 2025: 39, 2026: 39. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-07-31 | 68 | 2012, 2013, 2014, 2015, 2016, 2017, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AMZN | 2016-03-31 | 2021-04-30 | 62 | 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 54 | 2012, 2013, 2014, 2015, 2016, 2025 |
| PME.AX | 2021-04-30 | 2026-04-30 | 51 | 2021, 2022, 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| PWR | 2023-04-28 | 2026-12-31 | 45 | 2023, 2024, 2025, 2026 |
| DOL.TO | 2013-05-31 | 2024-04-30 | 44 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 41 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| MPWR | 2016-04-29 | 2022-11-30 | 39 | 2016, 2017, 2018, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 38 | 2014, 2015, 2016, 2017, 2026 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| CCL-B.TO | 2015-01-30 | 2017-11-30 | 35 | 2015, 2016, 2017 |
| HTHT | 2016-12-30 | 2019-09-30 | 34 | 2016, 2017, 2018, 2019 |
| CPRT | 2017-07-31 | 2020-10-30 | 33 | 2017, 2018, 2019, 2020 |
| SMCI | 2015-02-27 | 2025-08-29 | 32 | 2015, 2016, 2024, 2025 |
| ILMN | 2014-04-30 | 2019-09-30 | 31 | 2014, 2015, 2016, 2019 |
| PANW | 2015-11-30 | 2025-05-30 | 30 | 2015, 2016, 2022, 2023, 2024, 2025 |
| ODFL | 2012-11-30 | 2023-06-30 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FTNT | 2015-11-30 | 2023-10-31 | 30 | 2015, 2016, 2021, 2022, 2023 |
| GMAB.CO | 2015-04-30 | 2021-10-29 | 30 | 2015, 2016, 2017, 2018, 2021 |
| SE | 2020-12-31 | 2026-05-29 | 30 | 2020, 2021, 2022, 2025, 2026 |
| CNC | 2012-11-30 | 2016-12-30 | 29 | 2012, 2013, 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 20, 2014: 19, 2015: 21, 2016: 21, 2017: 19, 2018: 20, 2019: 14, 2020: 17, 2021: 17, 2022: 19, 2023: 16, 2024: 21, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2021-06-30 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2016-08-31 | 36 | 2012, 2013, 2014, 2015, 2016 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-11-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2014-12-31 | 2025-06-30 | 28 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| FTAI | 2024-01-31 | 2026-03-31 | 26 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 24 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 22 | 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2021-04-30 | 22 | 2019, 2020, 2021 |
| PME.AX | 2022-06-30 | 2025-07-31 | 22 | 2022, 2023, 2024, 2025 |
| NFLX | 2014-04-30 | 2019-04-30 | 21 | 2014, 2016, 2017, 2018, 2019 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| REA.AX | 2013-02-28 | 2014-08-29 | 19 | 2013, 2014 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| CCL-B.TO | 2015-09-30 | 2017-06-30 | 18 | 2015, 2016, 2017 |
| AMZN | 2016-04-29 | 2018-09-28 | 18 | 2016, 2017, 2018 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 17 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| WTC.AX | 2022-05-31 | 2023-10-31 | 17 | 2022, 2023 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| INSM | 2025-01-31 | 2026-12-31 | 16 | 2025, 2026 |
| ALL.AX | 2017-01-31 | 2018-05-31 | 15 | 2017, 2018 |
| ATZ.TO | 2022-06-30 | 2026-11-30 | 15 | 2022, 2023, 2026 |
| DOL.TO | 2013-05-31 | 2024-04-30 | 15 | 2013, 2016, 2023, 2024 |
| URI | 2013-09-30 | 2024-06-28 | 15 | 2013, 2014, 2024 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| SMCI | 2015-02-27 | 2025-03-31 | 15 | 2015, 2016, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 20, 2014: 19, 2015: 21, 2016: 21, 2017: 19, 2018: 20, 2019: 14, 2020: 17, 2021: 17, 2022: 19, 2023: 16, 2024: 21, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2021-06-30 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2016-08-31 | 36 | 2012, 2013, 2014, 2015, 2016 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-11-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2014-12-31 | 2025-06-30 | 28 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| FTAI | 2024-01-31 | 2026-03-31 | 26 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 24 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 22 | 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2021-04-30 | 22 | 2019, 2020, 2021 |
| PME.AX | 2022-06-30 | 2025-07-31 | 22 | 2022, 2023, 2024, 2025 |
| NFLX | 2014-04-30 | 2019-04-30 | 21 | 2014, 2016, 2017, 2018, 2019 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| REA.AX | 2013-02-28 | 2014-08-29 | 19 | 2013, 2014 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| CCL-B.TO | 2015-09-30 | 2017-06-30 | 18 | 2015, 2016, 2017 |
| AMZN | 2016-04-29 | 2018-09-28 | 18 | 2016, 2017, 2018 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 17 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| WTC.AX | 2022-05-31 | 2023-10-31 | 17 | 2022, 2023 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| INSM | 2025-01-31 | 2026-12-31 | 16 | 2025, 2026 |
| ALL.AX | 2017-01-31 | 2018-05-31 | 15 | 2017, 2018 |
| ATZ.TO | 2022-06-30 | 2026-11-30 | 15 | 2022, 2023, 2026 |
| DOL.TO | 2013-05-31 | 2024-04-30 | 15 | 2013, 2016, 2023, 2024 |
| URI | 2013-09-30 | 2024-06-28 | 15 | 2013, 2014, 2024 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| SMCI | 2015-02-27 | 2025-03-31 | 15 | 2015, 2016, 2024, 2025 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 8, 2013: 18, 2014: 20, 2015: 19, 2016: 20, 2017: 19, 2018: 21, 2019: 17, 2020: 17, 2021: 19, 2022: 26, 2023: 21, 2024: 22, 2025: 18, 2026: 15. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-09-30 | 49 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-12-31 | 49 | 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-03-31 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 39 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AXON | 2013-08-30 | 2025-06-30 | 27 | 2013, 2014, 2015, 2019, 2020, 2024, 2025 |
| PANW | 2015-07-31 | 2023-11-30 | 25 | 2015, 2016, 2022, 2023 |
| 6857.T | 2020-01-31 | 2026-12-31 | 24 | 2020, 2021, 2025, 2026 |
| AVGO | 2014-11-28 | 2016-10-31 | 24 | 2014, 2015, 2016 |
| VEEV | 2017-05-31 | 2020-09-30 | 24 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2021-10-29 | 22 | 2018, 2019, 2020, 2021 |
| NFLX | 2014-04-30 | 2019-04-30 | 21 | 2014, 2016, 2017, 2018, 2019 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 21 | 2018, 2019, 2022, 2023 |
| ALL.AX | 2016-05-31 | 2018-01-31 | 20 | 2016, 2017, 2018 |
| MELI | 2017-07-31 | 2021-02-26 | 20 | 2017, 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| GILD | 2013-03-29 | 2014-10-31 | 19 | 2013, 2014 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| URI | 2013-03-29 | 2024-05-31 | 19 | 2013, 2014, 2023, 2024 |
| CSU.TO | 2012-11-30 | 2016-05-31 | 19 | 2012, 2013, 2014, 2015, 2016 |
| FTNT | 2019-02-28 | 2023-03-31 | 18 | 2019, 2020, 2021, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ULTA | 2012-11-30 | 2023-04-28 | 17 | 2012, 2013, 2016, 2017, 2022, 2023 |
| REGN | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| REA.AX | 2013-02-28 | 2014-05-30 | 16 | 2013, 2014 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| VRT | 2024-04-30 | 2025-10-31 | 16 | 2024, 2025 |
| INSM | 2025-02-28 | 2026-12-31 | 15 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 15 | 2018, 2019, 2021 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| ILMN | 2014-04-30 | 2015-08-31 | 13 | 2014, 2015 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 19 | 10 / 9 | 41% | 6.8% | 58% | +14.9% | +15.8% | 8 | 10 | 7 | 4 | 93 |
| 2020-02-19 | 28 | 23 / 5 | 38% | 6.2% | 61% | +19.8% | +21.5% | 11 | 17 | 8 | 6 | 21 |
| 2025-02-19 | 28 | 21 / 7 | 42% | 4.3% | 54% | +21.9% | +20.8% | 13 | 15 | 12 | 8 | 50 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% | yes | 2x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% | yes | 2x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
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
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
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
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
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
| FICO | 2021 | 2016-07-29 | 2016-07-29 | +1782% |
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
| ORLY | 2015 | 2011-12-30 | 2011-12-30 | +1923% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 722; with income statements: 721; with ≥ 40 quarters (10y): 643; median first quarter: 1997-02-01; median earnings rows: 116
- Tickers with usable quarters: 721; median quarters per ticker: 118; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
