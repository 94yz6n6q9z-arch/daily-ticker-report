# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:30 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 770 tickers with prices · 794 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7858 | +0.6% | +2.0% | +4.4% | +9.6% | 52% | +22.9% | +2.2% |
| 2 | 8114 | +0.3% | +0.9% | +1.9% | +4.6% | 52% | +17.9% | -2.8% |
| 3 | 8177 | +0.3% | +0.9% | +1.7% | +3.9% | 52% | +17.2% | -3.5% |
| 4 | 8200 | +0.3% | +1.0% | +1.9% | +4.6% | 53% | +18.0% | -2.8% |
| 5 | 8169 | +0.7% | +1.9% | +3.1% | +5.9% | 53% | +19.3% | -1.4% |
| 6 | 8011 | +0.5% | +1.4% | +3.3% | +7.6% | 56% | +21.0% | +0.1% |
| 7 | 7987 | +0.5% | +1.5% | +3.2% | +7.6% | 55% | +21.0% | +0.2% |
| 8 | 7884 | +0.7% | +2.2% | +4.4% | +8.0% | 53% | +21.4% | +0.6% |
| 9 | 7783 | +0.6% | +1.8% | +4.4% | +10.6% | 56% | +24.0% | +3.2% |
| 10 | 7505 | +1.0% | +3.0% | +6.1% | +12.2% | 54% | +25.6% | +4.9% |

Top decile minus bottom decile, 12M excess return: **+2.6 pp**; rank correlation of decile vs 12M excess: **0.65**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 73475 | 15.0% | 3.9% | 5.2% |
| Score decile 10 | 6883 | 22.5% | 6.8% | 9.1% |
| Score decile 1 | 7250 | 16.7% | 5.3% | 5.6% |
| Score top quintile ∩ buy state | 5356 | 21.8% | 6.7% | 7.6% |
| Score top decile ∩ buy state | 2755 | 22.8% | 7.6% | 8.7% |
| Financials lane top decile ∩ buy state | 440 | 14.8% | 0.9% | 6.1% |
| Current gates proxy | 8848 | 18.4% | 5.6% | 8.9% |
| Inflection (buy state + accelerating growth) | 10560 | 17.7% | 5.3% | 6.0% |
| Score top quintile ∩ buy state OR Inflection | 12629 | 17.8% | 5.0% | 5.9% |
| Buy state, any score (all tickers) | 30823 | 14.2% | 3.8% | 5.1% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +14.1% / 59% (n=3515)
- 2020–22: +2.2% / 45% (n=1553)
- 2023–26: +16.9% / 53% (n=1815)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 38915 | +0.6% / +0.2% | 51% | +1.6% / +0.4% | 51% | +7.3% / +1.2% | 52% | +0.1% | +1.0% |
| Caution | 20359 | +0.3% / +0.1% | 50% | +0.9% / +0.0% | 50% | +4.4% / +0.0% | 50% | -0.1% | -1.4% |
| Ignition | 16 | +3.5% / -1.2% | 50% | +15.2% / +7.2% | 56% | +24.0% / +8.9% | 56% | +3.2% | +18.1% |
| Pullback-buy | 230 | +1.0% / -1.4% | 46% | +2.5% / +0.3% | 52% | +14.1% / +0.7% | 51% | +0.8% | +8.3% |
| Breakout | 4054 | +0.5% / -0.1% | 49% | +1.3% / -0.0% | 50% | +7.4% / +1.5% | 52% | +0.1% | +2.1% |
| Confirmed trend | 28912 | +0.5% / +0.0% | 50% | +1.5% / +0.2% | 51% | +6.8% / +1.6% | 52% | +0.1% | +1.4% |
| Base | 30675 | +0.2% / +0.0% | 50% | +0.8% / +0.2% | 51% | +3.3% / +0.4% | 51% | -0.2% | -2.0% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4415 | +0.7% | +2.1% | +11.1% | 55% |
| Caution | 2417 | +0.7% | +2.2% | +10.9% | 55% |
| Pullback-buy | 48 | +1.3% | +4.2% | +24.7% | 61% |
| Breakout | 703 | +0.8% | +1.1% | +11.1% | 52% |
| Confirmed trend | 4922 | +1.0% | +3.1% | +12.9% | 56% |
| Base | 2809 | +0.7% | +1.8% | +9.2% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.9% | +39.4% | 0.58 | -43.8% | 46% | 3 |
| Financials lane: top quintile ∩ Buy state | +16.5% | +20.1% | 0.86 | -22.9% | 57% | 6 |
| Score top decile | +25.0% | +18.9% | 1.29 | -32.8% | 66% | 41 |
| Score top quintile ∩ Buy state | +25.4% | +19.5% | 1.27 | -30.2% | 66% | 31 |
| Score top decile ∩ Buy state | +28.3% | +20.5% | 1.33 | -27.2% | 68% | 16 |
| Score top decile ∩ Confirmed trend | +30.2% | +21.0% | 1.37 | -27.1% | 68% | 14 |
| Buy state only (all tickers) | +18.9% | +14.1% | 1.30 | -19.6% | 65% | 184 |
| Inflection (buy state + accelerating growth) | +22.3% | +16.3% | 1.32 | -28.0% | 64% | 63 |
| Score top quintile ∩ Buy state OR Inflection | +22.1% | +16.0% | 1.33 | -27.0% | 63% | 75 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.5% | +18.2% | 1.44 | -21.8% | 67% | 56 |
| 12-1 momentum top decile (all) | +27.3% | +19.9% | 1.33 | -25.4% | 71% | 68 |
| Scored universe (equal weight) | +19.9% | +14.9% | 1.30 | -24.7% | 68% | 440 |
| All tickers (equal weight) | +18.0% | +14.4% | 1.23 | -22.9% | 69% | 680 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +27.4% | +20.2% | 1.31 | -27.2% | 65% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +28.8% | +20.7% | 1.34 | -27.1% | 64% | 14 |
| Score top decile + NDX storm-warning regime | +24.3% | +17.4% | 1.35 | -21.2% | 63% | 41 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.7% | +15.6% | 1.40 | -19.1% | 62% | 63 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.5% | +13.5% | 1.39 | -17.0% | 64% | 440 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +27.7% | +20.2% | 1.33 | -27.2% | 65% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +29.1% | +20.7% | 1.35 | -27.1% | 64% | 14 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.8% | +17.3% | 1.38 | -21.2% | 63% | 41 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.6% | +15.8% | 1.38 | -19.5% | 62% | 63 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.5% | +13.7% | 1.37 | -21.3% | 65% | 440 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1139** across 562 tickers (882 episodes in names with fundamentals). Median gain 178%, median length 596 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1139 | 91% | **78%** | 47% | 48% |
| Technical buy state (any) | with fundamentals | 882 | 93% | **79%** | 48% | 48% |
| Score top quintile | with fundamentals | 882 | 52% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 882 | 45% | **33%** | 19% | 37% |
| Current gates proxy | with fundamentals | 882 | 43% | **29%** | 21% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 882 | 80% | **60%** | 34% | 41% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 882 | 83% | **65%** | 37% | 43% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1105): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 56 | 41% | 73% | 77% | 91% |
| 2013 | 19 | 74% | 74% | 84% | 95% |
| 2014 | 25 | 48% | 48% | 64% | 92% |
| 2015 | 19 | 74% | 100% | 100% | 100% |
| 2016 | 61 | 44% | 80% | 84% | 93% |
| 2017 | 29 | 52% | 72% | 76% | 90% |
| 2018 | 29 | 52% | 86% | 86% | 90% |
| 2019 | 45 | 56% | 71% | 80% | 89% |
| 2020 | 237 | 15% | 52% | 55% | 76% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 107 | 36% | 47% | 52% | 58% |
| 2023 | 77 | 31% | 70% | 71% | 86% |
| 2024 | 82 | 43% | 63% | 72% | 84% |
| 2025 | 78 | 15% | 47% | 50% | 74% |
| 2026 | 12 | 0% | 0% | 0% | 0% |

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
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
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
| 1548.HK | 2015-12-30 | 2018-01-29 | +2338% | 2016-10-31 | 39% | 2016-10-31 | 39% | yes | -33% |
| 1888.HK | 2024-03-07 | 2026-06-25 | +2335% | – |  | 2025-05-30 | 50% | yes | -72% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-11-30 | 35% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| 2331.HK | 2017-04-26 | 2021-09-07 | +2164% | 2018-03-30 | 59% | 2019-08-30 | 17% | yes | -18% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| PWR | 2020-01-31 | 2026-05-06 | +1934% | – |  | 2020-10-30 | 61% | yes | -15% |
| TSLA | 2019-02-12 | 2021-11-04 | +1872% | 2020-10-30 | 12% | 2020-04-30 | 37% | yes | -24% |
| FUTU | 2019-06-17 | 2021-02-16 | +1835% | 2020-05-29 | 60% | 2020-05-29 | 60% | yes | -26% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +29.7% | -40.2% | 2026-11-23 | 1.25 | 1187 | 36% | +8.5% | -3.2% | 7% | 0% | 49 / 89 | 19.6 | 36 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.9% | -38.4% | 2026-11-20 | 1.22 | 1187 | 36% | +8.5% | -3.2% | 7% | 0% | 49 / 89 | 19.6 | 36 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -35.9% | 2026-11-23 | 1.27 | 1027 | 38% | +9.4% | -2.6% | 8% | 0% | 64 / 98 | 18.7 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.2% | -39.5% | 2023-05-02 | 1.28 | 694 | 43% | +13.9% | -3.4% | 13% | 1% | 96 / 135 | 17.7 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -39.2% | 2023-05-02 | 1.28 | 694 | 43% | +13.9% | -3.4% | 13% | 1% | 96 / 135 | 17.7 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -37.5% | 2023-05-02 | 1.19 | 619 | 42% | +11.6% | -3.9% | 11% | 0% | 96 / 135 | 15.7 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.6% | -33.4% | 2026-11-20 | 1.29 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.5% | -31.9% | 2023-05-02 | 1.31 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.8% | -33.1% | 2023-05-02 | 1.31 | 562 | 48% | +18.1% | -1.2% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -35.3% | 2023-05-03 | 1.14 | 528 | 45% | +14.0% | -2.3% | 12% | 1% | 114 / 156 | 15.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +29.9% | -31.7% | 2023-05-02 | 1.32 | 685 | 47% | +17.1% | -1.9% | 13% | 2% | 123 / 166 | 20.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +29.9% | -31.7% | 2023-05-02 | 1.33 | 694 | 47% | +17.3% | -1.8% | 13% | 2% | 126 / 166 | 21.2 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +27.4% | -30.4% | 2023-05-02 | 1.29 | 563 | 50% | +29.7% | -0.1% | 18% | 5% | 188 / 317 | 32.7 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +28.3% | -33.3% | 2023-05-02 | 1.27 | 533 | 48% | +24.6% | -1.7% | 17% | 4% | 163 / 270 | 26.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +30.4% | -35.2% | 2026-11-20 | 1.26 | 570 | 48% | +19.3% | -1.3% | 15% | 3% | 140 / 194 | 20.2 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +29.8% | -34.5% | 2026-11-20 | 1.26 | 576 | 48% | +19.5% | -1.5% | 15% | 3% | 136 / 188 | 19.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +30.3% | -33.8% | 2026-11-20 | 1.27 | 591 | 47% | +20.1% | -1.9% | 15% | 3% | 128 / 184 | 20.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.1% | -31.5% | 2023-05-02 | 1.28 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.4% | -32.1% | 2019-03-06 | 1.17 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.9% | -36.8% | 2023-05-02 | 1.24 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.1% | -42.4% | 2022-10-12 | 1.21 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +23.3% | -41.7% | 2026-11-20 | 1.10 | 581 | 49% | +9.8% | -0.7% | 10% | 1% | 87 / 131 | 14.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +28.5% | -30.7% | 2023-05-02 | 1.24 | 575 | 47% | +13.5% | -1.8% | 14% | 2% | 108 / 154 | 16.7 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +28.5% | -35.1% | 2023-05-24 | 1.20 | 475 | 44% | +15.3% | -2.5% | 12% | 1% | 105 / 155 | 14.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +28.4% | -31.9% | 2023-05-02 | 1.23 | 537 | 47% | +16.4% | -1.8% | 13% | 1% | 123 / 165 | 16.7 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +32.3% | -30.3% | 2026-11-20 | 1.35 | 513 | 47% | +18.2% | -1.9% | 14% | 2% | 126 / 166 | 16.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +31.0% | -29.4% | 2023-02-22 | 1.32 | 470 | 47% | +17.5% | -1.9% | 14% | 1% | 126 / 166 | 14.7 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +32.4% | -31.9% | 2026-11-25 | 1.33 | 452 | 48% | +18.7% | -1.5% | 14% | 1% | 126 / 162 | 13.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.8% | -28.3% | 2023-05-02 | 1.49 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.1% | -29.5% | 2023-04-27 | 1.50 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +25.1% | -32.3% | 2023-05-02 | 1.19 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +27.6% | -29.7% | 2023-05-02 | 1.25 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +24.7% | -34.0% | 2023-05-02 | 1.17 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +26.3% | -28.2% | 2026-12-14 | 1.24 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +38.6% | -39.1% | 2023-05-02 | 1.34 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +32.7% | -35.9% | 2023-05-02 | 1.28 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +32.4% | -35.8% | 2023-05-02 | 1.29 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +30.8% | -31.9% | 2023-05-02 | 1.30 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +32.4% | -31.9% | 2023-05-02 | 1.34 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +35.6% | -31.9% | 2023-05-02 | 1.40 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +34.0% | -31.9% | 2023-05-02 | 1.38 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +37.2% | -31.9% | 2023-05-02 | 1.43 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +36.8% | -31.9% | 2023-05-02 | 1.42 | 642 | 47% | +17.2% | -1.7% | 14% | 2% | 112 / 156 | 18.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +33.1% | -31.9% | 2023-05-02 | 1.36 | 649 | 47% | +17.6% | -1.6% | 13% | 2% | 101 / 151 | 18.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +36.7% | -31.9% | 2023-05-02 | 1.43 | 649 | 47% | +17.6% | -1.6% | 13% | 2% | 101 / 151 | 18.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +37.9% | -31.9% | 2023-05-02 | 1.45 | 649 | 47% | +17.6% | -1.6% | 13% | 2% | 101 / 151 | 18.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +38.0% | -31.9% | 2023-05-02 | 1.45 | 649 | 47% | +17.6% | -1.6% | 13% | 2% | 101 / 151 | 18.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +30.4% | -33.3% | 2023-03-10 | 1.26 | 583 | 46% | +16.9% | -1.9% | 14% | 2% | 127 / 166 | 17.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +37.4% | -33.3% | 2023-03-10 | 1.38 | 583 | 46% | +16.9% | -1.9% | 14% | 2% | 127 / 166 | 17.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +38.5% | -31.9% | 2023-05-02 | 1.43 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.7% | -39.1% | 2023-05-02 | 1.22 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.4% | -39.1% | 2023-05-02 | 1.26 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +31.0% | -36.8% | 2023-02-22 | 1.28 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +31.7% | -39.1% | 2023-05-02 | 1.22 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.3% | -39.1% | 2023-05-02 | 1.25 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +32.7% | -31.8% | 2023-05-02 | 1.26 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +39.8% | -31.8% | 2023-05-02 | 1.39 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +41.6% | -31.8% | 2023-05-02 | 1.43 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +38.8% | -31.6% | 2026-11-20 | 1.43 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +39.8% | -31.8% | 2023-05-02 | 1.39 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.4% | -31.8% | 2023-05-02 | 1.42 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.5% | -31.9% | 2023-05-02 | 1.31 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +36.1% | -31.6% | 2026-11-20 | 1.35 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +38.0% | -31.6% | 2026-11-20 | 1.38 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.3% | -31.6% | 2026-11-20 | 1.39 | 562 | 47% | +17.7% | -1.7% | 14% | 2% | 126 / 166 | 17.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +43.0% | -28.3% | 2023-05-02 | 1.60 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.6% | -29.5% | 2023-10-26 | 1.59 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +45.4% | -29.7% | 2023-10-26 | 1.58 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +42.6% | -29.0% | 2026-11-20 | 1.58 | 753 | 49% | +22.2% | -0.3% | 16% | 1% | 127 / 169 | 24.0 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.2% | -29.5% | 2023-10-26 | 1.58 | 753 | 49% | +22.2% | -0.3% | 16% | 1% | 127 / 169 | 24.0 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +42.7% | -31.4% | 2026-11-20 | 1.58 | 726 | 50% | +22.6% | -0.2% | 16% | 1% | 137 / 178 | 24.2 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.3% | -31.4% | 2026-11-20 | 1.57 | 726 | 50% | +22.6% | -0.2% | 16% | 1% | 137 / 178 | 24.2 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +41.3% | -34.3% | 2026-11-20 | 1.54 | 761 | 48% | +22.0% | -0.8% | 16% | 1% | 132 / 174 | 24.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.9% | -34.3% | 2026-11-20 | 1.53 | 761 | 48% | +22.0% | -0.8% | 16% | 1% | 132 / 174 | 24.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +37.8% | -27.7% | 2026-11-20 | 1.50 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +38.0% | -29.0% | 2023-05-02 | 1.50 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +40.5% | -29.5% | 2023-10-26 | 1.53 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +40.5% | -29.7% | 2023-10-26 | 1.52 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +42.3% | -29.5% | 2023-10-26 | 1.55 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +42.3% | -29.7% | 2023-10-26 | 1.54 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.7% | -29.5% | 2023-10-26 | 1.57 | 752 | 50% | +20.1% | -0.2% | 15% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.7% | -29.7% | 2023-10-26 | 1.56 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 123 / 164 | 23.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.2% | -34.5% | 2026-11-20 | 1.34 | 657 | 47% | +18.0% | -1.6% | 14% | 2% | 131 / 170 | 20.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.6% | -32.3% | 2026-11-20 | 1.34 | 657 | 47% | +18.0% | -1.6% | 14% | 2% | 131 / 170 | 20.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -33.4% | 2026-11-20 | 1.31 | 659 | 46% | +15.2% | -1.7% | 12% | 1% | 118 / 157 | 19.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +31.6% | -42.2% | 2022-10-12 | 1.24 | 657 | 47% | +18.0% | -1.6% | 14% | 2% | 131 / 170 | 20.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.3% | -32.3% | 2026-11-20 | 1.45 | 657 | 47% | +18.0% | -1.6% | 14% | 2% | 131 / 170 | 20.6 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.9% | -36.8% | 2023-05-02 | 1.23 | 550 | 45% | +16.0% | -3.2% | 12% | 1% | 112 / 156 | 16.5 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.1% | -36.4% | 2023-05-02 | 1.22 | 550 | 45% | +16.0% | -3.2% | 12% | 1% | 112 / 156 | 16.5 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -34.0% | 2023-05-02 | 1.24 | 511 | 48% | +15.4% | -1.8% | 13% | 1% | 115 / 154 | 15.1 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +33.8% | -34.0% | 2023-05-02 | 1.34 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.9% | -32.9% | 2023-05-02 | 1.33 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.2% | -35.6% | 2023-05-02 | 1.32 | 587 | 49% | +18.6% | -0.5% | 14% | 1% | 123 / 174 | 18.7 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.5% | -32.4% | 2023-05-02 | 1.30 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +25.0% | -32.0% | 2023-05-02 | 1.19 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +28.6% | -37.5% | 2023-05-02 | 1.26 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.1% | -42.5% | 2022-06-14 | 1.22 | 569 | 50% | +21.4% | +0.0% | 15% | 2% | 153 / 193 | 20.2 | 36 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +27.8% | -39.3% | 2026-11-25 | 1.17 | 1114 | 35% | +7.4% | -3.4% | 7% | 0% | 50 / 89 | 18.3 | 34 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +26.7% | -37.5% | 2026-11-25 | 1.16 | 1114 | 35% | +7.4% | -3.4% | 7% | 0% | 50 / 89 | 18.3 | 34 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -36.1% | 2026-11-25 | 1.18 | 964 | 37% | +8.1% | -3.0% | 7% | 0% | 66 / 98 | 17.3 | 34 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.6% | -35.1% | 2023-02-23 | 1.18 | 668 | 42% | +11.9% | -3.4% | 12% | 1% | 93 / 134 | 16.7 | 34 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -34.6% | 2023-05-02 | 1.20 | 668 | 42% | +11.9% | -3.4% | 12% | 1% | 93 / 134 | 16.7 | 34 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -34.7% | 2023-02-24 | 1.11 | 589 | 41% | +10.5% | -4.2% | 11% | 0% | 93 / 134 | 14.8 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.3% | -30.0% | 2026-11-20 | 1.24 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.4% | -29.3% | 2026-11-20 | 1.25 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.2% | -30.2% | 2023-02-22 | 1.24 | 537 | 49% | +16.3% | -1.1% | 14% | 2% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.9% | 2026-11-25 | 1.08 | 504 | 44% | +12.0% | -2.8% | 12% | 0% | 107 / 153 | 14.4 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.7% | -28.4% | 2023-02-21 | 1.21 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.7% | -32.8% | 2019-03-06 | 1.09 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.3% | -36.9% | 2023-02-21 | 1.17 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.2% | -38.4% | 2022-10-12 | 1.16 | 537 | 48% | +16.1% | -1.2% | 14% | 1% | 121 / 165 | 16.6 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.2% | -25.4% | 2023-02-24 | 1.44 | 720 | 51% | +19.0% | +0.2% | 14% | 1% | 120 / 162 | 21.8 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.0% | -26.9% | 2023-02-24 | 1.43 | 720 | 50% | +18.6% | +0.2% | 14% | 1% | 120 / 162 | 21.8 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.1% | -28.3% | 2023-10-27 | 1.52 | 720 | 51% | +19.0% | +0.2% | 14% | 1% | 120 / 162 | 21.8 | 34 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.0% | -29.9% | 2023-10-27 | 1.49 | 720 | 50% | +18.6% | +0.2% | 14% | 1% | 120 / 162 | 21.8 | 34 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.6% | -31.7% | 2026-11-20 | 1.24 | 625 | 48% | +15.9% | -1.9% | 13% | 1% | 125 / 168 | 19.4 | 34 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.5% | -29.0% | 2026-11-20 | 1.25 | 625 | 48% | +15.9% | -1.9% | 13% | 1% | 125 / 168 | 19.4 | 34 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -31.0% | 2026-12-16 | 1.19 | 633 | 45% | +13.1% | -2.8% | 12% | 0% | 109 / 154 | 17.9 | 34 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.5% | -34.6% | 2026-11-25 | 1.16 | 508 | 47% | +13.5% | -1.8% | 12% | 1% | 113 / 154 | 14.7 | 34 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.3% | -31.5% | 2023-02-24 | 1.16 | 508 | 47% | +13.5% | -1.8% | 12% | 1% | 113 / 154 | 14.7 | 34 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -31.0% | 2026-12-21 | 1.17 | 470 | 48% | +13.1% | -1.6% | 11% | 1% | 112 / 151 | 13.4 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +30.3% | -30.3% | 2026-11-20 | 1.23 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -28.0% | 2026-11-20 | 1.22 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -28.2% | 2023-02-24 | 1.20 | 566 | 47% | +16.0% | -0.9% | 13% | 1% | 122 / 172 | 17.8 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.3% | 2018-12-24 | 1.18 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -31.9% | 2019-03-06 | 1.06 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.8% | -35.6% | 2023-02-22 | 1.12 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +28.3% | -43.0% | 2022-06-14 | 1.10 | 555 | 47% | +18.8% | -1.4% | 14% | 1% | 151 / 189 | 19.2 | 34 |
| G14.Q75.G67 | daily | Caution/Exit | drift | storm | +29.4% | -42.4% | 2026-11-20 | 1.23 | 1126 | 36% | +8.9% | -3.1% | 8% | 0% | 50 / 89 | 18.6 | 34 |
| G14.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.6% | -40.7% | 2026-11-20 | 1.20 | 1126 | 36% | +8.9% | -3.1% | 8% | 0% | 50 / 89 | 18.6 | 34 |
| G14.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -38.1% | 2026-11-20 | 1.22 | 974 | 38% | +9.6% | -2.6% | 8% | 0% | 66 / 98 | 17.7 | 34 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.3% | -40.0% | 2023-05-02 | 1.27 | 661 | 42% | +13.8% | -3.7% | 13% | 1% | 95 / 133 | 16.5 | 34 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -39.5% | 2023-05-02 | 1.27 | 661 | 42% | +13.8% | -3.7% | 13% | 1% | 95 / 133 | 16.5 | 34 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -37.8% | 2023-05-02 | 1.16 | 588 | 42% | +11.3% | -4.1% | 11% | 0% | 96 / 133 | 14.7 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.4% | -34.7% | 2026-11-20 | 1.28 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.3% | -32.5% | 2026-11-20 | 1.30 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.8% | -33.9% | 2023-05-02 | 1.30 | 533 | 48% | +18.3% | -1.1% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -46.5% | 2026-11-20 | 1.11 | 497 | 45% | +13.9% | -2.3% | 13% | 1% | 115 / 154 | 14.4 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.1% | -32.1% | 2023-05-02 | 1.27 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.6% | -32.2% | 2019-03-06 | 1.17 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.9% | -37.3% | 2023-05-02 | 1.23 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.0% | -42.9% | 2022-10-12 | 1.21 | 533 | 47% | +17.9% | -1.7% | 14% | 2% | 126 / 164 | 16.5 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.9% | -30.6% | 2026-11-20 | 1.49 | 721 | 50% | +20.4% | -0.1% | 15% | 1% | 123 / 163 | 22.2 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.4% | -30.0% | 2026-11-20 | 1.50 | 721 | 50% | +20.2% | +0.6% | 15% | 1% | 123 / 163 | 22.2 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.1% | -30.6% | 2026-11-20 | 1.57 | 721 | 50% | +20.4% | -0.1% | 15% | 1% | 123 / 163 | 22.2 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.2% | -30.0% | 2023-05-02 | 1.57 | 721 | 50% | +20.2% | +0.6% | 15% | 1% | 123 / 163 | 22.2 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.0% | -36.6% | 2026-11-20 | 1.32 | 626 | 47% | +18.2% | -2.1% | 14% | 2% | 127 / 167 | 19.4 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.3% | -34.6% | 2026-11-20 | 1.31 | 626 | 47% | +18.2% | -2.1% | 14% | 2% | 127 / 167 | 19.4 | 34 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -38.1% | 2026-11-20 | 1.26 | 627 | 46% | +15.3% | -1.9% | 13% | 1% | 114 / 154 | 17.9 | 34 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.6% | -36.9% | 2023-05-02 | 1.21 | 528 | 45% | +15.9% | -3.4% | 12% | 1% | 112 / 154 | 15.6 | 34 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.7% | -36.4% | 2023-05-02 | 1.19 | 528 | 45% | +15.9% | -3.4% | 12% | 1% | 112 / 154 | 15.6 | 34 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -35.6% | 2023-05-02 | 1.21 | 492 | 48% | +15.1% | -1.7% | 12% | 1% | 113 / 152 | 14.4 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | drift | storm | +33.8% | -36.3% | 2026-11-20 | 1.32 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.7% | -34.8% | 2026-11-20 | 1.31 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.3% | -37.9% | 2023-05-02 | 1.28 | 556 | 48% | +18.8% | -0.8% | 14% | 1% | 123 / 171 | 17.6 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.5% | -34.3% | 2023-05-02 | 1.28 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +25.0% | -34.1% | 2023-05-02 | 1.17 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +28.6% | -38.8% | 2023-05-02 | 1.24 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.0% | -42.3% | 2022-06-14 | 1.22 | 541 | 49% | +21.7% | -0.4% | 15% | 2% | 153 / 189 | 18.9 | 34 |
| G14.U100.G67 | daily | Caution/Exit | drift | storm | +27.3% | -41.5% | 2026-11-20 | 1.14 | 1057 | 34% | +7.2% | -3.4% | 6% | 0% | 50 / 87 | 17.0 | 32 |
| G14.U100.G67 | daily | Caution/Exit | monthly EW | storm | +26.0% | -39.7% | 2026-11-20 | 1.13 | 1057 | 34% | +7.2% | -3.4% | 6% | 0% | 50 / 87 | 17.0 | 32 |
| G14.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -39.0% | 2026-11-20 | 1.14 | 909 | 36% | +7.9% | -3.0% | 7% | 0% | 66 / 96 | 16.1 | 32 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.1% | -35.1% | 2023-02-23 | 1.16 | 624 | 42% | +11.2% | -3.3% | 11% | 1% | 95 / 132 | 15.5 | 32 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -34.4% | 2023-02-23 | 1.18 | 624 | 42% | +11.2% | -3.3% | 11% | 1% | 95 / 132 | 15.5 | 32 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -39.1% | 2026-11-20 | 1.04 | 548 | 41% | +9.4% | -4.2% | 10% | 0% | 93 / 131 | 13.6 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.0% | -30.4% | 2026-11-20 | 1.23 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.1% | -28.3% | 2023-02-21 | 1.24 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.7% | -30.3% | 2023-02-22 | 1.22 | 504 | 49% | +15.5% | -0.7% | 13% | 2% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -42.9% | 2026-11-20 | 1.03 | 472 | 44% | +11.0% | -2.9% | 11% | 0% | 106 / 150 | 13.3 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.6% | -28.3% | 2023-02-21 | 1.20 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.7% | -32.9% | 2019-03-06 | 1.09 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.0% | -38.3% | 2023-02-21 | 1.16 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.2% | -42.8% | 2022-10-12 | 1.14 | 504 | 48% | +15.5% | -1.3% | 13% | 1% | 121 / 163 | 15.5 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.4% | -25.9% | 2026-11-20 | 1.41 | 692 | 51% | +18.5% | +0.2% | 14% | 1% | 120 / 160 | 20.9 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.2% | -26.9% | 2023-02-24 | 1.40 | 692 | 50% | +18.1% | +0.6% | 14% | 1% | 120 / 160 | 20.9 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.2% | -27.3% | 2023-10-26 | 1.50 | 692 | 51% | +18.5% | +0.2% | 14% | 1% | 120 / 160 | 20.9 | 32 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.0% | -29.1% | 2023-10-26 | 1.46 | 692 | 50% | +18.1% | +0.6% | 14% | 1% | 120 / 160 | 20.9 | 32 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.5% | -33.6% | 2026-11-20 | 1.23 | 593 | 48% | +15.6% | -1.9% | 13% | 2% | 124 / 166 | 18.3 | 32 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.3% | -31.1% | 2026-11-20 | 1.23 | 593 | 48% | +15.6% | -1.9% | 13% | 2% | 124 / 166 | 18.3 | 32 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -35.1% | 2026-11-20 | 1.14 | 598 | 45% | +12.7% | -2.8% | 12% | 1% | 108 / 151 | 16.7 | 32 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.8% | -35.2% | 2026-11-20 | 1.13 | 482 | 47% | +13.1% | -1.8% | 11% | 1% | 112 / 153 | 14.0 | 32 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.6% | -32.2% | 2026-11-20 | 1.13 | 482 | 47% | +13.1% | -1.8% | 11% | 1% | 112 / 153 | 14.0 | 32 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -33.0% | 2026-12-21 | 1.12 | 445 | 48% | +12.5% | -1.5% | 11% | 1% | 113 / 152 | 12.8 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | drift | storm | +29.9% | -33.7% | 2026-11-20 | 1.21 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -31.9% | 2026-11-20 | 1.20 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G14.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -30.4% | 2026-11-20 | 1.16 | 534 | 47% | +15.4% | -0.9% | 12% | 1% | 122 / 168 | 16.5 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -28.9% | 2026-11-20 | 1.16 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.3% | -32.3% | 2019-03-06 | 1.05 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.7% | -34.9% | 2023-02-22 | 1.12 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | none | +28.0% | -42.8% | 2022-06-14 | 1.10 | 523 | 48% | +18.4% | -1.4% | 13% | 1% | 151 / 186 | 17.9 | 32 |
| G13.Q75.G67 | daily | Caution/Exit | drift | storm | +29.2% | -43.3% | 2026-11-20 | 1.22 | 1076 | 36% | +8.9% | -3.2% | 8% | 0% | 50 / 89 | 17.8 | 31 |
| G13.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.5% | -41.7% | 2026-11-20 | 1.19 | 1076 | 36% | +8.9% | -3.2% | 8% | 0% | 50 / 89 | 17.8 | 31 |
| G13.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -38.9% | 2026-11-20 | 1.24 | 928 | 38% | +9.8% | -2.7% | 8% | 0% | 66 / 98 | 17.0 | 31 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.3% | -36.0% | 2023-05-02 | 1.26 | 634 | 42% | +13.7% | -4.1% | 13% | 1% | 94 / 133 | 15.9 | 31 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -35.5% | 2023-05-02 | 1.25 | 634 | 42% | +13.7% | -4.1% | 13% | 1% | 94 / 133 | 15.9 | 31 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -35.3% | 2026-11-20 | 1.16 | 563 | 42% | +11.6% | -4.1% | 12% | 0% | 95 / 133 | 14.1 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.4% | -33.3% | 2026-11-20 | 1.28 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.3% | -31.0% | 2026-11-20 | 1.30 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.0% | -31.6% | 2023-02-22 | 1.31 | 513 | 47% | +18.1% | -1.3% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -42.7% | 2026-11-20 | 1.15 | 477 | 45% | +14.3% | -2.4% | 13% | 1% | 115 / 154 | 13.9 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.2% | -29.5% | 2023-02-21 | 1.27 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.8% | -32.5% | 2019-03-06 | 1.18 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.1% | -35.1% | 2023-02-21 | 1.24 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.3% | -42.5% | 2022-10-12 | 1.22 | 513 | 47% | +17.7% | -1.9% | 14% | 2% | 123 / 164 | 15.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.5% | -28.1% | 2026-11-20 | 1.48 | 701 | 50% | +20.3% | -0.2% | 15% | 1% | 123 / 163 | 21.6 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.3% | -27.9% | 2026-11-20 | 1.50 | 701 | 50% | +20.2% | +0.0% | 15% | 1% | 123 / 163 | 21.6 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.2% | -28.1% | 2026-11-20 | 1.55 | 701 | 50% | +20.3% | -0.2% | 15% | 1% | 123 / 163 | 21.6 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.7% | -27.9% | 2023-02-22 | 1.56 | 701 | 50% | +20.2% | +0.0% | 15% | 1% | 123 / 163 | 21.6 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.7% | -36.2% | 2026-11-20 | 1.31 | 602 | 46% | +18.1% | -2.5% | 14% | 2% | 128 / 168 | 18.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.0% | -34.1% | 2026-11-20 | 1.30 | 602 | 46% | +18.1% | -2.5% | 14% | 2% | 128 / 168 | 18.8 | 31 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -37.3% | 2026-11-20 | 1.24 | 601 | 45% | +15.2% | -2.5% | 13% | 1% | 116 / 155 | 17.2 | 31 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.5% | -36.3% | 2023-05-02 | 1.21 | 497 | 44% | +16.0% | -3.6% | 12% | 1% | 112 / 153 | 14.6 | 31 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.7% | -35.8% | 2023-05-02 | 1.20 | 497 | 44% | +16.0% | -3.6% | 12% | 1% | 112 / 153 | 14.6 | 31 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -34.9% | 2023-05-02 | 1.21 | 464 | 48% | +15.6% | -1.7% | 12% | 1% | 113 / 152 | 13.5 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | drift | storm | +32.8% | -36.3% | 2026-11-20 | 1.29 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.5% | -34.8% | 2026-11-20 | 1.27 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -39.2% | 2023-05-04 | 1.20 | 534 | 46% | +18.1% | -1.6% | 13% | 1% | 123 / 170 | 16.7 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.4% | -34.3% | 2023-05-02 | 1.23 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.9% | -34.1% | 2023-05-02 | 1.13 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.6% | -38.3% | 2023-05-02 | 1.20 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.1% | -42.3% | 2022-06-14 | 1.19 | 522 | 48% | +21.6% | -1.1% | 15% | 2% | 152 / 188 | 18.1 | 31 |
| G13.U100.G67 | daily | Caution/Exit | drift | storm | +28.1% | -42.1% | 2026-11-20 | 1.16 | 992 | 35% | +7.6% | -3.4% | 7% | 0% | 49 / 88 | 16.1 | 30 |
| G13.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.1% | -40.3% | 2026-11-20 | 1.15 | 992 | 35% | +7.6% | -3.4% | 7% | 0% | 49 / 88 | 16.1 | 30 |
| G13.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -41.1% | 2026-11-20 | 1.15 | 846 | 37% | +8.4% | -2.8% | 7% | 0% | 66 / 97 | 15.1 | 30 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.8% | -35.3% | 2023-02-23 | 1.20 | 572 | 43% | +11.8% | -3.1% | 12% | 1% | 96 / 134 | 14.4 | 30 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.6% | -34.4% | 2023-02-23 | 1.22 | 572 | 43% | +11.8% | -3.1% | 12% | 1% | 96 / 134 | 14.4 | 30 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -38.0% | 2026-11-20 | 1.09 | 500 | 42% | +10.1% | -4.1% | 11% | 0% | 97 / 135 | 12.7 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.7% | -31.7% | 2026-11-20 | 1.27 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.0% | -29.8% | 2026-03-30 | 1.29 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.5% | -30.3% | 2026-03-30 | 1.26 | 465 | 49% | +16.5% | -0.3% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -41.1% | 2026-11-20 | 1.08 | 433 | 45% | +11.9% | -2.6% | 12% | 0% | 110 / 153 | 12.5 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.3% | -27.9% | 2023-02-21 | 1.25 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.3% | -32.8% | 2019-03-06 | 1.13 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.7% | -37.9% | 2023-02-21 | 1.20 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.1% | -42.4% | 2022-10-12 | 1.19 | 465 | 49% | +16.3% | -0.7% | 14% | 2% | 124 / 165 | 14.4 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.8% | -26.0% | 2026-11-20 | 1.45 | 652 | 51% | +19.3% | +0.8% | 14% | 1% | 122 / 162 | 20.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.6% | -26.5% | 2023-02-24 | 1.43 | 652 | 51% | +18.9% | +1.4% | 14% | 1% | 122 / 162 | 20.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.8% | -27.1% | 2023-10-26 | 1.53 | 652 | 51% | +19.3% | +0.8% | 14% | 1% | 122 / 162 | 20.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.6% | -28.2% | 2023-10-26 | 1.50 | 652 | 51% | +18.9% | +1.4% | 14% | 1% | 122 / 162 | 20.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.3% | -32.0% | 2026-11-20 | 1.24 | 552 | 48% | +16.1% | -1.9% | 13% | 2% | 124 / 166 | 17.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.0% | -29.5% | 2026-11-20 | 1.24 | 552 | 48% | +16.1% | -1.9% | 13% | 2% | 124 / 166 | 17.0 | 30 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -33.6% | 2026-11-20 | 1.17 | 554 | 45% | +13.2% | -2.7% | 12% | 1% | 109 / 152 | 15.6 | 30 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.2% | -35.9% | 2026-11-20 | 1.11 | 447 | 46% | +13.2% | -2.0% | 11% | 1% | 112 / 152 | 13.0 | 30 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.3% | -32.8% | 2026-11-20 | 1.12 | 447 | 46% | +13.2% | -2.0% | 11% | 1% | 112 / 152 | 13.0 | 30 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.6% | 2026-12-21 | 1.10 | 411 | 47% | +12.5% | -1.8% | 11% | 1% | 112 / 150 | 11.8 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | drift | storm | +30.6% | -32.4% | 2026-11-20 | 1.22 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -30.6% | 2026-11-20 | 1.20 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -30.6% | 2023-02-24 | 1.17 | 497 | 46% | +15.7% | -1.4% | 13% | 1% | 123 / 168 | 15.4 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.5% | -28.3% | 2018-12-24 | 1.16 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -33.4% | 2019-03-06 | 1.05 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.1% | -36.6% | 2023-02-22 | 1.11 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | none | +28.6% | -43.3% | 2022-06-14 | 1.10 | 487 | 47% | +18.6% | -1.6% | 13% | 1% | 151 / 185 | 16.7 | 30 |
| G12.Q75.G67 | daily | Caution/Exit | drift | storm | +29.4% | -43.3% | 2026-11-20 | 1.21 | 1032 | 35% | +8.8% | -3.5% | 8% | 0% | 49 / 89 | 17.0 | 29 |
| G12.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.5% | -41.6% | 2026-11-20 | 1.19 | 1032 | 35% | +8.8% | -3.5% | 8% | 0% | 49 / 89 | 17.0 | 29 |
| G12.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -38.8% | 2026-11-20 | 1.24 | 886 | 38% | +9.9% | -2.8% | 8% | 0% | 66 / 98 | 16.1 | 29 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.1% | -39.0% | 2023-05-02 | 1.29 | 593 | 41% | +13.8% | -4.1% | 13% | 1% | 92 / 133 | 14.8 | 29 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.3% | -38.5% | 2023-05-02 | 1.28 | 593 | 41% | +13.8% | -4.1% | 13% | 1% | 92 / 133 | 14.8 | 29 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -35.8% | 2023-05-02 | 1.18 | 524 | 42% | +11.9% | -4.1% | 12% | 0% | 94 / 134 | 13.2 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.3% | -34.7% | 2026-11-20 | 1.28 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.8% | -32.5% | 2026-11-20 | 1.29 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.5% | -33.2% | 2023-05-02 | 1.30 | 482 | 47% | +17.8% | -1.6% | 14% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -41.7% | 2026-11-20 | 1.12 | 446 | 44% | +14.2% | -2.6% | 13% | 1% | 112 / 153 | 12.9 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.7% | -31.7% | 2023-05-02 | 1.26 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.3% | -32.4% | 2019-03-06 | 1.17 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.1% | -40.8% | 2023-05-02 | 1.21 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.9% | -45.5% | 2023-05-02 | 1.19 | 482 | 46% | +17.4% | -2.3% | 15% | 2% | 122 / 162 | 14.7 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.9% | -29.3% | 2026-11-20 | 1.47 | 672 | 49% | +20.1% | -0.3% | 15% | 1% | 121 / 161 | 20.4 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.7% | -30.1% | 2023-04-27 | 1.48 | 672 | 50% | +20.0% | -0.3% | 15% | 1% | 121 / 161 | 20.4 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.2% | -30.1% | 2023-10-26 | 1.52 | 672 | 49% | +20.1% | -0.3% | 15% | 1% | 121 / 161 | 20.4 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.7% | -30.7% | 2023-05-02 | 1.53 | 672 | 50% | +20.0% | -0.3% | 15% | 1% | 121 / 161 | 20.4 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.1% | -36.4% | 2026-11-20 | 1.31 | 575 | 45% | +17.5% | -2.7% | 14% | 2% | 123 / 165 | 17.6 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.2% | -34.4% | 2026-11-20 | 1.30 | 575 | 45% | +17.5% | -2.7% | 14% | 2% | 123 / 165 | 17.6 | 29 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -37.2% | 2026-11-20 | 1.22 | 573 | 44% | +14.8% | -2.7% | 12% | 1% | 112 / 152 | 16.1 | 29 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.9% | -35.4% | 2026-11-20 | 1.22 | 484 | 44% | +16.1% | -3.7% | 13% | 1% | 112 / 154 | 14.3 | 29 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.9% | -33.1% | 2026-11-20 | 1.20 | 484 | 44% | +16.1% | -3.7% | 13% | 1% | 112 / 154 | 14.3 | 29 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +31.5% | -30.3% | 2026-11-20 | 1.23 | 450 | 47% | +16.1% | -2.3% | 13% | 1% | 112 / 153 | 13.2 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | drift | storm | +32.6% | -37.3% | 2026-11-20 | 1.27 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.3% | -36.1% | 2026-11-20 | 1.25 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -35.6% | 2026-11-20 | 1.20 | 504 | 45% | +18.0% | -2.0% | 13% | 1% | 122 / 168 | 15.6 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.0% | -33.2% | 2026-11-20 | 1.21 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.5% | -32.5% | 2026-11-05 | 1.11 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.2% | -35.7% | 2022-06-14 | 1.18 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +30.7% | -42.4% | 2022-06-14 | 1.17 | 496 | 46% | +21.0% | -1.7% | 14% | 2% | 151 / 186 | 17.0 | 29 |
| G12.U100.G67 | daily | Caution/Exit | drift | storm | +29.4% | -42.3% | 2026-11-20 | 1.19 | 942 | 35% | +7.5% | -3.4% | 7% | 0% | 48 / 87 | 15.1 | 28 |
| G12.U100.G67 | daily | Caution/Exit | monthly EW | storm | +28.5% | -40.7% | 2026-11-20 | 1.19 | 942 | 35% | +7.5% | -3.4% | 7% | 0% | 48 / 87 | 15.1 | 28 |
| G12.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -41.0% | 2026-11-20 | 1.20 | 806 | 37% | +8.4% | -2.8% | 7% | 0% | 65 / 96 | 14.3 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.4% | -35.2% | 2023-02-23 | 1.21 | 546 | 43% | +11.7% | -3.4% | 12% | 1% | 94 / 133 | 13.7 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.2% | -34.4% | 2023-02-23 | 1.23 | 546 | 43% | +11.7% | -3.4% | 12% | 1% | 94 / 133 | 13.7 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -36.7% | 2026-11-20 | 1.11 | 479 | 42% | +10.4% | -4.2% | 11% | 0% | 95 / 135 | 12.1 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.7% | -32.2% | 2026-11-20 | 1.25 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.9% | -29.7% | 2026-11-20 | 1.27 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.5% | -30.2% | 2026-03-30 | 1.25 | 448 | 49% | +16.3% | -0.7% | 13% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -39.9% | 2026-11-20 | 1.09 | 413 | 45% | +12.1% | -2.6% | 13% | 0% | 110 / 153 | 11.9 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.1% | -27.9% | 2023-02-21 | 1.23 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.1% | -32.8% | 2019-03-06 | 1.11 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.7% | -37.9% | 2023-02-21 | 1.19 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.3% | -42.4% | 2022-10-12 | 1.18 | 448 | 49% | +16.1% | -1.1% | 14% | 2% | 120 / 162 | 13.7 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.5% | -26.0% | 2026-11-20 | 1.43 | 635 | 51% | +19.2% | +0.7% | 14% | 1% | 120 / 161 | 19.3 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.5% | -26.5% | 2023-02-24 | 1.42 | 635 | 51% | +18.9% | +1.4% | 14% | 1% | 120 / 161 | 19.3 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.1% | -27.9% | 2023-10-26 | 1.51 | 635 | 51% | +19.2% | +0.7% | 14% | 1% | 120 / 161 | 19.3 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.2% | -29.1% | 2023-10-26 | 1.48 | 635 | 51% | +18.9% | +1.4% | 14% | 1% | 120 / 161 | 19.3 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.0% | -31.9% | 2026-11-20 | 1.26 | 523 | 47% | +16.3% | -2.0% | 14% | 2% | 124 / 165 | 16.0 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.8% | -29.5% | 2026-11-20 | 1.26 | 523 | 47% | +16.3% | -2.0% | 14% | 2% | 124 / 165 | 16.0 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -33.5% | 2026-11-20 | 1.15 | 526 | 44% | +13.0% | -2.7% | 12% | 1% | 108 / 151 | 14.7 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.7% | -35.8% | 2026-11-20 | 1.14 | 421 | 47% | +13.7% | -1.8% | 11% | 1% | 112 / 153 | 12.3 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.9% | -32.8% | 2026-11-20 | 1.15 | 421 | 47% | +13.7% | -1.8% | 11% | 1% | 112 / 153 | 12.3 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -33.0% | 2026-12-21 | 1.15 | 389 | 48% | +13.2% | -1.8% | 11% | 1% | 113 / 151 | 11.2 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | drift | storm | +30.9% | -32.9% | 2026-11-20 | 1.21 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -31.1% | 2026-11-20 | 1.18 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G12.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -30.9% | 2023-02-24 | 1.11 | 466 | 44% | +14.7% | -2.1% | 12% | 1% | 122 / 164 | 14.1 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -28.3% | 2026-11-20 | 1.14 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -33.5% | 2019-03-06 | 1.03 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.9% | -37.1% | 2023-02-21 | 1.10 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | none | +28.5% | -44.1% | 2022-06-14 | 1.09 | 458 | 45% | +18.2% | -2.2% | 13% | 1% | 124 / 181 | 15.3 | 28 |
| G11.Q75.G67 | daily | Caution/Exit | drift | storm | +30.2% | -44.2% | 2026-11-20 | 1.22 | 960 | 36% | +9.3% | -3.5% | 8% | 0% | 50 / 90 | 16.0 | 27 |
| G11.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +28.2% | -42.8% | 2026-11-20 | 1.19 | 960 | 36% | +9.3% | -3.5% | 8% | 0% | 50 / 90 | 16.0 | 27 |
| G11.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -40.3% | 2026-11-20 | 1.22 | 831 | 38% | +10.3% | -2.8% | 8% | 0% | 67 / 99 | 15.3 | 27 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.7% | -42.8% | 2023-05-02 | 1.28 | 546 | 42% | +13.7% | -4.1% | 13% | 1% | 91 / 131 | 13.5 | 27 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.9% | -41.9% | 2023-05-02 | 1.27 | 546 | 42% | +13.7% | -4.1% | 13% | 1% | 91 / 131 | 13.5 | 27 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -39.9% | 2023-05-02 | 1.16 | 482 | 43% | +11.7% | -4.1% | 12% | 0% | 94 / 133 | 12.1 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.4% | -36.3% | 2023-05-02 | 1.26 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.9% | -35.4% | 2023-05-02 | 1.27 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.9% | -35.9% | 2023-05-02 | 1.29 | 448 | 47% | +17.5% | -1.8% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -40.5% | 2023-05-03 | 1.09 | 417 | 45% | +13.6% | -2.4% | 13% | 1% | 118 / 153 | 12.0 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.6% | -34.6% | 2023-05-02 | 1.24 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.0% | -33.9% | 2023-05-02 | 1.14 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.6% | -38.8% | 2023-05-02 | 1.21 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.6% | -42.5% | 2022-10-12 | 1.19 | 448 | 46% | +17.0% | -2.4% | 14% | 2% | 126 / 161 | 13.6 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.3% | -30.3% | 2023-05-02 | 1.47 | 636 | 49% | +20.0% | -0.3% | 15% | 1% | 123 / 161 | 19.3 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.2% | -31.6% | 2023-04-27 | 1.48 | 636 | 50% | +19.9% | -0.3% | 15% | 1% | 123 / 161 | 19.3 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.3% | -31.4% | 2023-05-02 | 1.52 | 636 | 49% | +20.0% | -0.3% | 15% | 1% | 123 / 161 | 19.3 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.9% | -33.0% | 2023-05-02 | 1.53 | 636 | 50% | +19.9% | -0.3% | 15% | 1% | 123 / 161 | 19.3 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.0% | -38.2% | 2026-11-20 | 1.29 | 543 | 45% | +17.7% | -2.6% | 14% | 3% | 126 / 165 | 16.7 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.1% | -36.3% | 2026-11-20 | 1.29 | 543 | 45% | +17.7% | -2.6% | 14% | 3% | 126 / 165 | 16.7 | 27 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -38.0% | 2026-11-20 | 1.20 | 544 | 45% | +14.9% | -2.2% | 12% | 1% | 115 / 153 | 15.4 | 27 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +32.6% | -35.7% | 2023-05-02 | 1.22 | 447 | 45% | +16.4% | -3.7% | 13% | 1% | 111 / 153 | 13.1 | 27 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.9% | -35.2% | 2023-05-02 | 1.21 | 447 | 45% | +16.4% | -3.7% | 13% | 1% | 111 / 153 | 13.1 | 27 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.1% | -34.1% | 2023-05-02 | 1.23 | 416 | 48% | +16.2% | -1.6% | 12% | 1% | 112 / 152 | 12.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | drift | storm | +33.7% | -37.1% | 2026-11-20 | 1.30 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.3% | -36.1% | 2026-11-20 | 1.28 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -35.7% | 2026-11-20 | 1.21 | 481 | 46% | +18.1% | -2.1% | 13% | 1% | 123 / 168 | 14.9 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.8% | -33.5% | 2026-11-20 | 1.23 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.1% | -33.3% | 2026-11-05 | 1.12 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.8% | -36.1% | 2022-06-14 | 1.20 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.4% | -42.8% | 2022-06-14 | 1.18 | 473 | 46% | +20.7% | -2.3% | 14% | 2% | 151 / 184 | 16.1 | 27 |
| G11.U100.G67 | daily | Caution/Exit | drift | storm | +28.3% | -45.1% | 2026-11-25 | 1.14 | 895 | 35% | +7.4% | -3.5% | 7% | 0% | 45 / 86 | 14.1 | 25 |
| G11.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.2% | -43.3% | 2026-11-25 | 1.13 | 895 | 35% | +7.4% | -3.5% | 7% | 0% | 45 / 86 | 14.1 | 25 |
| G11.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -49.8% | 2026-11-20 | 1.09 | 762 | 37% | +8.5% | -2.9% | 7% | 0% | 63 / 95 | 13.4 | 25 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.0% | -35.2% | 2026-11-20 | 1.18 | 512 | 43% | +11.3% | -3.6% | 12% | 1% | 93 / 131 | 12.7 | 25 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.9% | -34.1% | 2023-02-23 | 1.21 | 512 | 43% | +11.3% | -3.6% | 12% | 1% | 93 / 131 | 12.7 | 25 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -36.1% | 2026-12-21 | 1.08 | 444 | 42% | +10.1% | -4.2% | 11% | 0% | 95 / 134 | 11.2 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.4% | -35.4% | 2026-11-20 | 1.20 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -32.8% | 2026-11-20 | 1.23 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.6% | -32.6% | 2026-11-20 | 1.21 | 420 | 49% | +15.9% | -0.5% | 13% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -38.8% | 2026-12-21 | 1.04 | 385 | 45% | +12.0% | -2.6% | 13% | 1% | 112 / 153 | 11.1 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.4% | -30.3% | 2026-11-05 | 1.19 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.6% | -32.3% | 2019-03-06 | 1.08 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.1% | -35.6% | 2023-02-21 | 1.16 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.5% | -42.3% | 2022-10-12 | 1.15 | 420 | 49% | +15.6% | -1.1% | 14% | 2% | 124 / 162 | 12.8 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.6% | -28.2% | 2026-11-20 | 1.40 | 607 | 51% | +19.1% | +0.8% | 14% | 1% | 122 / 160 | 18.3 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.7% | -27.7% | 2026-11-20 | 1.39 | 607 | 51% | +18.7% | +1.4% | 14% | 1% | 122 / 160 | 18.3 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.0% | -28.2% | 2026-11-20 | 1.47 | 607 | 51% | +19.1% | +0.8% | 14% | 1% | 122 / 160 | 18.3 | 25 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.3% | -29.1% | 2023-10-26 | 1.45 | 607 | 51% | +18.7% | +1.4% | 14% | 1% | 122 / 160 | 18.3 | 25 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.3% | -32.7% | 2026-11-20 | 1.22 | 495 | 47% | +16.2% | -2.0% | 14% | 2% | 122 / 164 | 15.0 | 25 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.0% | -29.7% | 2026-11-20 | 1.22 | 495 | 47% | +16.2% | -2.0% | 14% | 2% | 122 / 164 | 15.0 | 25 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -33.3% | 2026-12-31 | 1.12 | 497 | 44% | +13.1% | -2.7% | 12% | 1% | 107 / 150 | 13.8 | 25 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.0% | -37.1% | 2026-11-20 | 1.13 | 395 | 47% | +13.7% | -1.8% | 12% | 1% | 112 / 151 | 11.4 | 25 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.4% | -34.1% | 2026-11-20 | 1.14 | 395 | 47% | +13.7% | -1.8% | 12% | 1% | 112 / 151 | 11.4 | 25 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -35.0% | 2026-12-21 | 1.17 | 363 | 48% | +13.7% | -1.6% | 12% | 1% | 112 / 150 | 10.4 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | drift | storm | +32.2% | -32.1% | 2026-11-20 | 1.23 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +30.3% | -30.4% | 2026-11-20 | 1.22 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| G11.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -30.5% | 2023-02-24 | 1.16 | 443 | 45% | +15.4% | -1.8% | 13% | 1% | 122 / 164 | 13.4 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.7% | -27.7% | 2026-11-20 | 1.18 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -33.6% | 2019-03-06 | 1.06 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.2% | -36.4% | 2023-02-21 | 1.13 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | none | +29.8% | -43.4% | 2022-06-14 | 1.12 | 438 | 46% | +18.6% | -2.2% | 13% | 1% | 124 / 180 | 14.6 | 25 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +32.6% | +15.3% | +35.2% | +17.1% | +29.3% | +18.7% | +34.2% | +19.4% | +34.3% | +24.8% | +13.4% |
| 2013 | +70.4% | +54.7% | +71.2% | +54.6% | +68.3% | +52.2% | +68.6% | +52.1% | +64.8% | +52.1% | +29.6% |
| 2014 | +20.8% | +19.3% | +21.9% | +22.0% | +21.4% | +22.0% | +24.3% | +21.8% | +27.0% | +24.8% | +11.4% |
| 2015 | +17.4% | +22.0% | +18.7% | +23.2% | +17.2% | +23.2% | +17.4% | +19.7% | +15.4% | +20.2% | -0.7% |
| 2016 | +8.7% | +12.0% | +5.3% | +11.7% | +3.5% | +12.0% | +4.5% | +12.4% | +1.6% | +3.1% | +9.5% |
| 2017 | +93.8% | +68.0% | +95.3% | +67.3% | +99.7% | +69.7% | +103.0% | +71.1% | +99.2% | +71.0% | +19.4% |
| 2018 | +11.1% | +18.3% | +12.7% | +20.0% | +12.0% | +21.5% | +10.2% | +22.2% | +10.2% | +19.0% | -6.2% |
| 2019 | +53.1% | +40.2% | +54.9% | +44.4% | +55.7% | +44.8% | +51.9% | +41.6% | +56.7% | +41.7% | +28.9% |
| 2020 | +116.4% | +101.0% | +119.8% | +98.4% | +107.8% | +107.6% | +103.2% | +110.9% | +110.3% | +108.6% | +16.3% |
| 2021 | +23.8% | +25.2% | +22.5% | +24.8% | +25.3% | +28.9% | +27.7% | +29.0% | +26.3% | +28.1% | +26.9% |
| 2022 | -15.6% | -15.7% | -16.3% | -15.0% | -16.2% | -14.9% | -16.4% | -14.9% | -15.8% | -14.9% | -19.4% |
| 2023 | +30.1% | +42.3% | +29.0% | +41.7% | +35.4% | +45.3% | +32.1% | +42.8% | +32.8% | +43.1% | +24.2% |
| 2024 | +26.9% | +39.3% | +30.1% | +36.3% | +33.2% | +40.5% | +29.3% | +40.6% | +28.5% | +36.3% | +23.3% |
| 2025 | +36.5% | +41.3% | +35.5% | +37.2% | +33.3% | +35.7% | +36.2% | +34.7% | +36.7% | +34.1% | +16.4% |
| 2026 | +4.3% | +11.2% | -3.0% | +5.8% | +1.8% | +12.3% | +6.6% | +15.8% | +8.2% | +12.3% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +25.4% | +13.7% | +25.8% | +11.9% | +20.0% | +12.5% | +17.2% | +13.4% | +18.1% | +15.8% | +13.4% |
| 2013 | +70.6% | +66.3% | +73.7% | +62.8% | +75.3% | +52.4% | +76.9% | +52.9% | +73.5% | +53.6% | +29.6% |
| 2014 | +20.7% | +20.8% | +19.5% | +21.6% | +17.1% | +19.9% | +15.8% | +18.8% | +18.8% | +18.8% | +11.4% |
| 2015 | +14.1% | +15.1% | +15.6% | +16.4% | +17.0% | +17.7% | +16.0% | +16.2% | +15.5% | +15.4% | -0.7% |
| 2016 | +7.7% | +4.8% | +8.6% | +6.8% | +8.6% | +8.0% | +7.8% | +11.5% | +8.0% | +11.2% | +9.5% |
| 2017 | +84.2% | +59.9% | +93.4% | +62.1% | +94.6% | +66.3% | +95.2% | +66.5% | +96.4% | +64.8% | +19.4% |
| 2018 | +11.5% | +17.5% | +12.8% | +18.0% | +13.0% | +19.1% | +11.5% | +21.2% | +12.2% | +21.1% | -6.2% |
| 2019 | +56.9% | +39.9% | +57.4% | +46.0% | +56.5% | +47.7% | +58.8% | +43.1% | +58.1% | +43.1% | +28.9% |
| 2020 | +94.7% | +93.6% | +100.5% | +93.4% | +94.4% | +95.9% | +90.8% | +101.5% | +102.8% | +105.1% | +16.3% |
| 2021 | +25.7% | +22.5% | +24.6% | +21.9% | +27.5% | +23.6% | +26.9% | +25.7% | +25.4% | +28.5% | +26.9% |
| 2022 | -16.9% | -15.3% | -17.4% | -15.4% | -17.4% | -16.0% | -17.1% | -15.7% | -17.1% | -15.3% | -19.4% |
| 2023 | +37.0% | +47.3% | +37.3% | +51.1% | +33.9% | +48.1% | +34.7% | +45.6% | +36.4% | +46.2% | +24.2% |
| 2024 | +43.3% | +45.7% | +43.7% | +44.7% | +41.3% | +43.7% | +39.8% | +38.6% | +40.9% | +40.8% | +23.3% |
| 2025 | +41.2% | +33.3% | +40.7% | +35.0% | +36.7% | +31.0% | +38.6% | +29.1% | +37.9% | +26.9% | +16.4% |
| 2026 | +10.4% | +6.0% | -3.3% | -7.2% | -4.3% | +2.8% | -2.6% | +3.9% | +0.1% | +18.2% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +33.3% | +15.7% | +36.0% | +17.5% | +30.2% | +19.1% | +35.2% | +19.8% | +35.2% | +25.1% | +13.4% |
| 2013 | +77.3% | +54.5% | +78.5% | +54.6% | +76.7% | +52.3% | +77.3% | +52.3% | +73.2% | +52.4% | +29.6% |
| 2014 | +27.0% | +27.9% | +28.3% | +31.2% | +28.2% | +31.5% | +31.7% | +31.5% | +35.4% | +35.5% | +11.4% |
| 2015 | +18.1% | +22.8% | +19.6% | +24.2% | +18.4% | +24.4% | +18.6% | +21.4% | +17.3% | +22.1% | -0.7% |
| 2016 | +6.3% | +9.7% | +2.6% | +9.1% | +0.9% | +9.1% | +1.9% | +9.5% | -1.7% | -0.3% | +9.5% |
| 2017 | +99.3% | +70.3% | +101.1% | +69.1% | +105.5% | +70.9% | +109.8% | +72.7% | +107.0% | +72.1% | +19.4% |
| 2018 | +10.7% | +19.1% | +12.8% | +21.0% | +11.9% | +22.4% | +11.1% | +23.3% | +11.0% | +18.6% | -6.2% |
| 2019 | +51.9% | +39.5% | +54.0% | +43.6% | +54.4% | +43.9% | +51.0% | +40.1% | +55.5% | +40.2% | +28.9% |
| 2020 | +122.4% | +105.9% | +125.1% | +103.8% | +114.6% | +112.9% | +107.3% | +116.5% | +114.9% | +114.1% | +16.3% |
| 2021 | +22.5% | +25.2% | +19.9% | +25.1% | +22.7% | +27.2% | +26.1% | +27.2% | +24.2% | +26.6% | +26.9% |
| 2022 | -16.0% | -16.1% | -16.6% | -15.3% | -16.5% | -15.1% | -16.7% | -15.1% | -16.1% | -15.0% | -19.4% |
| 2023 | +29.8% | +42.4% | +29.2% | +42.7% | +34.8% | +46.6% | +33.1% | +42.4% | +34.4% | +42.8% | +24.2% |
| 2024 | +25.6% | +36.8% | +28.7% | +33.5% | +31.5% | +37.1% | +28.0% | +39.1% | +27.0% | +33.3% | +23.3% |
| 2025 | +38.5% | +44.8% | +37.4% | +38.5% | +35.1% | +37.1% | +38.2% | +35.7% | +38.2% | +34.9% | +16.4% |
| 2026 | +5.2% | +11.4% | -1.8% | +6.0% | +2.8% | +13.2% | +8.3% | +16.9% | +9.5% | +13.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +53.7% | +135.2% | +28.3% | +76.1% |  | +73.3% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.8% | +134.6% | +27.6% | +73.5% |  | +72.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +57.2% | +154.9% | +21.5% | +62.8% |  | +74.1% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +58.4% | +150.4% | +19.7% | +57.5% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +64.7% | +157.2% | +31.0% | +55.6% |  | +77.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +65.7% | +152.3% | +31.4% | +52.7% |  | +75.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +61.4% | +152.9% | +34.1% | +54.3% |  | +75.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +61.9% | +129.9% | +31.1% | +47.9% |  | +67.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +64.1% | +129.8% | +31.1% | +49.3% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +64.6% | +117.1% | +27.3% | +51.1% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +59.3% | +134.9% | +31.6% | +53.8% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +67.3% | +151.9% | +30.6% | +60.7% |  | +77.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +66.0% | +144.1% | +29.9% | +58.0% |  | +74.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +66.6% | +151.4% | +25.3% | +51.1% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +44.5% | +117.3% | +28.5% | +41.2% |  | +57.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.5% | +86.4% | +25.4% | +29.8% |  | +41.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +49.4% | +127.3% | +22.9% | +46.2% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +76.7% | +175.3% | +31.1% | +63.4% |  | +86.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +32.8% | +95.7% | +24.5% | +30.7% |  | +45.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +39.7% | +116.5% | +35.6% | +27.8% |  | +54.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +32.8% | +88.6% | +21.3% | +30.7% |  | +43.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +45.6% | +117.8% | +28.0% | +22.7% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +108.3% | +246.7% | +33.4% | +92.0% |  | +120.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +82.0% | +167.5% | +20.5% | +64.3% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +83.9% | +159.2% | +23.1% | +58.6% |  | +81.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +65.2% | +132.2% | +31.4% | +53.5% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +72.8% | +158.7% | +31.4% | +57.3% |  | +80.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +93.7% | +188.9% | +31.4% | +79.1% |  | +98.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +80.4% | +187.3% | +31.4% | +60.7% |  | +90.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +102.0% | +220.3% | +31.4% | +82.9% |  | +109.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +103.4% | +205.3% | +31.4% | +84.3% |  | +106.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +87.0% | +166.3% | +31.4% | +53.3% |  | +84.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +118.9% | +198.9% | +31.4% | +74.5% |  | +105.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +126.6% | +228.7% | +31.4% | +75.1% |  | +115.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +131.7% | +215.9% | +31.4% | +80.1% |  | +114.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +65.7% | +152.3% | +16.0% | +52.7% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +108.3% | +246.7% | +16.0% | +92.0% |  | +115.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +108.3% | +246.7% | +31.4% | +92.0% |  | +119.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +65.7% | +152.3% | +33.4% | +52.7% |  | +76.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +65.7% | +152.3% | +62.9% | +52.7% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +65.7% | +152.3% | +24.1% | +52.7% |  | +73.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +65.7% | +152.3% | +33.4% | +52.7% |  | +76.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +65.7% | +152.3% | +59.8% | +52.7% |  | +82.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +65.7% | +152.3% | +50.4% | +52.7% |  | +80.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +108.3% | +246.7% | +50.4% | +92.0% |  | +124.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +108.3% | +246.7% | +83.6% | +92.0% |  | +132.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +108.3% | +246.7% | +35.3% | +92.0% |  | +120.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +108.3% | +246.7% | +50.4% | +92.0% |  | +124.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +108.3% | +246.7% | +80.1% | +92.0% |  | +131.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +65.5% | +160.0% | +30.2% | +86.8% |  | +85.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +67.1% | +184.1% | +53.8% | +92.2% |  | +99.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +75.9% | +214.8% | +62.9% | +92.0% |  | +111.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +87.4% | +231.3% | +66.0% | +92.0% |  | +119.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +58.4% | +143.7% | +39.9% | +71.1% |  | +78.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +59.2% | +140.4% | +40.0% | +66.9% |  | +76.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +67.6% | +165.9% | +39.5% | +79.6% |  | +88.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +100.9% | +225.6% | +71.0% | +109.4% |  | +126.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.2% | +128.1% | +12.3% | +80.9% |  | +66.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.7% | +126.8% | +11.3% | +74.8% |  | +64.7% |
| G15.Q75.G67 | month-end | drift | storm | +65.0% | +140.2% | +39.7% | +67.9% |  | +78.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +66.2% | +131.2% | +37.8% | +60.9% |  | +74.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +45.1% | +102.2% | +35.4% | +47.4% |  | +57.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.3% | +76.3% | +33.0% | +34.5% |  | +42.5% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +48.6% | +115.1% | +35.1% | +52.9% |  | +62.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +74.1% | +160.7% | +39.2% | +72.8% |  | +86.7% |
| G15.U100.G67 | daily | drift | storm | +63.9% | +119.7% | +37.5% | +53.9% |  | +68.8% |
| G15.U100.G67 | daily | monthly EW | storm | +64.1% | +114.2% | +35.7% | +50.7% |  | +66.2% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +51.3% | +135.8% | +31.3% | +54.4% |  | +68.2% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +51.5% | +132.4% | +28.8% | +49.4% |  | +65.5% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +51.6% | +135.2% | +44.2% | +51.6% |  | +70.7% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +52.1% | +132.4% | +44.0% | +48.3% |  | +69.2% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +48.2% | +133.0% | +43.9% | +46.2% |  | +67.8% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.2% | +100.7% | +39.9% | +35.8% |  | +52.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.1% | +72.6% | +35.8% | +23.6% |  | +37.0% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +37.6% | +109.1% | +27.7% | +41.7% |  | +54.0% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +61.7% | +151.6% | +32.6% | +61.2% |  | +76.8% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +53.1% | +125.8% | +49.4% | +60.5% |  | +72.2% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +52.4% | +123.2% | +48.8% | +56.4% |  | +70.2% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.1% | +130.0% | +19.0% | +62.8% |  | +69.0% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +63.1% | +127.5% | +18.6% | +56.2% |  | +66.3% |
| G15.U100.G67 | month-end | drift | storm | +51.1% | +132.5% | +50.1% | +54.1% |  | +72.0% |
| G15.U100.G67 | month-end | monthly EW | storm | +49.4% | +123.2% | +48.3% | +45.8% |  | +66.7% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +30.8% | +94.2% | +44.5% | +35.5% |  | +51.3% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +14.1% | +68.3% | +40.6% | +25.4% |  | +37.1% |
| G15.U100.G67 | month-end | monthly EW | trend half | +34.5% | +104.8% | +37.9% | +40.6% |  | +54.4% |
| G15.U100.G67 | month-end | monthly EW | none | +57.4% | +147.2% | +41.6% | +56.8% |  | +75.7% |
| G14.Q75.G67 | daily | drift | storm | +57.7% | +137.1% | +29.3% | +62.4% |  | +71.6% |
| G14.Q75.G67 | daily | monthly EW | storm | +57.8% | +136.6% | +28.7% | +60.3% |  | +70.8% |
| G14.Q75.G67 | daily, 3-day confirmation | drift | storm | +62.5% | +160.8% | +20.9% | +52.1% |  | +74.1% |
| G14.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +63.3% | +157.5% | +18.9% | +46.6% |  | +71.6% |
| G14.Q75.G67 | daily, 5-day confirmation | drift | storm | +67.4% | +157.7% | +30.3% | +46.1% |  | +75.4% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +68.1% | +154.1% | +30.2% | +42.1% |  | +73.6% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +64.3% | +153.9% | +33.3% | +44.4% |  | +74.0% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +46.6% | +119.4% | +28.1% | +31.5% |  | +56.4% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.3% | +88.8% | +25.8% | +20.9% |  | +40.7% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +51.6% | +129.8% | +22.5% | +36.0% |  | +60.0% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +79.3% | +178.0% | +29.9% | +51.9% |  | +84.8% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +61.6% | +142.1% | +39.9% | +60.9% |  | +76.1% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +62.0% | +139.6% | +40.1% | +55.3% |  | +74.2% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.3% | +130.0% | +14.3% | +69.4% |  | +64.7% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.6% | +129.0% | +13.6% | +64.3% |  | +63.1% |
| G14.Q75.G67 | month-end | drift | storm | +67.2% | +143.5% | +41.1% | +58.5% |  | +77.6% |
| G14.Q75.G67 | month-end | monthly EW | storm | +67.8% | +134.7% | +38.1% | +51.9% |  | +73.1% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend half | +46.5% | +104.8% | +35.1% | +41.6% |  | +57.0% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend out | +27.5% | +78.2% | +32.1% | +31.4% |  | +42.3% |
| G14.Q75.G67 | month-end | monthly EW | trend half | +50.1% | +118.1% | +34.7% | +46.8% |  | +62.4% |
| G14.Q75.G67 | month-end | monthly EW | none | +75.8% | +165.4% | +39.5% | +63.2% |  | +86.0% |
| G14.U100.G67 | daily | drift | storm | +67.7% | +116.6% | +40.5% | +47.0% |  | +67.9% |
| G14.U100.G67 | daily | monthly EW | storm | +67.9% | +110.5% | +38.5% | +43.3% |  | +65.1% |
| G14.U100.G67 | daily, 3-day confirmation | drift | storm | +56.9% | +138.8% | +32.9% | +44.0% |  | +68.2% |
| G14.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +57.0% | +135.6% | +30.4% | +39.6% |  | +65.6% |
| G14.U100.G67 | daily, 5-day confirmation | drift | storm | +55.4% | +135.0% | +44.5% | +42.5% |  | +69.4% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +56.2% | +131.0% | +43.4% | +39.3% |  | +67.5% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.4% | +130.0% | +41.6% | +38.1% |  | +65.3% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.8% | +99.6% | +40.3% | +27.7% |  | +51.1% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.2% | +71.8% | +37.2% | +16.4% |  | +36.2% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.2% | +108.0% | +28.1% | +32.8% |  | +52.5% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | none | +66.0% | +150.0% | +32.1% | +50.3% |  | +74.6% |
| G14.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +56.3% | +120.3% | +50.5% | +54.2% |  | +70.3% |
| G14.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +55.8% | +116.5% | +50.0% | +49.7% |  | +68.0% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.7% | +129.8% | +19.0% | +55.9% |  | +67.4% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +63.9% | +126.8% | +18.4% | +49.2% |  | +64.6% |
| G14.U100.G67 | month-end | drift | storm | +57.1% | +129.0% | +53.8% | +46.9% |  | +71.7% |
| G14.U100.G67 | month-end | monthly EW | storm | +55.8% | +119.5% | +52.1% | +38.4% |  | +66.4% |
| G14.U100.G67 | month-end | monthly EW | storm + trend half | +36.2% | +91.2% | +48.6% | +29.0% |  | +51.2% |
| G14.U100.G67 | month-end | monthly EW | storm + trend out | +18.6% | +65.9% | +45.0% | +19.7% |  | +37.3% |
| G14.U100.G67 | month-end | monthly EW | trend half | +40.0% | +101.8% | +41.8% | +33.8% |  | +54.3% |
| G14.U100.G67 | month-end | monthly EW | none | +64.1% | +143.6% | +45.2% | +48.7% |  | +75.4% |
| G13.Q75.G67 | daily | drift | storm | +59.1% | +135.0% | +31.8% | +59.0% |  | +71.2% |
| G13.Q75.G67 | daily | monthly EW | storm | +60.8% | +134.9% | +31.6% | +56.7% |  | +71.0% |
| G13.Q75.G67 | daily, 3-day confirmation | drift | storm | +66.3% | +153.4% | +25.9% | +54.0% |  | +74.9% |
| G13.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +68.6% | +148.9% | +25.1% | +49.0% |  | +72.9% |
| G13.Q75.G67 | daily, 5-day confirmation | drift | storm | +67.8% | +149.4% | +36.0% | +47.2% |  | +75.1% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +69.0% | +143.7% | +36.7% | +43.6% |  | +73.3% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +64.7% | +144.4% | +39.8% | +45.7% |  | +73.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +47.4% | +117.0% | +34.1% | +32.0% |  | +57.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.0% | +92.5% | +31.5% | +20.6% |  | +43.2% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +52.4% | +130.4% | +28.0% | +36.5% |  | +61.8% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +80.2% | +174.1% | +35.4% | +53.4% |  | +85.8% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +60.3% | +136.0% | +42.3% | +60.3% |  | +74.7% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +61.1% | +132.1% | +43.0% | +55.1% |  | +72.8% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.0% | +124.5% | +16.5% | +69.3% |  | +66.3% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +56.8% | +123.3% | +16.3% | +66.3% |  | +65.7% |
| G13.Q75.G67 | month-end | drift | storm | +65.8% | +140.2% | +37.7% | +54.1% |  | +74.4% |
| G13.Q75.G67 | month-end | monthly EW | storm | +66.8% | +130.4% | +34.7% | +47.1% |  | +69.8% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend half | +45.7% | +101.5% | +32.3% | +37.1% |  | +54.1% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend out | +26.8% | +75.8% | +29.7% | +27.2% |  | +39.9% |
| G13.Q75.G67 | month-end | monthly EW | trend half | +49.3% | +114.7% | +33.2% | +42.2% |  | +59.8% |
| G13.Q75.G67 | month-end | monthly EW | none | +74.8% | +160.6% | +38.3% | +58.1% |  | +83.0% |
| G13.U100.G67 | daily | drift | storm | +71.1% | +130.1% | +44.4% | +47.2% |  | +73.2% |
| G13.U100.G67 | daily | monthly EW | storm | +71.1% | +125.4% | +42.6% | +44.2% |  | +70.8% |
| G13.U100.G67 | daily, 3-day confirmation | drift | storm | +58.4% | +146.1% | +36.4% | +42.4% |  | +70.8% |
| G13.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +58.5% | +143.4% | +33.7% | +37.5% |  | +68.3% |
| G13.U100.G67 | daily, 5-day confirmation | drift | storm | +55.8% | +142.1% | +48.4% | +40.8% |  | +71.8% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +56.5% | +138.4% | +47.0% | +37.0% |  | +69.7% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.7% | +137.4% | +45.2% | +35.4% |  | +67.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.1% | +106.2% | +44.5% | +26.0% |  | +53.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.5% | +77.5% | +41.9% | +15.2% |  | +38.5% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.5% | +114.8% | +31.9% | +31.0% |  | +54.8% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | none | +66.4% | +158.0% | +35.4% | +47.8% |  | +76.9% |
| G13.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +58.7% | +128.1% | +53.7% | +52.5% |  | +73.3% |
| G13.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +58.2% | +124.1% | +52.6% | +47.4% |  | +70.6% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.7% | +130.8% | +22.5% | +58.6% |  | +69.2% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +63.9% | +127.3% | +22.4% | +52.6% |  | +66.6% |
| G13.U100.G67 | month-end | drift | storm | +59.0% | +137.6% | +50.1% | +42.6% |  | +72.3% |
| G13.U100.G67 | month-end | monthly EW | storm | +57.7% | +126.4% | +49.1% | +34.3% |  | +66.9% |
| G13.U100.G67 | month-end | monthly EW | storm + trend half | +37.8% | +97.2% | +46.7% | +25.2% |  | +51.7% |
| G13.U100.G67 | month-end | monthly EW | storm + trend out | +20.0% | +71.1% | +44.1% | +16.2% |  | +37.8% |
| G13.U100.G67 | month-end | monthly EW | trend half | +41.6% | +108.2% | +39.9% | +29.8% |  | +54.9% |
| G13.U100.G67 | month-end | monthly EW | none | +66.0% | +151.3% | +42.3% | +44.3% |  | +76.0% |
| G12.Q75.G67 | daily | drift | storm | +55.5% | +137.4% | +32.4% | +56.7% |  | +70.5% |
| G12.Q75.G67 | daily | monthly EW | storm | +57.1% | +135.8% | +31.7% | +54.7% |  | +69.8% |
| G12.Q75.G67 | daily, 3-day confirmation | drift | storm | +65.4% | +148.8% | +24.4% | +55.3% |  | +73.5% |
| G12.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +67.2% | +145.5% | +22.5% | +48.7% |  | +71.0% |
| G12.Q75.G67 | daily, 5-day confirmation | drift | storm | +63.6% | +138.7% | +34.4% | +47.8% |  | +71.1% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +64.4% | +134.9% | +33.4% | +43.2% |  | +69.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.7% | +136.3% | +37.3% | +45.1% |  | +69.9% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +43.3% | +106.5% | +31.8% | +31.9% |  | +53.4% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.4% | +80.9% | +30.2% | +20.7% |  | +39.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +48.2% | +119.7% | +21.9% | +36.4% |  | +56.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +75.2% | +165.2% | +25.8% | +53.0% |  | +79.8% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +57.7% | +136.7% | +43.4% | +62.5% |  | +75.1% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +58.6% | +133.5% | +43.8% | +56.6% |  | +73.1% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +46.7% | +119.9% | +18.9% | +73.7% |  | +64.8% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +48.0% | +119.2% | +18.9% | +70.1% |  | +64.1% |
| G12.Q75.G67 | month-end | drift | storm | +67.5% | +132.8% | +36.7% | +55.6% |  | +73.1% |
| G12.Q75.G67 | month-end | monthly EW | storm | +68.9% | +124.1% | +35.4% | +47.1% |  | +68.9% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend half | +47.5% | +95.2% | +33.3% | +36.9% |  | +53.2% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend out | +28.3% | +69.5% | +31.1% | +26.8% |  | +39.0% |
| G12.Q75.G67 | month-end | monthly EW | trend half | +51.1% | +107.9% | +34.4% | +41.9% |  | +58.8% |
| G12.Q75.G67 | month-end | monthly EW | none | +77.0% | +153.4% | +39.2% | +57.9% |  | +81.9% |
| G12.U100.G67 | daily | drift | storm | +72.2% | +141.6% | +42.1% | +42.5% |  | +74.6% |
| G12.U100.G67 | daily | monthly EW | storm | +72.5% | +137.3% | +41.9% | +39.9% |  | +72.9% |
| G12.U100.G67 | daily, 3-day confirmation | drift | storm | +60.9% | +158.6% | +31.6% | +42.4% |  | +73.4% |
| G12.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +61.0% | +155.4% | +30.9% | +37.5% |  | +71.2% |
| G12.U100.G67 | daily, 5-day confirmation | drift | storm | +51.7% | +148.5% | +43.6% | +41.2% |  | +71.3% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +53.2% | +144.2% | +44.1% | +37.6% |  | +69.8% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +48.5% | +142.7% | +43.9% | +35.5% |  | +67.6% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.1% | +110.7% | +41.7% | +26.6% |  | +53.3% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.9% | +81.0% | +39.3% | +15.9% |  | +38.3% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +38.5% | +119.5% | +29.3% | +31.5% |  | +54.7% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | none | +62.9% | +164.4% | +32.7% | +48.3% |  | +77.0% |
| G12.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +55.1% | +131.1% | +51.5% | +55.1% |  | +73.2% |
| G12.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +55.6% | +127.1% | +51.9% | +49.7% |  | +71.1% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +65.4% | +140.1% | +23.9% | +59.2% |  | +72.2% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +64.9% | +137.0% | +24.5% | +54.1% |  | +70.1% |
| G12.U100.G67 | month-end | drift | storm | +54.6% | +140.4% | +47.8% | +44.2% |  | +71.8% |
| G12.U100.G67 | month-end | monthly EW | storm | +53.3% | +129.6% | +46.5% | +35.2% |  | +66.2% |
| G12.U100.G67 | month-end | monthly EW | storm + trend half | +34.0% | +98.1% | +44.5% | +26.5% |  | +50.8% |
| G12.U100.G67 | month-end | monthly EW | storm + trend out | +16.7% | +70.1% | +42.3% | +17.9% |  | +36.7% |
| G12.U100.G67 | month-end | monthly EW | trend half | +37.7% | +108.0% | +38.2% | +31.0% |  | +53.7% |
| G12.U100.G67 | month-end | monthly EW | none | +61.5% | +152.2% | +40.7% | +44.9% |  | +74.8% |
| G11.Q75.G67 | daily | drift | storm | +62.1% | +132.9% | +32.6% | +57.6% |  | +71.3% |
| G11.Q75.G67 | daily | monthly EW | storm | +63.9% | +131.6% | +32.1% | +55.6% |  | +70.8% |
| G11.Q75.G67 | daily, 3-day confirmation | drift | storm | +68.7% | +157.5% | +25.7% | +53.8% |  | +76.4% |
| G11.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +71.3% | +153.9% | +23.2% | +47.3% |  | +73.9% |
| G11.Q75.G67 | daily, 5-day confirmation | drift | storm | +69.6% | +150.1% | +35.6% | +47.2% |  | +75.6% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +70.7% | +146.5% | +34.1% | +42.8% |  | +73.5% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +66.0% | +144.9% | +39.7% | +45.2% |  | +73.9% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +48.5% | +111.3% | +32.6% | +31.9% |  | +56.1% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.7% | +80.3% | +31.0% | +21.1% |  | +40.3% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +53.6% | +122.8% | +29.6% | +36.5% |  | +60.6% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +82.0% | +173.6% | +34.9% | +52.7% |  | +85.8% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +63.4% | +136.9% | +42.4% | +63.7% |  | +76.6% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +64.1% | +134.5% | +42.4% | +57.9% |  | +74.7% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +58.2% | +118.6% | +16.4% | +75.0% |  | +67.1% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +60.2% | +117.6% | +16.1% | +71.3% |  | +66.3% |
| G11.Q75.G67 | month-end | drift | storm | +68.3% | +149.1% | +39.6% | +53.4% |  | +77.6% |
| G11.Q75.G67 | month-end | monthly EW | storm | +69.6% | +140.2% | +37.2% | +44.4% |  | +72.8% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend half | +47.7% | +104.7% | +34.4% | +35.0% |  | +55.5% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend out | +28.3% | +73.9% | +31.6% | +25.7% |  | +39.9% |
| G11.Q75.G67 | month-end | monthly EW | trend half | +51.3% | +117.5% | +35.5% | +39.9% |  | +61.1% |
| G11.Q75.G67 | month-end | monthly EW | none | +77.7% | +170.2% | +41.0% | +55.0% |  | +86.0% |
| G11.U100.G67 | daily | drift | storm | +73.7% | +148.5% | +43.0% | +41.3% |  | +76.6% |
| G11.U100.G67 | daily | monthly EW | storm | +73.9% | +144.1% | +42.5% | +38.4% |  | +74.7% |
| G11.U100.G67 | daily, 3-day confirmation | drift | storm | +60.9% | +158.0% | +33.5% | +39.8% |  | +73.0% |
| G11.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +60.8% | +154.0% | +32.6% | +35.0% |  | +70.6% |
| G11.U100.G67 | daily, 5-day confirmation | drift | storm | +51.7% | +145.8% | +44.0% | +41.1% |  | +70.7% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +53.3% | +141.2% | +44.4% | +37.5% |  | +69.1% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +48.6% | +139.9% | +44.6% | +35.0% |  | +67.0% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.2% | +108.0% | +42.1% | +27.0% |  | +52.8% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.0% | +78.7% | +39.6% | +16.6% |  | +38.0% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +38.6% | +115.9% | +32.6% | +32.0% |  | +54.8% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | none | +63.0% | +159.0% | +36.0% | +48.4% |  | +76.6% |
| G11.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +55.2% | +131.3% | +52.7% | +54.3% |  | +73.4% |
| G11.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +55.7% | +126.9% | +53.4% | +49.1% |  | +71.3% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.5% | +141.0% | +23.9% | +58.1% |  | +71.9% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +64.6% | +136.8% | +24.2% | +52.2% |  | +69.5% |
| G11.U100.G67 | month-end | drift | storm | +54.6% | +145.4% | +48.4% | +42.7% |  | +72.8% |
| G11.U100.G67 | month-end | monthly EW | storm | +53.3% | +134.2% | +47.1% | +34.2% |  | +67.2% |
| G11.U100.G67 | month-end | monthly EW | storm + trend half | +34.0% | +100.6% | +45.0% | +25.0% |  | +51.2% |
| G11.U100.G67 | month-end | monthly EW | storm + trend out | +16.7% | +71.1% | +42.8% | +15.8% |  | +36.6% |
| G11.U100.G67 | month-end | monthly EW | trend half | +37.7% | +110.6% | +38.7% | +29.4% |  | +54.1% |
| G11.U100.G67 | month-end | monthly EW | none | +61.5% | +157.0% | +41.3% | +43.7% |  | +75.9% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm [executed one close later] | -26.8% | -19.3% | -26.5% | -22.6% | -29.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.7% | -20.7% | -23.4% | -17.4% | -28.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.7% | -20.3% | -23.4% | -17.4% | -28.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -21.9% | -20.5% | -25.5% | -21.4% | -26.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.2% | -20.2% | -28.1% | -19.9% | -28.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.9% | -21.3% | -27.0% | -20.1% | -34.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -27.9% | -21.3% | -26.0% | -19.8% | -31.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.2% | -21.1% | -26.0% | -20.5% | -30.4% |
| G15.Q75.G67 | storm + trend half | -27.3% | -16.5% | -24.8% | -17.8% | -26.9% |
| G15.Q75.G67 | storm + trend out | -30.3% | -12.0% | -24.8% | -17.5% | -24.5% |
| G15.Q75.G67 | trend half | -28.6% | -23.1% | -33.8% | -19.8% | -26.9% |
| G15.Q75.G67 | none | -27.6% | -33.4% | -42.2% | -23.1% | -29.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.5% | -13.0% | -23.9% | -16.1% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.4% | -15.0% | -24.8% | -16.1% | -27.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.5% | -13.0% | -31.3% | -16.1% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -23.2% | -19.1% | -17.5% | -17.5% | -18.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 1x all | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x all | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V stop-sized all | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in V windows | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.U100.G67 | storm | -24.0% | -20.6% | -25.2% | -16.2% | -29.3% |
| G15.U100.G67 | storm [executed one close later] | -25.3% | -19.3% | -26.6% | -21.2% | -28.6% |
| G15.U100.G67 | storm + trend half | -27.2% | -16.9% | -25.2% | -15.0% | -26.6% |
| G15.U100.G67 | storm + trend out | -31.1% | -13.3% | -25.2% | -15.3% | -24.0% |
| G15.U100.G67 | trend half | -28.4% | -20.7% | -32.5% | -17.7% | -26.6% |
| G15.U100.G67 | none | -26.7% | -28.2% | -38.0% | -21.7% | -29.3% |
| G14.Q75.G67 | storm | -25.0% | -21.3% | -25.5% | -18.2% | -28.4% |
| G14.Q75.G67 | storm [executed one close later] | -26.9% | -19.6% | -27.3% | -21.9% | -27.4% |
| G14.Q75.G67 | storm + trend half | -27.4% | -17.0% | -25.5% | -17.4% | -25.1% |
| G14.Q75.G67 | storm + trend out | -30.4% | -12.6% | -25.5% | -17.2% | -23.9% |
| G14.Q75.G67 | trend half | -28.6% | -22.9% | -34.3% | -19.5% | -25.1% |
| G14.Q75.G67 | none | -27.6% | -32.5% | -42.6% | -22.4% | -28.4% |
| G14.U100.G67 | storm | -24.0% | -20.4% | -24.6% | -17.3% | -28.1% |
| G14.U100.G67 | storm [executed one close later] | -25.4% | -19.1% | -26.2% | -22.1% | -27.1% |
| G14.U100.G67 | storm + trend half | -27.2% | -16.8% | -24.6% | -15.8% | -25.0% |
| G14.U100.G67 | storm + trend out | -31.2% | -13.2% | -24.6% | -15.3% | -23.4% |
| G14.U100.G67 | trend half | -28.5% | -20.8% | -33.5% | -18.5% | -25.0% |
| G14.U100.G67 | none | -26.7% | -28.3% | -42.0% | -22.6% | -28.1% |
| G13.Q75.G67 | storm | -25.8% | -21.1% | -25.1% | -19.0% | -27.9% |
| G13.Q75.G67 | storm [executed one close later] | -27.5% | -19.3% | -27.0% | -22.1% | -27.1% |
| G13.Q75.G67 | storm + trend half | -27.8% | -16.9% | -25.1% | -18.2% | -24.7% |
| G13.Q75.G67 | storm + trend out | -30.6% | -12.8% | -25.1% | -18.3% | -23.9% |
| G13.Q75.G67 | trend half | -29.1% | -22.7% | -34.0% | -20.1% | -24.7% |
| G13.Q75.G67 | none | -28.3% | -32.1% | -42.3% | -22.8% | -27.9% |
| G13.U100.G67 | storm | -23.9% | -19.7% | -24.1% | -17.3% | -28.2% |
| G13.U100.G67 | storm [executed one close later] | -25.2% | -18.2% | -25.9% | -22.1% | -27.6% |
| G13.U100.G67 | storm + trend half | -27.1% | -16.3% | -24.1% | -15.8% | -25.1% |
| G13.U100.G67 | storm + trend out | -31.1% | -13.0% | -24.1% | -15.3% | -22.9% |
| G13.U100.G67 | trend half | -28.4% | -20.4% | -33.1% | -18.5% | -25.1% |
| G13.U100.G67 | none | -26.5% | -27.8% | -41.6% | -22.6% | -28.2% |
| G12.Q75.G67 | storm | -26.0% | -21.2% | -25.4% | -18.1% | -27.9% |
| G12.Q75.G67 | storm [executed one close later] | -27.6% | -19.4% | -26.8% | -21.4% | -27.1% |
| G12.Q75.G67 | storm + trend half | -27.9% | -17.0% | -25.4% | -17.4% | -24.7% |
| G12.Q75.G67 | storm + trend out | -30.5% | -12.9% | -25.4% | -17.5% | -23.9% |
| G12.Q75.G67 | trend half | -29.1% | -23.2% | -34.2% | -19.2% | -24.7% |
| G12.Q75.G67 | none | -28.5% | -32.9% | -42.6% | -21.9% | -27.9% |
| G12.U100.G67 | storm | -23.9% | -20.6% | -24.1% | -17.3% | -28.2% |
| G12.U100.G67 | storm [executed one close later] | -25.2% | -19.1% | -25.9% | -21.6% | -27.6% |
| G12.U100.G67 | storm + trend half | -27.1% | -17.4% | -24.1% | -16.0% | -25.1% |
| G12.U100.G67 | storm + trend out | -31.1% | -14.3% | -24.1% | -15.6% | -22.9% |
| G12.U100.G67 | trend half | -28.4% | -21.2% | -33.1% | -18.3% | -25.1% |
| G12.U100.G67 | none | -26.5% | -28.0% | -41.6% | -21.9% | -28.2% |
| G11.Q75.G67 | storm | -26.0% | -22.3% | -25.5% | -17.3% | -29.0% |
| G11.Q75.G67 | storm [executed one close later] | -27.7% | -20.7% | -27.3% | -20.8% | -27.7% |
| G11.Q75.G67 | storm + trend half | -27.9% | -18.0% | -25.5% | -16.7% | -26.3% |
| G11.Q75.G67 | storm + trend out | -30.5% | -13.8% | -25.5% | -17.3% | -26.3% |
| G11.Q75.G67 | trend half | -29.1% | -24.3% | -33.5% | -18.8% | -26.3% |
| G11.Q75.G67 | none | -28.5% | -34.3% | -42.1% | -21.5% | -29.0% |
| G11.U100.G67 | storm | -24.4% | -19.9% | -24.0% | -16.5% | -29.0% |
| G11.U100.G67 | storm [executed one close later] | -25.8% | -18.3% | -25.5% | -21.0% | -27.9% |
| G11.U100.G67 | storm + trend half | -27.1% | -16.5% | -24.0% | -15.3% | -26.4% |
| G11.U100.G67 | storm + trend out | -30.6% | -13.2% | -24.0% | -15.2% | -26.4% |
| G11.U100.G67 | trend half | -28.4% | -20.5% | -33.0% | -17.8% | -26.4% |
| G11.U100.G67 | none | -27.0% | -27.7% | -41.5% | -21.6% | -29.0% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 34; median capture 31%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +27.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 43% | +9097% | +534% | 41% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 24% | +2783% | +35% | 9% | -59% | -13% | +45% | +17% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 3 | 19% | +2777% | -8% | -3% | -66% | -15% | +13% | +1296% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 31% | +2351% | +14% | 4% | -69% | -27% | +37% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 51% | +1895% | +126% | 27% | -38% | -14% | +69% | +17% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 53% | +1578% | +198% | 39% | -51% | -14% | +104% | +16% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 6 | 43% | +1447% | +306% | 51% | -56% | -16% | +88% | +30% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 43% | +1331% | +75% | 21% | -48% | +5% | +46% | +303% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 33% | +1234% | +64% | 19% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 42% | +986% | +78% | 24% | -51% | -27% | +83% | +19% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| 1177.HK | 2012-06-25 → 2018-08-06 | 6.1 | 4 | 58% | +771% | +268% | 60% | -38% | -13% | +111% | +28% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 8 | 42% | +694% | +108% | 35% | -48% | -21% | +98% | +17% |
| SE | 2019-12-10 → 2021-11-30 | 2.0 | 2 | 96% | +686% | +519% | 88% | -29% | +6% | +483% | +27% |
| HTHT | 2013-01-10 → 2018-03-27 | 5.2 | 4 | 62% | +643% | +470% | 87% | -44% | -8% | +343% | +6% |
| RKLB | 2024-10-01 → 2026-04-01 | 1.5 | 2 | 48% | +610% | +139% | 44% | -48% | +18% | +102% | +197% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 41%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +24.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 43% | +9097% | +534% | 41% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 25% | +2783% | +62% | 14% | -59% | -13% | +45% | +15% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 3 | 19% | +2777% | -8% | -3% | -66% | -15% | +13% | +1296% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 12 | 64% | +1895% | +308% | 47% | -38% | -14% | +71% | +11% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 6 | 43% | +1447% | +306% | 51% | -56% | -16% | +88% | +30% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 11 | 43% | +1394% | +358% | 56% | -65% | -16% | +78% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 9 | 50% | +1234% | +122% | 31% | -34% | -13% | +97% | +18% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 6 | 21% | +1177% | +58% | 18% | -64% | -16% | +55% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| 1177.HK | 2012-06-25 → 2020-03-20 | 7.7 | 8 | 59% | +849% | +277% | 59% | -65% | -13% | +111% | +13% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| 9992.HK | 2023-09-06 → 2025-10-29 | 2.1 | 2 | 83% | +819% | +527% | 83% | -32% | -18% | +663% | +46% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 44%, median share of time held 62%, median round trips 3, median re-buy price vs the previous exit +37.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 17% | +5138% | +137% | 22% | -59% | -16% | +81% | +370% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 69% | +5097% | +1067% | 62% | -85% | +1% | +234% | +21% |
| NVDA | 2017-05-16 → 2026-11-30 | 9.5 | 3 | 67% | +4433% | +244% | 32% | -66% | -14% | +252% | +266% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 56% | +4028% | +28% | 7% | -60% | -44% | +42% | +83% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| MELI | 2012-03-23 → 2025-09-30 | 13.5 | 10 | 65% | +2369% | +239% | 38% | -69% | -23% | +233% | +14% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 3 | 47% | +2011% | +141% | 29% | -63% | -18% | +169% | +199% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 3 | 94% | +1895% | +1034% | 81% | -38% | +13% | +548% | +33% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 5 | 54% | +1591% | +232% | 42% | -48% | -14% | +96% | +31% |
| ODFL | 2013-01-08 → 2024-01-05 | 11.0 | 2 | 33% | +1582% | +133% | 30% | -38% | +23% | +89% | +623% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 69% | +1495% | +505% | 65% | -51% | -14% | +574% | +11% |
| URI | 2013-02-07 → 2025-12-31 | 12.9 | 2 | 42% | +1493% | +172% | 36% | -64% | +28% | +113% | +485% |
| META | 2013-08-15 → 2026-03-31 | 12.6 | 8 | 61% | +1477% | +190% | 39% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 46% | +1394% | +153% | 34% | -65% | -16% | +171% | +11% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 2 | 64% | +1331% | +108% | 28% | -48% | +15% | +81% | +588% |
| SMCI | 2015-04-20 → 2025-10-29 | 10.5 | 4 | 24% | +1322% | +322% | 54% | -85% | -29% | +159% | +27% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 3 | 56% | +1250% | +49% | 15% | -46% | -31% | +178% | +205% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| NVMI.TA | 2018-03-28 → 2026-08-31 | 8.4 | 3 | 58% | +1189% | +15% | 5% | -52% | -10% | +28% | +236% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| DXCM | 2013-11-13 → 2022-04-29 | 8.5 | 4 | 83% | +1113% | +685% | 83% | -56% | -16% | +173% | +27% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| 1177.HK | 2012-06-25 → 2019-12-05 | 7.4 | 3 | 70% | +848% | +664% | 90% | -65% | +15% | +214% | +13% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 8 | 58% | +843% | +225% | 52% | -51% | -14% | +77% | +9% |
| GMAB.CO | 2014-02-21 → 2023-02-16 | 9.0 | 4 | 69% | +777% | +299% | 64% | -48% | -21% | +356% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 40%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +33.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 6% | +5138% | -10% | -3% | -59% | -16% | +7% | +5736% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 65% | +5097% | +788% | 55% | -85% | +1% | +191% | +26% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| NVDA | 2017-12-27 → 2026-11-30 | 8.9 | 3 | 51% | +3037% | -34% | -12% | -66% | -35% | +30% | +608% |
| MELI | 2012-03-23 → 2025-09-30 | 13.5 | 10 | 65% | +2369% | +239% | 38% | -69% | -23% | +233% | +14% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 2 | 36% | +2011% | +146% | 29% | -63% | -9% | +169% | +760% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 3 | 94% | +1895% | +1034% | 81% | -38% | +13% | +548% | +33% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 7 | 51% | +1647% | -46% | -21% | -60% | -44% | +42% | +83% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 69% | +1495% | +505% | 65% | -51% | -14% | +574% | +11% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 30% | +1443% | +121% | 29% | -48% | -16% | +105% | +37% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 30% | +1394% | +52% | 16% | -65% | -16% | +171% | +11% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 2 | 64% | +1331% | +108% | 28% | -48% | +15% | +81% | +588% |
| SMCI | 2015-04-20 → 2025-10-29 | 10.5 | 4 | 24% | +1322% | +322% | 54% | -85% | -29% | +159% | +27% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 66% | +1234% | +326% | 56% | -34% | -8% | +365% | +95% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 23% | +1205% | +43% | 14% | -38% | -3% | +47% | +812% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| URI | 2013-05-10 → 2024-12-31 | 11.6 | 5 | 17% | +1137% | +15% | 5% | -64% | -16% | +55% | +48% |
| DXCM | 2013-11-13 → 2022-04-29 | 8.5 | 4 | 83% | +1113% | +685% | 83% | -56% | -16% | +173% | +27% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 54% | +843% | +87% | 28% | -51% | -27% | +77% | +17% |
| 1177.HK | 2012-06-25 → 2018-08-06 | 6.1 | 4 | 59% | +771% | +258% | 59% | -38% | -15% | +111% | +31% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 6 | 60% | +694% | +177% | 49% | -48% | -21% | +98% | +10% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 32%, median share of time held 48%, median round trips 6, median re-buy price vs the previous exit +31.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 55% | +9097% | +667% | 45% | -64% | -11% | +230% | +53% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 4% | +5138% | -26% | -8% | -59% | -16% | -11% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 39% | +3634% | -34% | -12% | -66% | -17% | +13% | +230% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 32% | +2783% | +126% | 24% | -59% | -13% | +69% | +22% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 38% | +2351% | +35% | 9% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 12 | 54% | +1895% | +133% | 28% | -38% | -14% | +80% | +14% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 54% | +1578% | +259% | 45% | -51% | -14% | +119% | +19% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 58% | +1447% | +271% | 48% | -56% | -16% | +108% | +32% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 67% | +1381% | +72% | 20% | -62% | -45% | +340% | +32% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 43% | +1363% | +286% | 50% | -61% | -5% | +261% | +100% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 55% | +1331% | +22% | 8% | -48% | +2% | +15% | +329% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 5 | 36% | +1234% | +86% | 24% | -34% | -13% | +139% | +56% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 19% | +1205% | +54% | 17% | -38% | -3% | +59% | +746% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 16% | +1177% | +18% | 7% | -64% | -16% | +55% | +48% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 40% | +914% | +285% | 58% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 66% | +856% | +225% | 52% | -37% | -21% | +253% | +30% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 54% | +843% | +87% | 28% | -51% | -27% | +77% | +17% |
| 1177.HK | 2012-06-25 → 2018-08-06 | 6.1 | 4 | 58% | +771% | +268% | 60% | -38% | -13% | +111% | +28% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 34%, median share of time held 49%, median round trips 5, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 2 | 4% | +4658% | -33% | -10% | -59% | -19% | -16% | +6967% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 31% | +2783% | +62% | 14% | -59% | -20% | +69% | +30% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 38% | +2351% | +35% | 9% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 12 | 54% | +1895% | +133% | 28% | -38% | -14% | +80% | +14% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 54% | +1578% | +259% | 45% | -51% | -14% | +119% | +19% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 57% | +1447% | +206% | 41% | -56% | -16% | +108% | +32% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 21% | +1394% | +72% | 20% | -65% | -16% | +78% | +9% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 61% | +1381% | +35% | 11% | -62% | -45% | +317% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 54% | +1331% | +25% | 8% | -48% | +4% | +15% | +327% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 5 | 36% | +1234% | +86% | 24% | -34% | -13% | +139% | +56% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 19% | +1205% | +54% | 17% | -38% | -3% | +59% | +746% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 16% | +1177% | +18% | 7% | -64% | -16% | +55% | +48% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 40% | +914% | +285% | 58% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 66% | +856% | +225% | 52% | -37% | -21% | +253% | +30% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 54% | +843% | +87% | 28% | -51% | -27% | +77% | +17% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| 1177.HK | 2012-06-25 → 2018-08-06 | 6.1 | 4 | 58% | +771% | +268% | 60% | -38% | -13% | +111% | +28% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 31%, median share of time held 51%, median round trips 5, median re-buy price vs the previous exit +31.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 61% | +5097% | +3848% | 93% | -85% | -23% | +1115% | +11% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 6% | +4658% | -30% | -9% | -59% | -19% | +5% | +726% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 28% | +3999% | -35% | -11% | -59% | -27% | +45% | +27% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 38% | +2351% | +42% | 11% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +417% | 54% | -69% | -22% | +159% | +125% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 51% | +1895% | +134% | 28% | -38% | -14% | +69% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 53% | +1578% | +198% | 39% | -51% | -14% | +104% | +16% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 55% | +1447% | +267% | 47% | -56% | -16% | +96% | +33% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 9 | 23% | +1394% | +53% | 16% | -65% | -16% | +78% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 57% | +1381% | +43% | 13% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 54% | +1331% | +25% | 8% | -48% | +4% | +15% | +327% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 5 | 36% | +1234% | +86% | 24% | -34% | -13% | +139% | +56% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 36% | +1178% | +97% | 27% | -48% | -14% | +54% | +36% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| URI | 2013-05-10 → 2024-06-28 | 11.1 | 4 | 22% | +1031% | +61% | 20% | -64% | -10% | +55% | +28% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 43% | +986% | +51% | 17% | -51% | -27% | +83% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 40% | +914% | +285% | 58% | -83% | -7% | +91% | +25% |
| FIX | 2023-06-15 → 2026-08-31 | 3.2 | 2 | 86% | +861% | +449% | 75% | -46% | +124% | +145% | +75% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 57% | +856% | +96% | 30% | -37% | -21% | +52% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| GMAB.CO | 2014-02-21 → 2023-02-16 | 9.0 | 4 | 54% | +777% | +311% | 65% | -48% | -21% | +350% | +17% |
| 1177.HK | 2012-06-25 → 2018-08-06 | 6.1 | 3 | 62% | +771% | +336% | 68% | -38% | -13% | +137% | +42% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 24, 2013: 34, 2014: 38, 2015: 46, 2016: 43, 2017: 41, 2018: 48, 2019: 50, 2020: 43, 2021: 53, 2022: 58, 2023: 36, 2024: 50, 2025: 57, 2026: 55. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 85 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-10-30 | 78 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2024, 2025 |
| TDG | 2012-11-30 | 2025-10-31 | 72 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| 2020.HK | 2014-11-28 | 2022-01-31 | 72 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2026-06-30 | 71 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| URI | 2012-12-31 | 2025-11-28 | 71 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2025-08-29 | 70 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| 2313.HK | 2013-01-31 | 2020-02-28 | 64 | 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AMZN | 2013-02-28 | 2021-04-30 | 64 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 61 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| PANW | 2015-07-31 | 2025-08-29 | 59 | 2015, 2016, 2022, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NVMI.TA | 2017-12-29 | 2026-07-31 | 54 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| META | 2015-01-30 | 2026-02-27 | 54 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| ADBE | 2017-02-28 | 2021-04-30 | 51 | 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2023-12-29 | 48 | 2012, 2013, 2014, 2015, 2016, 2023 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| 2018.HK | 2012-11-30 | 2018-07-31 | 48 | 2012, 2013, 2014, 2016, 2017, 2018 |
| KLAC | 2012-11-30 | 2023-09-29 | 46 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 2331.HK | 2019-07-31 | 2023-03-31 | 45 | 2019, 2020, 2021, 2022, 2023 |
| FTNT | 2012-11-30 | 2023-10-31 | 45 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 42 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2022-02-28 | 42 | 2018, 2019, 2020, 2021, 2022 |
| ODFL | 2012-11-30 | 2023-11-30 | 40 | 2012, 2013, 2014, 2015, 2022, 2023 |
| 1177.HK | 2013-08-30 | 2019-10-31 | 40 | 2013, 2014, 2015, 2018, 2019 |
| BX | 2014-03-31 | 2023-04-28 | 40 | 2014, 2015, 2021, 2022, 2023 |
| ISRG | 2012-11-30 | 2025-08-29 | 39 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| STZ | 2014-06-30 | 2017-07-31 | 38 | 2014, 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 13, 2013: 21, 2014: 25, 2015: 39, 2016: 35, 2017: 27, 2018: 31, 2019: 33, 2020: 27, 2021: 40, 2022: 39, 2023: 14, 2024: 24, 2025: 39, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| MELI | 2017-07-31 | 2025-08-29 | 70 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| 2313.HK | 2013-01-31 | 2020-02-28 | 64 | 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-10-30 | 62 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-06-30 | 61 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AMZN | 2013-02-28 | 2021-04-30 | 57 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 52 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| 2018.HK | 2012-11-30 | 2018-07-31 | 48 | 2012, 2013, 2014, 2016, 2017, 2018 |
| NFLX | 2014-04-30 | 2019-12-31 | 48 | 2014, 2016, 2017, 2018, 2019 |
| 2020.HK | 2016-12-30 | 2022-01-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| MPWR | 2015-10-30 | 2022-11-30 | 45 | 2015, 2016, 2017, 2021, 2022 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| 0175.HK | 2017-04-28 | 2026-11-30 | 36 | 2017, 2018, 2019, 2025, 2026 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 36 | 2020, 2021, 2022, 2023 |
| INCY | 2014-04-30 | 2017-03-31 | 35 | 2014, 2015, 2016, 2017 |
| PWR | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| SMCI | 2015-02-27 | 2025-08-29 | 32 | 2015, 2016, 2024, 2025 |
| GMAB.CO | 2015-04-30 | 2021-10-29 | 30 | 2015, 2016, 2017, 2018, 2021 |
| FTNT | 2015-11-30 | 2023-10-31 | 29 | 2015, 2016, 2021, 2022, 2023 |
| META | 2015-09-30 | 2018-01-31 | 29 | 2015, 2016, 2017, 2018 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2024, 2025 |
| 3808.HK | 2019-04-30 | 2026-12-31 | 28 | 2019, 2020, 2026 |
| CNC | 2012-11-30 | 2016-12-30 | 28 | 2012, 2013, 2015, 2016 |
| PLTR | 2024-10-31 | 2026-12-31 | 27 | 2024, 2025, 2026 |
| PYPL | 2018-10-31 | 2022-01-31 | 26 | 2018, 2019, 2021, 2022 |
| 0027.HK | 2012-11-30 | 2014-12-31 | 26 | 2012, 2013, 2014 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 17, 2014: 20, 2015: 21, 2016: 22, 2017: 18, 2018: 23, 2019: 16, 2020: 17, 2021: 17, 2022: 17, 2023: 14, 2024: 19, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2020-09-30 | 43 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 42 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 36 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 33 | 2020, 2021, 2022, 2023 |
| VEEV | 2017-05-31 | 2020-10-30 | 33 | 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2025-06-30 | 30 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| 2018.HK | 2013-02-28 | 2018-03-30 | 24 | 2013, 2016, 2017, 2018 |
| 2313.HK | 2013-01-31 | 2018-09-28 | 24 | 2013, 2014, 2016, 2018 |
| NFLX | 2014-04-30 | 2019-03-29 | 23 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2015-12-31 | 23 | 2012, 2013, 2014, 2015 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| 0027.HK | 2012-11-30 | 2014-08-29 | 22 | 2012, 2013, 2014 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| 0175.HK | 2017-04-28 | 2018-08-31 | 17 | 2017, 2018 |
| TFII.TO | 2012-12-31 | 2023-04-28 | 17 | 2012, 2013, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 16 | 2018, 2019, 2020 |
| TDG | 2012-11-30 | 2016-06-30 | 16 | 2012, 2013, 2014, 2016 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| ULTA | 2012-11-30 | 2017-02-28 | 16 | 2012, 2013, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| ILMN | 2014-04-30 | 2015-09-30 | 16 | 2014, 2015 |
| APO | 2014-01-31 | 2024-05-31 | 15 | 2014, 2023, 2024 |
| CNC | 2012-11-30 | 2016-07-29 | 15 | 2012, 2015, 2016 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| CVNA | 2020-08-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| CLS.TO | 2025-08-29 | 2026-10-30 | 15 | 2025, 2026 |
| PANW | 2015-11-30 | 2022-12-30 | 14 | 2015, 2016, 2022 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 17, 2014: 20, 2015: 21, 2016: 22, 2017: 18, 2018: 23, 2019: 16, 2020: 17, 2021: 17, 2022: 17, 2023: 14, 2024: 19, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-03-31 | 2020-09-30 | 43 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 42 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 36 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 33 | 2020, 2021, 2022, 2023 |
| VEEV | 2017-05-31 | 2020-10-30 | 33 | 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2025-06-30 | 30 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| 2018.HK | 2013-02-28 | 2018-03-30 | 24 | 2013, 2016, 2017, 2018 |
| 2313.HK | 2013-01-31 | 2018-09-28 | 24 | 2013, 2014, 2016, 2018 |
| NFLX | 2014-04-30 | 2019-03-29 | 23 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2015-12-31 | 23 | 2012, 2013, 2014, 2015 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| 0027.HK | 2012-11-30 | 2014-08-29 | 22 | 2012, 2013, 2014 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| 0175.HK | 2017-04-28 | 2018-08-31 | 17 | 2017, 2018 |
| TFII.TO | 2012-12-31 | 2023-04-28 | 17 | 2012, 2013, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 16 | 2018, 2019, 2020 |
| TDG | 2012-11-30 | 2016-06-30 | 16 | 2012, 2013, 2014, 2016 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| ULTA | 2012-11-30 | 2017-02-28 | 16 | 2012, 2013, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| ILMN | 2014-04-30 | 2015-09-30 | 16 | 2014, 2015 |
| APO | 2014-01-31 | 2024-05-31 | 15 | 2014, 2023, 2024 |
| CNC | 2012-11-30 | 2016-07-29 | 15 | 2012, 2015, 2016 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| CVNA | 2020-08-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| CLS.TO | 2025-08-29 | 2026-10-30 | 15 | 2025, 2026 |
| PANW | 2015-11-30 | 2022-12-30 | 14 | 2015, 2016, 2022 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 17, 2014: 16, 2015: 18, 2016: 21, 2017: 21, 2018: 22, 2019: 18, 2020: 17, 2021: 18, 2022: 23, 2023: 24, 2024: 22, 2025: 17, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 46 | 2017, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 42 | 2014, 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| DXCM | 2014-03-31 | 2020-09-30 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2331.HK | 2019-07-31 | 2023-01-31 | 38 | 2019, 2020, 2021, 2022, 2023 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 36 | 2014, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-11-30 | 27 | 2023, 2024, 2025, 2026 |
| PANW | 2015-07-31 | 2023-11-30 | 26 | 2015, 2016, 2022, 2023 |
| AVGO | 2014-11-28 | 2017-01-31 | 25 | 2014, 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| AXON | 2013-08-30 | 2024-08-30 | 21 | 2013, 2014, 2015, 2019, 2020, 2024 |
| TEAM | 2018-09-28 | 2021-10-29 | 21 | 2018, 2019, 2020, 2021 |
| URI | 2012-12-31 | 2024-05-31 | 21 | 2012, 2013, 2014, 2022, 2023, 2024 |
| 0027.HK | 2012-11-30 | 2018-05-31 | 21 | 2012, 2013, 2014, 2018 |
| NFLX | 2014-04-30 | 2019-03-29 | 20 | 2014, 2016, 2017, 2018, 2019 |
| APP | 2024-11-29 | 2026-06-30 | 20 | 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2020-09-30 | 20 | 2017, 2018, 2019, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 19 | 2019, 2020 |
| GILD | 2013-02-28 | 2014-10-31 | 19 | 2013, 2014 |
| FTAI | 2023-12-29 | 2025-05-30 | 18 | 2023, 2024, 2025 |
| 2018.HK | 2013-02-28 | 2018-02-28 | 17 | 2013, 2016, 2017, 2018 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ULTA | 2012-11-30 | 2023-04-28 | 17 | 2012, 2013, 2016, 2017, 2022, 2023 |
| MELI | 2017-07-31 | 2021-01-29 | 17 | 2017, 2018, 2020, 2021 |
| 2313.HK | 2013-01-31 | 2016-11-30 | 16 | 2013, 2016 |
| 0175.HK | 2017-04-28 | 2018-07-31 | 16 | 2017, 2018 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| HTHT | 2016-12-30 | 2019-03-29 | 15 | 2016, 2017, 2018, 2019 |
| INCY | 2014-09-30 | 2015-11-30 | 15 | 2014, 2015 |
| CVNA | 2020-08-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| FTNT | 2022-02-28 | 2023-05-31 | 15 | 2022, 2023 |
| 000660.KS | 2018-03-30 | 2026-12-31 | 15 | 2018, 2026 |
| CLS.TO | 2025-08-29 | 2026-10-30 | 15 | 2025, 2026 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |
| REGN | 2012-11-30 | 2023-09-29 | 15 | 2012, 2013, 2023 |
| INSM | 2025-02-28 | 2026-04-30 | 14 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-10-29 | 14 | 2018, 2019, 2021 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 18 | 12 / 6 | 41% | 6.3% | 61% | +16.2% | +20.0% | 7 | 10 | 7 | 3 | 51 |
| 2020-02-19 | 29 | 24 / 5 | 38% | 5.7% | 66% | +21.3% | +20.7% | 10 | 19 | 10 | 7 | 22 |
| 2025-02-19 | 31 | 23 / 8 | 40% | 4.2% | 48% | +17.6% | -1.4% | 16 | 15 | 12 | 6 | 33 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 2020.HK | 5.31 (2018-06-13) | 3.33 (2018-10-16) | 37% | third | 2019-01-18, 4.07 | 1.9% | 2019-03-04, 5.37 | peak | +32.2% | yes | 2x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 0966.HK | 3.46 (2018-01-23) | 1.87 (2019-01-10) | 46% | third | 2019-02-25, 2.57 | 6.5% | 2019-02-28, 2.38 | stop | -7.4% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2331.HK | 2.50 (2020-01-17) | 1.48 (2020-03-18) | 41% | db | 2020-03-25, 1.80 | 15.0% | 2020-06-02, 2.54 | peak | +41.1% | yes | 2x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | 1801.HK | 4.51 (2020-02-19) | 3.34 (2020-03-16) | 26% | third | 2020-03-26, 4.10 | 8.9% | 2020-04-20, 4.55 | peak | +11.2% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | 2020.HK | 8.74 (2020-01-16) | 5.13 (2020-03-19) | 41% | third | 2020-04-13, 6.63 | 4.4% | 2020-07-08, 8.84 | peak | +33.5% | yes | 2x |
| 2020-02-19 | 2313.HK | 12.32 (2020-01-17) | 7.69 (2020-03-23) | 38% | third | 2020-04-15, 9.63 | 4.1% | 2020-04-24, 9.16 | stop | -4.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | 1810.HK | 1.79 (2020-01-22) | 1.22 (2020-03-23) | 32% | third | 2020-05-11, 1.48 | 4.8% | 2020-06-24, 1.79 | peak | +20.7% |  | 1x |
| 2020-02-19 | 1530.HK | 1.84 (2019-04-09) | 0.79 (2020-03-23) | 57% | third | 2020-05-18, 1.15 | 0.5% | 2020-05-21, 1.12 | stop | -2.0% |  | 1x |
| 2025-02-19 | 9995.HK | 4.18 (2024-05-16) | 2.01 (2025-02-24) | 52% | third | 2025-04-09, 3.31 | 17.3% | 2025-04-15, 4.31 | peak | +30.2% |  | 1x |
| 2025-02-19 | 1209.HK | 4.46 (2024-10-07) | 3.30 (2025-02-20) | 26% | third | 2025-04-09, 4.09 | 9.8% | 2025-06-10, 4.53 | peak | +10.7% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | 2020.HK | 12.87 (2024-10-07) | 9.14 (2025-04-07) | 29% | third | 2025-04-16, 10.60 | 2.0% | 2025-10-30, 10.16 | stop | -4.1% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | 3998.HK | 0.56 (2024-10-23) | 0.42 (2025-04-07) | 26% | db | 2025-04-28, 0.47 | 6.6% | 2025-09-17, 0.56 | peak | +20.6% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2016-11-30 | 2016-11-30 | +10461% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-11-29 | +2463% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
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
| FICO | 2021 | 2016-07-29 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-07-31 | 2012-07-31 | +3383% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2021-02-26 | 2021-02-26 | +644% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | not in universe/prices | | |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2026-02-27 | – |  |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2012-05-31 | 2012-05-31 | +1588% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2015-09-30 | 2015-09-30 | +737% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 795; with income statements: 794; with ≥ 40 quarters (10y): 678; median first quarter: 1999-03-31; median earnings rows: 104
- Tickers with usable quarters: 794; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
