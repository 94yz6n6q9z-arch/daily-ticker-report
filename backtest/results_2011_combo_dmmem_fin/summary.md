# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 06:28 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1768 tickers with prices · 635 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6636 | +0.6% | +2.1% | +4.5% | +9.4% | 53% | +22.7% | +1.8% |
| 2 | 6843 | +0.3% | +0.8% | +1.7% | +3.9% | 52% | +17.2% | -3.8% |
| 3 | 6921 | +0.3% | +0.8% | +1.7% | +4.1% | 52% | +17.4% | -3.7% |
| 4 | 6979 | +0.3% | +1.1% | +2.2% | +5.0% | 54% | +18.4% | -2.7% |
| 5 | 6919 | +0.7% | +1.6% | +2.7% | +6.1% | 55% | +19.4% | -1.7% |
| 6 | 6891 | +0.6% | +1.8% | +4.0% | +8.5% | 56% | +21.8% | +0.7% |
| 7 | 6873 | +0.6% | +2.1% | +4.2% | +9.2% | 58% | +22.5% | +1.5% |
| 8 | 6858 | +0.7% | +2.4% | +4.6% | +8.7% | 55% | +22.1% | +0.9% |
| 9 | 6764 | +0.7% | +1.9% | +4.5% | +10.2% | 57% | +23.5% | +2.5% |
| 10 | 6590 | +1.0% | +3.1% | +6.3% | +12.5% | 57% | +25.8% | +4.9% |

Top decile minus bottom decile, 12M excess return: **+3.1 pp**; rank correlation of decile vs 12M excess: **0.65**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 63182 | 14.4% | 3.4% | 4.1% |
| Score decile 10 | 6089 | 21.7% | 5.5% | 6.9% |
| Score decile 1 | 6158 | 16.0% | 5.0% | 5.1% |
| Score top quintile ∩ buy state | 5038 | 19.8% | 5.2% | 5.8% |
| Score top decile ∩ buy state | 2620 | 20.3% | 5.4% | 7.1% |
| Financials lane top decile ∩ buy state | 402 | 11.9% | 1.0% | 3.5% |
| Current gates proxy | 8122 | 17.9% | 5.2% | 8.4% |
| Inflection (buy state + accelerating growth) | 9085 | 16.9% | 4.5% | 4.7% |
| Score top quintile ∩ buy state OR Inflection | 11180 | 16.9% | 4.3% | 4.6% |
| Buy state, any score (all tickers) | 68564 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +14.8% / 62% (n=3222)
- 2020–22: +2.0% / 47% (n=1359)
- 2023–26: +16.9% / 56% (n=1508)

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
| Exit | 3344 | +1.0% | +2.8% | +12.8% | 58% |
| Caution | 2116 | +0.8% | +2.6% | +11.4% | 57% |
| Pullback-buy | 30 | +3.5% | +3.1% | +12.1% | 80% |
| Breakout | 660 | +0.7% | +0.9% | +10.4% | 54% |
| Confirmed trend | 4634 | +0.8% | +2.7% | +11.9% | 57% |
| Base | 2619 | +0.7% | +1.8% | +8.7% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +20.3% | +28.4% | 0.78 | -29.8% | 53% | 3 |
| Financials lane: top quintile ∩ Buy state | +15.6% | +19.3% | 0.85 | -38.7% | 63% | 5 |
| Score top decile | +24.9% | +19.6% | 1.24 | -32.2% | 67% | 36 |
| Score top quintile ∩ Buy state | +24.0% | +19.6% | 1.20 | -29.8% | 65% | 29 |
| Score top decile ∩ Buy state | +24.7% | +20.7% | 1.17 | -25.6% | 67% | 15 |
| Score top decile ∩ Confirmed trend | +26.4% | +21.8% | 1.19 | -25.6% | 67% | 13 |
| Buy state only (all tickers) | +17.7% | +13.9% | 1.25 | -23.3% | 70% | 410 |
| Inflection (buy state + accelerating growth) | +22.7% | +17.1% | 1.29 | -26.4% | 63% | 54 |
| Score top quintile ∩ Buy state OR Inflection | +22.3% | +16.8% | 1.29 | -25.0% | 62% | 66 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.2% | +19.1% | 1.41 | -21.4% | 68% | 51 |
| 12-1 momentum top decile (all) | +26.5% | +18.3% | 1.39 | -23.5% | 71% | 160 |
| Scored universe (equal weight) | +20.3% | +15.3% | 1.29 | -24.9% | 68% | 377 |
| All tickers (equal weight) | +16.5% | +14.7% | 1.12 | -26.2% | 67% | 1601 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.5% | +20.6% | 1.14 | -25.3% | 62% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.7% | +21.6% | 1.14 | -28.3% | 63% | 13 |
| Score top decile + NDX storm-warning regime | +24.1% | +18.5% | 1.27 | -20.6% | 63% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.4% | +16.5% | 1.32 | -20.3% | 61% | 54 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.7% | +13.9% | 1.37 | -18.2% | 65% | 377 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.0% | +20.6% | 1.15 | -23.7% | 63% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.2% | +21.6% | 1.15 | -25.6% | 63% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.7% | +18.5% | 1.30 | -19.0% | 63% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.4% | +16.6% | 1.31 | -20.9% | 61% | 54 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.7% | +14.2% | 1.35 | -22.8% | 66% | 377 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2499** across 1193 tickers (594 episodes in names with fundamentals). Median gain 180%, median length 499 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2499 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 594 | 93% | **76%** | 43% | 44% |
| Score top quintile | with fundamentals | 594 | 53% | **43%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 594 | 46% | **32%** | 19% | 36% |
| Current gates proxy | with fundamentals | 594 | 49% | **33%** | 24% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 594 | 81% | **58%** | 31% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 594 | 84% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2446): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 32 | 28% | 62% | 62% | 84% |
| 2013 | 14 | 64% | 86% | 86% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 33 | 55% | 85% | 91% | 91% |
| 2017 | 23 | 57% | 74% | 87% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 31 | 58% | 81% | 90% | 94% |
| 2020 | 196 | 15% | 47% | 49% | 70% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 63 | 43% | 56% | 59% | 65% |
| 2023 | 45 | 38% | 76% | 76% | 82% |
| 2024 | 41 | 49% | 51% | 63% | 76% |
| 2025 | 71 | 20% | 55% | 56% | 80% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2018-02-28 | 14% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-05-31 | 35% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2023-10-31 | 38% | 2023-01-31 | 51% | yes | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
| 000660.KS | 2024-11-25 | 2026-06-22 | +1430% | 2025-06-30 | 56% | 2025-06-30 | 56% | yes | -37% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.9% | -43.8% | 2026-11-23 | 1.12 | 1046 | 38% | +8.1% | -2.4% | 7% | 0% | 56 / 97 | 18.5 | 30 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.2% | -42.6% | 2026-11-23 | 1.12 | 1046 | 38% | +8.1% | -2.4% | 7% | 0% | 56 / 97 | 18.5 | 30 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -37.5% | 2026-12-16 | 1.16 | 914 | 41% | +8.9% | -1.9% | 8% | 0% | 76 / 106 | 17.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -35.8% | 2026-11-20 | 1.18 | 619 | 45% | +13.3% | -2.0% | 12% | 1% | 104 / 148 | 16.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -32.6% | 2026-11-20 | 1.20 | 619 | 45% | +13.3% | -2.0% | 12% | 1% | 104 / 148 | 16.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -29.3% | 2025-04-07 | 1.14 | 558 | 45% | +11.3% | -2.0% | 11% | 0% | 104 / 148 | 15.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.1% | -33.8% | 2026-11-20 | 1.17 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -30.9% | 2026-11-20 | 1.20 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -30.3% | 2026-11-20 | 1.20 | 501 | 50% | +17.0% | +0.3% | 13% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -28.1% | 2025-04-07 | 1.13 | 474 | 48% | +13.8% | -1.1% | 12% | 0% | 122 / 170 | 14.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +28.2% | -27.8% | 2025-04-07 | 1.24 | 609 | 49% | +16.1% | -0.6% | 13% | 2% | 133 / 181 | 20.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.8% | -27.8% | 2025-04-07 | 1.23 | 622 | 49% | +16.1% | -0.3% | 13% | 2% | 132 / 181 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +25.0% | -31.0% | 2026-11-20 | 1.12 | 494 | 52% | +28.0% | +1.3% | 17% | 4% | 203 / 325 | 29.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.5% | -29.9% | 2023-05-02 | 1.15 | 470 | 51% | +23.3% | +0.4% | 17% | 3% | 170 / 283 | 24.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +28.2% | -32.8% | 2026-11-20 | 1.16 | 489 | 51% | +20.9% | +0.8% | 16% | 2% | 150 / 217 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +28.7% | -31.6% | 2026-11-20 | 1.19 | 494 | 51% | +20.7% | +0.8% | 16% | 3% | 148 / 211 | 19.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +28.1% | -32.0% | 2026-11-20 | 1.17 | 524 | 50% | +19.2% | -0.2% | 15% | 3% | 148 / 204 | 19.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -28.2% | 2026-11-20 | 1.17 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -32.1% | 2019-10-08 | 1.06 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.0% | -28.5% | 2022-02-22 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.0% | -34.7% | 2020-03-20 | 1.21 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.7% | -35.4% | 2026-11-20 | 1.07 | 519 | 52% | +10.6% | +1.4% | 9% | 2% | 95 / 148 | 14.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +26.6% | -28.1% | 2026-11-20 | 1.16 | 513 | 50% | +13.3% | -0.3% | 13% | 2% | 114 / 167 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +26.8% | -30.6% | 2026-11-20 | 1.13 | 425 | 46% | +14.3% | -2.1% | 12% | 2% | 112 / 166 | 12.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.0% | -27.5% | 2026-11-20 | 1.17 | 479 | 50% | +15.7% | -0.1% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +29.5% | -27.6% | 2025-04-07 | 1.24 | 449 | 50% | +17.4% | +0.0% | 14% | 1% | 132 / 183 | 15.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +28.6% | -28.7% | 2021-05-13 | 1.21 | 406 | 50% | +17.4% | -0.2% | 14% | 1% | 130 / 182 | 13.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +29.0% | -30.1% | 2026-11-25 | 1.22 | 389 | 52% | +18.1% | +1.4% | 14% | 1% | 134 / 183 | 13.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.3% | -29.1% | 2026-11-20 | 1.37 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.6% | -29.5% | 2025-04-07 | 1.38 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +34.2% | -29.4% | 2026-11-20 | 1.39 | 666 | 52% | +22.2% | +1.0% | 16% | 1% | 132 / 178 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +34.5% | -29.5% | 2025-04-07 | 1.40 | 666 | 52% | +22.0% | +1.5% | 15% | 1% | 132 / 178 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +33.9% | -29.9% | 2026-11-20 | 1.38 | 651 | 52% | +22.9% | +1.3% | 16% | 1% | 134 / 184 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +34.3% | -29.6% | 2026-11-20 | 1.39 | 651 | 52% | +22.6% | +1.6% | 16% | 1% | 134 / 184 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +33.5% | -29.8% | 2026-11-20 | 1.37 | 657 | 52% | +22.6% | +1.3% | 16% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +33.9% | -29.5% | 2025-04-07 | 1.38 | 657 | 52% | +22.3% | +1.5% | 15% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.4% | -27.5% | 2021-05-12 | 1.07 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.8% | -29.0% | 2026-11-20 | 1.13 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.4% | -28.2% | 2022-08-26 | 1.07 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.8% | -23.2% | 2019-01-14 | 1.18 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.3% | -30.9% | 2026-11-20 | 1.28 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.9% | -30.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.6% | -30.9% | 2026-11-20 | 1.20 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.5% | -30.9% | 2026-11-20 | 1.17 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.5% | -30.9% | 2026-11-20 | 1.20 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.8% | -33.8% | 2020-04-03 | 1.25 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.5% | -31.8% | 2020-04-03 | 1.21 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.8% | -35.0% | 2020-04-03 | 1.26 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.8% | -34.7% | 2020-04-03 | 1.26 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.0% | -30.9% | 2026-11-20 | 1.20 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.4% | -33.9% | 2020-04-03 | 1.27 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.9% | -35.1% | 2020-04-03 | 1.26 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.3% | -34.8% | 2020-04-03 | 1.28 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.6% | -30.9% | 2026-11-20 | 1.17 | 515 | 49% | +16.4% | -0.7% | 14% | 2% | 133 / 181 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.4% | -30.9% | 2026-11-20 | 1.30 | 515 | 49% | +16.4% | -0.7% | 14% | 2% | 133 / 181 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.6% | -30.9% | 2026-11-20 | 1.33 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.5% | -30.9% | 2026-11-20 | 1.15 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.2% | -30.9% | 2026-11-20 | 1.20 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.8% | -30.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.5% | -30.9% | 2026-11-20 | 1.15 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.0% | -30.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.1% | -30.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -30.9% | 2026-11-20 | 1.31 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.7% | -30.9% | 2026-11-20 | 1.35 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.8% | -30.9% | 2026-11-20 | 1.34 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.9% | -30.9% | 2026-11-20 | 1.31 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.5% | -30.9% | 2026-11-20 | 1.35 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.7% | -30.9% | 2026-11-20 | 1.21 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.6% | -30.9% | 2026-11-20 | 1.27 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.6% | -30.9% | 2026-11-20 | 1.30 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.1% | -30.9% | 2026-11-20 | 1.33 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +40.2% | -29.1% | 2026-11-20 | 1.49 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.9% | -29.1% | 2026-11-20 | 1.50 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +42.6% | -29.5% | 2025-04-07 | 1.49 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +40.8% | -29.5% | 2026-11-20 | 1.50 | 676 | 52% | +21.9% | +1.3% | 15% | 1% | 129 / 176 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.5% | -29.5% | 2026-11-20 | 1.51 | 676 | 52% | +21.9% | +1.3% | 15% | 1% | 129 / 176 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +40.6% | -33.3% | 2026-11-20 | 1.48 | 647 | 51% | +22.3% | +1.3% | 16% | 2% | 141 / 188 | 22.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.3% | -33.3% | 2026-11-20 | 1.49 | 647 | 51% | +22.3% | +1.3% | 16% | 2% | 141 / 188 | 22.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +38.9% | -34.8% | 2026-11-20 | 1.43 | 677 | 50% | +21.6% | +0.1% | 16% | 2% | 134 / 184 | 22.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.6% | -34.8% | 2026-11-20 | 1.45 | 677 | 50% | +21.6% | +0.1% | 16% | 2% | 134 / 184 | 22.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +36.1% | -29.1% | 2026-11-20 | 1.40 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +36.2% | -29.5% | 2025-04-07 | 1.40 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +39.4% | -29.1% | 2026-11-20 | 1.45 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +39.2% | -29.5% | 2025-04-07 | 1.45 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +41.2% | -29.1% | 2026-11-20 | 1.48 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +41.0% | -29.5% | 2025-04-07 | 1.47 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.3% | -29.1% | 2026-11-20 | 1.50 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.3% | -29.5% | 2025-04-07 | 1.49 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.3% | -29.4% | 2026-11-20 | 1.52 | 666 | 52% | +22.2% | +1.0% | 16% | 1% | 132 / 178 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.9% | -29.9% | 2026-11-20 | 1.50 | 651 | 52% | +22.9% | +1.3% | 16% | 1% | 134 / 184 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.6% | -29.8% | 2026-11-20 | 1.50 | 657 | 52% | +22.6% | +1.3% | 16% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -35.3% | 2026-11-20 | 1.16 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.8% | -32.3% | 2026-11-20 | 1.18 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.2% | 2026-11-23 | 1.16 | 593 | 49% | +14.4% | -0.6% | 12% | 1% | 123 / 168 | 18.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +29.9% | -33.9% | 2020-03-23 | 1.17 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.2% | -32.3% | 2026-11-20 | 1.31 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.3% | -37.1% | 2026-11-23 | 1.09 | 480 | 47% | +13.4% | -1.5% | 11% | 1% | 124 / 164 | 14.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.7% | -33.3% | 2026-11-23 | 1.10 | 480 | 47% | +13.4% | -1.5% | 11% | 1% | 124 / 164 | 14.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.9% | 2026-12-21 | 1.10 | 456 | 49% | +13.3% | -0.5% | 11% | 0% | 122 / 163 | 13.6 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.9% | -30.5% | 2026-11-20 | 1.16 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -28.7% | 2025-04-07 | 1.17 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.0% | 2025-04-07 | 1.14 | 532 | 50% | +17.0% | +0.0% | 13% | 1% | 150 / 185 | 17.9 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.4% | -28.5% | 2018-12-24 | 1.12 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.7% | -33.4% | 2019-10-02 | 1.01 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.5% | -29.6% | 2018-12-24 | 1.13 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +29.9% | -34.1% | 2020-03-18 | 1.15 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| Ab10.Q75.An30 | daily | Caution/Exit | drift | storm | +27.5% | -46.2% | 2026-11-23 | 1.11 | 923 | 37% | +8.2% | -2.5% | 7% | 0% | 56 / 95 | 16.1 | 27 |
| Ab10.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +26.6% | -44.9% | 2026-11-23 | 1.11 | 923 | 37% | +8.2% | -2.5% | 7% | 0% | 56 / 95 | 16.1 | 27 |
| Ab10.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -40.0% | 2026-12-16 | 1.15 | 801 | 40% | +9.1% | -1.9% | 7% | 0% | 77 / 105 | 15.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.0% | -35.5% | 2026-11-20 | 1.19 | 550 | 45% | +13.3% | -2.2% | 12% | 1% | 100 / 143 | 14.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -32.3% | 2026-11-20 | 1.20 | 550 | 45% | +13.3% | -2.2% | 12% | 1% | 100 / 143 | 14.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -29.4% | 2023-05-02 | 1.15 | 489 | 45% | +11.1% | -2.1% | 11% | 0% | 101 / 143 | 12.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.8% | -33.4% | 2026-11-20 | 1.17 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.2% | -30.6% | 2026-11-20 | 1.19 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.2% | -30.4% | 2026-11-20 | 1.19 | 451 | 49% | +16.4% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -27.9% | 2026-11-23 | 1.12 | 420 | 47% | +13.2% | -1.8% | 11% | 0% | 119 / 163 | 12.5 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.9% | -28.0% | 2026-11-20 | 1.16 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -33.2% | 2019-10-08 | 1.05 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.0% | -29.0% | 2022-02-22 | 1.16 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.5% | -36.5% | 2020-03-20 | 1.17 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.7% | -28.7% | 2026-11-20 | 1.37 | 626 | 51% | +20.3% | +0.5% | 14% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.1% | -29.5% | 2025-04-07 | 1.38 | 626 | 51% | +19.8% | +0.7% | 15% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.8% | -28.9% | 2023-10-26 | 1.49 | 626 | 51% | +20.3% | +0.5% | 14% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.7% | -29.5% | 2025-04-07 | 1.49 | 626 | 51% | +19.8% | +0.7% | 15% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +34.1% | -30.1% | 2026-11-20 | 1.37 | 609 | 52% | +23.0% | +1.4% | 16% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +34.6% | -29.5% | 2025-04-07 | 1.39 | 609 | 52% | +22.7% | +1.9% | 15% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.2% | -30.1% | 2026-11-20 | 1.50 | 609 | 52% | +23.0% | +1.4% | 16% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +34.6% | -30.0% | 2026-11-20 | 1.39 | 617 | 51% | +22.6% | +0.7% | 16% | 1% | 132 / 174 | 19.6 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +35.0% | -29.7% | 2026-11-20 | 1.40 | 617 | 52% | +22.4% | +1.5% | 15% | 1% | 132 / 174 | 19.6 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.7% | -30.0% | 2026-11-20 | 1.51 | 617 | 51% | +22.6% | +0.7% | 16% | 1% | 132 / 174 | 19.6 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +34.3% | -30.5% | 2026-11-20 | 1.37 | 604 | 51% | +23.2% | +1.3% | 16% | 1% | 134 / 180 | 19.9 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +34.8% | -30.2% | 2026-11-20 | 1.39 | 604 | 52% | +22.9% | +2.0% | 15% | 1% | 134 / 180 | 19.9 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.4% | -30.5% | 2026-11-20 | 1.50 | 604 | 51% | +23.2% | +1.3% | 16% | 1% | 134 / 180 | 19.9 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.6% | -34.4% | 2026-11-20 | 1.18 | 527 | 49% | +15.9% | -0.6% | 13% | 2% | 137 / 175 | 16.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.9% | -31.4% | 2026-11-20 | 1.20 | 527 | 49% | +15.9% | -0.6% | 13% | 2% | 137 / 175 | 16.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -30.5% | 2026-11-23 | 1.18 | 529 | 48% | +14.0% | -0.6% | 11% | 1% | 124 / 163 | 15.7 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.5% | -36.3% | 2026-11-23 | 1.11 | 424 | 47% | +13.8% | -1.5% | 11% | 1% | 120 / 162 | 12.6 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.9% | -32.4% | 2026-11-23 | 1.12 | 424 | 47% | +13.8% | -1.5% | 11% | 1% | 120 / 162 | 12.6 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -31.6% | 2026-12-21 | 1.12 | 400 | 50% | +13.7% | -0.1% | 11% | 0% | 124 / 160 | 11.8 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | drift | storm | +31.3% | -29.8% | 2025-04-07 | 1.22 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +30.0% | -28.5% | 2025-04-07 | 1.22 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -28.5% | 2025-04-07 | 1.18 | 466 | 52% | +17.9% | +0.6% | 13% | 1% | 151 / 184 | 15.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -28.9% | 2018-12-24 | 1.18 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -33.0% | 2019-10-02 | 1.07 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +27.5% | -30.0% | 2018-12-24 | 1.19 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +31.9% | -34.3% | 2020-03-18 | 1.19 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab8.Q75.An30 | daily | Caution/Exit | drift | storm | +28.6% | -46.0% | 2026-11-23 | 1.13 | 818 | 36% | +8.2% | -2.9% | 8% | 0% | 54 / 92 | 13.8 | 23 |
| Ab8.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +27.6% | -44.7% | 2026-11-23 | 1.12 | 818 | 36% | +8.2% | -2.9% | 8% | 0% | 54 / 92 | 13.8 | 23 |
| Ab8.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -39.9% | 2026-12-16 | 1.14 | 700 | 39% | +9.1% | -2.4% | 8% | 0% | 75 / 102 | 13.1 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.7% | -35.5% | 2026-11-20 | 1.25 | 487 | 44% | +13.5% | -2.6% | 13% | 1% | 98 / 137 | 12.2 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.7% | -32.3% | 2026-11-20 | 1.26 | 487 | 44% | +13.5% | -2.6% | 13% | 1% | 98 / 137 | 12.2 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -29.4% | 2023-05-02 | 1.16 | 427 | 44% | +10.9% | -2.9% | 11% | 0% | 99 / 138 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.7% | -33.3% | 2026-11-20 | 1.22 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.1% | -30.3% | 2026-11-20 | 1.24 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.0% | -30.0% | 2026-11-20 | 1.23 | 398 | 49% | +17.0% | -0.7% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -34.2% | 2026-11-23 | 1.12 | 367 | 46% | +13.2% | -2.3% | 13% | 1% | 121 / 159 | 10.7 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.6% | -28.0% | 2023-02-21 | 1.20 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.8% | -33.8% | 2019-10-08 | 1.09 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.9% | -29.0% | 2022-02-22 | 1.22 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.7% | -34.3% | 2020-03-20 | 1.23 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.1% | -28.2% | 2026-11-20 | 1.40 | 573 | 51% | +21.1% | +0.6% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.6% | -28.8% | 2025-04-07 | 1.41 | 573 | 51% | +20.7% | +1.4% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.4% | -28.6% | 2023-10-26 | 1.52 | 573 | 51% | +21.1% | +0.6% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.5% | -28.8% | 2025-04-07 | 1.52 | 573 | 51% | +20.7% | +1.4% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +35.4% | -30.0% | 2026-11-20 | 1.40 | 557 | 52% | +24.0% | +1.4% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +36.1% | -28.8% | 2025-04-07 | 1.42 | 557 | 52% | +23.8% | +2.1% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.8% | -30.0% | 2026-11-20 | 1.53 | 557 | 52% | +24.0% | +1.4% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +35.9% | -29.4% | 2026-11-20 | 1.41 | 563 | 52% | +23.7% | +0.8% | 17% | 1% | 135 / 173 | 17.8 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +36.4% | -29.0% | 2026-11-20 | 1.43 | 563 | 52% | +23.5% | +2.1% | 17% | 1% | 135 / 173 | 17.8 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.3% | -29.4% | 2026-11-20 | 1.54 | 563 | 52% | +23.7% | +0.8% | 17% | 1% | 135 / 173 | 17.8 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +35.7% | -29.8% | 2026-11-20 | 1.41 | 551 | 52% | +24.3% | +1.3% | 17% | 1% | 141 / 179 | 18.0 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +36.3% | -29.3% | 2026-11-20 | 1.42 | 551 | 52% | +24.0% | +2.1% | 17% | 1% | 141 / 179 | 18.0 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.1% | -29.8% | 2026-11-20 | 1.53 | 551 | 52% | +24.3% | +1.3% | 17% | 1% | 141 / 179 | 18.0 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.0% | -34.1% | 2026-11-20 | 1.20 | 465 | 48% | +16.5% | -1.2% | 14% | 3% | 133 / 171 | 14.6 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.9% | -31.2% | 2026-11-20 | 1.21 | 465 | 48% | +16.5% | -1.2% | 14% | 3% | 133 / 171 | 14.6 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -30.2% | 2026-11-23 | 1.15 | 467 | 47% | +14.0% | -1.7% | 12% | 1% | 123 / 158 | 13.5 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.7% | -37.0% | 2026-11-23 | 1.12 | 374 | 47% | +14.3% | -2.1% | 11% | 1% | 118 / 156 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.8% | -33.3% | 2026-11-23 | 1.12 | 374 | 47% | +14.3% | -2.1% | 11% | 1% | 118 / 156 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -32.8% | 2026-12-21 | 1.12 | 351 | 49% | +13.8% | -0.9% | 11% | 1% | 118 / 154 | 10.0 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | drift | storm | +33.1% | -29.5% | 2026-11-20 | 1.24 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +31.4% | -27.8% | 2026-11-20 | 1.24 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.5% | -29.6% | 2023-05-02 | 1.16 | 406 | 49% | +18.0% | -0.2% | 14% | 1% | 124 / 177 | 13.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.0% | -28.5% | 2018-12-24 | 1.20 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.3% | -31.8% | 2019-03-06 | 1.10 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +29.1% | -29.6% | 2018-12-24 | 1.21 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +33.5% | -33.9% | 2020-03-18 | 1.21 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +28.3% | -39.0% | 2026-11-25 | 1.17 | 933 | 38% | +8.6% | -2.5% | 7% | 0% | 58 / 99 | 16.8 | 26 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +27.5% | -38.1% | 2026-11-25 | 1.17 | 933 | 38% | +8.6% | -2.5% | 7% | 0% | 58 / 99 | 16.8 | 26 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -31.7% | 2026-11-23 | 1.17 | 813 | 41% | +9.1% | -1.9% | 8% | 0% | 77 / 108 | 16.1 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.7% | -33.6% | 2026-11-20 | 1.19 | 557 | 45% | +13.1% | -2.0% | 12% | 0% | 104 / 149 | 15.2 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.5% | -30.3% | 2026-11-20 | 1.23 | 557 | 45% | +13.1% | -2.0% | 12% | 0% | 104 / 149 | 15.2 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -30.2% | 2025-04-07 | 1.16 | 497 | 45% | +11.8% | -2.0% | 11% | 0% | 106 / 151 | 13.7 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -31.7% | 2026-11-20 | 1.20 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.1% | -28.2% | 2026-11-20 | 1.24 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.0% | -29.5% | 2025-04-07 | 1.23 | 466 | 50% | +16.4% | +0.7% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.4% | 2025-04-07 | 1.16 | 436 | 48% | +13.5% | -1.1% | 12% | 0% | 120 / 169 | 13.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.3% | -26.4% | 2018-12-24 | 1.19 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -36.2% | 2019-10-22 | 1.07 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.6% | -28.1% | 2018-12-24 | 1.20 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.7% | -35.3% | 2022-06-13 | 1.22 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.9% | -29.7% | 2026-11-20 | 1.41 | 636 | 51% | +20.2% | +0.5% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.2% | -29.8% | 2025-04-07 | 1.41 | 636 | 51% | +19.6% | +1.0% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.2% | -30.7% | 2023-10-27 | 1.51 | 636 | 51% | +20.2% | +0.5% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.4% | -31.8% | 2023-10-27 | 1.50 | 636 | 51% | +19.6% | +1.0% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +34.8% | -30.2% | 2026-11-20 | 1.41 | 618 | 51% | +22.4% | +0.7% | 16% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +35.3% | -29.8% | 2025-04-07 | 1.42 | 618 | 51% | +22.0% | +1.5% | 15% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.1% | -30.7% | 2023-10-27 | 1.52 | 618 | 51% | +22.4% | +0.7% | 16% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +35.3% | -30.1% | 2026-11-20 | 1.41 | 627 | 51% | +22.2% | +0.5% | 16% | 1% | 131 / 176 | 20.1 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +35.8% | -29.8% | 2026-11-20 | 1.42 | 627 | 52% | +21.8% | +1.5% | 15% | 1% | 131 / 176 | 20.1 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.6% | -30.7% | 2023-10-27 | 1.52 | 627 | 51% | +22.2% | +0.5% | 16% | 1% | 131 / 176 | 20.1 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +35.1% | -30.6% | 2026-11-20 | 1.41 | 612 | 51% | +22.7% | +0.6% | 16% | 1% | 132 / 181 | 20.3 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +35.7% | -30.4% | 2026-11-20 | 1.42 | 612 | 52% | +22.3% | +1.6% | 15% | 1% | 132 / 181 | 20.3 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.4% | -30.7% | 2023-10-27 | 1.51 | 612 | 51% | +22.7% | +0.6% | 16% | 1% | 132 / 181 | 20.3 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.4% | -30.5% | 2025-04-07 | 1.19 | 540 | 50% | +16.1% | -0.1% | 13% | 1% | 138 / 182 | 17.9 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -28.8% | 2025-04-07 | 1.22 | 540 | 50% | +16.1% | -0.1% | 13% | 1% | 138 / 182 | 17.9 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -30.8% | 2025-04-07 | 1.16 | 543 | 49% | +13.9% | -0.6% | 12% | 0% | 124 / 169 | 16.8 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.8% | -32.3% | 2026-11-23 | 1.10 | 432 | 48% | +13.2% | -0.8% | 11% | 0% | 126 / 167 | 13.2 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.0% | -30.2% | 2020-04-09 | 1.11 | 432 | 48% | +13.2% | -0.8% | 11% | 0% | 126 / 167 | 13.2 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.7% | 2019-01-14 | 1.11 | 408 | 49% | +12.5% | -0.3% | 11% | 0% | 122 / 164 | 12.3 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +29.1% | -29.7% | 2025-04-07 | 1.17 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -27.8% | 2025-04-07 | 1.18 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -29.5% | 2025-04-07 | 1.12 | 479 | 51% | +16.1% | +0.5% | 13% | 1% | 151 / 188 | 16.5 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -27.8% | 2018-12-24 | 1.14 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -32.8% | 2019-03-06 | 1.02 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.4% | -28.8% | 2018-12-24 | 1.13 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +29.3% | -33.4% | 2020-03-18 | 1.12 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +27.1% | -43.4% | 2026-11-25 | 1.10 | 840 | 37% | +7.3% | -2.8% | 6% | 0% | 56 / 94 | 14.4 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +26.2% | -42.4% | 2026-11-25 | 1.09 | 840 | 37% | +7.3% | -2.8% | 6% | 0% | 56 / 94 | 14.4 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -35.8% | 2026-11-23 | 1.13 | 725 | 39% | +8.0% | -2.3% | 7% | 0% | 78 / 103 | 13.7 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.4% | -31.3% | 2026-11-20 | 1.16 | 496 | 44% | +11.3% | -2.4% | 11% | 0% | 99 / 139 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -28.3% | 2025-04-07 | 1.19 | 496 | 44% | +11.3% | -2.4% | 11% | 0% | 99 / 139 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -30.6% | 2025-04-07 | 1.10 | 435 | 43% | +9.9% | -2.9% | 10% | 0% | 100 / 141 | 11.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.9% | -30.3% | 2025-04-07 | 1.19 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.2% | -28.7% | 2025-04-07 | 1.21 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.3% | -30.1% | 2025-04-07 | 1.18 | 409 | 49% | +15.1% | -0.4% | 11% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -29.8% | 2025-04-07 | 1.11 | 376 | 46% | +11.7% | -1.9% | 11% | 0% | 118 / 159 | 11.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.4% | -26.3% | 2019-10-22 | 1.16 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -38.1% | 2019-10-22 | 1.03 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.9% | -28.4% | 2022-06-13 | 1.14 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.8% | -36.2% | 2020-03-20 | 1.17 | 409 | 49% | +15.2% | -0.4% | 12% | 1% | 121 / 169 | 12.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.7% | -28.9% | 2025-04-07 | 1.38 | 575 | 51% | +19.8% | +0.3% | 14% | 1% | 123 / 166 | 17.4 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.4% | -30.4% | 2025-04-07 | 1.37 | 575 | 50% | +19.2% | +0.6% | 14% | 1% | 123 / 166 | 17.4 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.9% | -30.0% | 2023-10-27 | 1.49 | 575 | 51% | +19.8% | +0.3% | 14% | 1% | 123 / 166 | 17.4 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.5% | -31.1% | 2023-10-27 | 1.46 | 575 | 50% | +19.2% | +0.6% | 14% | 1% | 123 / 166 | 17.4 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +35.1% | -28.9% | 2025-04-07 | 1.39 | 561 | 51% | +22.6% | +0.5% | 15% | 1% | 127 / 175 | 18.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +34.7% | -30.4% | 2025-04-07 | 1.38 | 561 | 51% | +22.1% | +1.3% | 15% | 1% | 127 / 175 | 18.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.4% | -30.0% | 2023-10-27 | 1.50 | 561 | 51% | +22.6% | +0.5% | 15% | 1% | 127 / 175 | 18.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +35.5% | -28.9% | 2025-04-07 | 1.40 | 569 | 51% | +22.1% | +0.3% | 15% | 1% | 126 / 170 | 17.7 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +35.1% | -30.4% | 2025-04-07 | 1.38 | 569 | 51% | +21.7% | +1.2% | 15% | 1% | 126 / 170 | 17.7 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.8% | -30.0% | 2023-10-27 | 1.51 | 569 | 51% | +22.1% | +0.3% | 15% | 1% | 126 / 170 | 17.7 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +35.3% | -28.9% | 2025-04-07 | 1.39 | 557 | 51% | +22.7% | +0.3% | 15% | 1% | 126 / 176 | 17.9 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +34.9% | -30.4% | 2025-04-07 | 1.38 | 557 | 51% | +22.2% | +1.3% | 15% | 1% | 126 / 176 | 17.9 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.5% | -30.0% | 2023-10-27 | 1.50 | 557 | 51% | +22.7% | +0.3% | 15% | 1% | 126 / 176 | 17.9 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.9% | -30.6% | 2025-04-07 | 1.18 | 479 | 49% | +14.6% | -0.4% | 11% | 1% | 134 / 173 | 15.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.9% | -28.9% | 2025-04-07 | 1.19 | 479 | 49% | +14.6% | -0.4% | 11% | 1% | 134 / 173 | 15.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.8% | 2025-04-07 | 1.14 | 481 | 48% | +12.0% | -1.2% | 10% | 0% | 122 / 160 | 14.0 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -32.3% | 2026-11-23 | 1.04 | 383 | 48% | +11.4% | -1.5% | 9% | 1% | 124 / 160 | 11.3 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -31.2% | 2020-04-09 | 1.05 | 383 | 48% | +11.4% | -1.5% | 9% | 1% | 124 / 160 | 11.3 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.8% | 2019-01-14 | 1.05 | 359 | 49% | +11.2% | -0.7% | 10% | 0% | 125 / 158 | 10.4 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +30.5% | -29.8% | 2025-04-07 | 1.18 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +29.3% | -27.8% | 2025-04-07 | 1.18 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -29.5% | 2025-04-07 | 1.13 | 426 | 50% | +15.1% | +0.0% | 12% | 1% | 150 / 180 | 14.0 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.7% | -26.2% | 2018-12-24 | 1.14 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -31.3% | 2019-03-06 | 1.02 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +26.4% | -27.8% | 2022-03-08 | 1.13 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +30.6% | -31.6% | 2020-03-18 | 1.14 | 419 | 51% | +18.3% | +0.4% | 13% | 1% | 153 / 197 | 15.1 | 24 |
| Ab8.U75.An30 | daily | Caution/Exit | drift | storm | +28.0% | -43.3% | 2026-11-25 | 1.10 | 712 | 36% | +7.0% | -3.2% | 7% | 0% | 51 / 90 | 11.7 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit | monthly EW | storm | +27.3% | -42.3% | 2026-11-25 | 1.10 | 712 | 36% | +7.0% | -3.2% | 7% | 0% | 51 / 90 | 11.7 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -35.8% | 2026-11-23 | 1.12 | 606 | 39% | +7.7% | -2.5% | 7% | 0% | 74 / 100 | 11.1 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.8% | -31.6% | 2026-11-20 | 1.21 | 413 | 43% | +11.0% | -2.8% | 11% | 0% | 97 / 136 | 10.2 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.6% | -28.4% | 2026-11-20 | 1.23 | 413 | 43% | +11.0% | -2.8% | 11% | 0% | 97 / 136 | 10.2 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -28.7% | 2025-04-07 | 1.16 | 358 | 42% | +9.9% | -3.0% | 11% | 0% | 99 / 138 | 9.1 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.9% | -28.6% | 2026-11-20 | 1.23 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.2% | -26.3% | 2025-04-07 | 1.25 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.5% | -28.0% | 2025-04-07 | 1.22 | 341 | 49% | +15.2% | -0.8% | 12% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -28.0% | 2025-04-07 | 1.17 | 312 | 46% | +11.9% | -2.1% | 12% | 0% | 119 / 158 | 9.1 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.9% | -27.3% | 2018-12-24 | 1.19 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.3% | -36.7% | 2019-10-22 | 1.06 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.8% | -28.6% | 2018-12-24 | 1.19 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.4% | -34.5% | 2022-06-13 | 1.22 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.2% | -26.7% | 2025-04-07 | 1.43 | 507 | 51% | +20.8% | +0.5% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.3% | -28.5% | 2025-04-07 | 1.43 | 507 | 50% | +20.3% | +0.9% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.8% | -29.5% | 2023-10-27 | 1.54 | 507 | 51% | +20.8% | +0.5% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.9% | -30.0% | 2023-10-27 | 1.52 | 507 | 50% | +20.3% | +0.9% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +37.7% | -26.8% | 2026-11-20 | 1.45 | 492 | 52% | +24.2% | +1.3% | 17% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +37.8% | -28.5% | 2025-04-07 | 1.45 | 492 | 52% | +23.8% | +2.0% | 16% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.3% | -29.5% | 2023-10-27 | 1.55 | 492 | 52% | +24.2% | +1.3% | 17% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +38.2% | -26.7% | 2025-04-07 | 1.45 | 498 | 51% | +23.7% | +0.7% | 17% | 1% | 130 / 170 | 15.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +38.3% | -28.5% | 2025-04-07 | 1.45 | 498 | 52% | +23.4% | +1.6% | 16% | 1% | 130 / 170 | 15.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.9% | -29.5% | 2023-10-27 | 1.56 | 498 | 51% | +23.7% | +0.7% | 17% | 1% | 130 / 170 | 15.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +38.0% | -27.2% | 2026-11-20 | 1.44 | 487 | 52% | +24.3% | +1.3% | 17% | 1% | 132 / 176 | 15.8 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +38.2% | -28.5% | 2025-04-07 | 1.45 | 487 | 52% | +24.0% | +1.9% | 16% | 1% | 132 / 176 | 15.8 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.7% | -29.5% | 2023-10-27 | 1.55 | 487 | 52% | +24.3% | +1.3% | 17% | 1% | 132 / 176 | 15.8 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.5% | -29.7% | 2025-04-07 | 1.17 | 402 | 49% | +14.8% | -0.5% | 13% | 2% | 132 / 172 | 12.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.4% | -28.0% | 2025-04-07 | 1.18 | 402 | 49% | +14.8% | -0.5% | 13% | 2% | 132 / 172 | 12.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.0% | 2025-04-07 | 1.11 | 406 | 48% | +12.1% | -1.5% | 11% | 1% | 122 / 158 | 11.7 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -32.9% | 2026-11-23 | 1.05 | 313 | 48% | +12.1% | -1.5% | 10% | 1% | 117 / 157 | 9.1 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.3% | -29.9% | 2020-04-09 | 1.06 | 313 | 48% | +12.1% | -1.5% | 10% | 1% | 117 / 157 | 9.1 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.3% | 2026-12-21 | 1.07 | 295 | 49% | +11.7% | -0.4% | 11% | 0% | 118 / 154 | 8.4 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | drift | storm | +31.9% | -29.5% | 2025-04-07 | 1.19 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +30.4% | -27.5% | 2025-04-07 | 1.19 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -29.1% | 2025-04-07 | 1.11 | 356 | 49% | +15.2% | +0.0% | 12% | 1% | 123 / 176 | 11.4 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.6% | -26.3% | 2026-11-05 | 1.14 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -33.2% | 2019-03-06 | 1.02 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +27.5% | -29.0% | 2022-06-13 | 1.14 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | none | +32.0% | -33.4% | 2022-06-13 | 1.15 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +14.4% | +9.2% | +15.9% | +19.5% | +15.5% | +25.0% | +13.4% |
| 2013 | +54.2% | +55.8% | +63.1% | +54.2% | +54.7% | +59.5% | +29.6% |
| 2014 | +17.3% | +17.5% | +21.0% | +14.8% | +18.0% | +21.1% | +11.4% |
| 2015 | +15.6% | +17.4% | +16.8% | +15.5% | +17.4% | +16.2% | -0.7% |
| 2016 | +14.0% | +12.8% | +10.4% | +17.3% | +15.9% | +18.8% | +9.5% |
| 2017 | +63.4% | +75.2% | +78.1% | +57.5% | +61.5% | +65.3% | +19.4% |
| 2018 | +18.9% | +22.7% | +23.9% | +22.4% | +28.6% | +28.9% | -6.2% |
| 2019 | +39.0% | +37.2% | +43.2% | +32.2% | +24.8% | +37.3% | +28.9% |
| 2020 | +102.5% | +105.3% | +117.5% | +66.3% | +70.9% | +99.0% | +16.3% |
| 2021 | +33.9% | +30.4% | +31.0% | +55.8% | +59.5% | +59.7% | +26.9% |
| 2022 | -15.5% | -15.4% | -15.4% | -14.5% | -14.6% | -14.6% | -19.4% |
| 2023 | +38.4% | +40.9% | +45.1% | +50.7% | +46.6% | +53.4% | +24.2% |
| 2024 | +37.9% | +31.4% | +36.3% | +44.0% | +45.4% | +26.2% | +23.3% |
| 2025 | +25.5% | +21.4% | +19.7% | +33.4% | +21.2% | +18.4% | +16.4% |
| 2026 | +10.5% | +17.8% | +8.9% | +10.1% | +17.4% | +8.8% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +9.1% | +6.4% | +9.3% | +12.7% | +7.5% | +13.0% | +13.4% |
| 2013 | +52.6% | +56.5% | +56.4% | +62.3% | +65.8% | +58.6% | +29.6% |
| 2014 | +20.9% | +20.6% | +22.1% | +20.6% | +19.3% | +15.4% | +11.4% |
| 2015 | +18.1% | +18.9% | +21.4% | +13.4% | +13.4% | +14.9% | -0.7% |
| 2016 | +8.1% | +12.1% | +15.0% | +2.5% | +10.8% | +17.0% | +9.5% |
| 2017 | +56.2% | +66.3% | +65.6% | +50.5% | +55.7% | +54.5% | +19.4% |
| 2018 | +15.6% | +19.8% | +22.6% | +18.6% | +29.5% | +28.5% | -6.2% |
| 2019 | +40.9% | +43.6% | +50.2% | +37.9% | +32.9% | +42.9% | +28.9% |
| 2020 | +93.5% | +100.1% | +103.4% | +77.3% | +83.9% | +103.2% | +16.3% |
| 2021 | +28.5% | +26.4% | +27.5% | +36.8% | +34.3% | +37.0% | +26.9% |
| 2022 | -15.3% | -16.3% | -16.0% | -14.2% | -14.8% | -15.2% | -19.4% |
| 2023 | +37.3% | +43.5% | +43.9% | +48.8% | +49.9% | +54.3% | +24.2% |
| 2024 | +49.0% | +45.1% | +54.6% | +46.1% | +44.5% | +47.5% | +23.3% |
| 2025 | +24.5% | +22.2% | +20.4% | +28.0% | +22.8% | +15.6% | +16.4% |
| 2026 | +13.5% | +24.7% | +16.3% | +15.0% | +17.7% | +9.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +14.3% | +9.2% | +16.0% | +19.5% | +15.9% | +25.1% | +13.4% |
| 2013 | +54.7% | +56.2% | +63.9% | +54.9% | +55.5% | +60.1% | +29.6% |
| 2014 | +22.9% | +25.7% | +30.8% | +21.8% | +26.1% | +32.1% | +11.4% |
| 2015 | +14.7% | +16.4% | +15.9% | +14.1% | +16.1% | +14.5% | -0.7% |
| 2016 | +13.1% | +12.2% | +10.0% | +16.2% | +15.1% | +18.0% | +9.5% |
| 2017 | +65.4% | +76.6% | +79.1% | +59.4% | +64.8% | +67.0% | +19.4% |
| 2018 | +19.1% | +22.4% | +24.5% | +21.7% | +28.4% | +29.4% | -6.2% |
| 2019 | +37.4% | +35.7% | +41.5% | +31.5% | +24.3% | +36.3% | +28.9% |
| 2020 | +110.2% | +111.8% | +125.5% | +70.6% | +76.4% | +104.1% | +16.3% |
| 2021 | +34.1% | +31.6% | +32.4% | +55.5% | +60.9% | +61.0% | +26.9% |
| 2022 | -16.0% | -15.7% | -15.7% | -14.9% | -14.8% | -14.9% | -19.4% |
| 2023 | +37.0% | +39.6% | +43.5% | +55.3% | +46.2% | +53.6% | +24.2% |
| 2024 | +36.5% | +29.2% | +35.2% | +39.9% | +41.7% | +22.7% | +23.3% |
| 2025 | +23.7% | +21.3% | +17.5% | +31.8% | +19.5% | +17.3% | +16.4% |
| 2026 | +10.8% | +19.0% | +8.9% | +8.0% | +19.3% | +9.6% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +47.0% | +135.0% | +36.4% | +61.7% |  | +70.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +48.8% | +132.0% | +38.4% | +58.4% |  | +69.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +45.4% | +154.3% | +40.3% | +60.2% |  | +75.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +47.4% | +148.8% | +40.4% | +57.3% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +48.5% | +155.5% | +38.2% | +58.9% |  | +75.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +50.1% | +147.3% | +39.6% | +56.5% |  | +73.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +46.0% | +145.2% | +41.2% | +53.2% |  | +71.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +61.7% | +137.8% | +37.0% | +56.4% |  | +73.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +59.8% | +138.3% | +37.0% | +54.9% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +58.8% | +125.4% | +33.4% | +45.7% |  | +65.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +54.4% | +142.7% | +39.5% | +49.7% |  | +71.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +58.3% | +150.1% | +39.5% | +51.8% |  | +75.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +59.6% | +141.6% | +38.9% | +51.5% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +51.6% | +136.4% | +32.2% | +51.1% |  | +67.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.9% | +111.2% | +35.4% | +40.5% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.3% | +79.6% | +31.2% | +25.5% |  | +37.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.0% | +121.2% | +33.5% | +44.5% |  | +58.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +59.4% | +170.3% | +44.9% | +65.3% |  | +85.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +20.8% | +86.9% | +30.7% | +32.0% |  | +42.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +28.0% | +109.3% | +39.9% | +29.1% |  | +51.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +20.8% | +79.1% | +28.5% | +32.0% |  | +40.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +22.9% | +109.4% | +30.0% | +26.1% |  | +47.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +85.8% | +242.9% | +51.3% | +96.8% |  | +119.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +60.3% | +154.4% | +31.3% | +71.4% |  | +79.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +62.1% | +154.4% | +36.2% | +58.6% |  | +77.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +45.4% | +123.6% | +39.6% | +55.3% |  | +66.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +48.2% | +140.0% | +39.6% | +59.4% |  | +71.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +63.8% | +168.4% | +39.6% | +87.4% |  | +89.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +50.8% | +157.4% | +39.6% | +63.3% |  | +77.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +66.6% | +187.0% | +39.6% | +91.7% |  | +96.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +67.2% | +182.0% | +39.6% | +96.2% |  | +96.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +63.4% | +141.5% | +39.6% | +49.6% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +90.8% | +170.0% | +39.6% | +69.4% |  | +92.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +91.7% | +186.2% | +39.6% | +68.8% |  | +96.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +94.1% | +183.8% | +39.6% | +77.0% |  | +98.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +50.1% | +147.3% | +36.5% | +56.5% |  | +72.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +85.8% | +242.9% | +36.5% | +96.8% |  | +115.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +85.8% | +242.9% | +39.6% | +96.8% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +50.1% | +147.3% | +51.3% | +56.5% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +50.1% | +147.3% | +84.1% | +56.5% |  | +84.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +50.1% | +147.3% | +38.8% | +56.5% |  | +73.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +50.1% | +147.3% | +51.3% | +56.5% |  | +76.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +50.1% | +147.3% | +79.8% | +56.5% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +50.1% | +147.3% | +61.8% | +56.5% |  | +78.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +85.8% | +242.9% | +61.8% | +96.8% |  | +121.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +85.8% | +242.9% | +96.8% | +96.8% |  | +130.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +85.8% | +242.9% | +43.2% | +96.8% |  | +117.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +85.8% | +242.9% | +61.8% | +96.8% |  | +121.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +85.8% | +242.9% | +92.3% | +96.8% |  | +129.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +49.8% | +159.8% | +53.3% | +68.8% |  | +82.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +52.5% | +179.7% | +73.5% | +89.9% |  | +98.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +63.3% | +201.6% | +83.3% | +94.9% |  | +110.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +74.2% | +222.3% | +87.9% | +96.8% |  | +120.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +41.5% | +150.6% | +38.7% | +65.0% |  | +74.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +42.5% | +143.9% | +40.6% | +62.9% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +51.3% | +167.6% | +45.6% | +71.9% |  | +84.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +73.6% | +236.6% | +70.7% | +105.4% |  | +121.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +44.1% | +143.0% | +34.9% | +62.1% |  | +71.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.8% | +139.1% | +35.6% | +59.5% |  | +69.8% |
| G15.Q75.G67 | month-end | drift | storm | +49.8% | +150.2% | +37.3% | +65.3% |  | +75.6% |
| G15.Q75.G67 | month-end | monthly EW | storm | +50.4% | +138.3% | +38.3% | +59.5% |  | +71.6% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +30.3% | +105.0% | +33.4% | +43.0% |  | +52.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +12.4% | +75.6% | +28.5% | +27.6% |  | +36.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +33.8% | +118.1% | +36.7% | +46.9% |  | +58.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +58.3% | +168.5% | +45.6% | +68.1% |  | +85.1% |
| Ab10.Q75.An30 | daily | drift | storm | +47.2% | +136.9% | +39.2% | +69.1% |  | +73.1% |
| Ab10.Q75.An30 | daily | monthly EW | storm | +49.1% | +133.4% | +41.7% | +65.2% |  | +72.3% |
| Ab10.Q75.An30 | daily, 3-day confirmation | drift | storm | +43.8% | +158.3% | +41.9% | +63.0% |  | +76.8% |
| Ab10.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +45.8% | +152.5% | +41.9% | +59.5% |  | +74.9% |
| Ab10.Q75.An30 | daily, 5-day confirmation | drift | storm | +46.5% | +157.3% | +40.8% | +58.2% |  | +75.7% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +48.1% | +150.5% | +42.2% | +55.1% |  | +74.0% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +44.6% | +148.6% | +44.1% | +52.0% |  | +72.3% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.1% | +113.4% | +37.9% | +39.2% |  | +55.2% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.8% | +81.0% | +33.7% | +24.3% |  | +38.2% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +34.2% | +123.6% | +36.0% | +43.2% |  | +59.3% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +57.3% | +173.9% | +47.6% | +63.8% |  | +85.7% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +42.8% | +151.3% | +43.3% | +68.8% |  | +76.5% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +43.8% | +144.4% | +45.8% | +66.3% |  | +75.1% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +42.2% | +150.1% | +34.9% | +72.5% |  | +74.9% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +43.2% | +147.2% | +35.7% | +70.0% |  | +74.0% |
| Ab10.Q75.An30 | month-end | drift | storm | +52.7% | +155.7% | +43.1% | +71.8% |  | +80.8% |
| Ab10.Q75.An30 | month-end | monthly EW | storm | +53.4% | +142.5% | +44.6% | +64.5% |  | +76.3% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend half | +32.8% | +107.7% | +39.5% | +49.4% |  | +57.4% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend out | +14.5% | +77.2% | +34.4% | +35.0% |  | +40.3% |
| Ab10.Q75.An30 | month-end | monthly EW | trend half | +36.5% | +121.4% | +43.1% | +53.2% |  | +63.5% |
| Ab10.Q75.An30 | month-end | monthly EW | none | +61.8% | +174.0% | +52.4% | +72.7% |  | +90.2% |
| Ab8.Q75.An30 | daily | drift | storm | +52.0% | +149.3% | +41.4% | +46.3% |  | +72.3% |
| Ab8.Q75.An30 | daily | monthly EW | storm | +54.0% | +147.5% | +43.4% | +45.1% |  | +72.5% |
| Ab8.Q75.An30 | daily, 3-day confirmation | drift | storm | +51.0% | +177.3% | +44.4% | +45.0% |  | +79.4% |
| Ab8.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +53.2% | +172.4% | +44.3% | +43.6% |  | +78.4% |
| Ab8.Q75.An30 | daily, 5-day confirmation | drift | storm | +53.3% | +170.2% | +44.9% | +43.2% |  | +77.9% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +55.1% | +161.6% | +46.5% | +42.2% |  | +76.4% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.4% | +158.2% | +48.1% | +39.8% |  | +74.1% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.9% | +123.5% | +42.0% | +27.5% |  | +57.2% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.6% | +90.0% | +37.4% | +13.7% |  | +40.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +40.6% | +134.1% | +40.0% | +31.0% |  | +61.4% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +65.4% | +186.0% | +52.1% | +49.9% |  | +88.3% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +52.9% | +158.0% | +45.6% | +56.0% |  | +78.1% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +54.2% | +151.3% | +47.3% | +54.7% |  | +76.9% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +48.0% | +156.5% | +35.4% | +44.1% |  | +71.0% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.6% | +153.7% | +35.5% | +44.2% |  | +70.8% |
| Ab8.Q75.An30 | month-end | drift | storm | +60.1% | +159.3% | +44.8% | +52.2% |  | +79.1% |
| Ab8.Q75.An30 | month-end | monthly EW | storm | +60.8% | +144.8% | +45.1% | +47.1% |  | +74.5% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend half | +39.1% | +110.2% | +40.5% | +34.8% |  | +56.1% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend out | +19.8% | +79.8% | +35.8% | +22.9% |  | +39.6% |
| Ab8.Q75.An30 | month-end | monthly EW | trend half | +43.0% | +123.4% | +44.1% | +38.4% |  | +62.2% |
| Ab8.Q75.An30 | month-end | monthly EW | none | +69.5% | +175.2% | +52.9% | +55.0% |  | +88.2% |
| G15.U75.G67 | daily | drift | storm | +49.8% | +121.2% | +40.3% | +69.7% |  | +70.3% |
| G15.U75.G67 | daily | monthly EW | storm | +51.1% | +115.3% | +37.9% | +66.4% |  | +67.7% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +38.8% | +123.6% | +53.4% | +74.0% |  | +72.5% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +38.8% | +116.9% | +47.4% | +72.0% |  | +68.8% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +41.9% | +118.0% | +57.1% | +75.1% |  | +73.0% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +42.3% | +112.0% | +52.3% | +73.7% |  | +70.1% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +35.2% | +111.0% | +54.6% | +72.4% |  | +68.3% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.0% | +80.9% | +45.5% | +56.1% |  | +51.9% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.2% | +53.5% | +38.9% | +39.8% |  | +35.3% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.8% | +95.7% | +45.3% | +60.5% |  | +57.6% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +50.8% | +146.8% | +58.9% | +83.2% |  | +84.9% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +41.9% | +113.3% | +52.7% | +75.3% |  | +70.8% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +41.3% | +107.7% | +48.1% | +73.1% |  | +67.6% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.4% | +105.9% | +31.3% | +60.3% |  | +60.7% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.5% | +99.5% | +30.7% | +57.6% |  | +58.1% |
| G15.U75.G67 | month-end | drift | storm | +46.4% | +130.4% | +51.5% | +71.1% |  | +74.8% |
| G15.U75.G67 | month-end | monthly EW | storm | +46.6% | +121.3% | +50.2% | +65.3% |  | +70.9% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +28.1% | +90.2% | +44.0% | +49.7% |  | +53.0% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +11.4% | +62.7% | +37.8% | +35.0% |  | +36.8% |
| G15.U75.G67 | month-end | monthly EW | trend half | +31.5% | +102.5% | +49.4% | +53.6% |  | +59.3% |
| G15.U75.G67 | month-end | monthly EW | none | +54.1% | +149.6% | +59.0% | +73.9% |  | +84.1% |
| Ab10.U75.An30 | daily | drift | storm | +47.1% | +123.8% | +38.5% | +57.1% |  | +66.6% |
| Ab10.U75.An30 | daily | monthly EW | storm | +48.4% | +117.7% | +38.1% | +52.0% |  | +64.0% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +34.9% | +131.2% | +44.2% | +59.2% |  | +67.4% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +35.1% | +123.7% | +42.3% | +54.4% |  | +63.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +34.0% | +126.0% | +47.8% | +59.9% |  | +66.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +34.3% | +118.6% | +48.0% | +57.0% |  | +64.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +26.8% | +115.9% | +48.1% | +55.3% |  | +61.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +17.3% | +86.6% | +41.6% | +40.4% |  | +46.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.1% | +58.3% | +35.3% | +25.1% |  | +30.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +21.0% | +101.8% | +39.9% | +44.3% |  | +51.8% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +42.4% | +154.5% | +56.9% | +65.6% |  | +79.8% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +37.1% | +114.4% | +49.1% | +60.7% |  | +65.3% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +36.6% | +106.8% | +49.2% | +57.6% |  | +62.6% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.0% | +124.8% | +30.4% | +53.4% |  | +61.7% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.7% | +118.0% | +30.7% | +49.5% |  | +59.0% |
| Ab10.U75.An30 | month-end | drift | storm | +41.1% | +130.9% | +51.7% | +62.0% |  | +71.4% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +41.1% | +118.7% | +51.2% | +54.8% |  | +66.5% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +23.3% | +88.0% | +44.3% | +40.0% |  | +48.9% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +7.3% | +60.8% | +37.5% | +25.9% |  | +32.9% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +26.5% | +100.4% | +50.0% | +43.6% |  | +55.1% |
| Ab10.U75.An30 | month-end | monthly EW | none | +48.2% | +147.3% | +60.4% | +62.8% |  | +79.7% |
| Ab8.U75.An30 | daily | drift | storm | +52.9% | +150.5% | +45.3% | +41.7% |  | +72.6% |
| Ab8.U75.An30 | daily | monthly EW | storm | +54.4% | +146.2% | +44.2% | +38.5% |  | +70.8% |
| Ab8.U75.An30 | daily, 3-day confirmation | drift | storm | +40.6% | +163.5% | +52.5% | +39.8% |  | +74.1% |
| Ab8.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +41.0% | +157.1% | +48.7% | +37.4% |  | +71.0% |
| Ab8.U75.An30 | daily, 5-day confirmation | drift | storm | +46.3% | +151.1% | +55.4% | +41.7% |  | +73.6% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +47.3% | +145.2% | +55.0% | +40.4% |  | +72.0% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +38.7% | +140.5% | +56.9% | +39.6% |  | +68.9% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.1% | +107.7% | +48.6% | +25.0% |  | +52.6% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.6% | +74.8% | +42.2% | +11.0% |  | +35.1% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +33.3% | +124.6% | +46.4% | +28.5% |  | +58.2% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | none | +56.6% | +185.4% | +63.6% | +48.1% |  | +88.4% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +47.2% | +131.7% | +55.0% | +49.4% |  | +70.8% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +47.2% | +125.0% | +53.9% | +46.8% |  | +68.3% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +39.6% | +144.2% | +36.3% | +36.3% |  | +64.1% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +40.7% | +137.9% | +35.9% | +35.5% |  | +62.5% |
| Ab8.U75.An30 | month-end | drift | storm | +51.9% | +151.0% | +57.0% | +46.6% |  | +76.6% |
| Ab8.U75.An30 | month-end | monthly EW | storm | +51.7% | +137.8% | +56.0% | +40.9% |  | +71.6% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend half | +32.4% | +103.0% | +50.4% | +27.9% |  | +53.4% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend out | +15.0% | +72.5% | +44.7% | +15.5% |  | +36.9% |
| Ab8.U75.An30 | month-end | monthly EW | trend half | +36.0% | +115.8% | +56.0% | +31.2% |  | +59.8% |
| Ab8.U75.An30 | month-end | monthly EW | none | +59.8% | +167.4% | +65.1% | +48.2% |  | +85.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm [executed one close later] | -25.8% | -23.5% | -23.8% | -28.4% | -27.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.0% | -24.1% | -22.8% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.5% | -24.1% | -22.9% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.2% | -24.4% | -26.2% | -27.6% | -31.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.0% | -24.9% | -27.6% | -27.1% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.9% | -24.8% | -26.4% | -26.1% | -32.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.5% | -24.7% | -25.2% | -25.4% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.3% | -24.6% | -25.2% | -27.1% | -29.2% |
| G15.Q75.G67 | storm + trend half | -26.4% | -20.5% | -23.5% | -24.2% | -25.3% |
| G15.Q75.G67 | storm + trend out | -28.6% | -16.0% | -23.5% | -21.6% | -24.2% |
| G15.Q75.G67 | trend half | -28.3% | -25.5% | -28.5% | -24.6% | -25.3% |
| G15.Q75.G67 | none | -28.8% | -34.7% | -32.0% | -27.6% | -28.0% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.4% | -16.1% | -22.3% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.2% | -18.4% | -23.5% | -23.2% | -26.0% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.4% | -16.1% | -28.2% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.6% | -20.6% | -18.3% | -20.9% | -14.3% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 1x all | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in V windows | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| Ab10.Q75.An30 | storm | -24.9% | -24.9% | -23.5% | -26.4% | -28.0% |
| Ab10.Q75.An30 | storm [executed one close later] | -25.8% | -23.3% | -24.1% | -28.1% | -27.4% |
| Ab10.Q75.An30 | storm + trend half | -26.4% | -20.4% | -23.5% | -23.6% | -25.3% |
| Ab10.Q75.An30 | storm + trend out | -28.6% | -15.8% | -23.5% | -20.9% | -24.2% |
| Ab10.Q75.An30 | trend half | -28.3% | -26.4% | -28.5% | -23.9% | -25.3% |
| Ab10.Q75.An30 | none | -28.9% | -36.5% | -32.1% | -27.1% | -28.0% |
| Ab8.Q75.An30 | storm | -25.3% | -24.2% | -23.5% | -25.6% | -28.0% |
| Ab8.Q75.An30 | storm [executed one close later] | -27.1% | -22.3% | -24.1% | -27.1% | -27.4% |
| Ab8.Q75.An30 | storm + trend half | -27.6% | -19.8% | -23.5% | -23.0% | -25.3% |
| Ab8.Q75.An30 | storm + trend out | -30.6% | -15.5% | -23.5% | -20.6% | -24.2% |
| Ab8.Q75.An30 | trend half | -28.8% | -25.1% | -28.5% | -23.3% | -25.3% |
| Ab8.Q75.An30 | none | -27.9% | -34.3% | -32.1% | -26.2% | -28.0% |
| G15.U75.G67 | storm | -24.4% | -23.8% | -21.0% | -26.3% | -26.4% |
| G15.U75.G67 | storm [executed one close later] | -25.1% | -22.3% | -21.7% | -27.9% | -25.5% |
| G15.U75.G67 | storm + trend half | -26.4% | -20.1% | -21.0% | -23.6% | -23.3% |
| G15.U75.G67 | storm + trend out | -29.1% | -16.5% | -21.0% | -21.0% | -22.9% |
| G15.U75.G67 | trend half | -28.1% | -25.3% | -27.7% | -24.0% | -23.3% |
| G15.U75.G67 | none | -27.9% | -33.9% | -35.3% | -27.0% | -26.4% |
| Ab10.U75.An30 | storm | -24.0% | -23.7% | -20.9% | -26.9% | -25.5% |
| Ab10.U75.An30 | storm [executed one close later] | -25.1% | -22.1% | -21.1% | -28.4% | -24.6% |
| Ab10.U75.An30 | storm + trend half | -25.8% | -20.0% | -20.9% | -24.0% | -22.8% |
| Ab10.U75.An30 | storm + trend out | -28.3% | -16.4% | -20.9% | -21.3% | -22.8% |
| Ab10.U75.An30 | trend half | -27.6% | -25.2% | -28.3% | -24.4% | -22.8% |
| Ab10.U75.An30 | none | -27.6% | -33.7% | -34.0% | -27.6% | -25.5% |
| Ab8.U75.An30 | storm | -24.0% | -22.0% | -21.6% | -24.9% | -25.5% |
| Ab8.U75.An30 | storm [executed one close later] | -25.3% | -19.8% | -22.2% | -26.8% | -24.6% |
| Ab8.U75.An30 | storm + trend half | -27.3% | -18.7% | -21.6% | -22.0% | -22.8% |
| Ab8.U75.An30 | storm + trend out | -31.4% | -15.5% | -21.6% | -19.1% | -22.8% |
| Ab8.U75.An30 | trend half | -28.6% | -24.3% | -28.4% | -22.4% | -22.8% |
| Ab8.U75.An30 | none | -26.6% | -32.8% | -34.3% | -25.6% | -25.5% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 33; median capture 35%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 5 | 21% | +6859% | -6% | -1% | -66% | -15% | +13% | +194% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 30% | +2860% | +5% | 2% | -59% | -27% | +45% | +20% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 35% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 8 | 39% | +1291% | +122% | 30% | -85% | -23% | +137% | +24% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 40% | +1234% | +116% | 30% | -34% | -13% | +97% | +16% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 25% | +819% | +120% | 35% | -57% | +12% | +44% | +133% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| SE | 2019-12-10 → 2021-11-30 | 2.0 | 2 | 96% | +686% | +519% | 88% | -29% | +6% | +483% | +27% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 52% | +668% | +112% | 37% | -31% | -15% | +74% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 37%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +22.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 5 | 31% | +6859% | +77% | 13% | -66% | -15% | +80% | +136% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 30% | +2860% | +5% | 2% | -59% | -27% | +45% | +20% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 36% | +1638% | +157% | 33% | -85% | -23% | +137% | +21% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 34% | +1577% | +105% | 25% | -56% | -13% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 6 | 71% | +845% | +214% | 51% | -35% | -8% | +138% | +8% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 26% | +819% | +107% | 33% | -57% | -6% | +44% | +25% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 40%, median share of time held 57%, median round trips 4, median re-buy price vs the previous exit +60.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 60% | +6859% | +174% | 24% | -66% | -23% | +296% | +249% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 50% | +3341% | +636% | 56% | -48% | +63% | +352% | +367% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 55% | +3206% | +140% | 25% | -52% | -19% | +116% | +273% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 3 | 50% | +3009% | +288% | 39% | -63% | -9% | +307% | +188% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +100% | 24% | -64% | -9% | +64% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 72% | +1497% | +788% | 79% | -51% | -14% | +602% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 32% | +1370% | +96% | 25% | -58% | -9% | +71% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-08-22 → 2021-12-30 | 9.4 | 6 | 58% | +1287% | +182% | 39% | -34% | -9% | +165% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-10-06 | 12.3 | 3 | 36% | +1048% | +151% | 38% | -57% | +12% | +80% | +149% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 24% | +946% | +14% | 6% | -50% | -13% | +24% | +153% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 73% | +931% | +224% | 50% | -68% | -28% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| 0700.HK | 2012-09-25 → 2021-09-30 | 9.0 | 5 | 77% | +820% | +299% | 62% | -47% | -2% | +122% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 37%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +36.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 49% | +6859% | -19% | -5% | -66% | -41% | +54% | +360% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 2 | 38% | +3009% | +257% | 37% | -63% | -12% | +307% | +771% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 50% | +3002% | -9% | -3% | -60% | -44% | +167% | +67% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| PANW | 2014-02-07 → 2025-04-30 | 11.2 | 8 | 57% | +1606% | +299% | 49% | -48% | -23% | +130% | +27% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 19% | +1503% | +48% | 14% | -64% | -9% | +55% | +48% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 67% | +1497% | +609% | 71% | -51% | -14% | +602% | +19% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 21% | +1370% | +24% | 8% | -58% | -9% | +23% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-08-22 → 2021-12-30 | 9.4 | 6 | 58% | +1287% | +182% | 39% | -34% | -9% | +165% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 3 | 32% | +1112% | +165% | 39% | -57% | +12% | +90% | +149% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 62% | +986% | +166% | 41% | -51% | -19% | +111% | +16% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 16% | +946% | -15% | -7% | -50% | -13% | +6% | +210% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 5 | 30% | +832% | +115% | 34% | -48% | -13% | +61% | +21% |
| 0700.HK | 2012-09-25 → 2021-09-30 | 9.0 | 7 | 71% | +820% | +161% | 43% | -47% | -8% | +56% | +23% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 74% | +784% | +193% | 49% | -44% | -10% | +149% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 37%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +30.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 34% | +6859% | -30% | -8% | -66% | -17% | +13% | +92% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 9 | 39% | +3999% | +66% | 14% | -59% | -27% | +101% | +20% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 41% | +1971% | +373% | 51% | -61% | -9% | +411% | +112% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 58% | +1578% | +422% | 59% | -51% | -14% | +474% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 18% | +1370% | +35% | 11% | -58% | -9% | +23% | +83% |
| SMCI | 2014-06-11 → 2024-11-29 | 10.5 | 3 | 25% | +1341% | +251% | 47% | -85% | +7% | +158% | +125% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 59% | +1303% | +378% | 59% | -58% | -16% | +140% | +23% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 44% | +1234% | +148% | 35% | -34% | -13% | +142% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +141% | 37% | -51% | -19% | +104% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 73% | +856% | +250% | 56% | -37% | -21% | +180% | +21% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 27% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 69% | +784% | +196% | 50% | -44% | -10% | +151% | +25% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 37%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +32.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 33% | +6859% | -26% | -7% | -66% | -16% | +13% | +92% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 9 | 39% | +3999% | +66% | 14% | -59% | -27% | +101% | +20% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 58% | +1578% | +422% | 59% | -51% | -14% | +474% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 18% | +1370% | +35% | 11% | -58% | -9% | +23% | +83% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 44% | +1234% | +148% | 35% | -34% | -13% | +142% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +141% | 37% | -51% | -19% | +104% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 73% | +856% | +250% | 56% | -37% | -21% | +180% | +21% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 27% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 61% | +784% | +129% | 38% | -44% | -10% | +95% | +43% |
| FUTU | 2020-06-03 → 2026-01-27 | 5.7 | 6 | 27% | +732% | +237% | 57% | -87% | -27% | +133% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 33%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +33.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 41% | +6859% | +90% | 15% | -66% | -16% | +161% | +92% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 34% | +3999% | -17% | -5% | -59% | -27% | +45% | +31% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 37% | +3131% | +181% | 30% | -48% | -12% | +107% | +95% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +75% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +441% | 64% | -58% | -16% | +140% | +23% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| SHOP.TO | 2017-10-20 → 2026-01-30 | 8.3 | 5 | 57% | +1181% | +669% | 80% | -85% | -23% | +527% | +22% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 25% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 3 | 18% | +797% | +59% | 21% | -64% | -9% | +61% | +203% |
| NOVO-B.CO | 2013-04-30 → 2024-09-24 | 11.4 | 2 | 12% | +791% | +49% | 18% | -46% | -6% | +58% | +498% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 60% | +784% | +133% | 39% | -44% | -10% | +98% | +43% |
| GMAB.CO | 2014-02-21 → 2023-02-16 | 9.0 | 5 | 42% | +777% | +87% | 29% | -48% | -21% | +116% | +41% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 21, 2013: 29, 2014: 37, 2015: 45, 2016: 35, 2017: 30, 2018: 33, 2019: 36, 2020: 34, 2021: 48, 2022: 45, 2023: 35, 2024: 47, 2025: 49, 2026: 44. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-05-31 | 72 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| AVGO | 2014-11-30 | 2026-12-31 | 71 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-09-30 | 67 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| NOW | 2014-12-31 | 2025-07-31 | 66 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 64 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| GMAB.CO | 2014-01-31 | 2021-11-30 | 62 | 2014, 2015, 2016, 2017, 2020, 2021 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2024-10-31 | 56 | 2017, 2018, 2019, 2020, 2021, 2024 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| ADBE | 2016-09-30 | 2021-08-31 | 50 | 2016, 2017, 2018, 2019, 2020, 2021 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 50 | 2014, 2015, 2017, 2018, 2021 |
| NVMI.TA | 2017-12-31 | 2026-08-31 | 50 | 2017, 2018, 2021, 2022, 2025, 2026 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-11-30 | 2023-10-31 | 48 | 2012, 2013, 2014, 2015, 2016, 2023 |
| FIX | 2019-04-30 | 2026-12-31 | 47 | 2019, 2023, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-09-30 | 46 | 2016, 2017, 2018, 2019, 2021 |
| NFLX | 2013-12-31 | 2019-10-31 | 46 | 2013, 2014, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 45 | 2013, 2014, 2015, 2023, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-09-30 | 42 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| ULTA | 2012-11-30 | 2023-07-31 | 36 | 2012, 2013, 2016, 2017, 2022, 2023 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| APO | 2014-01-31 | 2025-07-31 | 35 | 2014, 2020, 2023, 2024, 2025 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| BKNG | 2012-11-30 | 2025-09-30 | 33 | 2012, 2014, 2015, 2024, 2025 |
| CRWD | 2021-09-30 | 2026-12-31 | 33 | 2021, 2022, 2024, 2025, 2026 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 33 | 2012, 2013, 2014, 2015, 2022, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 18, 2014: 24, 2015: 37, 2016: 24, 2017: 20, 2018: 27, 2019: 25, 2020: 21, 2021: 35, 2022: 32, 2023: 15, 2024: 30, 2025: 36, 2026: 34. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2025-07-31 | 54 | 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| MPWR | 2015-06-30 | 2022-10-31 | 48 | 2015, 2016, 2017, 2021, 2022 |
| FIX | 2019-04-30 | 2026-12-31 | 47 | 2019, 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-10-31 | 46 | 2013, 2014, 2016, 2017, 2018, 2019 |
| AMZN | 2016-05-31 | 2021-09-30 | 46 | 2016, 2017, 2018, 2019, 2021 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-09-30 | 41 | 2012, 2013, 2015, 2016, 2025 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 35 | 2015, 2017, 2018, 2021 |
| GMAB.CO | 2015-01-30 | 2021-09-30 | 34 | 2015, 2016, 2017, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ILMN | 2014-01-31 | 2019-09-30 | 32 | 2014, 2015, 2019 |
| CPRT | 2017-06-30 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ADBE | 2018-05-31 | 2021-07-30 | 29 | 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2025-03-31 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| SPOT | 2021-02-28 | 2026-01-30 | 28 | 2021, 2024, 2025, 2026 |
| SMCI | 2015-01-30 | 2025-03-31 | 27 | 2015, 2024, 2025 |
| ODFL | 2012-12-31 | 2023-05-31 | 27 | 2012, 2013, 2014, 2015, 2022, 2023 |
| ISRG | 2012-11-30 | 2025-09-30 | 26 | 2012, 2013, 2018, 2019, 2024, 2025 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| BKNG | 2012-11-30 | 2025-04-30 | 24 | 2012, 2014, 2015, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 15, 2014: 20, 2015: 20, 2016: 18, 2017: 18, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 18, 2023: 15, 2024: 19, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-04-30 | 36 | 2013, 2014, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-10-31 | 35 | 2013, 2014, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2025-11-30 | 29 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| MPWR | 2015-09-30 | 2022-10-31 | 25 | 2015, 2016, 2017, 2021, 2022 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| REGN | 2012-12-31 | 2016-01-31 | 23 | 2012, 2013, 2014, 2015, 2016 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-04-30 | 19 | 2015, 2016, 2022, 2023 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ULTA | 2012-11-30 | 2017-05-31 | 17 | 2012, 2013, 2016, 2017 |
| TFII.TO | 2012-11-30 | 2023-03-31 | 17 | 2012, 2013, 2022, 2023 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| CNC | 2014-12-31 | 2016-06-30 | 16 | 2014, 2015, 2016 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |
| SPOT | 2024-06-30 | 2025-08-31 | 15 | 2024, 2025 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| META | 2016-01-31 | 2017-03-31 | 15 | 2016, 2017 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| APO | 2014-01-31 | 2024-05-31 | 14 | 2014, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-10-31 | 14 | 2015, 2024 |
| TDG | 2012-11-30 | 2016-10-31 | 14 | 2012, 2013, 2016 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 15, 2014: 20, 2015: 20, 2016: 18, 2017: 18, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 18, 2023: 15, 2024: 19, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-04-30 | 36 | 2013, 2014, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-10-31 | 35 | 2013, 2014, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2025-11-30 | 29 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| NOW | 2018-08-31 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| MPWR | 2015-09-30 | 2022-10-31 | 25 | 2015, 2016, 2017, 2021, 2022 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| REGN | 2012-12-31 | 2016-01-31 | 23 | 2012, 2013, 2014, 2015, 2016 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-04-30 | 19 | 2015, 2016, 2022, 2023 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ULTA | 2012-11-30 | 2017-05-31 | 17 | 2012, 2013, 2016, 2017 |
| TFII.TO | 2012-11-30 | 2023-03-31 | 17 | 2012, 2013, 2022, 2023 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| CNC | 2014-12-31 | 2016-06-30 | 16 | 2014, 2015, 2016 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |
| SPOT | 2024-06-30 | 2025-08-31 | 15 | 2024, 2025 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| META | 2016-01-31 | 2017-03-31 | 15 | 2016, 2017 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| APO | 2014-01-31 | 2024-05-31 | 14 | 2014, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-10-31 | 14 | 2015, 2024 |
| TDG | 2012-11-30 | 2016-10-31 | 14 | 2012, 2013, 2016 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 23, 2014: 19, 2015: 18, 2016: 21, 2017: 19, 2018: 21, 2019: 15, 2020: 18, 2021: 21, 2022: 23, 2023: 26, 2024: 20, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-08-31 | 2025-12-31 | 47 | 2017, 2018, 2019, 2020, 2021, 2025 |
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 44 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2017-06-30 | 33 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 32 | 2017, 2018, 2022, 2023, 2024, 2026 |
| AVGO | 2014-11-30 | 2025-11-30 | 32 | 2014, 2015, 2016, 2017, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| NFLX | 2013-12-31 | 2019-02-28 | 27 | 2013, 2014, 2016, 2018, 2019 |
| PANW | 2015-05-31 | 2023-08-31 | 25 | 2015, 2016, 2022, 2023 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2020-11-30 | 21 | 2017, 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2023-03-31 | 21 | 2012, 2016, 2017, 2022, 2023 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 19 | 2014, 2015, 2016 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| ILMN | 2014-01-31 | 2015-06-30 | 17 | 2014, 2015 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| REGN | 2012-11-30 | 2015-12-31 | 16 | 2012, 2013, 2014, 2015 |
| FTNT | 2015-09-30 | 2022-10-31 | 16 | 2015, 2019, 2022 |
| VRT | 2024-04-30 | 2026-06-30 | 16 | 2024, 2025, 2026 |
| NVMI.TA | 2017-12-31 | 2022-07-31 | 14 | 2017, 2018, 2021, 2022 |
| 0700.HK | 2014-07-31 | 2018-02-28 | 14 | 2014, 2017, 2018 |
| META | 2014-09-30 | 2024-10-31 | 14 | 2014, 2015, 2016, 2017, 2024 |
| AMZN | 2016-05-31 | 2018-09-30 | 14 | 2016, 2017, 2018 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| ZS | 2020-06-30 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 14 | 2012, 2013, 2019, 2020 |
| NOVO-B.CO | 2013-04-30 | 2024-04-30 | 13 | 2013, 2023, 2024 |
| SPOT | 2024-06-30 | 2025-08-31 | 13 | 2024, 2025 |
| CVNA | 2020-08-31 | 2021-10-31 | 13 | 2020, 2021 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 16 | 8 / 8 | 41% | 8.1% | 62% | +15.4% | +19.8% | 6 | 9 | 6 | 1 | 126 |
| 2020-02-19 | 27 | 21 / 6 | 38% | 7.6% | 59% | +18.5% | +20.6% | 11 | 16 | 9 | 8 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.8% | +20.6% | 13 | 14 | 11 | 8 | 42 |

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
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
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
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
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
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | 8411.T | 27.72 (2025-02-19) | 19.38 (2025-04-07) | 30% | third | 2025-04-25, 23.53 | 5.9% | 2025-07-23, 28.88 | peak | +22.7% |  | 1x |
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
| NVDA | 2016 | 2015-01-30 | 2016-11-30 | +10461% |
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
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-09-30 | 2015-09-30 | +8021% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2018-02-28 | +1191% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | no fundamentals | – |  |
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

- FMP symbols requested: 640; with income statements: 635; with ≥ 40 quarters (10y): 567; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 635; median quarters per ticker: 120; earliest usable quarter overall: 1985-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
