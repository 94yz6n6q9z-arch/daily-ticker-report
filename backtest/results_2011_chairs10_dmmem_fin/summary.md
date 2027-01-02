# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 06:59 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1768 tickers with prices · 635 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.9% | -39.3% | 2026-12-15 | 1.07 | 1046 | 38% | +8.1% | -2.4% | 7% | 0% | 56 / 97 | 18.5 | 30 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.4% | -38.3% | 2026-12-15 | 1.07 | 1046 | 38% | +8.1% | -2.4% | 7% | 0% | 56 / 97 | 18.5 | 30 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -31.1% | 2026-12-16 | 1.09 | 914 | 41% | +8.9% | -1.9% | 8% | 0% | 76 / 106 | 17.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.8% | -31.1% | 2026-12-14 | 1.10 | 619 | 45% | +13.3% | -2.0% | 12% | 1% | 104 / 148 | 16.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -28.5% | 2026-12-14 | 1.13 | 619 | 45% | +13.3% | -2.0% | 12% | 1% | 104 / 148 | 16.7 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.0% | -27.0% | 2025-04-07 | 1.04 | 558 | 45% | +11.3% | -2.0% | 11% | 0% | 104 / 148 | 15.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.0% | -31.9% | 2026-11-20 | 1.09 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.0% | -29.9% | 2026-11-20 | 1.12 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.9% | -29.7% | 2025-04-07 | 1.11 | 501 | 50% | +17.0% | +0.3% | 13% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.4% | -29.7% | 2026-11-06 | 1.00 | 474 | 48% | +13.8% | -1.1% | 12% | 0% | 122 / 170 | 14.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.8% | -27.8% | 2025-04-07 | 1.17 | 609 | 49% | +16.1% | -0.6% | 13% | 2% | 133 / 181 | 20.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.8% | -27.8% | 2025-04-07 | 1.18 | 622 | 49% | +16.1% | -0.3% | 13% | 2% | 132 / 181 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -31.0% | 2026-11-20 | 1.11 | 494 | 52% | +28.0% | +1.3% | 17% | 4% | 203 / 325 | 29.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.2% | -29.9% | 2023-05-02 | 1.14 | 470 | 51% | +23.3% | +0.4% | 17% | 3% | 170 / 283 | 24.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.6% | -32.8% | 2026-11-20 | 1.14 | 489 | 51% | +20.9% | +0.8% | 16% | 2% | 150 / 217 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.1% | -31.1% | 2026-11-20 | 1.15 | 494 | 51% | +20.7% | +0.8% | 16% | 3% | 148 / 211 | 19.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.3% | -31.5% | 2026-11-20 | 1.13 | 524 | 50% | +19.2% | -0.2% | 15% | 3% | 148 / 204 | 19.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.6% | -27.5% | 2026-11-20 | 1.09 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -28.9% | 2019-03-06 | 1.00 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.7% | -27.5% | 2026-11-20 | 1.08 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.4% | -32.9% | 2020-03-16 | 1.10 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.5% | -35.1% | 2026-11-20 | 1.01 | 519 | 52% | +10.6% | +1.4% | 9% | 2% | 95 / 148 | 14.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +22.8% | -26.8% | 2026-11-20 | 1.08 | 513 | 50% | +13.3% | -0.3% | 13% | 2% | 114 / 167 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +20.4% | -28.9% | 2026-11-20 | 0.98 | 425 | 46% | +14.3% | -2.1% | 12% | 2% | 112 / 166 | 12.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.0% | -26.6% | 2026-11-20 | 1.08 | 479 | 50% | +15.7% | -0.1% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +25.7% | -27.5% | 2025-04-07 | 1.17 | 449 | 50% | +17.4% | +0.0% | 14% | 1% | 132 / 183 | 15.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.4% | -26.8% | 2020-03-12 | 1.14 | 406 | 50% | +17.4% | -0.2% | 14% | 1% | 130 / 182 | 13.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +25.0% | -25.7% | 2020-03-12 | 1.17 | 389 | 52% | +18.1% | +1.4% | 14% | 1% | 134 / 183 | 13.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -27.8% | 2025-04-07 | 1.31 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -29.5% | 2025-04-07 | 1.31 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +30.9% | -28.3% | 2026-11-20 | 1.32 | 657 | 52% | +22.6% | +1.3% | 16% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +30.9% | -29.5% | 2025-04-07 | 1.32 | 657 | 52% | +22.3% | +1.5% | 15% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.1% | -26.8% | 2026-11-05 | 1.01 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.3% | -28.5% | 2026-11-20 | 1.07 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.0% | -27.0% | 2023-05-02 | 1.00 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.5% | -22.6% | 2019-01-14 | 1.10 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.9% | -29.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.8% | -29.9% | 2026-11-20 | 1.10 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +25.6% | -29.9% | 2026-11-20 | 1.11 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.2% | -29.9% | 2026-11-20 | 1.13 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.2% | -30.8% | 2020-04-03 | 1.15 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.3% | -34.1% | 2020-04-03 | 1.20 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.2% | -32.1% | 2020-04-03 | 1.17 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.3% | -35.4% | 2020-04-03 | 1.21 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.2% | -35.0% | 2020-04-03 | 1.22 | 574 | 49% | +16.0% | -0.5% | 13% | 2% | 123 / 169 | 17.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.0% | -31.4% | 2020-04-03 | 1.14 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.2% | -34.7% | 2020-04-03 | 1.21 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +29.7% | -36.0% | 2020-04-03 | 1.20 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.1% | -35.6% | 2020-04-03 | 1.22 | 581 | 50% | +16.1% | +0.1% | 13% | 2% | 112 / 161 | 17.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +24.9% | -29.9% | 2026-11-20 | 1.09 | 515 | 49% | +16.4% | -0.7% | 14% | 2% | 133 / 181 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +30.3% | -29.9% | 2026-11-20 | 1.21 | 515 | 49% | +16.4% | -0.7% | 14% | 2% | 133 / 181 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +30.4% | -29.9% | 2026-11-20 | 1.24 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +25.5% | -29.9% | 2026-11-20 | 1.07 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +27.1% | -29.9% | 2026-11-20 | 1.12 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.0% | -29.9% | 2026-11-20 | 1.11 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +25.5% | -29.9% | 2026-11-20 | 1.07 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +26.9% | -29.9% | 2026-11-20 | 1.11 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +26.0% | -29.9% | 2026-11-20 | 1.10 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +31.5% | -29.9% | 2026-11-20 | 1.22 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +33.2% | -29.9% | 2026-11-20 | 1.26 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.6% | -29.9% | 2026-11-20 | 1.24 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.5% | -29.9% | 2026-11-20 | 1.22 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.0% | -29.9% | 2026-11-20 | 1.26 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +26.8% | -29.9% | 2026-11-20 | 1.13 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +29.6% | -29.9% | 2026-11-20 | 1.19 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.1% | -29.9% | 2026-11-20 | 1.22 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +32.2% | -29.9% | 2026-11-20 | 1.24 | 501 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 180 | 16.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +36.2% | -27.8% | 2025-04-07 | 1.43 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.8% | -28.6% | 2023-10-27 | 1.44 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +38.4% | -29.5% | 2025-04-07 | 1.43 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +36.8% | -28.7% | 2025-04-07 | 1.43 | 676 | 52% | +21.9% | +1.3% | 15% | 1% | 129 / 176 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.3% | -28.7% | 2025-04-07 | 1.44 | 676 | 52% | +21.9% | +1.3% | 15% | 1% | 129 / 176 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.3% | -32.4% | 2026-11-20 | 1.41 | 647 | 51% | +22.3% | +1.3% | 16% | 2% | 141 / 188 | 22.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.9% | -32.4% | 2026-11-20 | 1.42 | 647 | 51% | +22.3% | +1.3% | 16% | 2% | 141 / 188 | 22.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +36.0% | -34.8% | 2026-11-20 | 1.39 | 677 | 50% | +21.6% | +0.1% | 16% | 2% | 134 / 184 | 22.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.5% | -34.8% | 2026-11-20 | 1.40 | 677 | 50% | +21.6% | +0.1% | 16% | 2% | 134 / 184 | 22.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.9% | -28.6% | 2023-10-27 | 1.33 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.8% | -29.5% | 2025-04-07 | 1.33 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +36.0% | -28.6% | 2023-10-27 | 1.39 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +35.6% | -29.5% | 2025-04-07 | 1.38 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +37.5% | -28.6% | 2023-10-27 | 1.41 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.1% | -29.5% | 2025-04-07 | 1.40 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.4% | -28.6% | 2023-10-27 | 1.43 | 674 | 51% | +20.1% | +0.7% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.1% | -29.5% | 2025-04-07 | 1.42 | 674 | 51% | +19.8% | +1.0% | 15% | 1% | 128 / 173 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.1% | -28.6% | 2023-10-27 | 1.44 | 657 | 52% | +22.6% | +1.3% | 16% | 1% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.6% | -34.3% | 2026-11-20 | 1.10 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.2% | -32.1% | 2026-11-20 | 1.11 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -30.2% | 2025-04-07 | 1.07 | 593 | 49% | +14.4% | -0.6% | 12% | 1% | 123 / 168 | 18.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +25.4% | -33.1% | 2020-03-16 | 1.09 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.2% | -32.1% | 2026-11-20 | 1.23 | 586 | 49% | +16.3% | -0.4% | 13% | 2% | 134 / 181 | 19.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.8% | -29.6% | 2026-11-23 | 0.98 | 480 | 47% | +13.4% | -1.5% | 11% | 1% | 124 / 164 | 14.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.6% | -28.1% | 2025-04-07 | 1.00 | 480 | 47% | +13.4% | -1.5% | 11% | 1% | 124 / 164 | 14.4 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -26.8% | 2025-04-07 | 1.04 | 456 | 49% | +13.3% | -0.5% | 11% | 0% | 122 / 163 | 13.6 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.4% | -30.1% | 2025-04-07 | 1.08 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.3% | -28.7% | 2025-04-07 | 1.07 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -27.1% | 2023-03-13 | 1.03 | 532 | 50% | +17.0% | +0.0% | 13% | 1% | 150 / 185 | 17.9 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -28.4% | 2018-12-24 | 1.04 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.8% | -32.7% | 2019-10-02 | 0.94 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.3% | -29.7% | 2020-03-18 | 1.04 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.7% | -35.4% | 2020-03-18 | 1.07 | 522 | 51% | +19.0% | +0.6% | 14% | 2% | 153 / 200 | 19.1 | 30 |
| Ab8.Q75.An30 | daily | Caution/Exit | drift | storm | +23.8% | -37.9% | 2026-12-14 | 1.06 | 818 | 36% | +8.2% | -2.9% | 8% | 0% | 54 / 92 | 13.8 | 23 |
| Ab8.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +22.9% | -36.9% | 2026-12-14 | 1.04 | 818 | 36% | +8.2% | -2.9% | 8% | 0% | 54 / 92 | 13.8 | 23 |
| Ab8.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -30.7% | 2026-11-23 | 1.06 | 700 | 39% | +9.1% | -2.4% | 8% | 0% | 75 / 102 | 13.1 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.0% | -30.5% | 2026-11-20 | 1.11 | 487 | 44% | +13.5% | -2.6% | 13% | 1% | 98 / 137 | 12.2 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.5% | -28.1% | 2026-11-20 | 1.12 | 487 | 44% | +13.5% | -2.6% | 13% | 1% | 98 / 137 | 12.2 | 23 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.1% | -26.5% | 2025-04-07 | 1.01 | 427 | 44% | +10.9% | -2.9% | 11% | 0% | 99 / 138 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.7% | -31.2% | 2026-11-20 | 1.09 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.2% | -29.3% | 2026-11-20 | 1.10 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.2% | -28.9% | 2026-11-20 | 1.09 | 398 | 49% | +17.0% | -0.7% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.0% | -33.4% | 2026-11-06 | 0.96 | 367 | 46% | +13.2% | -2.3% | 13% | 1% | 121 / 159 | 10.7 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.9% | -26.9% | 2026-11-20 | 1.06 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.3% | -29.9% | 2019-03-06 | 0.98 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.9% | -27.9% | 2023-02-21 | 1.05 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -32.1% | 2020-03-16 | 1.08 | 398 | 49% | +16.9% | -0.5% | 14% | 2% | 128 / 169 | 12.3 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.2% | -27.2% | 2025-04-07 | 1.35 | 573 | 51% | +21.1% | +0.6% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.4% | -28.8% | 2025-04-07 | 1.35 | 573 | 51% | +20.7% | +1.4% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.6% | -28.6% | 2023-10-26 | 1.47 | 573 | 51% | +21.1% | +0.6% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.4% | -28.8% | 2025-04-07 | 1.46 | 573 | 51% | +20.7% | +1.4% | 16% | 1% | 128 / 166 | 17.4 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +32.0% | -28.4% | 2026-11-20 | 1.36 | 557 | 52% | +24.0% | +1.4% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +32.3% | -28.8% | 2025-04-07 | 1.37 | 557 | 52% | +23.8% | +2.1% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.5% | -28.6% | 2023-10-26 | 1.48 | 557 | 52% | +24.0% | +1.4% | 17% | 1% | 141 / 177 | 18.1 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.4% | -32.8% | 2026-11-20 | 1.10 | 465 | 48% | +16.5% | -1.2% | 14% | 3% | 133 / 171 | 14.6 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.9% | -31.0% | 2026-11-20 | 1.11 | 465 | 48% | +16.5% | -1.2% | 14% | 3% | 133 / 171 | 14.6 | 23 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -29.3% | 2025-04-07 | 1.04 | 467 | 47% | +14.0% | -1.7% | 12% | 1% | 123 / 158 | 13.5 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.4% | -28.9% | 2026-11-23 | 0.99 | 374 | 47% | +14.3% | -2.1% | 11% | 1% | 118 / 156 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.0% | -27.3% | 2026-11-23 | 0.99 | 374 | 47% | +14.3% | -2.1% | 11% | 1% | 118 / 156 | 10.8 | 23 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -26.7% | 2023-05-02 | 1.02 | 351 | 49% | +13.8% | -0.9% | 11% | 1% | 118 / 154 | 10.0 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | drift | storm | +26.5% | -29.2% | 2025-04-07 | 1.12 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +25.4% | -27.8% | 2026-11-20 | 1.10 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -28.3% | 2023-05-02 | 1.04 | 406 | 49% | +18.0% | -0.2% | 14% | 1% | 124 / 177 | 13.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.7% | -27.8% | 2018-12-24 | 1.07 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.9% | -31.4% | 2019-03-06 | 0.98 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +23.4% | -28.8% | 2018-12-24 | 1.08 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +26.9% | -33.9% | 2020-03-18 | 1.11 | 396 | 52% | +21.3% | +0.7% | 15% | 2% | 153 / 195 | 14.1 | 23 |
| Ab10.Q75.An30 | daily | Caution/Exit | drift | storm | +23.8% | -38.2% | 2026-12-14 | 1.06 | 923 | 37% | +8.2% | -2.5% | 7% | 0% | 56 / 95 | 16.1 | 27 |
| Ab10.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +23.1% | -37.2% | 2026-12-14 | 1.05 | 923 | 37% | +8.2% | -2.5% | 7% | 0% | 56 / 95 | 16.1 | 27 |
| Ab10.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -30.8% | 2026-11-23 | 1.08 | 801 | 40% | +9.1% | -1.9% | 7% | 0% | 77 / 105 | 15.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -30.5% | 2026-11-20 | 1.09 | 550 | 45% | +13.3% | -2.2% | 12% | 1% | 100 / 143 | 14.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -28.0% | 2026-11-20 | 1.10 | 550 | 45% | +13.3% | -2.2% | 12% | 1% | 100 / 143 | 14.3 | 27 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.2% | -26.3% | 2025-04-07 | 1.01 | 489 | 45% | +11.1% | -2.1% | 11% | 0% | 101 / 143 | 12.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.1% | -31.5% | 2026-11-20 | 1.06 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.8% | -29.6% | 2026-11-20 | 1.07 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.7% | -29.3% | 2026-11-20 | 1.07 | 451 | 49% | +16.4% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.3% | -28.1% | 2026-11-06 | 0.96 | 420 | 47% | +13.2% | -1.8% | 11% | 0% | 119 / 163 | 12.5 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -27.3% | 2026-11-20 | 1.04 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -29.2% | 2019-10-02 | 0.96 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.5% | -27.9% | 2023-02-21 | 1.03 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.9% | -33.3% | 2020-03-16 | 1.05 | 451 | 49% | +16.3% | -0.4% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -27.8% | 2025-04-07 | 1.31 | 626 | 51% | +20.3% | +0.5% | 14% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.5% | -29.5% | 2025-04-07 | 1.31 | 626 | 51% | +19.8% | +0.7% | 15% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.5% | -28.9% | 2023-10-26 | 1.43 | 626 | 51% | +20.3% | +0.5% | 14% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.1% | -29.5% | 2025-04-07 | 1.42 | 626 | 51% | +19.8% | +0.7% | 15% | 1% | 126 / 169 | 19.3 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +31.1% | -28.6% | 2026-11-20 | 1.32 | 609 | 52% | +23.0% | +1.4% | 16% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +31.3% | -29.5% | 2025-04-07 | 1.33 | 609 | 52% | +22.7% | +1.9% | 15% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.4% | -28.9% | 2023-10-26 | 1.44 | 609 | 52% | +23.0% | +1.4% | 16% | 1% | 135 / 180 | 20.0 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.7% | -33.3% | 2026-11-20 | 1.10 | 527 | 49% | +15.9% | -0.6% | 13% | 2% | 137 / 175 | 16.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.1% | -31.3% | 2026-11-20 | 1.11 | 527 | 49% | +15.9% | -0.6% | 13% | 2% | 137 / 175 | 16.8 | 27 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -29.8% | 2025-04-07 | 1.06 | 529 | 48% | +14.0% | -0.6% | 11% | 1% | 124 / 163 | 15.7 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.6% | -28.9% | 2026-11-23 | 1.02 | 424 | 47% | +13.8% | -1.5% | 11% | 1% | 120 / 162 | 12.6 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.4% | -27.4% | 2025-04-07 | 1.02 | 424 | 47% | +13.8% | -1.5% | 11% | 1% | 120 / 162 | 12.6 | 27 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -26.7% | 2020-05-01 | 1.07 | 400 | 50% | +13.7% | -0.1% | 11% | 0% | 124 / 160 | 11.8 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | drift | storm | +26.7% | -29.2% | 2025-04-07 | 1.13 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -28.4% | 2025-04-07 | 1.11 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -28.0% | 2023-03-13 | 1.05 | 466 | 52% | +17.9% | +0.6% | 13% | 1% | 151 / 184 | 15.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.0% | -28.2% | 2018-12-24 | 1.08 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.2% | 2019-10-02 | 0.99 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -29.2% | 2018-12-24 | 1.09 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +27.0% | -35.1% | 2020-03-18 | 1.11 | 455 | 53% | +20.2% | +0.7% | 14% | 2% | 153 / 200 | 16.6 | 27 |
| Ab8.U75.An30 | daily | Caution/Exit | drift | storm | +21.3% | -35.4% | 2026-11-25 | 0.98 | 712 | 36% | +7.0% | -3.2% | 7% | 0% | 51 / 90 | 11.7 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit | monthly EW | storm | +21.0% | -34.9% | 2026-11-25 | 0.98 | 712 | 36% | +7.0% | -3.2% | 7% | 0% | 51 / 90 | 11.7 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.7% | -27.3% | 2026-11-23 | 1.01 | 606 | 39% | +7.7% | -2.5% | 7% | 0% | 74 / 100 | 11.1 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +21.5% | -27.0% | 2026-11-20 | 1.03 | 413 | 43% | +11.0% | -2.8% | 11% | 0% | 97 / 136 | 10.2 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +21.8% | -25.5% | 2025-04-07 | 1.05 | 413 | 43% | +11.0% | -2.8% | 11% | 0% | 97 / 136 | 10.2 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +18.1% | -26.2% | 2020-04-09 | 0.97 | 358 | 42% | +9.9% | -3.0% | 11% | 0% | 99 / 138 | 9.1 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +22.4% | -26.8% | 2025-04-07 | 1.05 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.6% | -26.3% | 2025-04-07 | 1.07 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.5% | -28.0% | 2025-04-07 | 1.06 | 341 | 49% | +15.2% | -0.8% | 12% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +18.4% | -29.9% | 2026-11-06 | 0.98 | 312 | 46% | +11.9% | -2.1% | 12% | 0% | 119 / 158 | 9.1 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.3% | -25.7% | 2018-12-24 | 1.02 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.7% | -31.0% | 2019-03-06 | 0.93 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.4% | -26.6% | 2018-12-24 | 1.02 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.0% | -27.5% | 2020-03-16 | 1.06 | 341 | 50% | +15.3% | -0.3% | 13% | 1% | 126 / 167 | 10.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.9% | -26.6% | 2025-04-07 | 1.38 | 507 | 51% | +20.8% | +0.5% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.9% | -28.4% | 2025-04-07 | 1.37 | 507 | 50% | +20.3% | +0.9% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.3% | -29.5% | 2023-10-27 | 1.48 | 507 | 51% | +20.8% | +0.5% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.4% | -30.0% | 2023-10-27 | 1.46 | 507 | 50% | +20.3% | +0.9% | 15% | 1% | 123 / 164 | 15.2 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +32.9% | -26.6% | 2025-04-07 | 1.39 | 492 | 52% | +24.2% | +1.3% | 17% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +33.1% | -28.4% | 2025-04-07 | 1.39 | 492 | 52% | +23.8% | +2.0% | 16% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.4% | -29.5% | 2023-10-27 | 1.50 | 492 | 52% | +24.2% | +1.3% | 17% | 1% | 132 / 176 | 15.9 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +23.2% | -29.6% | 2025-04-07 | 1.04 | 402 | 49% | +14.8% | -0.5% | 13% | 2% | 132 / 172 | 12.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.9% | -28.0% | 2025-04-07 | 1.04 | 402 | 49% | +14.8% | -0.5% | 13% | 2% | 132 / 172 | 12.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +20.1% | -28.9% | 2025-04-07 | 0.99 | 406 | 48% | +12.1% | -1.5% | 11% | 1% | 122 / 158 | 11.7 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +18.3% | -27.3% | 2025-04-07 | 0.90 | 313 | 48% | +12.1% | -1.5% | 10% | 1% | 117 / 157 | 9.1 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +18.5% | -25.9% | 2025-04-07 | 0.91 | 313 | 48% | +12.1% | -1.5% | 10% | 1% | 117 / 157 | 9.1 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +18.2% | -26.7% | 2020-04-09 | 0.94 | 295 | 49% | +11.7% | -0.4% | 11% | 0% | 118 / 154 | 8.4 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | drift | storm | +24.0% | -28.4% | 2025-04-07 | 1.05 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +23.4% | -26.9% | 2026-11-20 | 1.03 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +20.1% | -26.5% | 2026-11-20 | 0.95 | 356 | 49% | +15.2% | +0.0% | 12% | 1% | 123 / 176 | 11.4 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.9% | -26.1% | 2026-11-05 | 1.00 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -32.3% | 2019-03-06 | 0.90 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +21.7% | -27.1% | 2018-12-24 | 1.01 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | none | +25.1% | -30.9% | 2020-03-16 | 1.05 | 349 | 51% | +19.1% | +0.5% | 13% | 1% | 152 / 193 | 12.3 | 19 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +24.6% | -34.4% | 2026-11-25 | 1.10 | 933 | 38% | +8.6% | -2.5% | 7% | 0% | 58 / 99 | 16.8 | 26 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +24.1% | -33.7% | 2026-11-25 | 1.10 | 933 | 38% | +8.6% | -2.5% | 7% | 0% | 58 / 99 | 16.8 | 26 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -27.6% | 2025-04-07 | 1.11 | 813 | 41% | +9.1% | -1.9% | 8% | 0% | 77 / 108 | 16.1 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.3% | -27.8% | 2026-11-20 | 1.14 | 557 | 45% | +13.1% | -2.0% | 12% | 0% | 104 / 149 | 15.2 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -27.9% | 2020-03-12 | 1.16 | 557 | 45% | +13.1% | -2.0% | 12% | 0% | 104 / 149 | 15.2 | 26 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -29.8% | 2020-04-09 | 1.09 | 497 | 45% | +11.8% | -2.0% | 11% | 0% | 106 / 151 | 13.7 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.0% | -29.3% | 2025-04-07 | 1.11 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -27.9% | 2025-04-07 | 1.15 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.1% | -29.4% | 2025-04-07 | 1.14 | 466 | 50% | +16.4% | +0.7% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -27.8% | 2025-04-07 | 1.07 | 436 | 48% | +13.5% | -1.1% | 12% | 0% | 120 / 169 | 13.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.8% | -27.4% | 2020-03-12 | 1.12 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -33.3% | 2020-03-05 | 1.03 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.9% | -29.0% | 2020-03-12 | 1.12 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.7% | -30.6% | 2020-03-12 | 1.14 | 466 | 50% | +16.4% | -0.1% | 13% | 1% | 128 / 178 | 15.2 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.3% | -28.2% | 2025-04-07 | 1.35 | 636 | 51% | +20.2% | +0.5% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.2% | -29.8% | 2025-04-07 | 1.35 | 636 | 51% | +19.6% | +1.0% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.5% | -30.7% | 2023-10-27 | 1.46 | 636 | 51% | +20.2% | +0.5% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.5% | -31.8% | 2023-10-27 | 1.44 | 636 | 51% | +19.6% | +1.0% | 15% | 1% | 125 / 170 | 19.8 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +31.5% | -28.6% | 2026-11-20 | 1.34 | 618 | 51% | +22.4% | +0.7% | 16% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +31.5% | -29.8% | 2025-04-07 | 1.34 | 618 | 51% | +22.0% | +1.5% | 15% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.8% | -30.7% | 2023-10-27 | 1.46 | 618 | 51% | +22.4% | +0.7% | 16% | 1% | 132 / 180 | 20.4 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.7% | -30.5% | 2025-04-07 | 1.12 | 540 | 50% | +16.1% | -0.1% | 13% | 1% | 138 / 182 | 17.9 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.6% | -28.8% | 2025-04-07 | 1.15 | 540 | 50% | +16.1% | -0.1% | 13% | 1% | 138 / 182 | 17.9 | 26 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -29.7% | 2025-04-07 | 1.10 | 543 | 49% | +13.9% | -0.6% | 12% | 0% | 124 / 169 | 16.8 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.1% | -28.6% | 2025-04-07 | 1.01 | 432 | 48% | +13.2% | -0.8% | 11% | 0% | 126 / 167 | 13.2 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.9% | -28.7% | 2020-04-09 | 1.02 | 432 | 48% | +13.2% | -0.8% | 11% | 0% | 126 / 167 | 13.2 | 26 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -30.0% | 2020-04-09 | 1.04 | 408 | 49% | +12.5% | -0.3% | 11% | 0% | 122 / 164 | 12.3 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +25.7% | -28.6% | 2025-04-07 | 1.10 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.9% | -26.9% | 2025-04-07 | 1.09 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -26.6% | 2020-04-09 | 1.03 | 479 | 51% | +16.1% | +0.5% | 13% | 1% | 151 / 188 | 16.5 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.4% | -27.7% | 2018-12-24 | 1.07 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.6% | -32.2% | 2019-03-06 | 0.98 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.0% | -28.8% | 2018-12-24 | 1.07 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +26.1% | -35.1% | 2020-03-18 | 1.08 | 473 | 52% | +18.9% | +0.7% | 15% | 1% | 153 / 204 | 17.6 | 26 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab8.Q75.An30 | Ab10.Q75.An30 | Ab8.U75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +10.8% | -0.7% | -0.9% | +1.9% | +9.6% | +13.4% |
| 2013 | +54.2% | +56.3% | +54.1% | +55.8% | +54.2% | +29.6% |
| 2014 | +17.3% | +17.7% | +17.4% | +14.2% | +14.9% | +11.4% |
| 2015 | +15.4% | +14.4% | +16.8% | +13.1% | +15.0% | -0.7% |
| 2016 | +6.0% | +3.3% | +2.3% | +6.0% | +7.3% | +9.5% |
| 2017 | +63.4% | +70.7% | +73.4% | +51.5% | +57.5% | +19.4% |
| 2018 | +19.2% | +23.9% | +23.0% | +27.3% | +20.5% | -6.2% |
| 2019 | +22.9% | +24.6% | +21.2% | +19.4% | +17.2% | +28.9% |
| 2020 | +89.5% | +103.8% | +89.4% | +66.5% | +46.2% | +16.3% |
| 2021 | +30.8% | +24.2% | +24.7% | +42.8% | +55.6% | +26.9% |
| 2022 | -15.5% | -14.6% | -14.6% | -13.4% | -14.5% | -19.4% |
| 2023 | +35.6% | +38.0% | +35.9% | +49.2% | +46.4% | +24.2% |
| 2024 | +37.9% | +36.1% | +31.4% | +26.2% | +44.0% | +23.3% |
| 2025 | +24.8% | +18.9% | +20.6% | +17.2% | +32.1% | +16.4% |
| 2026 | -1.4% | -5.4% | +1.8% | -6.3% | +1.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab8.Q75.An30 | Ab10.Q75.An30 | Ab8.U75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.3% | +1.6% | +0.4% | +6.5% | +10.3% | +13.4% |
| 2013 | +52.6% | +54.8% | +56.5% | +56.6% | +62.3% | +29.6% |
| 2014 | +20.9% | +19.3% | +20.6% | +12.3% | +20.6% | +11.4% |
| 2015 | +18.1% | +18.3% | +18.8% | +11.8% | +12.5% | -0.7% |
| 2016 | -0.6% | +1.7% | +0.0% | +1.7% | -2.9% | +9.5% |
| 2017 | +56.2% | +58.4% | +61.8% | +44.2% | +50.5% | +19.4% |
| 2018 | +16.0% | +23.7% | +20.8% | +29.1% | +18.7% | -6.2% |
| 2019 | +22.4% | +27.8% | +24.3% | +26.6% | +23.6% | +28.9% |
| 2020 | +93.3% | +103.3% | +99.1% | +80.8% | +63.7% | +16.3% |
| 2021 | +27.4% | +25.0% | +23.8% | +32.6% | +36.8% | +26.9% |
| 2022 | -15.3% | -16.0% | -16.3% | -15.2% | -14.2% | -19.4% |
| 2023 | +34.4% | +34.0% | +39.6% | +45.4% | +45.8% | +24.2% |
| 2024 | +49.0% | +54.6% | +45.1% | +47.5% | +46.1% | +23.3% |
| 2025 | +24.4% | +20.3% | +22.1% | +15.8% | +28.2% | +16.4% |
| 2026 | -2.2% | -0.9% | +10.3% | -7.3% | +3.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab8.Q75.An30 | Ab10.Q75.An30 | Ab8.U75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +10.6% | -0.8% | -1.1% | +1.9% | +9.4% | +13.4% |
| 2013 | +54.7% | +56.9% | +54.5% | +56.1% | +54.9% | +29.6% |
| 2014 | +18.5% | +19.5% | +19.9% | +16.2% | +16.4% | +11.4% |
| 2015 | +14.5% | +15.0% | +16.0% | +11.6% | +13.8% | -0.7% |
| 2016 | +5.8% | +3.3% | +2.7% | +6.1% | +7.5% | +9.5% |
| 2017 | +65.5% | +72.4% | +75.7% | +51.9% | +59.4% | +19.4% |
| 2018 | +21.1% | +25.6% | +24.3% | +27.4% | +20.4% | -6.2% |
| 2019 | +23.7% | +25.4% | +22.2% | +19.6% | +17.3% | +28.9% |
| 2020 | +97.2% | +111.7% | +95.4% | +69.9% | +50.2% | +16.3% |
| 2021 | +28.9% | +23.2% | +23.5% | +43.8% | +55.4% | +26.9% |
| 2022 | -15.7% | -14.5% | -14.5% | -13.4% | -14.9% | -19.4% |
| 2023 | +34.3% | +36.1% | +34.3% | +48.3% | +46.1% | +24.2% |
| 2024 | +37.7% | +38.8% | +31.0% | +22.8% | +41.0% | +23.3% |
| 2025 | +23.1% | +17.1% | +20.7% | +16.5% | +30.9% | +16.4% |
| 2026 | -3.8% | -7.6% | +0.2% | -8.7% | -1.8% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +29.8% | +126.1% | +36.2% | +56.2% |  | +62.1% |
| G15.Q75.G67 | daily | monthly EW | storm | +30.3% | +124.1% | +37.3% | +52.1% |  | +61.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +25.3% | +139.5% | +38.4% | +50.6% |  | +63.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +24.7% | +132.8% | +38.7% | +50.0% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +29.3% | +139.8% | +35.4% | +51.7% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.4% | +131.3% | +36.8% | +51.3% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +28.4% | +129.4% | +36.8% | +48.5% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +46.6% | +128.0% | +34.6% | +53.7% |  | +65.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +45.8% | +128.5% | +34.6% | +52.5% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +58.8% | +125.4% | +33.4% | +45.7% |  | +65.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +54.4% | +142.7% | +38.4% | +49.7% |  | +71.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +55.0% | +150.1% | +38.4% | +52.8% |  | +74.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +51.2% | +141.5% | +37.7% | +52.2% |  | +70.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +39.5% | +134.0% | +31.5% | +51.9% |  | +64.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.3% | +104.2% | +32.6% | +37.9% |  | +48.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +8.7% | +79.6% | +28.4% | +25.4% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +20.2% | +107.1% | +30.0% | +41.7% |  | +49.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +32.6% | +137.8% | +38.5% | +59.6% |  | +67.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +10.9% | +82.6% | +28.5% | +31.3% |  | +38.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +17.4% | +102.3% | +37.2% | +29.9% |  | +46.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +10.9% | +79.4% | +26.3% | +31.3% |  | +37.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +15.5% | +96.1% | +27.4% | +28.8% |  | +41.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +49.1% | +201.6% | +46.0% | +89.3% |  | +96.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +33.7% | +137.6% | +30.1% | +65.2% |  | +66.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +35.2% | +137.7% | +34.2% | +53.3% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +36.7% | +122.9% | +36.8% | +50.6% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +39.5% | +139.1% | +36.8% | +54.5% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +53.4% | +166.9% | +36.8% | +80.4% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +42.2% | +156.3% | +36.8% | +58.3% |  | +73.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +56.3% | +185.2% | +36.8% | +84.6% |  | +90.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +56.6% | +180.4% | +36.8% | +88.1% |  | +90.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +47.2% | +140.7% | +36.8% | +44.1% |  | +67.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +71.0% | +168.5% | +36.8% | +61.9% |  | +84.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +71.9% | +184.3% | +36.8% | +61.4% |  | +88.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +74.0% | +182.2% | +36.8% | +68.6% |  | +90.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +28.4% | +131.3% | +35.6% | +51.3% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +49.1% | +201.6% | +35.6% | +89.3% |  | +93.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +49.1% | +201.6% | +36.8% | +89.3% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +28.4% | +131.3% | +46.0% | +51.3% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +28.4% | +131.3% | +77.6% | +51.3% |  | +72.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.4% | +131.3% | +36.8% | +51.3% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +28.4% | +131.3% | +46.0% | +51.3% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +28.4% | +131.3% | +73.5% | +51.3% |  | +71.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +28.4% | +131.3% | +55.0% | +51.3% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +49.1% | +201.6% | +55.0% | +89.3% |  | +98.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +49.1% | +201.6% | +88.6% | +89.3% |  | +107.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +49.1% | +201.6% | +40.5% | +89.3% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +49.1% | +201.6% | +55.0% | +89.3% |  | +98.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +49.1% | +201.6% | +84.3% | +89.3% |  | +106.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.2% | +143.0% | +50.3% | +63.2% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +29.9% | +161.3% | +70.0% | +83.4% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +36.8% | +176.3% | +78.3% | +87.7% |  | +94.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.6% | +189.2% | +81.5% | +89.3% |  | +100.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +24.2% | +135.5% | +37.0% | +63.1% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +23.9% | +128.1% | +38.4% | +59.6% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +27.9% | +136.8% | +41.1% | +68.1% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.2% | +196.0% | +68.2% | +100.2% |  | +101.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +15.5% | +117.5% | +34.2% | +44.8% |  | +53.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +16.5% | +113.5% | +35.0% | +43.9% |  | +52.2% |
| G15.Q75.G67 | month-end | drift | storm | +30.6% | +151.1% | +34.3% | +57.7% |  | +68.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +30.5% | +138.1% | +35.4% | +50.3% |  | +63.6% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +18.2% | +104.9% | +30.6% | +38.9% |  | +48.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +6.8% | +75.6% | +25.8% | +27.9% |  | +34.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +21.4% | +118.0% | +33.6% | +42.6% |  | +53.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +37.4% | +168.3% | +41.5% | +58.3% |  | +76.4% |
| Ab8.Q75.An30 | daily | drift | storm | +33.2% | +140.6% | +36.3% | +47.6% |  | +64.4% |
| Ab8.Q75.An30 | daily | monthly EW | storm | +33.4% | +136.8% | +36.9% | +45.9% |  | +63.2% |
| Ab8.Q75.An30 | daily, 3-day confirmation | drift | storm | +28.3% | +162.5% | +38.0% | +39.9% |  | +67.2% |
| Ab8.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +27.8% | +154.8% | +38.7% | +39.5% |  | +65.2% |
| Ab8.Q75.An30 | daily, 5-day confirmation | drift | storm | +30.2% | +154.5% | +37.4% | +37.5% |  | +64.9% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +29.4% | +145.1% | +39.4% | +37.8% |  | +62.9% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +29.2% | +141.9% | +38.4% | +35.9% |  | +61.4% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.4% | +116.2% | +34.9% | +26.0% |  | +49.1% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.0% | +90.0% | +30.5% | +15.1% |  | +36.4% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +21.1% | +119.3% | +32.3% | +29.4% |  | +50.5% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +32.9% | +152.0% | +41.1% | +44.9% |  | +67.8% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +29.9% | +143.3% | +38.5% | +53.4% |  | +66.3% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.7% | +135.4% | +40.2% | +50.8% |  | +64.0% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +15.4% | +127.9% | +28.8% | +27.8% |  | +50.0% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +15.6% | +123.7% | +29.7% | +28.9% |  | +49.5% |
| Ab8.Q75.An30 | month-end | drift | storm | +36.2% | +161.5% | +33.9% | +47.9% |  | +69.9% |
| Ab8.Q75.An30 | month-end | monthly EW | storm | +35.9% | +144.7% | +35.1% | +43.0% |  | +64.7% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend half | +23.2% | +110.2% | +30.8% | +33.5% |  | +49.4% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend out | +11.5% | +79.8% | +26.4% | +24.4% |  | +35.5% |
| Ab8.Q75.An30 | month-end | monthly EW | trend half | +26.3% | +123.3% | +33.8% | +37.1% |  | +55.1% |
| Ab8.Q75.An30 | month-end | monthly EW | none | +42.6% | +175.0% | +41.1% | +50.7% |  | +77.4% |
| Ab10.Q75.An30 | daily | drift | storm | +29.9% | +129.0% | +38.3% | +65.2% |  | +65.6% |
| Ab10.Q75.An30 | daily | monthly EW | storm | +30.4% | +125.4% | +39.2% | +61.6% |  | +64.2% |
| Ab10.Q75.An30 | daily, 3-day confirmation | drift | storm | +23.9% | +143.8% | +37.7% | +52.5% |  | +64.5% |
| Ab10.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +23.4% | +136.3% | +38.0% | +51.2% |  | +62.2% |
| Ab10.Q75.An30 | daily, 5-day confirmation | drift | storm | +27.6% | +137.7% | +35.4% | +50.3% |  | +62.8% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +26.6% | +131.1% | +37.1% | +49.3% |  | +61.0% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +27.0% | +129.1% | +36.5% | +46.6% |  | +59.8% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.6% | +104.8% | +32.8% | +36.1% |  | +47.6% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +7.2% | +81.0% | +28.6% | +23.7% |  | +35.1% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +18.5% | +107.1% | +30.2% | +39.9% |  | +48.9% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +30.7% | +136.2% | +38.8% | +57.5% |  | +65.8% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +24.9% | +132.4% | +41.0% | +67.5% |  | +66.5% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +24.4% | +125.6% | +42.6% | +64.0% |  | +64.1% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +15.4% | +123.9% | +30.9% | +47.0% |  | +54.3% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +15.7% | +120.7% | +31.9% | +46.7% |  | +53.7% |
| Ab10.Q75.An30 | month-end | drift | storm | +32.3% | +155.7% | +39.1% | +64.1% |  | +72.8% |
| Ab10.Q75.An30 | month-end | monthly EW | storm | +32.1% | +141.3% | +40.7% | +58.5% |  | +68.1% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend half | +19.9% | +107.2% | +35.7% | +47.2% |  | +52.5% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend out | +8.6% | +77.2% | +30.8% | +36.4% |  | +38.2% |
| Ab10.Q75.An30 | month-end | monthly EW | trend half | +22.9% | +120.8% | +38.8% | +50.9% |  | +58.4% |
| Ab10.Q75.An30 | month-end | monthly EW | none | +38.7% | +172.6% | +46.9% | +66.3% |  | +81.1% |
| Ab8.U75.An30 | daily | drift | storm | +28.9% | +126.5% | +41.7% | +39.1% |  | +59.1% |
| Ab8.U75.An30 | daily | monthly EW | storm | +28.3% | +122.7% | +40.5% | +37.1% |  | +57.1% |
| Ab8.U75.An30 | daily, 3-day confirmation | drift | storm | +19.0% | +128.3% | +44.5% | +33.5% |  | +56.3% |
| Ab8.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +18.8% | +122.3% | +43.5% | +32.8% |  | +54.4% |
| Ab8.U75.An30 | daily, 5-day confirmation | drift | storm | +24.8% | +116.5% | +49.9% | +34.5% |  | +56.5% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +24.6% | +109.5% | +50.8% | +34.7% |  | +54.9% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +23.1% | +106.1% | +50.1% | +34.1% |  | +53.3% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.7% | +91.7% | +44.3% | +23.5% |  | +43.3% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +3.5% | +74.9% | +37.9% | +13.0% |  | +32.3% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +16.0% | +93.7% | +42.0% | +26.5% |  | +44.5% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | none | +29.5% | +113.8% | +51.8% | +41.2% |  | +59.1% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +32.1% | +104.7% | +48.6% | +45.0% |  | +57.6% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +31.8% | +95.5% | +48.4% | +42.9% |  | +54.6% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +14.5% | +102.3% | +29.4% | +25.3% |  | +42.9% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.0% | +96.4% | +30.1% | +26.3% |  | +41.7% |
| Ab8.U75.An30 | month-end | drift | storm | +34.4% | +127.4% | +46.3% | +38.8% |  | +61.7% |
| Ab8.U75.An30 | month-end | monthly EW | storm | +34.2% | +114.2% | +47.0% | +34.3% |  | +57.4% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend half | +20.9% | +91.8% | +41.5% | +24.9% |  | +44.8% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend out | +8.7% | +71.4% | +36.1% | +15.9% |  | +33.0% |
| Ab8.U75.An30 | month-end | monthly EW | trend half | +24.3% | +103.8% | +44.9% | +27.8% |  | +50.2% |
| Ab8.U75.An30 | month-end | monthly EW | none | +41.5% | +140.9% | +52.2% | +40.6% |  | +68.8% |
| G15.U75.G67 | daily | drift | storm | +28.4% | +106.2% | +36.0% | +63.3% |  | +58.5% |
| G15.U75.G67 | daily | monthly EW | storm | +28.0% | +99.6% | +35.4% | +60.1% |  | +55.8% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +16.0% | +103.7% | +43.6% | +67.2% |  | +57.6% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +15.5% | +94.6% | +42.2% | +65.9% |  | +54.6% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +23.8% | +93.6% | +47.8% | +70.3% |  | +58.9% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +23.7% | +86.4% | +47.9% | +69.5% |  | +56.9% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.2% | +86.6% | +48.9% | +68.2% |  | +56.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.7% | +69.4% | +41.1% | +54.4% |  | +44.4% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.3% | +53.6% | +34.5% | +40.4% |  | +32.7% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +15.2% | +71.1% | +40.2% | +58.2% |  | +46.2% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +29.2% | +90.2% | +49.7% | +77.7% |  | +61.7% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.2% | +89.7% | +44.8% | +73.0% |  | +58.9% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.3% | +84.3% | +44.6% | +70.5% |  | +56.6% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +14.8% | +87.4% | +25.8% | +48.0% |  | +44.0% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.1% | +79.3% | +26.9% | +45.4% |  | +41.4% |
| G15.U75.G67 | month-end | drift | storm | +31.5% | +113.3% | +46.4% | +64.4% |  | +63.9% |
| G15.U75.G67 | month-end | monthly EW | storm | +31.3% | +104.5% | +47.2% | +58.2% |  | +60.3% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +18.5% | +82.5% | +41.0% | +46.6% |  | +47.1% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +6.5% | +62.5% | +35.0% | +35.3% |  | +34.8% |
| G15.U75.G67 | month-end | monthly EW | trend half | +21.7% | +94.3% | +44.4% | +50.0% |  | +52.6% |
| G15.U75.G67 | month-end | monthly EW | none | +38.4% | +130.7% | +52.4% | +65.6% |  | +71.8% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm [executed one close later] | -23.3% | -23.5% | -23.8% | -28.4% | -26.3% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -23.1% | -24.1% | -22.8% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -22.6% | -24.1% | -22.9% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.2% | -24.4% | -26.2% | -27.6% | -31.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.0% | -24.9% | -27.6% | -27.1% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.5% | -24.8% | -26.4% | -26.1% | -32.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -25.6% | -24.7% | -25.2% | -25.4% | -28.7% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -25.6% | -24.6% | -25.2% | -27.1% | -28.7% |
| G15.Q75.G67 | storm + trend half | -24.4% | -20.5% | -23.5% | -24.2% | -24.5% |
| G15.Q75.G67 | storm + trend out | -27.1% | -16.0% | -23.5% | -21.6% | -24.2% |
| G15.Q75.G67 | trend half | -25.5% | -24.3% | -26.0% | -24.6% | -24.5% |
| G15.Q75.G67 | none | -24.4% | -32.5% | -28.1% | -27.6% | -26.9% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.1% | -16.1% | -22.3% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -19.5% | -18.4% | -23.5% | -23.2% | -25.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.1% | -16.1% | -25.6% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.3% | -20.6% | -18.3% | -20.9% | -14.3% |
| G15.Q75.G67 | storm, V-shape 2x all | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 1x all | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 2x top-quartile | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 2x all | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 3x top-quartile | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V stop-sized all | -22.1% | -24.9% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 2x all, index exit | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in V windows | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -22.1% | -25.1% | -23.5% | -26.9% | -26.9% |
| Ab8.Q75.An30 | storm | -22.1% | -24.2% | -22.7% | -25.6% | -26.9% |
| Ab8.Q75.An30 | storm [executed one close later] | -23.6% | -22.3% | -23.6% | -27.1% | -26.3% |
| Ab8.Q75.An30 | storm + trend half | -24.9% | -19.8% | -22.7% | -23.0% | -24.5% |
| Ab8.Q75.An30 | storm + trend out | -28.1% | -15.5% | -22.7% | -20.6% | -24.2% |
| Ab8.Q75.An30 | trend half | -25.6% | -23.9% | -25.1% | -23.3% | -24.5% |
| Ab8.Q75.An30 | none | -23.5% | -32.1% | -27.0% | -26.1% | -26.9% |
| Ab10.Q75.An30 | storm | -22.1% | -24.9% | -22.7% | -26.4% | -26.9% |
| Ab10.Q75.An30 | storm [executed one close later] | -23.4% | -23.3% | -23.6% | -28.1% | -26.3% |
| Ab10.Q75.An30 | storm + trend half | -24.4% | -20.4% | -22.7% | -23.6% | -24.5% |
| Ab10.Q75.An30 | storm + trend out | -27.1% | -15.8% | -22.7% | -20.9% | -24.2% |
| Ab10.Q75.An30 | trend half | -25.5% | -24.5% | -25.1% | -23.9% | -24.5% |
| Ab10.Q75.An30 | none | -24.4% | -32.9% | -27.0% | -27.1% | -26.9% |
| Ab8.U75.An30 | storm | -22.8% | -20.5% | -20.5% | -24.9% | -25.0% |
| Ab8.U75.An30 | storm [executed one close later] | -24.4% | -18.1% | -21.2% | -26.7% | -24.1% |
| Ab8.U75.An30 | storm + trend half | -25.7% | -17.1% | -20.5% | -21.9% | -22.8% |
| Ab8.U75.An30 | storm + trend out | -29.1% | -13.8% | -20.5% | -19.1% | -22.8% |
| Ab8.U75.An30 | trend half | -26.6% | -19.3% | -23.8% | -22.3% | -22.8% |
| Ab8.U75.An30 | none | -24.7% | -24.9% | -26.4% | -25.5% | -25.0% |
| G15.U75.G67 | storm | -24.0% | -23.8% | -21.0% | -26.2% | -25.3% |
| G15.U75.G67 | storm [executed one close later] | -25.3% | -22.3% | -21.7% | -27.9% | -24.3% |
| G15.U75.G67 | storm + trend half | -25.8% | -20.1% | -21.0% | -23.6% | -22.9% |
| G15.U75.G67 | storm + trend out | -28.2% | -16.5% | -21.0% | -21.0% | -22.9% |
| G15.U75.G67 | trend half | -27.1% | -22.2% | -24.6% | -23.9% | -22.9% |
| G15.U75.G67 | none | -26.8% | -28.0% | -28.1% | -26.8% | -25.3% |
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
