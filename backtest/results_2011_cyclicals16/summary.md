# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 20:15 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1746 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5879 | +0.6% | +2.2% | +4.9% | +10.4% | 55% | +23.7% | +2.2% |
| 2 | 6067 | +0.3% | +0.9% | +1.8% | +4.3% | 53% | +17.6% | -3.9% |
| 3 | 6190 | +0.3% | +0.9% | +1.9% | +4.5% | 52% | +17.8% | -3.7% |
| 4 | 6191 | +0.4% | +1.4% | +2.9% | +6.4% | 56% | +19.7% | -1.8% |
| 5 | 6181 | +0.7% | +1.6% | +3.1% | +6.3% | 55% | +19.7% | -1.9% |
| 6 | 6092 | +0.6% | +2.0% | +4.1% | +8.7% | 58% | +22.0% | +0.5% |
| 7 | 6095 | +0.6% | +2.0% | +4.1% | +9.0% | 58% | +22.3% | +0.8% |
| 8 | 6107 | +0.8% | +2.6% | +5.0% | +9.0% | 55% | +22.3% | +0.8% |
| 9 | 5991 | +0.7% | +1.8% | +4.4% | +9.8% | 57% | +23.1% | +1.6% |
| 10 | 5787 | +1.1% | +3.4% | +6.8% | +14.1% | 59% | +27.3% | +5.9% |

Top decile minus bottom decile, 12M excess return: **+3.7 pp**; rank correlation of decile vs 12M excess: **0.55**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 56045 | 14.8% | 3.4% | 4.1% |
| Score decile 10 | 5344 | 23.1% | 5.8% | 6.7% |
| Score decile 1 | 5448 | 16.9% | 4.8% | 5.0% |
| Score top quintile ∩ buy state | 4553 | 19.7% | 4.9% | 6.0% |
| Score top decile ∩ buy state | 2352 | 21.3% | 5.9% | 7.1% |
| Financials lane top decile ∩ buy state | 283 | 10.2% | 1.4% | 3.5% |
| Current gates proxy | 7055 | 18.2% | 5.5% | 8.6% |
| Inflection (buy state + accelerating growth) | 7880 | 16.9% | 4.4% | 4.9% |
| Score top quintile ∩ buy state OR Inflection | 9792 | 16.8% | 4.1% | 4.9% |
| Buy state, any score (all tickers) | 68038 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.0% / 64% (n=2809)
- 2020–22: +3.1% / 48% (n=1201)
- 2023–26: +17.7% / 57% (n=1334)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 97541 | +0.4% / +0.0% | 50% | +1.3% / +0.1% | 50% | +6.0% / -0.3% | 50% | +0.0% | +0.2% |
| Caution | 47425 | +0.2% / -0.0% | 50% | +0.5% / -0.4% | 49% | +2.9% / -1.7% | 47% | -0.1% | -1.7% |
| Ignition | 41 | +1.9% / +0.3% | 54% | +4.9% / +1.7% | 51% | +15.2% / -0.1% | 50% | +1.5% | +11.2% |
| Pullback-buy | 671 | +0.3% / -1.1% | 46% | +3.0% / +0.2% | 51% | +11.7% / -0.6% | 50% | +0.2% | +7.0% |
| Breakout | 9647 | +0.4% / -0.1% | 49% | +1.1% / -0.5% | 49% | +6.2% / -0.4% | 49% | +0.1% | +2.7% |
| Confirmed trend | 63236 | +0.4% / -0.1% | 50% | +1.2% / -0.2% | 50% | +5.7% / -0.4% | 49% | +0.2% | +1.9% |
| Base | 67499 | +0.1% / -0.1% | 49% | +0.4% / -0.4% | 49% | +2.3% / -1.4% | 48% | -0.2% | -1.4% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2914 | +1.1% | +3.2% | +13.9% | 59% |
| Caution | 1833 | +0.8% | +2.7% | +12.1% | 59% |
| Breakout | 601 | +0.7% | +0.7% | +10.7% | 54% |
| Confirmed trend | 4178 | +0.8% | +2.5% | +11.8% | 58% |
| Base | 2256 | +0.9% | +2.1% | +9.4% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.0% | +27.6% | 0.72 | -24.4% | 44% | 2 |
| Financials lane: top quintile ∩ Buy state | +14.6% | +22.2% | 0.72 | -37.1% | 56% | 3 |
| Score top decile | +26.4% | +19.7% | 1.30 | -31.7% | 68% | 32 |
| Score top quintile ∩ Buy state | +23.2% | +19.6% | 1.17 | -29.8% | 65% | 27 |
| Score top decile ∩ Buy state | +25.1% | +20.9% | 1.19 | -26.9% | 66% | 14 |
| Score top decile ∩ Confirmed trend | +26.5% | +22.1% | 1.18 | -26.5% | 66% | 12 |
| Buy state only (all tickers) | +17.8% | +13.9% | 1.25 | -23.1% | 69% | 407 |
| Inflection (buy state + accelerating growth) | +22.9% | +17.6% | 1.27 | -26.8% | 64% | 46 |
| Score top quintile ∩ Buy state OR Inflection | +22.2% | +17.0% | 1.27 | -26.1% | 63% | 58 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.9% | +19.7% | 1.40 | -22.5% | 67% | 44 |
| 12-1 momentum top decile (all) | +26.5% | +18.4% | 1.38 | -23.7% | 71% | 158 |
| Scored universe (equal weight) | +20.8% | +15.6% | 1.30 | -25.1% | 68% | 334 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -26.3% | 67% | 1580 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.1% | +20.7% | 1.16 | -25.6% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.0% | +21.9% | 1.13 | -29.5% | 62% | 12 |
| Score top decile + NDX storm-warning regime | +25.4% | +18.5% | 1.32 | -19.8% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.5% | +16.9% | 1.29 | -21.6% | 62% | 46 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.1% | +14.1% | 1.38 | -18.4% | 64% | 334 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.6% | +20.7% | 1.18 | -23.3% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.5% | +21.8% | 1.16 | -26.5% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +26.1% | +18.6% | 1.35 | -19.3% | 64% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.5% | +17.1% | 1.28 | -21.3% | 62% | 46 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.2% | +14.4% | 1.36 | -22.9% | 65% | 334 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2484** across 1186 tickers (524 episodes in names with fundamentals). Median gain 180%, median length 498 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2484 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 524 | 93% | **75%** | 43% | 45% |
| Score top quintile | with fundamentals | 524 | 53% | **42%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 524 | 47% | **32%** | 18% | 35% |
| Current gates proxy | with fundamentals | 524 | 52% | **35%** | 25% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 524 | 81% | **58%** | 32% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 524 | 84% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2432): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 26 | 35% | 65% | 65% | 88% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 27 | 48% | 81% | 85% | 89% |
| 2017 | 22 | 59% | 77% | 91% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 29 | 52% | 79% | 86% | 93% |
| 2020 | 165 | 15% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 42 | 36% | 74% | 74% | 81% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
| 2025 | 63 | 17% | 48% | 51% | 78% |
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
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |
| NBIS | 2024-10-21 | 2026-06-18 | +1333% | 2026-05-31 | 2% | 2025-10-31 | 9% | yes | -34% |
| COHR | 2023-05-10 | 2026-06-02 | +1308% | – |  | 2023-07-31 | 61% | yes | -38% |
| ECHO | 2023-11-09 | 2026-05-20 | +1305% | – |  | – |  | no | -28% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +28.2% | -43.1% | 2026-11-23 | 1.11 | 886 | 37% | +8.3% | -2.7% | 7% | 0% | 56 / 97 | 15.8 | 26 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.3% | -42.4% | 2026-11-23 | 1.10 | 886 | 37% | +8.3% | -2.7% | 7% | 0% | 56 / 97 | 15.8 | 26 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -38.1% | 2025-04-10 | 1.12 | 781 | 40% | +9.1% | -2.2% | 8% | 0% | 74 / 106 | 15.1 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.4% | -36.4% | 2026-11-20 | 1.13 | 525 | 44% | +13.5% | -2.2% | 12% | 1% | 102 / 147 | 14.1 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -35.1% | 2025-04-21 | 1.13 | 525 | 44% | +13.5% | -2.2% | 12% | 1% | 102 / 147 | 14.1 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -39.3% | 2025-04-21 | 1.08 | 471 | 45% | +12.0% | -2.2% | 11% | 0% | 104 / 147 | 12.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.0% | -32.6% | 2025-04-08 | 1.14 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -31.1% | 2025-04-07 | 1.14 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -33.5% | 2025-04-08 | 1.08 | 403 | 48% | +14.2% | -0.8% | 12% | 0% | 123 / 168 | 12.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.7% | -30.2% | 2025-04-07 | 1.16 | 515 | 49% | +16.7% | -0.8% | 13% | 2% | 135 / 182 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.3% | -30.2% | 2025-04-07 | 1.15 | 522 | 49% | +16.6% | -0.4% | 13% | 2% | 135 / 181 | 17.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.0% | -30.9% | 2026-11-20 | 1.05 | 425 | 52% | +27.4% | +1.4% | 17% | 5% | 208 / 327 | 25.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.5% | -29.4% | 2023-02-21 | 1.10 | 400 | 51% | +24.4% | +0.3% | 17% | 4% | 170 / 285 | 20.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.2% | -32.4% | 2026-11-20 | 1.08 | 423 | 51% | +20.5% | +0.2% | 15% | 3% | 150 / 219 | 16.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.5% | -30.9% | 2026-11-20 | 1.10 | 429 | 50% | +19.9% | +0.1% | 15% | 3% | 148 / 211 | 16.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.8% | -31.8% | 2025-04-08 | 1.08 | 457 | 49% | +17.9% | -0.3% | 13% | 3% | 152 / 204 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.7% | -28.8% | 2025-04-07 | 1.10 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.1% | -34.4% | 2019-10-02 | 1.00 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.0% | -29.0% | 2025-04-07 | 1.15 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.5% | -34.2% | 2020-03-20 | 1.18 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.0% | -51.9% | 2026-11-20 | 0.90 | 443 | 51% | +10.7% | +1.3% | 10% | 2% | 92 / 144 | 11.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +26.8% | -29.6% | 2026-11-20 | 1.09 | 434 | 49% | +13.4% | -0.3% | 13% | 2% | 118 / 165 | 13.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +26.8% | -36.9% | 2020-03-12 | 1.06 | 359 | 46% | +15.4% | -2.1% | 12% | 2% | 112 / 166 | 10.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.9% | -36.9% | 2026-03-30 | 1.11 | 406 | 50% | +16.1% | -0.2% | 13% | 2% | 128 / 178 | 13.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +29.3% | -31.7% | 2025-04-07 | 1.16 | 382 | 49% | +17.5% | -0.4% | 13% | 2% | 132 / 179 | 12.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +27.4% | -31.9% | 2025-04-07 | 1.11 | 342 | 48% | +17.2% | -1.0% | 12% | 2% | 128 / 178 | 11.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +29.5% | -32.4% | 2026-12-14 | 1.15 | 340 | 50% | +18.8% | +0.1% | 13% | 1% | 138 / 182 | 11.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +26.3% | -31.1% | 2025-04-07 | 1.07 | 388 | 50% | +17.3% | -0.2% | 13% | 2% | 132 / 180 | 12.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +30.8% | -33.6% | 2026-11-20 | 1.20 | 469 | 50% | +17.7% | -0.1% | 13% | 2% | 134 / 181 | 15.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +31.4% | -34.0% | 2026-11-20 | 1.22 | 574 | 49% | +17.9% | -0.4% | 13% | 2% | 132 / 177 | 18.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +30.5% | -32.4% | 2026-11-20 | 1.20 | 559 | 49% | +17.5% | -0.6% | 13% | 2% | 131 / 176 | 18.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +28.2% | -31.1% | 2025-04-07 | 1.12 | 418 | 50% | +16.8% | -0.1% | 13% | 2% | 126 / 176 | 13.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +28.2% | -31.1% | 2025-04-07 | 1.13 | 425 | 49% | +17.0% | -0.3% | 13% | 2% | 128 / 177 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.15 | 425 | 49% | +17.3% | -0.3% | 13% | 2% | 128 / 177 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +29.4% | -31.1% | 2025-04-07 | 1.16 | 426 | 50% | +17.5% | -0.2% | 13% | 2% | 128 / 176 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.15 | 425 | 49% | +17.4% | -0.3% | 13% | 2% | 128 / 177 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.14 | 425 | 49% | +17.3% | -0.4% | 13% | 2% | 128 / 177 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.14 | 425 | 49% | +17.3% | -0.4% | 13% | 2% | 131 / 177 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +28.9% | -31.1% | 2025-04-07 | 1.15 | 425 | 49% | +17.1% | -0.3% | 13% | 2% | 128 / 177 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +28.8% | -31.1% | 2025-04-07 | 1.14 | 426 | 50% | +17.3% | -0.2% | 13% | 2% | 127 / 176 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +28.0% | -28.8% | 2026-11-20 | 1.12 | 432 | 49% | +14.3% | -0.3% | 13% | 2% | 120 / 168 | 13.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +27.7% | -27.9% | 2026-03-30 | 1.12 | 432 | 49% | +14.1% | -0.4% | 13% | 2% | 119 / 167 | 13.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +31.4% | -32.0% | 2026-11-20 | 1.23 | 578 | 49% | +17.6% | -0.3% | 14% | 2% | 128 / 174 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +31.5% | -31.6% | 2025-04-07 | 1.24 | 578 | 49% | +17.6% | -0.3% | 13% | 2% | 126 / 173 | 18.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +31.3% | -33.7% | 2026-11-20 | 1.23 | 578 | 49% | +17.4% | -0.5% | 14% | 2% | 128 / 174 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +30.6% | -31.6% | 2025-04-07 | 1.22 | 562 | 49% | +17.2% | -0.5% | 13% | 2% | 128 / 174 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +30.7% | -31.6% | 2025-04-07 | 1.22 | 562 | 49% | +17.2% | -0.5% | 13% | 2% | 127 / 173 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +30.7% | -31.6% | 2025-04-07 | 1.20 | 471 | 50% | +17.8% | +0.0% | 13% | 2% | 132 / 179 | 15.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +31.3% | -31.6% | 2025-04-07 | 1.25 | 575 | 50% | +16.6% | +0.1% | 13% | 2% | 119 / 165 | 17.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +30.7% | -30.9% | 2026-11-20 | 1.22 | 585 | 49% | +15.3% | -0.6% | 14% | 2% | 120 / 167 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +30.8% | -31.8% | 2026-11-20 | 1.22 | 585 | 49% | +15.4% | -0.4% | 14% | 2% | 121 / 167 | 17.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +31.3% | -31.6% | 2025-04-07 | 1.25 | 575 | 50% | +16.6% | +0.1% | 13% | 2% | 119 / 165 | 17.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +30.4% | -29.4% | 2026-11-20 | 1.23 | 582 | 50% | +14.4% | -0.2% | 13% | 1% | 112 / 158 | 16.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +31.5% | -31.4% | 2026-11-20 | 1.24 | 519 | 48% | +17.5% | -1.4% | 13% | 2% | 125 / 172 | 16.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +31.1% | -32.1% | 2025-04-07 | 1.23 | 480 | 48% | +17.5% | -1.6% | 12% | 2% | 126 / 171 | 15.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +31.8% | -30.9% | 2025-04-07 | 1.26 | 527 | 49% | +16.5% | -0.8% | 13% | 2% | 114 / 162 | 15.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +31.4% | -33.6% | 2026-11-20 | 1.23 | 578 | 49% | +17.7% | -0.4% | 14% | 2% | 128 / 174 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +29.7% | -31.7% | 2025-04-07 | 1.20 | 586 | 49% | +15.8% | -0.3% | 13% | 2% | 119 / 165 | 17.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +30.7% | -31.6% | 2025-04-07 | 1.20 | 471 | 50% | +17.7% | +0.0% | 13% | 2% | 131 / 179 | 15.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +30.7% | -31.3% | 2026-11-20 | 1.22 | 529 | 48% | +15.2% | -1.3% | 13% | 2% | 118 / 165 | 16.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +31.6% | -32.0% | 2026-11-20 | 1.24 | 542 | 48% | +17.6% | -1.1% | 14% | 2% | 126 / 173 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +31.2% | -33.0% | 2026-11-20 | 1.22 | 554 | 49% | +17.6% | -0.7% | 14% | 2% | 126 / 173 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +31.5% | -33.0% | 2026-11-20 | 1.23 | 561 | 49% | +17.8% | -0.4% | 14% | 2% | 127 / 174 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +30.7% | -31.6% | 2026-11-25 | 1.22 | 528 | 49% | +17.7% | -0.6% | 13% | 2% | 128 / 176 | 17.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +31.6% | -31.6% | 2025-04-07 | 1.24 | 545 | 49% | +17.8% | -0.4% | 14% | 2% | 128 / 176 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +31.7% | -31.6% | 2025-04-07 | 1.25 | 554 | 49% | +17.6% | -0.5% | 14% | 2% | 128 / 176 | 17.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +29.3% | -30.4% | 2025-04-07 | 1.15 | 404 | 49% | +17.1% | -0.7% | 13% | 2% | 132 / 178 | 13.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +28.9% | -31.0% | 2025-04-07 | 1.14 | 406 | 49% | +17.5% | -0.3% | 13% | 2% | 132 / 179 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +32.2% | -31.6% | 2025-04-07 | 1.26 | 547 | 50% | +18.3% | -0.1% | 14% | 2% | 131 / 176 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +31.3% | -32.2% | 2026-11-20 | 1.23 | 546 | 50% | +17.6% | -0.2% | 14% | 2% | 132 / 176 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +31.3% | -32.2% | 2026-11-20 | 1.23 | 546 | 50% | +17.6% | -0.2% | 14% | 2% | 132 / 176 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +31.7% | -32.8% | 2026-11-20 | 1.23 | 540 | 50% | +18.8% | -0.1% | 13% | 2% | 135 / 178 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +31.5% | -31.6% | 2025-04-07 | 1.24 | 547 | 50% | +17.8% | -0.2% | 14% | 2% | 129 / 175 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +32.5% | -31.6% | 2025-04-07 | 1.27 | 546 | 50% | +18.4% | -0.1% | 14% | 2% | 132 / 176 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +32.4% | -31.6% | 2025-04-07 | 1.27 | 546 | 50% | +18.3% | -0.1% | 14% | 2% | 132 / 176 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +32.3% | -32.2% | 2026-11-20 | 1.26 | 549 | 50% | +18.2% | -0.2% | 14% | 2% | 129 / 175 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +29.4% | -34.1% | 2026-11-20 | 1.19 | 559 | 50% | +16.1% | -0.2% | 13% | 2% | 121 / 167 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -31.6% | 2025-04-07 | 1.20 | 569 | 49% | +15.8% | -0.7% | 13% | 1% | 120 / 165 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -31.9% | 2026-11-20 | 1.21 | 557 | 50% | +16.9% | -0.4% | 13% | 2% | 126 / 171 | 17.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +31.5% | -32.2% | 2026-11-20 | 1.24 | 549 | 50% | +17.9% | -0.1% | 14% | 2% | 131 / 175 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +31.5% | -34.1% | 2026-11-20 | 1.23 | 545 | 50% | +18.0% | -0.2% | 14% | 2% | 132 / 176 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.0% | -31.6% | 2025-04-07 | 1.21 | 565 | 49% | +16.2% | -0.6% | 12% | 2% | 125 / 167 | 17.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.1% | -31.8% | 2026-11-20 | 1.20 | 565 | 51% | +15.6% | +0.2% | 12% | 2% | 118 / 164 | 16.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -32.2% | 2026-11-20 | 1.26 | 549 | 50% | +18.2% | -0.2% | 14% | 2% | 129 / 175 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +32.5% | -31.9% | 2026-11-20 | 1.27 | 548 | 50% | +18.3% | -0.2% | 14% | 2% | 130 / 175 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -32.2% | 2026-11-20 | 1.25 | 571 | 50% | +18.4% | -0.2% | 14% | 2% | 131 / 176 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -32.2% | 2026-11-20 | 1.25 | 571 | 50% | +18.4% | -0.2% | 14% | 2% | 131 / 176 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -32.6% | 2025-04-07 | 1.25 | 583 | 49% | +18.2% | -0.6% | 14% | 2% | 128 / 174 | 18.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +32.0% | -31.9% | 2026-11-20 | 1.25 | 570 | 50% | +18.4% | -0.2% | 14% | 2% | 132 / 177 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +31.6% | -32.1% | 2026-11-20 | 1.24 | 567 | 50% | +18.3% | -0.2% | 14% | 2% | 132 / 177 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -32.2% | 2026-11-20 | 1.26 | 557 | 49% | +17.9% | -0.4% | 14% | 2% | 128 / 174 | 17.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -31.9% | 2026-11-20 | 1.25 | 580 | 50% | +18.2% | -0.3% | 14% | 2% | 128 / 177 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -32.6% | 2025-04-07 | 1.24 | 595 | 49% | +18.2% | -0.6% | 14% | 2% | 127 / 174 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.8% | -31.9% | 2026-11-20 | 1.25 | 584 | 50% | +18.3% | -0.2% | 14% | 2% | 128 / 176 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +32.5% | -33.2% | 2026-11-20 | 1.26 | 585 | 50% | +18.5% | -0.2% | 15% | 2% | 128 / 176 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -32.4% | 2026-11-20 | 1.26 | 581 | 50% | +18.4% | -0.4% | 14% | 2% | 128 / 176 | 18.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +31.6% | -33.5% | 2026-11-20 | 1.23 | 541 | 50% | +18.9% | -0.1% | 13% | 2% | 135 / 178 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +32.3% | -34.1% | 2026-11-20 | 1.24 | 576 | 50% | +20.3% | -0.3% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +31.4% | -32.0% | 2026-11-20 | 1.23 | 541 | 50% | +18.8% | +0.0% | 13% | 2% | 134 / 178 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +30.8% | -33.1% | 2026-11-20 | 1.22 | 541 | 50% | +17.8% | +0.0% | 13% | 2% | 134 / 178 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +31.6% | -32.7% | 2026-11-20 | 1.23 | 543 | 50% | +18.0% | -0.1% | 13% | 2% | 134 / 177 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +31.7% | -34.3% | 2026-11-20 | 1.23 | 574 | 50% | +19.7% | -0.2% | 14% | 2% | 134 / 179 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +31.4% | -32.5% | 2026-11-20 | 1.23 | 575 | 50% | +19.0% | -0.4% | 14% | 2% | 135 / 180 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +31.4% | -33.0% | 2026-11-20 | 1.22 | 575 | 50% | +19.0% | -0.4% | 14% | 2% | 135 / 180 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +32.3% | -32.9% | 2026-11-20 | 1.24 | 576 | 50% | +20.2% | -0.3% | 14% | 2% | 134 / 180 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +31.9% | -33.6% | 2026-11-20 | 1.24 | 575 | 50% | +19.0% | -0.1% | 14% | 2% | 135 / 179 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +31.8% | -31.9% | 2026-11-20 | 1.25 | 584 | 50% | +18.3% | -0.2% | 14% | 2% | 128 / 176 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape + cap max(4, 25%) | monthly EW | storm | +32.3% | -34.1% | 2026-11-20 | 1.24 | 576 | 50% | +20.3% | -0.3% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -34.1% | 2026-11-20 | 1.24 | 576 | 50% | +20.3% | -0.3% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -34.7% | 2026-11-20 | 1.24 | 577 | 50% | +20.4% | -0.2% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB (USD tape), shock re-entry + cap max(4, 25%) | monthly EW | storm | +32.3% | -34.1% | 2026-11-20 | 1.24 | 576 | 50% | +20.3% | -0.3% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L3 + cap max(4, 25%) | monthly EW | storm | +32.6% | -33.0% | 2026-11-20 | 1.26 | 562 | 51% | +19.2% | +0.4% | 13% | 2% | 136 / 180 | 18.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L2 + cap max(4, 25%) | monthly EW | storm | +31.2% | -31.6% | 2025-04-07 | 1.24 | 565 | 51% | +17.6% | +0.5% | 13% | 2% | 131 / 176 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -20% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +30.7% | -32.7% | 2026-11-20 | 1.22 | 610 | 48% | +16.1% | -1.2% | 13% | 1% | 120 / 165 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -25% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +31.3% | -34.3% | 2026-11-20 | 1.23 | 596 | 49% | +17.9% | -0.7% | 14% | 2% | 126 / 172 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3; lane: PCB local, shock re-entry + cap max(4, 25%) | monthly EW | storm | +31.6% | -34.1% | 2026-12-16 | 1.22 | 548 | 50% | +16.5% | -0.1% | 12% | 1% | 128 / 170 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 50% | monthly EW | storm | +29.9% | -34.9% | 2026-11-20 | 1.17 | 575 | 49% | +19.4% | -0.6% | 14% | 2% | 133 / 180 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% | monthly EW | storm | +29.2% | -35.9% | 2026-11-20 | 1.16 | 547 | 49% | +18.5% | -0.4% | 14% | 2% | 134 / 180 | 18.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% | monthly EW | storm | +28.5% | -34.4% | 2026-11-20 | 1.13 | 512 | 49% | +17.8% | -0.9% | 14% | 2% | 132 / 178 | 16.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 2x its share | monthly EW | storm | +32.3% | -34.7% | 2026-11-20 | 1.24 | 577 | 50% | +20.4% | -0.2% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 1.5x its share | monthly EW | storm | +32.1% | -34.7% | 2026-11-20 | 1.24 | 577 | 50% | +20.4% | -0.2% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim cyclicals at 2x their share | monthly EW | storm | +32.3% | -34.7% | 2026-11-20 | 1.24 | 577 | 50% | +20.4% | -0.2% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% + trim any name at 2x its share | monthly EW | storm | +29.2% | -35.9% | 2026-11-20 | 1.16 | 547 | 49% | +18.5% | -0.4% | 14% | 2% | 134 / 180 | 18.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.14 | 416 | 50% | +17.6% | -0.2% | 13% | 2% | 133 / 180 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; trim any name at 2x its share (no lane) | monthly EW | storm | +29.0% | -31.1% | 2025-04-07 | 1.14 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit [attributed] | monthly EW | storm | +29.0% | -31.1% | 2025-04-07 | 1.14 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) [attributed] | monthly EW | storm | +29.1% | -31.1% | 2025-04-07 | 1.14 | 416 | 50% | +17.6% | -0.2% | 13% | 2% | 133 / 180 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%) [attributed] | monthly EW | storm | +32.3% | -34.7% | 2026-11-20 | 1.24 | 577 | 50% | +20.4% | -0.2% | 14% | 2% | 135 / 180 | 19.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% [attributed] | monthly EW | storm | +29.2% | -35.9% | 2026-11-20 | 1.16 | 547 | 49% | +18.5% | -0.4% | 14% | 2% | 134 / 180 | 18.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% [attributed] | monthly EW | storm | +28.5% | -34.4% | 2026-11-20 | 1.13 | 512 | 49% | +17.8% | -0.9% | 14% | 2% | 132 / 178 | 16.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 10% under its high | monthly EW | storm | +32.9% | -34.9% | 2026-11-20 | 1.26 | 555 | 51% | +20.9% | +0.3% | 14% | 2% | 142 / 184 | 18.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 15% under its high | monthly EW | storm | +32.6% | -35.1% | 2026-11-20 | 1.25 | 564 | 50% | +20.6% | +0.1% | 14% | 2% | 139 / 182 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 20% under its high | monthly EW | storm | +32.4% | -34.6% | 2026-11-20 | 1.24 | 569 | 50% | +20.6% | +0.0% | 14% | 2% | 137 / 181 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is under its 150-day | monthly EW | storm | +32.9% | -34.6% | 2026-11-20 | 1.26 | 562 | 50% | +20.6% | +0.1% | 14% | 2% | 139 / 182 | 18.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm | +34.1% | -31.6% | 2025-04-07 | 1.30 | 547 | 51% | +21.5% | +1.3% | 15% | 2% | 146 / 185 | 18.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high | monthly EW | storm | +33.2% | -32.1% | 2026-11-20 | 1.27 | 559 | 51% | +20.9% | +0.3% | 14% | 2% | 141 / 183 | 18.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 20% under its high | monthly EW | storm | +32.5% | -34.1% | 2026-11-20 | 1.25 | 567 | 50% | +20.7% | +0.1% | 14% | 2% | 137 / 182 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 25% under its high | monthly EW | storm | +32.6% | -34.6% | 2026-11-20 | 1.25 | 571 | 50% | +20.7% | +0.1% | 14% | 2% | 137 / 181 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is under its 150-day | monthly EW | storm | +33.0% | -34.6% | 2026-11-20 | 1.26 | 561 | 50% | +20.7% | +0.1% | 14% | 2% | 141 / 182 | 18.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high and under its 150-day | monthly EW | storm | +32.6% | -34.6% | 2026-11-20 | 1.25 | 567 | 50% | +20.4% | -0.1% | 14% | 2% | 137 / 181 | 18.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 126 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +33.2% | -31.6% | 2025-04-07 | 1.27 | 563 | 51% | +21.3% | +0.5% | 15% | 2% | 141 / 184 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 252 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +33.2% | -31.6% | 2025-04-07 | 1.27 | 563 | 51% | +21.3% | +0.5% | 15% | 2% | 141 / 184 | 18.9 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 15% under its high (no lane) | monthly EW | storm | +29.6% | -31.1% | 2025-04-07 | 1.16 | 419 | 50% | +17.4% | -0.2% | 13% | 2% | 132 / 180 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is under its 150-day (no lane) | monthly EW | storm | +29.0% | -31.1% | 2025-04-07 | 1.14 | 422 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 8% under its high | monthly EW | storm | +34.8% | -31.6% | 2025-04-07 | 1.32 | 542 | 51% | +21.6% | +1.2% | 15% | 1% | 146 / 185 | 18.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 12% under its high | monthly EW | storm | +33.9% | -31.6% | 2025-04-07 | 1.29 | 552 | 51% | +21.4% | +1.2% | 14% | 2% | 146 / 185 | 18.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 50% | monthly EW | storm | +31.6% | -32.9% | 2026-11-20 | 1.23 | 546 | 50% | +20.3% | +0.2% | 14% | 2% | 137 / 184 | 18.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 40% | monthly EW | storm | +30.9% | -33.8% | 2026-11-20 | 1.22 | 518 | 51% | +19.3% | +0.7% | 14% | 2% | 144 / 185 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 30% | monthly EW | storm | +30.9% | -31.6% | 2025-04-07 | 1.21 | 485 | 51% | +19.2% | +0.3% | 14% | 2% | 141 / 184 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 25% | monthly EW | storm | +31.1% | -32.6% | 2026-11-20 | 1.20 | 464 | 52% | +18.8% | +1.3% | 14% | 2% | 141 / 184 | 15.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; PCB lock 126 + complex cap 40% | monthly EW | storm | +29.2% | -35.9% | 2026-11-20 | 1.16 | 547 | 49% | +18.5% | -0.4% | 14% | 2% | 134 / 180 | 18.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15% + complex cap 40% | monthly EW | storm | +29.7% | -38.0% | 2026-11-20 | 1.18 | 531 | 50% | +18.7% | +0.1% | 14% | 2% | 137 / 183 | 17.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + PCB lock 126 | monthly EW | storm | +34.1% | -31.6% | 2025-04-07 | 1.30 | 547 | 51% | +21.5% | +1.3% | 15% | 2% | 146 / 185 | 18.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10% + complex cap 40% (no lane) | monthly EW | storm | +29.7% | -31.1% | 2025-04-07 | 1.17 | 411 | 50% | +17.9% | +0.1% | 14% | 2% | 134 / 181 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 10% under its high (no lane) | monthly EW | storm | +30.0% | -31.1% | 2025-04-07 | 1.17 | 416 | 50% | +17.7% | -0.1% | 13% | 2% | 133 / 180 | 13.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day | monthly EW | storm | +34.6% | -30.4% | 2026-11-20 | 1.32 | 558 | 51% | +20.0% | +1.0% | 14% | 2% | 133 / 179 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +34.0% | -30.4% | 2025-04-07 | 1.30 | 585 | 50% | +16.7% | +0.1% | 12% | 2% | 117 / 159 | 17.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA | monthly EW | storm | +32.4% | -30.4% | 2025-04-07 | 1.26 | 588 | 51% | +15.9% | +0.2% | 12% | 2% | 110 / 157 | 16.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high | monthly EW | storm | +34.0% | -30.4% | 2025-04-07 | 1.31 | 565 | 51% | +17.3% | +0.3% | 13% | 2% | 125 / 170 | 17.5 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold | monthly EW | storm | +32.0% | -30.4% | 2025-04-07 | 1.25 | 589 | 51% | +15.6% | +0.2% | 12% | 2% | 108 / 156 | 16.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +34.6% | -30.4% | 2025-04-07 | 1.32 | 564 | 50% | +21.1% | +0.2% | 14% | 2% | 132 / 176 | 18.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, all cyclicals sold | monthly EW | storm | +34.7% | -30.4% | 2025-04-07 | 1.32 | 566 | 50% | +21.2% | +0.1% | 14% | 2% | 130 / 175 | 18.1 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 12%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +33.9% | -30.4% | 2025-04-07 | 1.30 | 581 | 51% | +17.0% | +0.3% | 13% | 2% | 123 / 165 | 17.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 8%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +34.2% | -30.4% | 2025-04-07 | 1.31 | 592 | 50% | +15.9% | +0.1% | 11% | 1% | 110 / 152 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane) | monthly EW | storm | +29.0% | -31.8% | 2026-03-30 | 1.14 | 423 | 49% | +17.0% | -0.4% | 13% | 2% | 126 / 172 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.5% | -27.6% | 2026-11-05 | 1.01 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.8% | -29.5% | 2026-03-30 | 1.06 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.7% | -27.6% | 2026-11-05 | 1.01 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.6% | -29.2% | 2026-11-05 | 1.04 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.5% | -31.8% | 2023-10-26 | 1.22 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.2% | -31.1% | 2025-04-07 | 1.13 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.8% | -31.1% | 2025-04-07 | 1.13 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.6% | -31.1% | 2025-04-07 | 1.11 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.0% | -31.1% | 2025-04-07 | 1.14 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +32.0% | -32.0% | 2020-04-03 | 1.18 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +30.4% | -31.2% | 2025-04-21 | 1.16 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.4% | -32.6% | 2025-04-21 | 1.20 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.8% | -33.1% | 2020-04-03 | 1.19 | 484 | 49% | +16.4% | -0.4% | 13% | 2% | 125 / 170 | 14.7 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.4% | -31.1% | 2025-04-07 | 1.14 | 495 | 51% | +16.0% | +0.2% | 12% | 2% | 108 / 159 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.5% | -31.8% | 2025-04-21 | 1.19 | 495 | 51% | +16.0% | +0.2% | 12% | 2% | 108 / 159 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +33.4% | -32.6% | 2025-04-21 | 1.20 | 495 | 51% | +16.0% | +0.2% | 12% | 2% | 108 / 159 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.4% | -32.8% | 2025-04-21 | 1.20 | 495 | 51% | +16.0% | +0.2% | 12% | 2% | 108 / 159 | 14.2 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.3% | -31.1% | 2025-04-07 | 1.12 | 433 | 48% | +16.9% | -0.8% | 13% | 2% | 132 / 179 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.2% | -31.1% | 2025-04-07 | 1.25 | 433 | 48% | +16.9% | -0.8% | 13% | 2% | 132 / 179 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.9% | -31.1% | 2025-04-07 | 1.27 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.6% | -31.8% | 2023-10-26 | 1.09 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.7% | -33.1% | 2023-10-26 | 1.14 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.0% | -31.1% | 2025-04-07 | 1.13 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.6% | -31.8% | 2023-10-26 | 1.09 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.5% | -31.8% | 2023-10-26 | 1.13 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.1% | -31.8% | 2023-10-26 | 1.11 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.1% | -31.8% | 2023-10-26 | 1.24 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.3% | -33.1% | 2023-10-26 | 1.29 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +36.2% | -31.1% | 2025-04-07 | 1.27 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +37.1% | -31.8% | 2023-10-26 | 1.24 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.1% | -31.8% | 2023-10-26 | 1.28 | 424 | 49% | +17.1% | -0.3% | 13% | 2% | 132 / 178 | 13.8 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.3% | -34.4% | 2026-11-20 | 1.13 | 502 | 48% | +16.5% | -0.7% | 13% | 3% | 136 / 179 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.6% | -32.7% | 2026-11-20 | 1.14 | 502 | 48% | +16.5% | -0.7% | 13% | 3% | 136 / 179 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -34.8% | 2025-04-08 | 1.11 | 509 | 48% | +14.5% | -0.8% | 12% | 1% | 125 / 166 | 15.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +32.5% | -33.0% | 2020-03-23 | 1.17 | 502 | 48% | +16.5% | -0.7% | 13% | 3% | 136 / 179 | 16.4 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.5% | -32.7% | 2026-11-20 | 1.27 | 502 | 48% | +16.5% | -0.7% | 13% | 3% | 136 / 179 | 16.4 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.0% | -36.2% | 2026-11-23 | 1.04 | 415 | 48% | +14.0% | -0.9% | 11% | 1% | 126 / 165 | 12.6 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.3% | -34.1% | 2025-04-11 | 1.04 | 415 | 48% | +14.0% | -0.9% | 11% | 1% | 126 / 165 | 12.6 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -35.4% | 2025-04-11 | 1.06 | 392 | 51% | +14.1% | +0.5% | 12% | 1% | 126 / 163 | 11.8 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.2% | -33.1% | 2026-11-20 | 1.13 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -31.7% | 2026-11-20 | 1.13 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -33.0% | 2025-04-08 | 1.12 | 450 | 51% | +17.8% | +0.4% | 13% | 1% | 151 / 187 | 15.3 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -29.2% | 2026-11-20 | 1.08 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.9% | -33.0% | 2019-10-02 | 0.97 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.6% | -29.2% | 2026-11-20 | 1.12 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.9% | -33.9% | 2020-03-18 | 1.15 | 445 | 51% | +19.7% | +0.5% | 13% | 2% | 153 / 201 | 16.4 | 26 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +9.6% | +13.4% |
| 2013 | +55.7% | +29.6% |
| 2014 | +18.0% | +11.4% |
| 2015 | +14.9% | -0.7% |
| 2016 | +12.4% | +9.5% |
| 2017 | +65.0% | +19.4% |
| 2018 | +21.3% | -6.2% |
| 2019 | +44.6% | +28.9% |
| 2020 | +92.8% | +16.3% |
| 2021 | +27.9% | +26.9% |
| 2022 | -15.4% | -19.4% |
| 2023 | +43.0% | +24.2% |
| 2024 | +40.8% | +23.3% |
| 2025 | +22.4% | +16.4% |
| 2026 | +18.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +4.7% | +13.4% |
| 2013 | +55.8% | +29.6% |
| 2014 | +22.8% | +11.4% |
| 2015 | +14.8% | -0.7% |
| 2016 | +5.8% | +9.5% |
| 2017 | +56.3% | +19.4% |
| 2018 | +20.6% | -6.2% |
| 2019 | +46.5% | +28.9% |
| 2020 | +81.3% | +16.3% |
| 2021 | +28.4% | +26.9% |
| 2022 | -15.3% | -19.4% |
| 2023 | +47.6% | +24.2% |
| 2024 | +53.0% | +23.3% |
| 2025 | +23.9% | +16.4% |
| 2026 | +13.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +9.6% | +13.4% |
| 2013 | +56.0% | +29.6% |
| 2014 | +26.2% | +11.4% |
| 2015 | +13.7% | -0.7% |
| 2016 | +11.8% | +9.5% |
| 2017 | +67.0% | +19.4% |
| 2018 | +21.7% | -6.2% |
| 2019 | +43.1% | +28.9% |
| 2020 | +100.5% | +16.3% |
| 2021 | +30.9% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +42.5% | +24.2% |
| 2024 | +40.1% | +23.3% |
| 2025 | +20.7% | +16.4% |
| 2026 | +20.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +54.2% | +112.5% | +46.6% | +68.5% |  | +70.4% |
| G15.Q75.G67 | daily | monthly EW | storm | +56.2% | +109.5% | +47.7% | +64.4% |  | +69.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +54.2% | +127.2% | +47.7% | +58.5% |  | +71.9% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +55.7% | +119.7% | +47.3% | +52.7% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +55.3% | +128.6% | +43.6% | +60.4% |  | +72.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +56.8% | +120.4% | +44.2% | +55.0% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +63.6% | +120.0% | +41.5% | +48.9% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +62.4% | +119.3% | +41.5% | +46.4% |  | +67.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +55.9% | +112.4% | +43.2% | +42.6% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +49.2% | +122.8% | +48.7% | +50.9% |  | +67.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +53.5% | +123.4% | +48.7% | +51.2% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +55.0% | +118.2% | +48.7% | +51.1% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +49.3% | +115.4% | +40.1% | +56.7% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.4% | +93.0% | +39.0% | +38.4% |  | +52.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.9% | +68.4% | +33.9% | +22.3% |  | +36.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +42.1% | +104.9% | +37.2% | +42.8% |  | +56.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +67.2% | +147.6% | +52.6% | +64.7% |  | +83.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.7% | +72.2% | +35.8% | +27.2% |  | +40.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.2% | +91.2% | +44.4% | +22.8% |  | +47.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +25.7% | +65.2% | +32.6% | +27.2% |  | +37.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +30.7% | +86.6% | +34.8% | +12.8% |  | +41.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +94.1% | +192.6% | +53.6% | +106.0% |  | +111.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +67.5% | +128.1% | +35.6% | +71.1% |  | +75.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +69.3% | +128.1% | +40.7% | +55.6% |  | +73.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +48.3% | +104.2% | +44.2% | +47.8% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +51.2% | +126.4% | +44.2% | +53.8% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +63.3% | +146.5% | +44.2% | +83.7% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +54.5% | +150.2% | +44.2% | +59.6% |  | +77.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +66.7% | +171.9% | +44.2% | +90.4% |  | +93.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +67.4% | +149.7% | +44.2% | +94.3% |  | +88.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +75.5% | +125.1% | +44.2% | +42.1% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +102.8% | +144.6% | +44.2% | +61.1% |  | +88.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +107.2% | +164.8% | +44.2% | +61.1% |  | +94.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +107.1% | +148.0% | +44.2% | +71.1% |  | +92.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +56.8% | +120.4% | +48.5% | +55.0% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +94.1% | +192.6% | +48.5% | +106.0% |  | +110.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +94.1% | +192.6% | +44.2% | +106.0% |  | +109.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +56.8% | +120.4% | +53.6% | +55.0% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +56.8% | +120.4% | +95.0% | +55.0% |  | +81.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +56.8% | +120.4% | +43.4% | +55.0% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +56.8% | +120.4% | +53.6% | +55.0% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +56.8% | +120.4% | +91.2% | +55.0% |  | +80.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +56.8% | +120.4% | +63.9% | +55.0% |  | +74.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +94.1% | +192.6% | +63.9% | +106.0% |  | +114.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +94.1% | +192.6% | +108.1% | +106.0% |  | +125.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +94.1% | +192.6% | +48.7% | +106.0% |  | +110.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +94.1% | +192.6% | +63.9% | +106.0% |  | +114.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +94.1% | +192.6% | +104.0% | +106.0% |  | +124.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +51.4% | +125.7% | +47.7% | +69.4% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +52.5% | +118.4% | +49.3% | +66.4% |  | +71.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +62.6% | +145.7% | +57.1% | +76.8% |  | +85.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +88.8% | +188.6% | +88.4% | +121.3% |  | +121.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.8% | +123.8% | +41.6% | +51.9% |  | +66.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.5% | +119.2% | +42.2% | +47.2% |  | +65.0% |
| G15.Q75.G67 | month-end | drift | storm | +56.2% | +118.6% | +48.8% | +73.6% |  | +74.3% |
| G15.Q75.G67 | month-end | monthly EW | storm | +57.0% | +109.6% | +48.8% | +69.7% |  | +71.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +35.8% | +83.9% | +42.0% | +48.9% |  | +52.7% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +17.0% | +60.8% | +35.5% | +29.4% |  | +35.7% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +39.6% | +96.3% | +47.5% | +54.3% |  | +59.4% |
| G15.Q75.G67 | month-end | monthly EW | none | +65.5% | +137.8% | +59.6% | +81.6% |  | +86.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -26.0% | -24.2% | -23.4% | -28.2% | -26.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -26.0% | -24.2% | -23.4% | -28.2% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.5% | -24.2% | -25.4% | -28.1% | -30.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.7% | -24.3% | -26.6% | -27.7% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.0% | -24.4% | -25.5% | -28.8% | -32.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -27.6% | -24.3% | -24.2% | -27.8% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.4% | -25.0% | -24.1% | -29.7% | -30.0% |
| G15.Q75.G67 | storm + trend half | -27.5% | -20.6% | -22.0% | -26.9% | -25.7% |
| G15.Q75.G67 | storm + trend out | -30.2% | -16.6% | -22.0% | -24.8% | -25.4% |
| G15.Q75.G67 | trend half | -28.8% | -25.5% | -25.3% | -27.1% | -25.7% |
| G15.Q75.G67 | none | -28.1% | -34.2% | -29.9% | -29.6% | -28.4% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.9% | -16.1% | -20.7% | -23.6% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.5% | -18.3% | -22.0% | -26.2% | -26.8% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.9% | -16.1% | -25.3% | -23.6% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -23.6% | -20.6% | -18.7% | -16.7% | -19.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 1x all | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x all | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in V windows | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.6% | -24.7% | -22.0% | -29.3% | -28.4% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 31; median capture 34%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +23.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -48% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 32% | +2351% | +20% | 6% | -69% | -27% | +37% | +13% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 30% | +1982% | +44% | 12% | -59% | -18% | +45% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 39% | +1275% | +278% | 51% | -58% | -16% | +88% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 52% | +856% | +94% | 29% | -37% | -21% | +43% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 41% | +667% | +126% | 40% | -44% | -19% | +132% | +31% |
| MPWR | 2015-11-03 → 2022-01-11 | 6.2 | 3 | 46% | +663% | +77% | 28% | -31% | -1% | +78% | +139% |
| URI | 2013-04-11 → 2023-10-25 | 10.5 | 4 | 15% | +631% | +22% | 10% | -64% | -12% | +55% | +15% |
| UTHR | 2012-07-25 → 2025-02-10 | 12.5 | 5 | 23% | +586% | +121% | 41% | -60% | -8% | +59% | +31% |
| CRM | 2012-05-10 → 2020-12-02 | 8.6 | 10 | 56% | +552% | +41% | 18% | -36% | -18% | +48% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 41%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +20.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -48% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 30% | +1982% | +44% | 12% | -59% | -18% | +45% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 6 | 22% | +1248% | +67% | 20% | -64% | -12% | +55% | +16% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 10 | 58% | +1140% | +196% | 43% | -51% | -14% | +104% | +19% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-10-09 → 2022-01-05 | 7.2 | 6 | 40% | +761% | +101% | 32% | -44% | -19% | +132% | +26% |
| VRTX | 2012-07-02 → 2024-10-28 | 12.3 | 8 | 34% | +757% | +79% | 27% | -49% | -13% | +37% | +20% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 7 | 66% | +687% | +171% | 48% | -31% | -15% | +79% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 41%, median share of time held 57%, median round trips 3, median re-buy price vs the previous exit +40.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 49% | +3031% | +226% | 34% | -63% | -9% | +227% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 69% | +1443% | +422% | 60% | -48% | -14% | +178% | +25% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-06-30 | 12.2 | 4 | 33% | +1303% | +49% | 15% | -64% | -12% | +50% | +28% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 30% | +1218% | +92% | 25% | -58% | -9% | +71% | +173% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 5 | 77% | +1209% | +468% | 68% | -47% | +2% | +122% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| APO | 2013-08-09 → 2025-07-31 | 12.0 | 3 | 29% | +963% | +76% | 24% | -57% | +1% | +56% | +168% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 23% | +946% | +13% | 5% | -50% | -13% | +23% | +154% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 72% | +931% | +259% | 55% | -68% | -20% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 47% | +914% | +364% | 66% | -83% | -7% | +157% | +25% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| BKNG | 2012-02-24 → 2025-10-31 | 13.7 | 5 | 30% | +772% | +114% | 35% | -48% | -13% | +50% | +21% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 35%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +28.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 3 | 36% | +3031% | +200% | 32% | -63% | -12% | +227% | +396% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 52% | +2082% | +25% | 7% | -60% | -44% | +167% | +40% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 55% | +1443% | +338% | 54% | -48% | -14% | +130% | +27% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| URI | 2013-04-11 → 2025-01-31 | 11.8 | 5 | 19% | +1305% | +34% | 11% | -64% | -12% | +55% | +45% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 74% | +1275% | +642% | 76% | -58% | -16% | +176% | +23% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 7 | 70% | +1209% | +272% | 51% | -47% | -8% | +56% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| NOW | 2015-07-29 → 2025-09-30 | 10.2 | 5 | 74% | +1080% | +652% | 82% | -51% | -14% | +609% | +15% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 62% | +986% | +166% | 41% | -51% | -19% | +111% | +16% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 16% | +946% | -15% | -7% | -50% | -13% | +6% | +210% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 47% | +914% | +364% | 66% | -83% | -7% | +157% | +25% |
| APO | 2013-08-09 → 2025-03-06 | 11.6 | 3 | 26% | +882% | +63% | 21% | -57% | +1% | +44% | +168% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| BKNG | 2012-02-24 → 2025-04-30 | 13.2 | 5 | 27% | +773% | +114% | 35% | -48% | -13% | +51% | +21% |
| VEEV | 2015-02-10 → 2021-12-31 | 6.9 | 3 | 82% | +750% | +469% | 81% | -37% | -19% | +413% | +23% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 34; median capture 36%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +127% | 24% | -59% | -18% | +101% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 63% | +1275% | +425% | 63% | -58% | -16% | +140% | +25% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +348% | 58% | -47% | -10% | +85% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 7 | 65% | +1140% | +449% | 68% | -51% | -14% | +474% | +16% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +151% | 39% | -51% | -19% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 65% | +667% | +145% | 44% | -44% | -19% | +151% | +25% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 23% | +645% | +23% | 10% | -57% | +1% | +12% | +168% |
| FIX | 2023-06-15 → 2026-12-31 | 3.5 | 2 | 91% | +616% | +465% | 88% | -53% | +131% | +145% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 36; median capture 36%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +33.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +127% | 24% | -59% | -18% | +101% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 26% | +1518% | +141% | 32% | -38% | +18% | +104% | +571% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 59% | +1275% | +337% | 56% | -58% | -16% | +140% | +25% |
| URI | 2013-04-11 → 2024-12-24 | 11.7 | 5 | 19% | +1248% | +29% | 10% | -64% | -12% | +55% | +45% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +348% | 58% | -47% | -10% | +85% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 44% | +1184% | +140% | 34% | -34% | -13% | +115% | +40% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 6 | 56% | +1178% | +401% | 63% | -48% | -14% | +130% | +25% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 7 | 65% | +1140% | +449% | 68% | -51% | -14% | +474% | +16% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +151% | 39% | -51% | -19% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 6 | 72% | +856% | +243% | 55% | -37% | -21% | +253% | +24% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 56% | +667% | +90% | 31% | -44% | -19% | +95% | +45% |
| APO | 2013-08-09 → 2024-08-08 | 11.0 | 3 | 23% | +645% | +23% | 10% | -57% | +1% | +12% | +168% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 32%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +31.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 34% | +3999% | -17% | -5% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 6 | 58% | +1275% | +422% | 63% | -58% | -16% | +140% | +27% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 23% | +1218% | +94% | 26% | -58% | -9% | +41% | +51% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 55% | +1178% | +146% | 35% | -48% | -14% | +54% | +32% |
| NOW | 2015-07-29 → 2025-07-16 | 10.0 | 9 | 59% | +1140% | +229% | 47% | -51% | -14% | +104% | +19% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| URI | 2013-04-11 → 2024-06-17 | 11.2 | 4 | 19% | +1043% | +58% | 19% | -64% | -12% | +61% | +28% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 37% | +914% | +214% | 49% | -83% | -7% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 64% | +856% | +115% | 34% | -37% | -21% | +50% | +21% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 79% | +816% | +305% | 63% | -48% | +31% | +102% | +51% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 38% | +687% | +13% | 6% | -31% | -15% | +54% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 38% | +668% | +9% | 4% | -31% | -15% | +57% | +19% |
| NFLX | 2014-10-09 → 2021-04-27 | 6.5 | 5 | 56% | +667% | +93% | 32% | -44% | -19% | +98% | +44% |
| MPWR | 2015-11-03 → 2022-01-11 | 6.2 | 3 | 46% | +663% | +77% | 28% | -31% | -1% | +78% | +139% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 27, 2014: 29, 2015: 39, 2016: 30, 2017: 27, 2018: 30, 2019: 34, 2020: 32, 2021: 44, 2022: 40, 2023: 27, 2024: 41, 2025: 47, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2026-05-31 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| CPRT | 2017-01-31 | 2024-10-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2024 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| AVGO | 2015-06-30 | 2026-12-31 | 60 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| TDG | 2012-11-30 | 2025-08-31 | 57 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| REGN | 2012-11-30 | 2023-10-31 | 46 | 2012, 2013, 2014, 2015, 2016, 2023 |
| ADBE | 2017-01-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 40 | 2014, 2015, 2017, 2018, 2021 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| ISRG | 2012-11-30 | 2025-09-30 | 37 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| KLAC | 2020-05-31 | 2023-03-31 | 35 | 2020, 2021, 2022, 2023 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| ODFL | 2012-11-30 | 2023-12-31 | 34 | 2012, 2013, 2014, 2015, 2022, 2023 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| BKNG | 2012-11-30 | 2025-09-30 | 33 | 2012, 2013, 2014, 2015, 2024, 2025 |
| CRWD | 2021-09-30 | 2026-12-31 | 32 | 2021, 2022, 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-04-30 | 32 | 2012, 2013, 2016, 2017, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| MDB | 2020-01-31 | 2022-07-31 | 31 | 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 17, 2014: 21, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 24, 2020: 20, 2021: 31, 2022: 26, 2023: 12, 2024: 26, 2025: 36, 2026: 29. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| MPWR | 2015-11-30 | 2022-10-31 | 42 | 2015, 2016, 2017, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-08-31 | 35 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ADBE | 2018-07-31 | 2021-07-30 | 27 | 2018, 2019, 2020, 2021 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 27 | 2015, 2017, 2018, 2021 |
| ISRG | 2012-11-30 | 2025-09-30 | 25 | 2012, 2013, 2018, 2019, 2024, 2025 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| APO | 2013-11-29 | 2025-01-31 | 25 | 2013, 2014, 2023, 2024, 2025 |
| ILMN | 2014-02-28 | 2019-06-30 | 24 | 2014, 2015, 2019 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| BKNG | 2012-11-30 | 2025-03-31 | 23 | 2012, 2013, 2014, 2015, 2024, 2025 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| KKR | 2021-06-30 | 2025-01-31 | 23 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 14, 2014: 19, 2015: 20, 2016: 16, 2017: 17, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2020-10-30 | 29 | 2017, 2018, 2019, 2020 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 19 | 2013, 2014, 2023, 2024 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-09-30 | 14 | 2023, 2024, 2026 |
| KKR | 2021-10-31 | 2025-01-31 | 13 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 14, 2014: 19, 2015: 20, 2016: 16, 2017: 17, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 35 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2020-10-30 | 29 | 2017, 2018, 2019, 2020 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 27 | 2012, 2013, 2014, 2015, 2016 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 19 | 2013, 2014, 2023, 2024 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-09-30 | 14 | 2023, 2024, 2026 |
| KKR | 2021-10-31 | 2025-01-31 | 13 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 20, 2014: 18, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 18, 2021: 19, 2022: 23, 2023: 24, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 31 | 2015, 2016, 2022, 2023, 2024 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 26 | 2015, 2016, 2017, 2024, 2025 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-01-31 | 25 | 2017, 2018, 2019, 2020, 2021 |
| TEAM | 2018-06-29 | 2020-05-31 | 24 | 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-04-30 | 23 | 2012, 2016, 2017, 2022, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| REGN | 2012-11-30 | 2023-10-31 | 21 | 2012, 2013, 2014, 2015, 2023 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| VRT | 2024-04-30 | 2026-11-30 | 19 | 2024, 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| TDG | 2012-11-30 | 2024-02-29 | 18 | 2012, 2013, 2019, 2020, 2024 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| FTNT | 2015-08-31 | 2022-10-31 | 17 | 2015, 2019, 2022 |
| HEI | 2017-08-31 | 2023-09-29 | 17 | 2017, 2018, 2019, 2023 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| BX | 2013-12-31 | 2022-10-31 | 16 | 2013, 2014, 2022 |
| AMZN | 2016-05-31 | 2018-09-30 | 16 | 2016, 2017, 2018 |
| ZS | 2020-06-30 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| URI | 2013-07-31 | 2024-04-30 | 15 | 2013, 2014, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 14 | 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| NET | 2021-12-31 | 2026-12-31 | 13 | 2021, 2022, 2025, 2026 |
| MPWR | 2016-05-31 | 2022-06-30 | 13 | 2016, 2017, 2020, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 14 | 8 / 6 | 42% | 7.1% | 57% | +12.8% | +11.1% | 6 | 7 | 4 | 1 | 85 |
| 2020-02-19 | 22 | 16 / 6 | 37% | 7.4% | 64% | +21.4% | +23.4% | 8 | 14 | 9 | 6 | 21 |
| 2025-02-19 | 23 | 15 / 8 | 41% | 5.3% | 48% | +20.1% | -1.4% | 12 | 11 | 8 | 7 | 42 |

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
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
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
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% | yes | 2x |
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
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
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
| NVDA | 2016 | 2014-12-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2013-05-31 | +17384% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-03-31 | 2014-03-31 | +3425% |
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
| FIX | 2023 | 2015-08-31 | 2015-08-31 | +7886% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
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
| ORLY | 2015 | 2012-02-29 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 531; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
