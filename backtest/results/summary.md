# Backtest — Compounder Score v2.3.0 + state machine

_Run 2026-12-31 22:34 UTC · 180 month-ends 2011-12-30 → 2026-11-30 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5933 | +0.7% | +2.4% | +5.2% | +11.3% | 56% | +24.6% | +2.8% |
| 2 | 6105 | +0.4% | +1.1% | +2.1% | +5.0% | 54% | +18.3% | -3.5% |
| 3 | 6194 | +0.4% | +0.9% | +1.9% | +4.7% | 53% | +18.0% | -3.8% |
| 4 | 6189 | +0.5% | +1.5% | +3.0% | +6.6% | 56% | +20.0% | -1.9% |
| 5 | 6179 | +0.6% | +1.6% | +3.1% | +6.4% | 55% | +19.8% | -2.1% |
| 6 | 6088 | +0.7% | +2.0% | +4.2% | +9.0% | 58% | +22.2% | +0.4% |
| 7 | 6124 | +0.6% | +2.0% | +4.1% | +9.0% | 58% | +22.3% | +0.5% |
| 8 | 6106 | +0.8% | +2.6% | +5.1% | +9.4% | 55% | +22.7% | +0.9% |
| 9 | 6006 | +0.8% | +1.9% | +4.5% | +9.9% | 58% | +23.3% | +1.4% |
| 10 | 5814 | +1.1% | +3.4% | +6.9% | +14.3% | 59% | +27.6% | +5.8% |

Top decile minus bottom decile, 12M excess return: **+3.0 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 56549 | 14.9% | 3.5% | 4.1% |
| Score decile 10 | 5397 | 23.1% | 5.8% | 6.7% |
| Score decile 1 | 5536 | 17.4% | 5.2% | 4.8% |
| Score top quintile ∩ buy state | 4591 | 19.7% | 4.8% | 5.9% |
| Score top decile ∩ buy state | 2359 | 21.4% | 5.8% | 7.1% |
| Financials lane top decile ∩ buy state | 283 | 10.2% | 1.4% | 3.5% |
| Current gates proxy | 7109 | 18.2% | 5.5% | 8.5% |
| Inflection (buy state + accelerating growth) | 7968 | 16.9% | 4.5% | 4.8% |
| Score top quintile ∩ buy state OR Inflection | 9897 | 16.8% | 4.2% | 4.8% |
| Buy state, any score (all tickers) | 75283 | 15.9% | 4.5% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.9% / 64% (n=2825)
- 2020–22: +3.7% / 50% (n=1220)
- 2023–26: +18.2% / 58% (n=1352)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 94522 | +0.5% / +0.0% | 50% | +1.2% / +0.0% | 50% | +7.0% / +0.3% | 50% | +0.0% | -0.0% |
| Caution | 49963 | +0.4% / +0.0% | 50% | +1.1% / +0.0% | 50% | +5.3% / +0.2% | 50% | -0.1% | -1.3% |
| Ignition | 56 | +3.1% / +1.1% | 59% | +8.3% / +1.5% | 55% | +21.6% / +2.7% | 53% | +2.4% | +15.0% |
| Pullback-buy | 800 | +0.5% / -1.2% | 45% | +3.1% / +0.1% | 50% | +13.6% / +1.9% | 53% | +0.1% | +6.8% |
| Breakout | 10870 | +0.7% / +0.0% | 50% | +2.0% / +0.3% | 51% | +9.2% / +2.1% | 53% | +0.1% | +3.2% |
| Confirmed trend | 69403 | +0.7% / +0.1% | 51% | +2.1% / +0.4% | 51% | +8.7% / +2.1% | 53% | +0.2% | +2.4% |
| Base | 73518 | +0.3% / -0.0% | 50% | +1.0% / +0.1% | 50% | +4.3% / +0.5% | 51% | -0.2% | -1.8% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2900 | +1.1% | +3.3% | +14.2% | 60% |
| Caution | 1826 | +0.8% | +2.7% | +12.3% | 59% |
| Breakout | 604 | +0.7% | +0.7% | +10.7% | 54% |
| Confirmed trend | 4207 | +0.8% | +2.6% | +12.0% | 58% |
| Base | 2288 | +0.9% | +2.2% | +9.7% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-10-30 (179 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.1% | +27.6% | 0.72 | -24.4% | 45% | 2 |
| Financials lane: top quintile ∩ Buy state | +15.1% | +22.2% | 0.74 | -37.1% | 56% | 3 |
| Score top decile | +26.4% | +19.7% | 1.30 | -31.6% | 68% | 32 |
| Score top quintile ∩ Buy state | +23.5% | +19.6% | 1.18 | -30.0% | 65% | 27 |
| Score top decile ∩ Buy state | +25.0% | +20.7% | 1.19 | -27.4% | 65% | 14 |
| Score top decile ∩ Confirmed trend | +26.5% | +21.8% | 1.20 | -25.8% | 66% | 12 |
| Buy state only (all tickers) | +21.3% | +12.5% | 1.61 | -20.4% | 76% | 451 |
| Inflection (buy state + accelerating growth) | +23.4% | +17.5% | 1.29 | -26.3% | 64% | 47 |
| Score top quintile ∩ Buy state OR Inflection | +22.6% | +17.0% | 1.29 | -25.7% | 63% | 58 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.8% | +19.7% | 1.40 | -22.6% | 68% | 44 |
| 12-1 momentum top decile (all) | +30.7% | +17.9% | 1.60 | -24.0% | 74% | 166 |
| Scored universe (equal weight) | +21.2% | +15.6% | 1.32 | -24.6% | 68% | 337 |
| All tickers (equal weight) | +18.9% | +12.5% | 1.46 | -23.6% | 74% | 1661 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.0% | +20.5% | 1.16 | -24.8% | 61% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.0% | +21.5% | 1.15 | -27.7% | 63% | 12 |
| Score top decile + NDX storm-warning regime | +25.4% | +18.5% | 1.33 | -19.8% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.8% | +17.0% | 1.31 | -21.3% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.5% | +14.1% | 1.40 | -18.5% | 65% | 337 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.5% | +20.5% | 1.18 | -23.3% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.5% | +21.5% | 1.17 | -24.3% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +26.1% | +18.6% | 1.35 | -19.4% | 64% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.9% | +17.1% | 1.30 | -21.6% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.6% | +14.4% | 1.39 | -23.0% | 65% | 337 |
| S&P 500 | +12.6% | +13.9% | 0.92 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.4% | +12.6% | 1.00 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +11.1% | +13.6% | 0.84 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2511** across 1178 tickers (535 episodes in names with fundamentals). Median gain 184%, median length 496 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2511 | 92% | **78%** | 50% | 50% |
| Technical buy state (any) | with fundamentals | 535 | 93% | **76%** | 44% | 45% |
| Score top quintile | with fundamentals | 535 | 53% | **42%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 535 | 46% | **31%** | 18% | 35% |
| Current gates proxy | with fundamentals | 535 | 52% | **35%** | 25% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 535 | 80% | **58%** | 31% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 535 | 83% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2422): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 4%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 28 | 32% | 64% | 64% | 86% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 9 | 44% | 56% | 78% | 100% |
| 2015 | 6 | 67% | 100% | 100% | 100% |
| 2016 | 29 | 48% | 79% | 83% | 86% |
| 2017 | 21 | 57% | 76% | 90% | 90% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 30 | 50% | 77% | 83% | 93% |
| 2020 | 167 | 14% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 45 | 38% | 71% | 73% | 82% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
| 2025 | 65 | 17% | 48% | 51% | 78% |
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

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book and then drifts (buy and hold, no rebalancing); the NDX storm-warning exposure known at the previous close scales each day's return; no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Weights (level/durability/profit/ROIC/EQ/balance) | Cadence | Exit | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Avg days held | Avg positions |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | +17.8% | -38.3% | 2026-11-20 | 0.95 | 1192 | 38% | +6.9% | -2.6% | 6% | 0% | 89 | 22.5 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | +17.3% | -37.4% | 2025-04-08 | 0.93 | 1090 | 40% | +7.3% | -2.3% | 6% | 0% | 94 | 21.8 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | +19.4% | -33.9% | 2026-11-20 | 1.04 | 759 | 43% | +10.3% | -2.3% | 9% | 0% | 122 | 19.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +17.6% | -35.0% | 2025-04-08 | 0.98 | 696 | 43% | +9.3% | -2.6% | 8% | 0% | 123 | 18.4 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | +18.4% | -32.8% | 2026-12-15 | 0.99 | 651 | 45% | +11.5% | -1.9% | 10% | 1% | 142 | 19.7 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +16.8% | -32.9% | 2025-04-04 | 0.94 | 612 | 44% | +10.3% | -2.1% | 9% | 0% | 139 | 18.3 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +18.1% | -36.1% | 2026-12-31 | 0.92 | 527 | 48% | +11.4% | -1.1% | 10% | 1% | 143 | 16.1 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +17.5% | -34.9% | 2025-04-21 | 0.91 | 513 | 49% | +10.9% | -0.9% | 10% | 1% | 140 | 15.5 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | +18.9% | -33.1% | 2026-11-20 | 0.99 | 601 | 52% | +17.9% | +0.7% | 14% | 1% | 186 | 23.8 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | +18.6% | -33.4% | 2025-04-08 | 0.98 | 614 | 52% | +16.1% | +0.6% | 13% | 1% | 172 | 22.5 |
| 50/50/0/0/0/0 | daily | Caution/Exit | +23.3% | -41.2% | 2026-11-25 | 1.05 | 1094 | 37% | +8.7% | -3.0% | 8% | 0% | 83 | 19.3 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | +23.4% | -35.9% | 2025-04-08 | 1.07 | 954 | 39% | +9.5% | -2.4% | 8% | 0% | 91 | 18.5 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | +24.3% | -36.3% | 2025-04-21 | 1.09 | 716 | 44% | +12.5% | -2.5% | 11% | 0% | 115 | 17.6 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +23.2% | -38.6% | 2025-04-21 | 1.07 | 638 | 45% | +11.5% | -2.4% | 11% | 0% | 117 | 16.0 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | +24.6% | -31.4% | 2026-11-25 | 1.09 | 588 | 47% | +14.8% | -1.6% | 13% | 1% | 137 | 17.2 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +22.7% | -32.9% | 2025-04-08 | 1.04 | 545 | 47% | +12.9% | -1.8% | 12% | 1% | 133 | 15.4 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +22.7% | -35.3% | 2025-04-11 | 1.01 | 526 | 48% | +13.2% | -1.1% | 11% | 1% | 132 | 14.9 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +22.8% | -36.6% | 2025-04-11 | 1.01 | 492 | 50% | +13.1% | +0.2% | 12% | 1% | 131 | 13.9 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | +24.0% | -31.9% | 2025-04-08 | 1.06 | 532 | 52% | +20.3% | +0.8% | 15% | 1% | 172 | 19.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | +24.4% | -32.9% | 2025-04-08 | 1.07 | 537 | 53% | +18.6% | +0.9% | 14% | 1% | 159 | 18.2 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | +20.8% | -46.0% | 2026-11-23 | 0.97 | 1144 | 36% | +7.6% | -3.0% | 7% | 0% | 82 | 20.0 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | +20.5% | -39.3% | 2026-11-23 | 0.96 | 1010 | 38% | +8.3% | -2.7% | 7% | 0% | 89 | 19.2 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | +21.8% | -39.7% | 2026-11-20 | 1.01 | 735 | 42% | +11.7% | -2.9% | 11% | 0% | 113 | 17.8 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +20.4% | -36.6% | 2025-04-21 | 0.97 | 653 | 42% | +10.1% | -3.0% | 10% | 0% | 115 | 15.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | +22.1% | -33.9% | 2026-11-25 | 1.01 | 606 | 46% | +14.4% | -2.4% | 13% | 1% | 138 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +19.9% | -35.1% | 2025-04-08 | 0.94 | 563 | 45% | +12.1% | -2.9% | 11% | 0% | 133 | 15.9 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +22.7% | -39.2% | 2026-11-23 | 1.01 | 527 | 46% | +12.7% | -1.8% | 11% | 1% | 136 | 15.3 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +22.6% | -37.9% | 2026-12-21 | 1.00 | 500 | 48% | +12.0% | -0.8% | 11% | 1% | 133 | 14.2 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | +21.0% | -35.2% | 2026-11-20 | 0.97 | 560 | 51% | +19.5% | +0.7% | 14% | 2% | 176 | 21.0 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | +20.7% | -35.1% | 2025-04-08 | 0.96 | 569 | 51% | +17.6% | +0.7% | 13% | 1% | 161 | 19.5 |
| 22/35/24/6/7/6 | daily | Caution/Exit | +19.8% | -42.7% | 2026-11-20 | 0.97 | 1169 | 37% | +7.4% | -3.0% | 7% | 0% | 84 | 21.0 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | +19.6% | -38.0% | 2025-04-08 | 0.95 | 1042 | 38% | +8.0% | -2.5% | 7% | 0% | 91 | 20.3 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | +21.1% | -38.0% | 2026-11-20 | 1.01 | 739 | 42% | +10.9% | -3.0% | 10% | 0% | 114 | 18.0 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +19.7% | -35.9% | 2025-04-21 | 0.97 | 657 | 42% | +9.6% | -3.3% | 9% | 0% | 116 | 16.3 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | +20.2% | -34.9% | 2026-11-20 | 0.97 | 616 | 45% | +12.6% | -2.5% | 11% | 1% | 137 | 18.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +18.7% | -35.5% | 2025-04-08 | 0.92 | 565 | 45% | +11.3% | -2.9% | 10% | 1% | 134 | 16.2 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +20.3% | -36.6% | 2018-12-24 | 0.95 | 536 | 47% | +11.9% | -1.8% | 11% | 1% | 140 | 16.0 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +20.0% | -39.4% | 2019-01-14 | 0.93 | 517 | 47% | +11.5% | -1.3% | 10% | 1% | 137 | 15.1 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | +20.4% | -33.4% | 2026-11-20 | 0.97 | 581 | 50% | +18.0% | -0.4% | 14% | 1% | 175 | 21.7 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | +19.5% | -33.6% | 2025-04-08 | 0.94 | 591 | 50% | +16.2% | +0.2% | 13% | 1% | 162 | 20.4 |
| S&P 500 | | | +9.8% | -33.9% | 2020-03-23 | 0.70 | | | | | | | | |

**Calendar years (daily cadence, exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +3.2% | +13.3% | +4.1% | +0.5% | +13.4% |
| 2013 | +53.6% | +73.2% | +57.2% | +56.1% | +29.6% |
| 2014 | +22.1% | +22.4% | +20.9% | +26.1% | +11.4% |
| 2015 | +11.7% | +13.7% | +11.4% | +14.5% | -0.7% |
| 2016 | +7.6% | +1.2% | +3.3% | +4.9% | +9.5% |
| 2017 | +51.7% | +60.0% | +60.4% | +62.2% | +19.4% |
| 2018 | +0.5% | +29.1% | +20.1% | +13.7% | -6.2% |
| 2019 | +43.3% | +50.9% | +39.1% | +37.6% | +28.9% |
| 2020 | +44.0% | +101.8% | +93.8% | +82.3% | +16.3% |
| 2021 | +32.6% | +31.8% | +33.7% | +32.6% | +26.9% |
| 2022 | -13.7% | -16.7% | -15.8% | -15.5% | -19.4% |
| 2023 | +25.7% | +36.2% | +33.3% | +27.5% | +24.2% |
| 2024 | +48.1% | +45.4% | +62.2% | +43.5% | +23.3% |
| 2025 | +19.1% | +19.9% | +21.3% | +23.7% | +16.4% |
| 2026 | +13.3% | +8.2% | -4.0% | +4.2% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 252 trading days, daily cadence, exit on Caution/Exit, breaker on):

| Weights | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-21 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | +35.7% | +63.1% | +9.2% | +74.1% |  | +45.6% |
| 50/50/0/0/0/0 | +37.5% | +132.0% | +10.9% | +76.4% |  | +64.2% |
| 35/35/25/2.5/2.5/0 | +27.4% | +124.8% | +12.7% | +78.8% |  | +60.9% |
| 22/35/24/6/7/6 | +31.2% | +105.4% | +8.6% | +79.6% |  | +56.2% |
| S&P 500 | +26.2% | +65.0% | +13.1% | +40.0% |  | +36.1% |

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
| 2330.TW | 2020 | 2012-09-30 | 2012-09-30 | +4049% |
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

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 2006-12-31; median earnings rows: 80
- Tickers with usable quarters: 531; median quarters per ticker: 80; earliest usable quarter overall: 1986-12-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
