# Backtest — Compounder Score v2.3.0 + state machine

_Run 2026-12-31 22:44 UTC · 180 month-ends 2011-12-30 → 2026-11-30 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return; no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Weights (level/durability/profit/ROIC/EQ/balance) | Cadence | Exit | Weights held | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Avg days held | Avg positions |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | +17.8% | -38.3% | 2026-11-20 | 0.95 | 1192 | 38% | +6.9% | -2.6% | 6% | 0% | 89 | 22.5 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | +17.4% | -36.5% | 2026-11-20 | 0.96 | 1192 | 38% | +6.9% | -2.6% | 6% | 0% | 89 | 22.5 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | +17.1% | -35.5% | 2025-04-08 | 0.95 | 1090 | 40% | +7.3% | -2.3% | 6% | 0% | 94 | 21.8 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | +19.4% | -33.9% | 2026-11-20 | 1.04 | 759 | 43% | +10.3% | -2.3% | 9% | 0% | 122 | 19.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | +19.0% | -31.5% | 2026-11-20 | 1.05 | 759 | 43% | +10.3% | -2.3% | 9% | 0% | 122 | 19.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +17.6% | -33.2% | 2025-04-08 | 0.99 | 696 | 43% | +9.3% | -2.6% | 8% | 0% | 123 | 18.4 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | +18.4% | -32.8% | 2026-12-15 | 0.99 | 651 | 45% | +11.5% | -1.9% | 10% | 1% | 142 | 19.7 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | +17.9% | -30.2% | 2026-12-15 | 1.00 | 651 | 45% | +11.5% | -1.9% | 10% | 1% | 142 | 19.7 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +16.7% | -30.8% | 2025-04-04 | 0.96 | 612 | 44% | +10.3% | -2.1% | 9% | 0% | 139 | 18.3 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +18.1% | -36.1% | 2026-12-31 | 0.92 | 527 | 48% | +11.4% | -1.1% | 10% | 1% | 143 | 16.1 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +17.8% | -32.8% | 2026-12-31 | 0.94 | 527 | 48% | +11.4% | -1.1% | 10% | 1% | 143 | 16.1 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +17.2% | -32.8% | 2025-04-21 | 0.92 | 513 | 49% | +10.9% | -0.9% | 10% | 1% | 140 | 15.5 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | +18.9% | -33.1% | 2026-11-20 | 0.99 | 601 | 52% | +17.9% | +0.7% | 14% | 1% | 186 | 23.8 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | +18.4% | -30.0% | 2026-11-20 | 1.01 | 601 | 52% | +17.9% | +0.7% | 14% | 1% | 186 | 23.8 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | +18.3% | -30.3% | 2025-04-08 | 1.00 | 614 | 52% | +16.1% | +0.6% | 13% | 1% | 172 | 22.5 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | +23.3% | -41.2% | 2026-11-25 | 1.05 | 1094 | 37% | +8.7% | -3.0% | 8% | 0% | 83 | 19.3 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | +22.5% | -40.1% | 2026-11-25 | 1.05 | 1094 | 37% | +8.7% | -3.0% | 8% | 0% | 83 | 19.3 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | +22.9% | -34.8% | 2025-04-08 | 1.07 | 954 | 39% | +9.5% | -2.4% | 8% | 0% | 91 | 18.5 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | +24.3% | -36.3% | 2025-04-21 | 1.09 | 716 | 44% | +12.5% | -2.5% | 11% | 0% | 115 | 17.6 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +23.6% | -35.0% | 2025-04-21 | 1.09 | 716 | 44% | +12.5% | -2.5% | 11% | 0% | 115 | 17.6 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.3% | -37.3% | 2025-04-21 | 1.09 | 638 | 45% | +11.5% | -2.4% | 11% | 0% | 117 | 16.0 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | +24.6% | -31.4% | 2026-11-25 | 1.09 | 588 | 47% | +14.8% | -1.6% | 13% | 1% | 137 | 17.2 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +24.0% | -29.9% | 2025-04-08 | 1.10 | 588 | 47% | +14.8% | -1.6% | 13% | 1% | 137 | 17.2 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.7% | -31.6% | 2025-04-08 | 1.06 | 545 | 47% | +12.9% | -1.8% | 12% | 1% | 133 | 15.4 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +22.7% | -35.3% | 2025-04-11 | 1.01 | 526 | 48% | +13.2% | -1.1% | 11% | 1% | 132 | 14.9 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +22.0% | -33.8% | 2025-04-11 | 1.01 | 526 | 48% | +13.2% | -1.1% | 11% | 1% | 132 | 14.9 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +22.3% | -35.3% | 2025-04-11 | 1.02 | 492 | 50% | +13.1% | +0.2% | 12% | 1% | 131 | 13.9 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | +24.0% | -31.9% | 2025-04-08 | 1.06 | 532 | 52% | +20.3% | +0.8% | 15% | 1% | 172 | 19.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | +23.3% | -30.2% | 2025-04-08 | 1.06 | 532 | 52% | +20.3% | +0.8% | 15% | 1% | 172 | 19.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +23.8% | -31.0% | 2025-04-08 | 1.07 | 537 | 53% | +18.6% | +0.9% | 14% | 1% | 159 | 18.2 |
| 30/30/25/5/5/0 | daily | Caution/Exit | drift | +19.5% | -44.6% | 2026-12-14 | 0.94 | 1160 | 36% | +7.3% | -3.2% | 7% | 0% | 83 | 20.6 |
| 30/30/25/5/5/0 | daily | Caution/Exit | monthly EW | +19.0% | -43.4% | 2026-12-14 | 0.94 | 1160 | 36% | +7.3% | -3.2% | 7% | 0% | 83 | 20.6 |
| 30/30/25/5/5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +19.0% | -36.9% | 2025-04-08 | 0.94 | 1027 | 37% | +8.0% | -2.7% | 7% | 0% | 90 | 19.7 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | drift | +21.3% | -37.8% | 2026-11-20 | 1.00 | 742 | 41% | +11.1% | -3.3% | 10% | 0% | 114 | 18.0 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +20.5% | -35.6% | 2026-11-20 | 1.00 | 742 | 41% | +11.1% | -3.3% | 10% | 0% | 114 | 18.0 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +19.9% | -35.2% | 2025-04-21 | 0.98 | 658 | 41% | +10.0% | -3.4% | 10% | 0% | 115 | 16.2 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | drift | +20.8% | -34.5% | 2026-11-20 | 0.98 | 619 | 44% | +13.1% | -2.8% | 12% | 1% | 136 | 18.0 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +20.0% | -32.3% | 2026-11-20 | 0.98 | 619 | 44% | +13.1% | -2.8% | 12% | 1% | 136 | 18.0 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +18.7% | -33.3% | 2025-04-04 | 0.93 | 572 | 44% | +11.6% | -2.9% | 10% | 1% | 132 | 16.1 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +21.5% | -35.8% | 2026-11-23 | 0.98 | 525 | 46% | +12.1% | -1.9% | 11% | 1% | 136 | 15.2 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +21.2% | -33.3% | 2025-04-21 | 0.99 | 525 | 46% | +12.1% | -1.9% | 11% | 1% | 136 | 15.2 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +22.0% | -35.1% | 2025-04-21 | 1.00 | 498 | 48% | +12.0% | -1.0% | 11% | 1% | 134 | 14.3 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | drift | +20.5% | -35.3% | 2026-11-20 | 0.97 | 571 | 51% | +18.6% | +0.4% | 15% | 2% | 176 | 21.4 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | +20.0% | -34.1% | 2026-11-20 | 0.97 | 571 | 51% | +18.6% | +0.4% | 15% | 2% | 176 | 21.4 |
| 30/30/25/5/5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +19.4% | -31.5% | 2025-04-08 | 0.95 | 583 | 51% | +16.7% | +0.5% | 14% | 2% | 162 | 20.2 |
| 30/30/20/10/10/0 | daily | Caution/Exit | drift | +20.4% | -44.1% | 2026-11-20 | 0.99 | 1173 | 38% | +8.0% | -2.8% | 7% | 0% | 85 | 21.2 |
| 30/30/20/10/10/0 | daily | Caution/Exit | monthly EW | +19.9% | -42.5% | 2026-11-20 | 0.99 | 1173 | 38% | +8.0% | -2.8% | 7% | 0% | 85 | 21.2 |
| 30/30/20/10/10/0 | daily | Caution/Exit or TCB L3 | monthly EW | +19.8% | -37.0% | 2025-04-08 | 0.99 | 1044 | 40% | +8.8% | -2.4% | 7% | 0% | 92 | 20.4 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | drift | +21.2% | -39.5% | 2026-11-20 | 1.01 | 744 | 43% | +11.4% | -2.6% | 10% | 0% | 116 | 18.4 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +20.5% | -37.4% | 2026-11-20 | 1.01 | 744 | 43% | +11.4% | -2.6% | 10% | 0% | 116 | 18.4 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +19.7% | -35.2% | 2025-04-21 | 0.98 | 665 | 43% | +10.2% | -2.7% | 9% | 0% | 117 | 16.6 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | drift | +20.5% | -35.7% | 2026-11-20 | 0.98 | 623 | 46% | +13.3% | -1.8% | 11% | 1% | 138 | 18.4 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +19.8% | -33.3% | 2026-11-20 | 0.98 | 623 | 46% | +13.3% | -1.8% | 11% | 1% | 138 | 18.4 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +18.3% | -33.1% | 2025-04-04 | 0.92 | 571 | 46% | +12.1% | -1.9% | 10% | 1% | 135 | 16.5 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +21.2% | -36.4% | 2018-12-24 | 0.98 | 537 | 48% | +12.8% | -1.1% | 11% | 1% | 140 | 16.0 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +20.8% | -35.2% | 2018-12-24 | 0.99 | 537 | 48% | +12.8% | -1.1% | 11% | 1% | 140 | 16.0 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +20.8% | -38.7% | 2019-01-14 | 0.97 | 516 | 49% | +12.5% | -0.6% | 11% | 1% | 137 | 15.1 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | drift | +20.7% | -35.6% | 2026-11-20 | 0.99 | 581 | 52% | +19.5% | +0.7% | 14% | 2% | 178 | 22.0 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | +20.2% | -33.7% | 2026-11-20 | 1.00 | 581 | 52% | +19.5% | +0.7% | 14% | 2% | 178 | 22.0 |
| 30/30/20/10/10/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +19.5% | -31.5% | 2025-04-08 | 0.97 | 595 | 52% | +17.9% | +0.9% | 14% | 1% | 164 | 20.8 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | drift | +20.8% | -46.0% | 2026-11-23 | 0.97 | 1144 | 36% | +7.6% | -3.0% | 7% | 0% | 82 | 20.0 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | monthly EW | +20.3% | -44.6% | 2026-11-23 | 0.97 | 1144 | 36% | +7.6% | -3.0% | 7% | 0% | 82 | 20.0 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +20.1% | -37.5% | 2026-11-23 | 0.97 | 1010 | 38% | +8.3% | -2.7% | 7% | 0% | 89 | 19.2 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | drift | +21.8% | -39.7% | 2026-11-20 | 1.01 | 735 | 42% | +11.7% | -2.9% | 11% | 0% | 113 | 17.8 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +21.0% | -37.6% | 2026-11-20 | 1.00 | 735 | 42% | +11.7% | -2.9% | 11% | 0% | 113 | 17.8 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +20.4% | -35.2% | 2025-04-21 | 0.98 | 653 | 42% | +10.1% | -3.0% | 10% | 0% | 115 | 15.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | drift | +22.1% | -33.9% | 2026-11-25 | 1.01 | 606 | 46% | +14.4% | -2.4% | 13% | 1% | 138 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +21.3% | -31.5% | 2026-11-25 | 1.01 | 606 | 46% | +14.4% | -2.4% | 13% | 1% | 138 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +19.7% | -32.4% | 2025-04-04 | 0.95 | 563 | 45% | +12.1% | -2.9% | 11% | 0% | 133 | 15.9 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +22.7% | -39.2% | 2026-11-23 | 1.01 | 527 | 46% | +12.7% | -1.8% | 11% | 1% | 136 | 15.3 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +22.3% | -36.3% | 2026-11-23 | 1.02 | 527 | 46% | +12.7% | -1.8% | 11% | 1% | 136 | 15.3 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +22.4% | -35.4% | 2026-12-21 | 1.01 | 500 | 48% | +12.0% | -0.8% | 11% | 1% | 133 | 14.2 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | drift | +21.0% | -35.2% | 2026-11-20 | 0.97 | 560 | 51% | +19.5% | +0.7% | 14% | 2% | 176 | 21.0 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | +20.4% | -33.0% | 2026-11-20 | 0.97 | 560 | 51% | +19.5% | +0.7% | 14% | 2% | 176 | 21.0 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +20.3% | -32.2% | 2025-04-08 | 0.96 | 569 | 51% | +17.6% | +0.7% | 13% | 1% | 161 | 19.5 |
| 22/35/24/6/7/6 | daily | Caution/Exit | drift | +19.8% | -42.7% | 2026-11-20 | 0.97 | 1169 | 37% | +7.4% | -3.0% | 7% | 0% | 84 | 21.0 |
| 22/35/24/6/7/6 | daily | Caution/Exit | monthly EW | +19.3% | -41.1% | 2026-11-20 | 0.97 | 1169 | 37% | +7.4% | -3.0% | 7% | 0% | 84 | 21.0 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | monthly EW | +19.2% | -36.3% | 2025-04-08 | 0.96 | 1042 | 38% | +8.0% | -2.5% | 7% | 0% | 91 | 20.3 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | drift | +21.1% | -38.0% | 2026-11-20 | 1.01 | 739 | 42% | +10.9% | -3.0% | 10% | 0% | 114 | 18.0 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | monthly EW | +20.2% | -35.8% | 2026-11-20 | 1.01 | 739 | 42% | +10.9% | -3.0% | 10% | 0% | 114 | 18.0 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +19.5% | -34.7% | 2025-04-21 | 0.98 | 657 | 42% | +9.6% | -3.3% | 9% | 0% | 116 | 16.3 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | drift | +20.2% | -34.9% | 2026-11-20 | 0.97 | 616 | 45% | +12.6% | -2.5% | 11% | 1% | 137 | 18.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | +19.3% | -32.6% | 2026-11-20 | 0.97 | 616 | 45% | +12.6% | -2.5% | 11% | 1% | 137 | 18.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +18.2% | -32.7% | 2025-04-04 | 0.92 | 565 | 45% | +11.3% | -2.9% | 10% | 1% | 134 | 16.2 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +20.3% | -36.6% | 2018-12-24 | 0.95 | 536 | 47% | +11.9% | -1.8% | 11% | 1% | 140 | 16.0 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +19.9% | -35.2% | 2018-12-24 | 0.96 | 536 | 47% | +11.9% | -1.8% | 11% | 1% | 140 | 16.0 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +19.6% | -38.7% | 2019-01-14 | 0.93 | 517 | 47% | +11.5% | -1.3% | 10% | 1% | 137 | 15.1 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | drift | +20.4% | -33.4% | 2026-11-20 | 0.97 | 581 | 50% | +18.0% | -0.4% | 14% | 1% | 175 | 21.7 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | +19.8% | -31.6% | 2026-11-20 | 0.98 | 581 | 50% | +18.0% | -0.4% | 14% | 1% | 175 | 21.7 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | monthly EW | +19.0% | -30.8% | 2025-04-08 | 0.94 | 591 | 50% | +16.2% | +0.2% | 13% | 1% | 162 | 20.4 |
| S&P 500 | | | | +9.8% | -33.9% | 2020-03-23 | 0.70 | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.9% | +11.9% | +7.3% | +10.1% | +9.2% | +6.5% | +13.4% |
| 2013 | +57.5% | +58.3% | +61.4% | +60.5% | +55.8% | +58.8% | +29.6% |
| 2014 | +22.9% | +20.5% | +18.2% | +21.7% | +17.1% | +25.8% | +11.4% |
| 2015 | +7.6% | +12.7% | +5.1% | +7.1% | +6.0% | +9.2% | -0.7% |
| 2016 | +5.9% | +7.1% | -0.6% | +0.8% | +4.5% | +0.4% | +9.5% |
| 2017 | +50.7% | +59.8% | +56.3% | +60.3% | +60.0% | +59.8% | +19.4% |
| 2018 | +9.6% | +26.3% | +18.8% | +18.9% | +18.5% | +18.9% | -6.2% |
| 2019 | +42.0% | +56.5% | +45.8% | +41.0% | +46.0% | +38.9% | +28.9% |
| 2020 | +38.0% | +92.8% | +73.3% | +71.8% | +86.6% | +69.4% | +16.3% |
| 2021 | +38.0% | +29.5% | +33.9% | +33.1% | +37.4% | +32.7% | +26.9% |
| 2022 | -15.1% | -16.5% | -15.5% | -16.2% | -15.7% | -15.8% | -19.4% |
| 2023 | +31.6% | +35.8% | +36.3% | +33.6% | +36.1% | +31.3% | +24.2% |
| 2024 | +48.8% | +54.2% | +59.1% | +47.3% | +61.5% | +47.4% | +23.3% |
| 2025 | +17.2% | +22.0% | +15.9% | +19.0% | +18.8% | +9.2% | +16.4% |
| 2026 | +4.5% | +25.9% | +4.9% | +2.4% | +6.1% | +8.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.4% | +4.6% | +0.9% | +3.7% | -3.6% | +2.5% | +13.4% |
| 2013 | +50.7% | +68.8% | +56.6% | +57.0% | +57.4% | +55.2% | +29.6% |
| 2014 | +24.8% | +22.6% | +22.0% | +25.0% | +21.2% | +24.7% | +11.4% |
| 2015 | +5.0% | +11.2% | +9.3% | +6.6% | +9.3% | +7.8% | -0.7% |
| 2016 | +6.7% | +1.7% | +6.0% | -0.4% | +1.8% | +3.7% | +9.5% |
| 2017 | +48.9% | +58.1% | +57.3% | +61.8% | +57.2% | +58.6% | +19.4% |
| 2018 | +5.7% | +18.2% | +12.9% | +10.9% | +15.4% | +8.3% | -6.2% |
| 2019 | +39.1% | +50.0% | +39.6% | +41.1% | +38.6% | +39.2% | +28.9% |
| 2020 | +44.3% | +84.0% | +73.2% | +70.2% | +73.9% | +71.7% | +16.3% |
| 2021 | +33.2% | +31.2% | +31.1% | +29.5% | +32.2% | +28.9% | +26.9% |
| 2022 | -14.0% | -16.2% | -16.1% | -16.0% | -16.2% | -15.6% | -19.4% |
| 2023 | +34.1% | +50.6% | +36.9% | +39.4% | +39.0% | +34.1% | +24.2% |
| 2024 | +41.5% | +50.4% | +55.3% | +57.5% | +61.5% | +46.9% | +23.3% |
| 2025 | +21.3% | +21.9% | +16.0% | +17.6% | +15.3% | +16.7% | +16.4% |
| 2026 | +23.9% | +29.5% | +15.2% | +17.9% | +24.6% | +26.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.8% | +12.3% | +6.8% | +9.5% | +8.5% | +6.4% | +13.4% |
| 2013 | +57.5% | +58.2% | +61.7% | +60.6% | +56.2% | +59.1% | +29.6% |
| 2014 | +27.1% | +26.8% | +22.8% | +25.5% | +22.8% | +30.5% | +11.4% |
| 2015 | +6.9% | +11.6% | +4.6% | +6.3% | +5.7% | +8.6% | -0.7% |
| 2016 | +5.6% | +6.8% | -0.8% | +1.1% | +4.3% | +0.3% | +9.5% |
| 2017 | +51.3% | +61.0% | +57.4% | +60.9% | +61.4% | +60.8% | +19.4% |
| 2018 | +8.6% | +28.5% | +18.8% | +19.1% | +19.1% | +19.4% | -6.2% |
| 2019 | +42.6% | +55.6% | +44.6% | +40.1% | +43.9% | +37.8% | +28.9% |
| 2020 | +42.3% | +100.8% | +79.1% | +77.8% | +94.0% | +75.7% | +16.3% |
| 2021 | +38.0% | +32.7% | +35.0% | +33.4% | +38.9% | +32.9% | +26.9% |
| 2022 | -15.4% | -16.9% | -15.9% | -16.6% | -16.2% | -16.2% | -19.4% |
| 2023 | +31.7% | +38.3% | +36.4% | +33.7% | +36.2% | +31.3% | +24.2% |
| 2024 | +51.5% | +51.8% | +63.7% | +52.2% | +66.2% | +52.3% | +23.3% |
| 2025 | +18.0% | +22.5% | +16.8% | +20.5% | +19.3% | +11.1% | +16.4% |
| 2026 | +3.7% | +21.6% | +6.3% | +3.8% | +6.7% | +10.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 252 trading days, exit on Caution/Exit, breaker on):

| Weights | Cadence | Weights held | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-21 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | drift | +35.7% | +63.1% | +9.2% | +74.1% |  | +45.6% |
| 20/15/15/10/15/10 | daily | monthly EW | +36.0% | +61.1% | +10.1% | +71.6% |  | +44.7% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | +33.6% | +69.1% | +8.7% | +56.8% |  | +42.1% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | +33.6% | +65.4% | +9.0% | +55.8% |  | +41.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | +35.3% | +67.9% | +10.3% | +55.0% |  | +42.2% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | +35.1% | +63.6% | +10.0% | +54.1% |  | +40.7% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | +24.3% | +69.0% | +9.9% | +78.1% |  | +45.3% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | +24.7% | +64.4% | +10.6% | +76.3% |  | +44.0% |
| 20/15/15/10/15/10 | month-end | drift | +34.1% | +75.9% | +12.8% | +69.0% |  | +48.0% |
| 20/15/15/10/15/10 | month-end | monthly EW | +33.7% | +73.2% | +13.1% | +65.8% |  | +46.5% |
| 50/50/0/0/0/0 | daily | drift | +37.5% | +132.0% | +10.9% | +76.4% |  | +64.2% |
| 50/50/0/0/0/0 | daily | monthly EW | +37.7% | +129.5% | +11.9% | +75.2% |  | +63.6% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | +39.2% | +139.0% | +13.1% | +58.5% |  | +62.4% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | +38.7% | +131.1% | +12.3% | +57.5% |  | +59.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | +38.0% | +143.7% | +11.8% | +62.4% |  | +64.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | +37.7% | +134.2% | +10.6% | +61.6% |  | +61.0% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | +37.2% | +141.3% | +10.2% | +39.1% |  | +57.0% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +36.9% | +136.4% | +9.7% | +38.6% |  | +55.4% |
| 50/50/0/0/0/0 | month-end | drift | +34.2% | +136.0% | +15.0% | +66.0% |  | +62.8% |
| 50/50/0/0/0/0 | month-end | monthly EW | +34.5% | +126.2% | +15.9% | +65.3% |  | +60.5% |
| 30/30/25/5/5/0 | daily | drift | +29.0% | +113.0% | +12.8% | +74.1% |  | +57.2% |
| 30/30/25/5/5/0 | daily | monthly EW | +29.9% | +108.0% | +14.3% | +72.5% |  | +56.2% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | drift | +29.7% | +113.7% | +15.5% | +50.7% |  | +52.4% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | monthly EW | +30.1% | +107.2% | +15.9% | +49.4% |  | +50.6% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | drift | +35.7% | +116.2% | +16.8% | +50.3% |  | +54.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | +36.3% | +108.4% | +16.7% | +48.9% |  | +52.6% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | drift | +23.7% | +116.2% | +16.2% | +76.2% |  | +58.1% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +24.5% | +111.4% | +16.9% | +75.2% |  | +57.0% |
| 30/30/25/5/5/0 | month-end | drift | +32.7% | +116.5% | +14.5% | +56.4% |  | +55.0% |
| 30/30/25/5/5/0 | month-end | monthly EW | +32.6% | +110.4% | +15.1% | +54.7% |  | +53.2% |
| 30/30/20/10/10/0 | daily | drift | +31.6% | +116.8% | +11.5% | +88.0% |  | +62.0% |
| 30/30/20/10/10/0 | daily | monthly EW | +32.6% | +112.7% | +12.6% | +84.7% |  | +60.6% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | drift | +32.0% | +115.6% | +11.9% | +56.3% |  | +54.0% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | monthly EW | +32.4% | +108.0% | +12.0% | +55.5% |  | +52.0% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | drift | +33.8% | +115.8% | +13.9% | +55.5% |  | +54.8% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | +34.1% | +107.8% | +13.8% | +54.9% |  | +52.6% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | drift | +25.0% | +123.8% | +14.0% | +90.8% |  | +63.4% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +25.7% | +116.8% | +14.7% | +88.0% |  | +61.3% |
| 30/30/20/10/10/0 | month-end | drift | +34.5% | +118.6% | +15.9% | +65.8% |  | +58.7% |
| 30/30/20/10/10/0 | month-end | monthly EW | +34.3% | +109.0% | +16.7% | +62.3% |  | +55.6% |
| 35/35/25/2.5/2.5/0 | daily | drift | +27.4% | +124.8% | +12.7% | +78.8% |  | +60.9% |
| 35/35/25/2.5/2.5/0 | daily | monthly EW | +28.3% | +120.9% | +14.4% | +77.6% |  | +60.3% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | drift | +28.0% | +135.1% | +15.4% | +55.5% |  | +58.5% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | monthly EW | +28.8% | +126.0% | +15.7% | +54.1% |  | +56.1% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | drift | +31.4% | +141.3% | +16.8% | +55.6% |  | +61.3% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | +32.6% | +130.4% | +16.6% | +54.5% |  | +58.5% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | drift | +30.5% | +132.6% | +13.0% | +82.3% |  | +64.6% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +31.7% | +126.4% | +13.7% | +81.5% |  | +63.3% |
| 35/35/25/2.5/2.5/0 | month-end | drift | +29.0% | +124.7% | +14.8% | +57.2% |  | +56.4% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | +28.9% | +115.1% | +15.8% | +55.6% |  | +53.9% |
| 22/35/24/6/7/6 | daily | drift | +31.2% | +105.4% | +8.6% | +79.6% |  | +56.2% |
| 22/35/24/6/7/6 | daily | monthly EW | +32.0% | +100.8% | +9.8% | +76.1% |  | +54.7% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | drift | +32.7% | +112.2% | +10.2% | +45.4% |  | +50.1% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | monthly EW | +32.8% | +104.6% | +10.3% | +44.0% |  | +47.9% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | drift | +33.8% | +112.3% | +12.7% | +43.7% |  | +50.6% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | +34.3% | +104.2% | +12.5% | +42.0% |  | +48.2% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | drift | +21.0% | +113.9% | +11.1% | +81.5% |  | +56.9% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | monthly EW | +21.5% | +108.7% | +12.0% | +78.8% |  | +55.3% |
| 22/35/24/6/7/6 | month-end | drift | +33.8% | +111.7% | +12.1% | +63.6% |  | +55.3% |
| 22/35/24/6/7/6 | month-end | monthly EW | +33.6% | +105.3% | +12.2% | +59.7% |  | +52.7% |
| S&P 500 | | | +26.2% | +65.0% | +13.1% | +40.0% |  | +36.1% |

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
