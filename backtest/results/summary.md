# Backtest — Compounder Score v2.3.0 + state machine

_Run 2026-12-31 22:58 UTC · 180 month-ends 2011-12-30 → 2026-11-30 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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

| Weights (level/durability/profit/ROIC/EQ/balance) | Cadence | Exit | Weights held | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | +22.5% | -36.1% | 2026-11-20 | 1.06 | 1185 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | +21.9% | -35.0% | 2026-11-20 | 1.06 | 1185 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | +21.4% | -35.5% | 2025-04-08 | 1.05 | 1083 | 40% | +7.2% | -2.2% | 6% | 0% | 75 / 109 | 21.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | +24.8% | -32.7% | 2025-04-21 | 1.16 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | +24.1% | -30.8% | 2025-04-21 | 1.17 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.2% | -33.4% | 2025-04-21 | 1.11 | 661 | 44% | +9.4% | -2.7% | 8% | 0% | 104 / 150 | 18.3 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | +24.1% | -31.5% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | +23.1% | -28.9% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +21.5% | -31.0% | 2025-04-04 | 1.09 | 568 | 46% | +11.3% | -1.8% | 11% | 0% | 122 / 174 | 18.2 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +23.0% | -34.7% | 2026-11-20 | 1.03 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +22.6% | -31.6% | 2026-11-20 | 1.05 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +22.0% | -32.2% | 2025-04-21 | 1.04 | 503 | 48% | +11.1% | -1.0% | 10% | 1% | 123 / 169 | 15.6 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | +23.7% | -33.4% | 2026-11-20 | 1.10 | 593 | 52% | +17.8% | +0.9% | 14% | 2% | 153 / 217 | 23.5 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | +23.1% | -30.5% | 2026-11-20 | 1.12 | 593 | 52% | +17.8% | +0.9% | 14% | 2% | 153 / 217 | 23.5 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | +22.8% | -30.3% | 2025-04-08 | 1.10 | 607 | 51% | +16.0% | +0.5% | 13% | 1% | 152 / 200 | 22.2 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | +29.1% | -41.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | +28.2% | -40.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | +28.4% | -34.8% | 2025-04-08 | 1.16 | 954 | 39% | +9.3% | -2.4% | 8% | 0% | 70 / 105 | 18.4 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | +30.6% | -36.1% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +29.7% | -35.0% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +28.5% | -36.9% | 2025-04-21 | 1.18 | 594 | 45% | +12.1% | -2.2% | 11% | 0% | 104 / 146 | 15.8 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | +31.7% | -31.5% | 2025-04-08 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +30.9% | -30.5% | 2025-04-08 | 1.23 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +28.7% | -31.9% | 2025-04-08 | 1.18 | 507 | 48% | +13.9% | -1.0% | 13% | 1% | 122 / 166 | 15.4 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +28.1% | -34.8% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +27.2% | -33.5% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +27.8% | -34.8% | 2025-04-11 | 1.12 | 482 | 51% | +13.7% | +0.4% | 12% | 0% | 126 / 162 | 14.3 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | +29.9% | -31.9% | 2026-11-20 | 1.16 | 531 | 53% | +19.9% | +0.9% | 14% | 1% | 153 / 202 | 19.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | +29.2% | -30.0% | 2025-04-08 | 1.16 | 531 | 53% | +19.9% | +0.9% | 14% | 1% | 153 / 202 | 19.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +29.7% | -30.6% | 2025-04-08 | 1.17 | 536 | 53% | +18.2% | +1.0% | 13% | 1% | 151 / 186 | 18.3 |
| 30/30/25/5/5/0 | daily | Caution/Exit | drift | +24.8% | -44.5% | 2026-12-14 | 1.05 | 1145 | 36% | +7.4% | -3.1% | 7% | 0% | 57 / 97 | 20.4 |
| 30/30/25/5/5/0 | daily | Caution/Exit | monthly EW | +24.0% | -43.5% | 2026-12-14 | 1.04 | 1145 | 36% | +7.4% | -3.1% | 7% | 0% | 57 / 97 | 20.4 |
| 30/30/25/5/5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +24.1% | -36.9% | 2025-04-08 | 1.04 | 1015 | 37% | +8.1% | -2.7% | 8% | 0% | 71 / 106 | 19.6 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | drift | +26.7% | -35.7% | 2026-11-20 | 1.11 | 685 | 43% | +12.0% | -2.8% | 11% | 1% | 99 / 145 | 18.1 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +25.6% | -33.4% | 2025-04-21 | 1.10 | 685 | 43% | +12.0% | -2.8% | 11% | 1% | 99 / 145 | 18.1 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +24.3% | -34.8% | 2025-04-21 | 1.06 | 614 | 43% | +10.6% | -2.9% | 10% | 0% | 101 / 146 | 16.3 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | drift | +25.7% | -34.5% | 2025-04-08 | 1.06 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +24.6% | -32.5% | 2025-04-08 | 1.06 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.8% | -33.6% | 2025-04-04 | 1.00 | 532 | 45% | +12.5% | -2.2% | 11% | 1% | 119 / 165 | 16.0 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +26.2% | -35.0% | 2026-11-20 | 1.06 | 517 | 46% | +12.5% | -1.8% | 11% | 1% | 127 / 168 | 15.8 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +25.8% | -33.0% | 2025-04-21 | 1.07 | 517 | 46% | +12.5% | -1.8% | 11% | 1% | 127 / 168 | 15.8 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +27.1% | -34.0% | 2025-04-21 | 1.09 | 493 | 48% | +12.3% | -0.7% | 12% | 1% | 125 / 164 | 14.8 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | drift | +26.3% | -35.5% | 2026-11-20 | 1.09 | 569 | 51% | +18.5% | +0.6% | 15% | 2% | 153 / 205 | 21.3 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | +25.7% | -34.6% | 2026-11-20 | 1.09 | 569 | 51% | +18.5% | +0.6% | 15% | 2% | 153 / 205 | 21.3 |
| 30/30/25/5/5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +24.9% | -31.5% | 2025-04-08 | 1.07 | 580 | 51% | +16.5% | +0.5% | 14% | 2% | 149 / 189 | 20.0 |
| 30/30/20/10/10/0 | daily | Caution/Exit | drift | +25.1% | -42.2% | 2026-11-20 | 1.07 | 1162 | 38% | +7.8% | -2.8% | 7% | 0% | 59 / 99 | 21.0 |
| 30/30/20/10/10/0 | daily | Caution/Exit | monthly EW | +24.3% | -41.6% | 2026-11-20 | 1.07 | 1162 | 38% | +7.8% | -2.8% | 7% | 0% | 59 / 99 | 21.0 |
| 30/30/20/10/10/0 | daily | Caution/Exit or TCB L3 | monthly EW | +24.2% | -37.0% | 2025-04-08 | 1.07 | 1034 | 40% | +8.5% | -2.4% | 7% | 0% | 71 / 107 | 20.1 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | drift | +27.2% | -34.9% | 2025-04-21 | 1.14 | 688 | 44% | +12.4% | -2.2% | 11% | 0% | 102 / 148 | 18.6 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +26.1% | -32.8% | 2025-04-21 | 1.14 | 688 | 44% | +12.4% | -2.2% | 11% | 0% | 102 / 148 | 18.6 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.6% | -35.5% | 2018-12-24 | 1.05 | 619 | 44% | +11.0% | -2.7% | 11% | 0% | 104 / 149 | 16.8 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | drift | +25.0% | -34.1% | 2025-04-08 | 1.06 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +24.1% | -32.2% | 2025-04-08 | 1.07 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +21.3% | -36.2% | 2018-12-24 | 0.97 | 545 | 46% | +12.8% | -1.9% | 11% | 1% | 120 / 169 | 16.8 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +25.6% | -35.1% | 2026-11-20 | 1.05 | 530 | 47% | +12.5% | -1.2% | 11% | 1% | 133 / 170 | 16.5 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +25.1% | -33.4% | 2025-04-21 | 1.06 | 530 | 47% | +12.5% | -1.2% | 11% | 1% | 133 / 170 | 16.5 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +25.9% | -35.2% | 2019-01-14 | 1.07 | 507 | 49% | +12.5% | -0.5% | 11% | 1% | 126 / 166 | 15.4 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | drift | +25.3% | -36.9% | 2026-11-20 | 1.07 | 575 | 52% | +18.5% | +0.7% | 14% | 2% | 153 / 206 | 21.6 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | +24.7% | -35.3% | 2026-11-20 | 1.08 | 575 | 52% | +18.5% | +0.7% | 14% | 2% | 153 / 206 | 21.6 |
| 30/30/20/10/10/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +23.9% | -32.9% | 2026-11-20 | 1.05 | 589 | 52% | +16.9% | +0.9% | 13% | 2% | 152 / 190 | 20.4 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | drift | +27.1% | -45.1% | 2026-11-23 | 1.11 | 1128 | 36% | +7.8% | -3.0% | 7% | 0% | 57 / 97 | 20.0 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | monthly EW | +26.3% | -43.9% | 2026-11-23 | 1.10 | 1128 | 36% | +7.8% | -3.0% | 7% | 0% | 57 / 97 | 20.0 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +26.0% | -36.6% | 2026-11-23 | 1.10 | 996 | 38% | +8.5% | -2.6% | 7% | 0% | 71 / 105 | 19.1 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | drift | +27.9% | -37.4% | 2026-11-20 | 1.12 | 677 | 43% | +12.9% | -2.7% | 11% | 1% | 100 / 147 | 18.2 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +26.7% | -35.0% | 2026-11-20 | 1.12 | 677 | 43% | +12.9% | -2.7% | 11% | 1% | 100 / 147 | 18.2 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +25.3% | -34.8% | 2025-04-21 | 1.08 | 609 | 43% | +11.0% | -2.9% | 11% | 0% | 100 / 146 | 16.3 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | drift | +28.8% | -33.6% | 2025-04-08 | 1.14 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +27.7% | -31.6% | 2025-04-07 | 1.14 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +25.3% | -32.6% | 2025-04-04 | 1.07 | 526 | 46% | +13.3% | -2.1% | 12% | 0% | 119 / 166 | 16.0 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +27.8% | -38.0% | 2026-11-23 | 1.09 | 511 | 47% | +13.6% | -1.0% | 12% | 1% | 126 / 170 | 15.8 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +27.3% | -35.0% | 2026-11-23 | 1.10 | 511 | 47% | +13.6% | -1.0% | 12% | 1% | 126 / 170 | 15.8 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +27.9% | -34.0% | 2026-12-21 | 1.11 | 486 | 50% | +12.8% | -0.1% | 12% | 1% | 124 / 165 | 14.6 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | drift | +26.9% | -34.7% | 2026-11-20 | 1.09 | 554 | 52% | +19.8% | +0.8% | 14% | 2% | 153 / 207 | 20.9 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | +26.1% | -32.9% | 2026-11-20 | 1.10 | 554 | 52% | +19.8% | +0.8% | 14% | 2% | 153 / 207 | 20.9 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +25.9% | -32.2% | 2025-04-08 | 1.09 | 562 | 52% | +17.9% | +0.8% | 13% | 1% | 151 / 189 | 19.4 |
| 22/35/24/6/7/6 | daily | Caution/Exit | drift | +25.1% | -40.9% | 2026-11-20 | 1.07 | 1151 | 37% | +7.4% | -2.9% | 7% | 0% | 59 / 99 | 20.9 |
| 22/35/24/6/7/6 | daily | Caution/Exit | monthly EW | +24.2% | -40.1% | 2026-11-20 | 1.06 | 1151 | 37% | +7.4% | -2.9% | 7% | 0% | 59 / 99 | 20.9 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | monthly EW | +24.0% | -36.3% | 2025-04-08 | 1.05 | 1029 | 38% | +8.0% | -2.5% | 7% | 0% | 70 / 107 | 20.1 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | drift | +26.8% | -35.2% | 2025-04-21 | 1.14 | 685 | 43% | +11.6% | -2.8% | 11% | 0% | 97 / 146 | 18.3 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | monthly EW | +25.4% | -33.0% | 2025-04-21 | 1.13 | 685 | 43% | +11.6% | -2.8% | 11% | 0% | 97 / 146 | 18.3 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +24.4% | -34.1% | 2025-04-21 | 1.10 | 616 | 43% | +10.2% | -3.0% | 10% | 0% | 99 / 147 | 16.6 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | drift | +25.2% | -33.8% | 2025-04-08 | 1.08 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | +24.0% | -31.7% | 2025-04-08 | 1.07 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.5% | -33.5% | 2025-04-04 | 1.02 | 533 | 45% | +12.0% | -2.2% | 11% | 1% | 119 / 167 | 16.3 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +24.9% | -34.1% | 2025-04-21 | 1.04 | 525 | 46% | +12.2% | -1.8% | 11% | 1% | 126 / 172 | 16.5 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +24.5% | -32.7% | 2025-04-21 | 1.05 | 525 | 46% | +12.2% | -1.8% | 11% | 1% | 126 / 172 | 16.5 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +24.4% | -35.1% | 2019-01-14 | 1.03 | 509 | 48% | +11.6% | -1.1% | 11% | 1% | 125 / 166 | 15.5 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | drift | +25.5% | -35.0% | 2026-11-20 | 1.07 | 579 | 50% | +17.7% | -0.3% | 14% | 2% | 153 / 204 | 21.6 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | +24.6% | -33.5% | 2026-11-20 | 1.07 | 579 | 50% | +17.7% | -0.3% | 14% | 2% | 153 / 204 | 21.6 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | monthly EW | +23.7% | -30.8% | 2025-04-08 | 1.03 | 590 | 50% | +15.9% | +0.5% | 13% | 1% | 149 / 189 | 20.4 |
| S&P 500 | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | -3.1% | +11.0% | -3.2% | +0.2% | +6.4% | -2.1% | +13.4% |
| 2013 | +57.1% | +57.3% | +62.4% | +60.0% | +55.7% | +58.3% | +29.6% |
| 2014 | +21.5% | +18.2% | +17.7% | +19.7% | +16.1% | +24.0% | +11.4% |
| 2015 | +6.5% | +16.2% | +5.3% | +9.7% | +10.5% | +11.5% | -0.7% |
| 2016 | +15.9% | +10.7% | +1.6% | +5.5% | +6.5% | +2.7% | +9.5% |
| 2017 | +54.1% | +61.8% | +60.9% | +65.5% | +63.7% | +64.5% | +19.4% |
| 2018 | +4.3% | +21.9% | +13.9% | +9.9% | +17.3% | +10.0% | -6.2% |
| 2019 | +40.4% | +56.9% | +39.4% | +28.9% | +46.0% | +31.1% | +28.9% |
| 2020 | +37.8% | +91.9% | +72.8% | +72.2% | +85.7% | +67.4% | +16.3% |
| 2021 | +38.1% | +27.9% | +36.1% | +35.8% | +37.1% | +35.4% | +26.9% |
| 2022 | -14.4% | -16.1% | -15.2% | -15.3% | -15.6% | -15.3% | -19.4% |
| 2023 | +32.4% | +38.2% | +37.5% | +34.8% | +37.1% | +34.3% | +24.2% |
| 2024 | +50.2% | +49.5% | +56.2% | +45.4% | +58.5% | +47.3% | +23.3% |
| 2025 | +17.6% | +21.3% | +10.1% | +15.4% | +17.1% | +5.6% | +16.4% |
| 2026 | +15.5% | +34.2% | +13.2% | +9.6% | +13.4% | +20.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.0% | +4.6% | +0.9% | +3.7% | -3.6% | +2.5% | +13.4% |
| 2013 | +50.0% | +65.1% | +55.4% | +55.3% | +55.5% | +53.6% | +29.6% |
| 2014 | +24.3% | +22.6% | +21.9% | +25.8% | +21.0% | +25.1% | +11.4% |
| 2015 | +5.1% | +11.7% | +9.3% | +6.6% | +9.3% | +7.8% | -0.7% |
| 2016 | +6.5% | +2.4% | +6.6% | +0.1% | +3.4% | +3.9% | +9.5% |
| 2017 | +49.1% | +56.4% | +57.3% | +61.8% | +57.3% | +58.6% | +19.4% |
| 2018 | +5.5% | +19.1% | +13.9% | +10.9% | +17.2% | +8.6% | -6.2% |
| 2019 | +40.5% | +49.2% | +42.6% | +41.0% | +41.2% | +39.1% | +28.9% |
| 2020 | +42.5% | +83.9% | +72.9% | +64.3% | +73.9% | +68.7% | +16.3% |
| 2021 | +32.9% | +26.8% | +32.1% | +27.1% | +30.4% | +28.3% | +26.9% |
| 2022 | -14.0% | -16.0% | -15.9% | -16.3% | -16.0% | -15.5% | -19.4% |
| 2023 | +34.4% | +52.9% | +38.6% | +39.6% | +40.3% | +35.2% | +24.2% |
| 2024 | +41.5% | +48.8% | +55.3% | +55.3% | +61.5% | +46.9% | +23.3% |
| 2025 | +21.8% | +19.8% | +13.8% | +15.7% | +13.5% | +13.4% | +16.4% |
| 2026 | +21.6% | +29.1% | +14.8% | +14.4% | +24.0% | +25.2% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | -3.2% | +11.3% | -3.8% | -0.5% | +5.5% | -2.2% | +13.4% |
| 2013 | +57.4% | +57.0% | +62.7% | +60.2% | +56.0% | +58.8% | +29.6% |
| 2014 | +25.8% | +25.3% | +22.4% | +23.3% | +22.1% | +28.8% | +11.4% |
| 2015 | +5.8% | +15.1% | +4.8% | +8.9% | +9.9% | +10.9% | -0.7% |
| 2016 | +14.9% | +10.0% | +1.1% | +5.3% | +6.0% | +2.2% | +9.5% |
| 2017 | +55.3% | +64.2% | +62.4% | +66.4% | +65.9% | +66.0% | +19.4% |
| 2018 | +2.6% | +23.4% | +13.4% | +9.1% | +16.8% | +9.3% | -6.2% |
| 2019 | +41.5% | +56.3% | +39.4% | +28.6% | +44.9% | +30.7% | +28.9% |
| 2020 | +42.4% | +100.0% | +79.4% | +78.5% | +95.0% | +73.8% | +16.3% |
| 2021 | +38.2% | +31.0% | +37.6% | +36.9% | +38.6% | +36.3% | +26.9% |
| 2022 | -14.7% | -16.6% | -15.6% | -15.8% | -16.1% | -15.8% | -19.4% |
| 2023 | +31.8% | +38.9% | +36.7% | +34.0% | +36.4% | +33.6% | +24.2% |
| 2024 | +59.5% | +48.3% | +61.2% | +50.3% | +63.6% | +52.4% | +23.3% |
| 2025 | +18.5% | +22.0% | +11.3% | +17.2% | +18.0% | +7.5% | +16.4% |
| 2026 | +16.1% | +29.5% | +16.0% | +11.9% | +14.4% | +24.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Weights | Cadence | Weights held | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | drift | +56.3% | +54.0% | +26.5% | +80.7% |  | +54.4% |
| 20/15/15/10/15/10 | daily | monthly EW | +56.5% | +52.7% | +27.5% | +78.1% |  | +53.7% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | +54.6% | +62.9% | +30.6% | +66.0% |  | +53.5% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | +54.2% | +58.7% | +31.0% | +63.7% |  | +51.9% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | +50.9% | +65.7% | +32.4% | +63.0% |  | +53.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | +49.5% | +60.6% | +33.0% | +61.1% |  | +51.0% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | +45.3% | +59.9% | +31.5% | +87.6% |  | +56.1% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | +45.9% | +54.9% | +32.3% | +86.6% |  | +54.9% |
| 20/15/15/10/15/10 | month-end | drift | +48.8% | +69.4% | +34.1% | +79.4% |  | +57.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | +47.8% | +67.5% | +35.0% | +76.2% |  | +56.6% |
| 50/50/0/0/0/0 | daily | drift | +62.9% | +111.9% | +40.6% | +75.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily | monthly EW | +64.5% | +110.5% | +40.6% | +73.3% |  | +72.2% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | +66.1% | +126.1% | +42.2% | +63.7% |  | +74.5% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | +67.3% | +120.5% | +40.5% | +62.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | +68.8% | +129.0% | +40.4% | +66.6% |  | +76.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | +69.2% | +123.0% | +39.7% | +65.2% |  | +74.3% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | +64.7% | +124.8% | +36.1% | +42.7% |  | +67.1% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +64.8% | +122.4% | +35.6% | +40.2% |  | +65.8% |
| 50/50/0/0/0/0 | month-end | drift | +59.6% | +123.0% | +53.4% | +68.2% |  | +76.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | +60.1% | +115.9% | +54.5% | +65.5% |  | +74.0% |
| 30/30/25/5/5/0 | daily | drift | +49.6% | +93.5% | +34.8% | +65.7% |  | +60.9% |
| 30/30/25/5/5/0 | daily | monthly EW | +51.3% | +89.6% | +36.5% | +63.6% |  | +60.2% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | drift | +47.3% | +104.4% | +38.8% | +56.0% |  | +61.6% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | monthly EW | +48.1% | +96.4% | +39.2% | +51.3% |  | +58.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | drift | +50.2% | +107.6% | +37.7% | +47.3% |  | +60.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | +50.1% | +100.7% | +38.5% | +41.9% |  | +57.8% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | drift | +43.9% | +94.2% | +34.9% | +77.0% |  | +62.5% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +45.0% | +90.0% | +35.8% | +72.6% |  | +60.9% |
| 30/30/25/5/5/0 | month-end | drift | +51.7% | +105.1% | +38.1% | +59.6% |  | +63.6% |
| 30/30/25/5/5/0 | month-end | monthly EW | +51.9% | +100.7% | +39.4% | +56.4% |  | +62.1% |
| 30/30/20/10/10/0 | daily | drift | +48.1% | +94.3% | +33.0% | +82.7% |  | +64.5% |
| 30/30/20/10/10/0 | daily | monthly EW | +49.8% | +90.9% | +33.9% | +81.8% |  | +64.1% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | drift | +40.0% | +107.4% | +37.0% | +66.5% |  | +62.7% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | monthly EW | +40.5% | +99.8% | +37.4% | +63.4% |  | +60.3% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | drift | +38.1% | +104.9% | +34.8% | +58.2% |  | +59.0% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | +38.3% | +98.1% | +35.6% | +55.2% |  | +56.8% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | drift | +39.5% | +96.7% | +34.2% | +89.3% |  | +64.9% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +40.5% | +92.7% | +34.8% | +88.3% |  | +64.1% |
| 30/30/20/10/10/0 | month-end | drift | +50.1% | +98.6% | +38.9% | +66.6% |  | +63.6% |
| 30/30/20/10/10/0 | month-end | monthly EW | +50.0% | +94.0% | +40.3% | +64.5% |  | +62.2% |
| 35/35/25/2.5/2.5/0 | daily | drift | +53.4% | +102.7% | +36.5% | +74.4% |  | +66.8% |
| 35/35/25/2.5/2.5/0 | daily | monthly EW | +55.7% | +99.3% | +38.3% | +73.0% |  | +66.5% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | drift | +54.0% | +120.4% | +37.8% | +58.3% |  | +67.6% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | monthly EW | +56.0% | +112.0% | +38.1% | +54.4% |  | +65.2% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | drift | +56.9% | +121.4% | +37.4% | +55.2% |  | +67.7% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | +58.0% | +113.8% | +38.2% | +51.5% |  | +65.4% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | drift | +52.6% | +107.8% | +31.3% | +82.0% |  | +68.4% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +54.1% | +103.6% | +32.2% | +78.2% |  | +67.0% |
| 35/35/25/2.5/2.5/0 | month-end | drift | +50.2% | +112.6% | +39.6% | +62.1% |  | +66.1% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | +50.8% | +105.9% | +41.2% | +58.7% |  | +64.1% |
| 22/35/24/6/7/6 | daily | drift | +50.9% | +89.3% | +30.5% | +80.0% |  | +62.7% |
| 22/35/24/6/7/6 | daily | monthly EW | +52.3% | +85.9% | +31.9% | +77.5% |  | +61.9% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | drift | +43.7% | +99.1% | +33.3% | +57.4% |  | +58.4% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | monthly EW | +44.1% | +91.5% | +33.7% | +53.0% |  | +55.6% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | drift | +40.1% | +98.0% | +34.4% | +48.7% |  | +55.3% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | +40.5% | +91.3% | +35.1% | +43.8% |  | +52.7% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | drift | +34.4% | +95.1% | +28.9% | +86.3% |  | +61.2% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | monthly EW | +35.9% | +90.5% | +29.7% | +82.4% |  | +59.6% |
| 22/35/24/6/7/6 | month-end | drift | +47.9% | +99.5% | +35.2% | +72.0% |  | +63.7% |
| 22/35/24/6/7/6 | month-end | monthly EW | +47.4% | +94.9% | +35.9% | +68.0% |  | +61.5% |
| S&P 500 | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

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
