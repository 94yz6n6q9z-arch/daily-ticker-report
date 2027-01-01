# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 02:31 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5970 | +0.7% | +2.4% | +5.2% | +11.3% | 56% | +24.6% | +2.8% |
| 2 | 6143 | +0.4% | +1.1% | +2.1% | +5.0% | 54% | +18.3% | -3.5% |
| 3 | 6233 | +0.4% | +0.9% | +1.9% | +4.7% | 53% | +18.0% | -3.8% |
| 4 | 6227 | +0.5% | +1.5% | +3.0% | +6.6% | 56% | +20.0% | -1.9% |
| 5 | 6216 | +0.6% | +1.6% | +3.1% | +6.4% | 55% | +19.8% | -2.1% |
| 6 | 6127 | +0.7% | +2.0% | +4.2% | +9.0% | 58% | +22.2% | +0.4% |
| 7 | 6163 | +0.6% | +2.0% | +4.1% | +9.0% | 58% | +22.3% | +0.5% |
| 8 | 6144 | +0.8% | +2.6% | +5.1% | +9.4% | 55% | +22.7% | +0.9% |
| 9 | 6045 | +0.8% | +1.9% | +4.5% | +9.9% | 58% | +23.3% | +1.4% |
| 10 | 5852 | +1.1% | +3.4% | +6.9% | +14.3% | 59% | +27.6% | +5.8% |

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
| Exit | 95295 | +0.5% / +0.0% | 50% | +1.2% / +0.0% | 50% | +7.0% / +0.3% | 50% | +0.0% | -0.0% |
| Caution | 50222 | +0.4% / +0.0% | 50% | +1.1% / +0.0% | 50% | +5.3% / +0.2% | 50% | -0.1% | -1.3% |
| Ignition | 56 | +3.1% / +1.1% | 59% | +8.3% / +1.5% | 55% | +21.6% / +2.7% | 53% | +2.4% | +15.0% |
| Pullback-buy | 801 | +0.5% / -1.2% | 45% | +3.1% / +0.1% | 50% | +13.6% / +1.9% | 53% | +0.1% | +6.8% |
| Breakout | 10899 | +0.7% / +0.0% | 50% | +2.0% / +0.3% | 51% | +9.2% / +2.1% | 53% | +0.1% | +3.2% |
| Confirmed trend | 69823 | +0.7% / +0.1% | 51% | +2.1% / +0.4% | 51% | +8.7% / +2.1% | 53% | +0.2% | +2.4% |
| Base | 73866 | +0.3% / -0.0% | 50% | +1.0% / +0.1% | 50% | +4.3% / +0.5% | 51% | -0.2% | -1.8% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 2941 | +1.1% | +3.3% | +14.2% | 60% |
| Caution | 1841 | +0.8% | +2.7% | +12.3% | 59% |
| Breakout | 604 | +0.7% | +0.7% | +10.7% | 54% |
| Confirmed trend | 4225 | +0.8% | +2.6% | +12.0% | 58% |
| Base | 2291 | +0.9% | +2.2% | +9.7% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +18.0% | +27.6% | 0.72 | -24.4% | 44% | 2 |
| Financials lane: top quintile ∩ Buy state | +14.6% | +22.2% | 0.72 | -37.1% | 56% | 3 |
| Score top decile | +26.4% | +19.7% | 1.30 | -31.6% | 68% | 32 |
| Score top quintile ∩ Buy state | +23.4% | +19.6% | 1.18 | -30.0% | 65% | 27 |
| Score top decile ∩ Buy state | +24.9% | +20.6% | 1.19 | -27.4% | 66% | 14 |
| Score top decile ∩ Confirmed trend | +26.4% | +21.7% | 1.19 | -25.8% | 67% | 12 |
| Buy state only (all tickers) | +21.2% | +12.5% | 1.61 | -20.4% | 76% | 451 |
| Inflection (buy state + accelerating growth) | +23.1% | +17.5% | 1.29 | -26.3% | 64% | 47 |
| Score top quintile ∩ Buy state OR Inflection | +22.4% | +17.0% | 1.28 | -25.7% | 62% | 58 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.9% | +19.6% | 1.40 | -22.6% | 68% | 44 |
| 12-1 momentum top decile (all) | +30.5% | +17.8% | 1.60 | -24.2% | 73% | 166 |
| Scored universe (equal weight) | +21.0% | +15.5% | 1.32 | -24.6% | 67% | 337 |
| All tickers (equal weight) | +18.8% | +12.4% | 1.46 | -23.6% | 74% | 1662 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +20.4% | 1.16 | -24.8% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.9% | +21.5% | 1.15 | -27.7% | 63% | 12 |
| Score top decile + NDX storm-warning regime | +25.3% | +18.5% | 1.32 | -19.8% | 63% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.7% | +16.9% | 1.30 | -21.7% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.3% | +14.1% | 1.39 | -18.5% | 64% | 337 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.4% | +20.4% | 1.18 | -23.3% | 62% | 14 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.4% | +21.4% | 1.17 | -24.3% | 63% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +26.0% | +18.5% | 1.35 | -19.4% | 64% | 32 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.7% | +17.0% | 1.29 | -21.6% | 62% | 47 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.4% | +14.4% | 1.38 | -23.0% | 64% | 337 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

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

**Exit after the peak** (all episodes with a later Caution/Exit, n=2444): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 3%.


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

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | storm | +22.5% | -36.1% | 2026-11-20 | 1.06 | 1186 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 | 34 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | storm | +21.9% | -35.0% | 2026-11-20 | 1.06 | 1186 | 38% | +6.8% | -2.6% | 6% | 0% | 65 / 103 | 22.4 | 34 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -35.5% | 2025-04-08 | 1.05 | 1084 | 40% | +7.2% | -2.2% | 6% | 0% | 75 / 109 | 21.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.8% | -32.7% | 2025-04-21 | 1.16 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -30.8% | 2025-04-21 | 1.17 | 715 | 44% | +10.5% | -2.4% | 9% | 0% | 102 / 151 | 19.7 | 34 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -33.4% | 2025-04-21 | 1.11 | 661 | 44% | +9.4% | -2.7% | 8% | 0% | 104 / 150 | 18.3 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.1% | -31.5% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -28.9% | 2025-04-08 | 1.13 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -31.0% | 2025-04-04 | 1.09 | 568 | 46% | +11.3% | -1.8% | 11% | 0% | 122 / 174 | 18.2 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.0% | 2018-12-24 | 1.11 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.0% | -30.0% | 2019-03-07 | 1.02 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.2% | -28.1% | 2018-12-24 | 1.10 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -33.3% | 2022-06-13 | 1.07 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.2% | -22.3% | 2026-11-05 | 1.02 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +20.1% | -23.7% | 2025-04-04 | 1.08 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +17.9% | -22.4% | 2026-12-03 | 1.00 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.3% | -24.4% | 2018-12-17 | 1.09 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +28.4% | -28.9% | 2025-04-08 | 1.20 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.6% | -28.9% | 2025-04-08 | 1.15 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.7% | -28.9% | 2025-04-08 | 1.14 | 596 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 180 | 19.6 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.0% | -34.7% | 2026-11-20 | 1.03 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.6% | -31.6% | 2026-11-20 | 1.05 | 515 | 48% | +11.6% | -1.1% | 10% | 1% | 128 / 174 | 16.4 | 34 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -32.2% | 2025-04-21 | 1.04 | 503 | 48% | +11.1% | -1.0% | 10% | 1% | 123 / 169 | 15.6 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | storm | +23.7% | -33.4% | 2026-11-20 | 1.10 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm | +23.1% | -30.5% | 2026-11-20 | 1.12 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -30.3% | 2025-04-08 | 1.10 | 610 | 51% | +15.9% | +0.4% | 13% | 1% | 152 / 199 | 22.2 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.2% | -27.8% | 2026-11-20 | 1.07 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.1% | -27.8% | 2019-02-21 | 0.96 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -27.8% | 2026-11-20 | 1.07 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | none | +24.6% | -30.5% | 2026-11-20 | 1.08 | 595 | 52% | +17.7% | +0.7% | 14% | 2% | 153 / 216 | 23.5 | 34 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +29.1% | -41.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 | 34 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +28.2% | -40.7% | 2026-11-25 | 1.15 | 1093 | 37% | +8.5% | -3.0% | 8% | 0% | 51 / 96 | 19.2 | 34 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -34.8% | 2025-04-08 | 1.16 | 954 | 39% | +9.3% | -2.4% | 8% | 0% | 70 / 105 | 18.4 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.6% | -36.1% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -35.0% | 2025-04-21 | 1.20 | 657 | 44% | +13.3% | -2.2% | 11% | 1% | 103 / 146 | 17.5 | 34 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -36.9% | 2025-04-21 | 1.18 | 594 | 45% | +12.1% | -2.2% | 11% | 0% | 104 / 146 | 15.8 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.7% | -31.5% | 2025-04-08 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -30.5% | 2025-04-08 | 1.23 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -31.9% | 2025-04-08 | 1.18 | 507 | 48% | +13.9% | -1.0% | 13% | 1% | 122 / 166 | 15.4 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.4% | -29.3% | 2023-02-21 | 1.19 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.7% | -31.5% | 2019-02-13 | 1.08 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.1% | -29.7% | 2022-06-13 | 1.21 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.1% | -34.8% | 2020-03-20 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +24.3% | -27.6% | 2023-05-02 | 1.10 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +26.7% | -28.3% | 2023-05-02 | 1.16 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +24.4% | -28.9% | 2022-08-26 | 1.10 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +25.7% | -24.4% | 2023-02-21 | 1.15 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.6% | -34.5% | 2023-05-02 | 1.28 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +32.5% | -31.0% | 2023-02-21 | 1.23 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +31.5% | -31.2% | 2023-05-02 | 1.22 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +29.5% | -30.5% | 2025-04-08 | 1.19 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +30.6% | -31.5% | 2020-04-03 | 1.21 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +34.2% | -35.7% | 2020-04-03 | 1.26 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +31.7% | -32.7% | 2020-04-03 | 1.23 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +35.3% | -36.9% | 2020-04-03 | 1.27 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +35.1% | -36.5% | 2020-04-03 | 1.27 | 621 | 48% | +16.3% | -1.0% | 14% | 2% | 117 / 164 | 18.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +31.5% | -31.5% | 2020-04-03 | 1.23 | 628 | 49% | +15.9% | -0.7% | 12% | 2% | 103 / 155 | 17.6 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +35.1% | -35.7% | 2020-04-03 | 1.29 | 628 | 49% | +15.9% | -0.7% | 12% | 2% | 103 / 155 | 17.6 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +35.9% | -36.9% | 2020-04-03 | 1.29 | 628 | 49% | +15.9% | -0.7% | 12% | 2% | 103 / 155 | 17.6 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +35.9% | -36.5% | 2020-04-03 | 1.29 | 628 | 49% | +15.9% | -0.7% | 12% | 2% | 103 / 155 | 17.6 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +31.5% | -30.5% | 2025-04-08 | 1.22 | 541 | 48% | +16.6% | -0.7% | 13% | 2% | 132 / 178 | 17.3 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +38.3% | -30.5% | 2025-04-08 | 1.35 | 541 | 48% | +16.6% | -0.7% | 13% | 2% | 132 / 178 | 17.3 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +37.7% | -30.5% | 2025-04-08 | 1.35 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.8% | -34.5% | 2023-05-02 | 1.15 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.3% | -34.5% | 2023-05-02 | 1.21 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +30.6% | -34.1% | 2023-02-21 | 1.21 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.8% | -34.5% | 2023-05-02 | 1.15 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.1% | -34.5% | 2023-05-02 | 1.21 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.3% | -32.1% | 2023-10-26 | 1.18 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +38.1% | -32.1% | 2023-10-26 | 1.30 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.7% | -33.1% | 2023-10-26 | 1.36 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +37.8% | -31.1% | 2023-02-21 | 1.35 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +38.1% | -32.1% | 2023-10-26 | 1.30 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.5% | -32.1% | 2023-10-26 | 1.35 | 531 | 49% | +16.8% | -0.4% | 13% | 2% | 131 / 176 | 17.1 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.1% | -34.8% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.2% | -33.5% | 2025-04-11 | 1.10 | 512 | 48% | +13.7% | -0.9% | 12% | 1% | 126 / 163 | 15.3 | 34 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -34.8% | 2025-04-11 | 1.12 | 482 | 51% | +13.7% | +0.4% | 12% | 0% | 126 / 162 | 14.3 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +29.9% | -31.9% | 2026-11-20 | 1.16 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -30.0% | 2025-04-08 | 1.16 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -30.6% | 2025-04-08 | 1.17 | 540 | 52% | +18.0% | +0.9% | 13% | 1% | 151 / 185 | 18.3 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.7% | -27.9% | 2018-12-24 | 1.13 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -34.1% | 2019-10-02 | 1.02 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +27.0% | -29.1% | 2018-12-24 | 1.14 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +31.6% | -34.0% | 2020-03-18 | 1.15 | 532 | 53% | +19.8% | +0.9% | 14% | 1% | 153 / 201 | 19.5 | 34 |
| 30/30/25/5/5/0 | daily | Caution/Exit | drift | storm | +24.8% | -44.5% | 2026-12-14 | 1.05 | 1145 | 36% | +7.4% | -3.1% | 7% | 0% | 57 / 97 | 20.4 | 34 |
| 30/30/25/5/5/0 | daily | Caution/Exit | monthly EW | storm | +24.0% | -43.5% | 2026-12-14 | 1.04 | 1145 | 36% | +7.4% | -3.1% | 7% | 0% | 57 / 97 | 20.4 | 34 |
| 30/30/25/5/5/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -36.9% | 2025-04-08 | 1.04 | 1015 | 37% | +8.1% | -2.7% | 8% | 0% | 71 / 106 | 19.6 | 34 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -35.7% | 2026-11-20 | 1.11 | 685 | 43% | +12.0% | -2.8% | 11% | 1% | 99 / 145 | 18.1 | 34 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -33.4% | 2025-04-21 | 1.10 | 685 | 43% | +12.0% | -2.8% | 11% | 1% | 99 / 145 | 18.1 | 34 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -34.8% | 2025-04-21 | 1.06 | 614 | 43% | +10.6% | -2.9% | 10% | 0% | 101 / 146 | 16.3 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.7% | -34.5% | 2025-04-08 | 1.06 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.6% | -32.5% | 2025-04-08 | 1.06 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -33.6% | 2025-04-04 | 1.00 | 532 | 45% | +12.5% | -2.2% | 11% | 1% | 119 / 165 | 16.0 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.8% | -28.9% | 2025-04-08 | 1.03 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.7% | -32.9% | 2019-03-06 | 0.93 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.8% | -31.2% | 2022-06-13 | 1.03 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.5% | -38.9% | 2022-06-13 | 1.04 | 564 | 46% | +14.5% | -2.3% | 12% | 2% | 122 / 173 | 17.8 | 34 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -35.0% | 2026-11-20 | 1.06 | 517 | 46% | +12.5% | -1.8% | 11% | 1% | 127 / 168 | 15.8 | 34 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -33.0% | 2025-04-21 | 1.07 | 517 | 46% | +12.5% | -1.8% | 11% | 1% | 127 / 168 | 15.8 | 34 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -34.0% | 2025-04-21 | 1.09 | 493 | 48% | +12.3% | -0.7% | 12% | 1% | 125 / 164 | 14.8 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | drift | storm | +26.3% | -35.5% | 2026-11-20 | 1.09 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -34.6% | 2026-11-20 | 1.09 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -31.5% | 2025-04-08 | 1.07 | 583 | 50% | +16.4% | +0.4% | 14% | 2% | 149 / 188 | 20.0 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.3% | -32.1% | 2026-11-20 | 1.05 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.7% | -31.3% | 2019-02-13 | 0.93 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | trend half | +23.4% | -32.1% | 2026-11-20 | 1.06 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | none | +27.6% | -34.6% | 2026-11-20 | 1.07 | 570 | 51% | +18.4% | +0.6% | 15% | 2% | 153 / 204 | 21.3 | 34 |
| 30/30/20/10/10/0 | daily | Caution/Exit | drift | storm | +25.1% | -42.2% | 2026-11-20 | 1.07 | 1163 | 38% | +7.8% | -2.8% | 7% | 0% | 59 / 99 | 21.0 | 34 |
| 30/30/20/10/10/0 | daily | Caution/Exit | monthly EW | storm | +24.3% | -41.6% | 2026-11-20 | 1.07 | 1163 | 38% | +7.8% | -2.8% | 7% | 0% | 59 / 99 | 21.0 | 34 |
| 30/30/20/10/10/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -37.0% | 2025-04-08 | 1.07 | 1035 | 40% | +8.5% | -2.4% | 7% | 0% | 71 / 106 | 20.1 | 34 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.2% | -34.9% | 2025-04-21 | 1.14 | 688 | 44% | +12.4% | -2.2% | 11% | 0% | 102 / 148 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -32.8% | 2025-04-21 | 1.14 | 688 | 44% | +12.4% | -2.2% | 11% | 0% | 102 / 148 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -35.5% | 2018-12-24 | 1.05 | 619 | 44% | +11.0% | -2.7% | 11% | 0% | 104 / 149 | 16.8 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.0% | -34.1% | 2025-04-08 | 1.06 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -32.2% | 2025-04-08 | 1.07 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -36.2% | 2018-12-24 | 0.97 | 545 | 46% | +12.8% | -1.9% | 11% | 1% | 120 / 169 | 16.8 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.8% | -29.9% | 2018-12-24 | 1.05 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -35.1% | 2019-10-02 | 0.97 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -31.0% | 2018-12-24 | 1.04 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.2% | -34.2% | 2020-03-20 | 1.02 | 580 | 47% | +14.6% | -1.7% | 12% | 2% | 125 / 175 | 18.6 | 34 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -35.1% | 2026-11-20 | 1.05 | 530 | 47% | +12.5% | -1.2% | 11% | 1% | 133 / 170 | 16.5 | 34 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -33.4% | 2025-04-21 | 1.06 | 530 | 47% | +12.5% | -1.2% | 11% | 1% | 133 / 170 | 16.5 | 34 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -35.2% | 2019-01-14 | 1.07 | 507 | 49% | +12.5% | -0.5% | 11% | 1% | 126 / 166 | 15.4 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | drift | storm | +25.3% | -36.9% | 2026-11-20 | 1.07 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm | +24.7% | -35.3% | 2026-11-20 | 1.08 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -32.9% | 2026-11-20 | 1.05 | 593 | 51% | +16.8% | +0.7% | 13% | 2% | 151 / 188 | 20.4 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -32.7% | 2026-11-20 | 1.04 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.5% | -30.9% | 2019-02-13 | 0.94 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | trend half | +22.3% | -32.7% | 2026-11-20 | 1.03 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | none | +25.6% | -35.3% | 2026-11-20 | 1.03 | 577 | 51% | +18.4% | +0.7% | 14% | 2% | 153 / 205 | 21.6 | 34 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | drift | storm | +27.1% | -45.1% | 2026-11-23 | 1.11 | 1128 | 36% | +7.8% | -3.0% | 7% | 0% | 57 / 97 | 20.0 | 34 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | monthly EW | storm | +26.3% | -43.9% | 2026-11-23 | 1.10 | 1128 | 36% | +7.8% | -3.0% | 7% | 0% | 57 / 97 | 20.0 | 34 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.6% | 2026-11-23 | 1.10 | 996 | 38% | +8.5% | -2.6% | 7% | 0% | 71 / 105 | 19.1 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -37.4% | 2026-11-20 | 1.12 | 677 | 43% | +12.9% | -2.7% | 11% | 1% | 100 / 147 | 18.2 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -35.0% | 2026-11-20 | 1.12 | 677 | 43% | +12.9% | -2.7% | 11% | 1% | 100 / 147 | 18.2 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -34.8% | 2025-04-21 | 1.08 | 609 | 43% | +11.0% | -2.9% | 11% | 0% | 100 / 146 | 16.3 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -33.6% | 2025-04-08 | 1.14 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -31.6% | 2025-04-07 | 1.14 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -32.6% | 2025-04-04 | 1.07 | 526 | 46% | +13.3% | -2.1% | 12% | 0% | 119 / 166 | 16.0 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -28.7% | 2018-12-24 | 1.10 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.9% | -34.8% | 2019-10-02 | 1.00 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.2% | -33.2% | 2022-06-13 | 1.13 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.1% | -40.6% | 2022-06-13 | 1.15 | 554 | 48% | +16.2% | -1.4% | 13% | 2% | 126 / 177 | 17.9 | 34 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.8% | -38.0% | 2026-11-23 | 1.09 | 511 | 47% | +13.6% | -1.0% | 12% | 1% | 126 / 170 | 15.8 | 34 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.3% | -35.0% | 2026-11-23 | 1.10 | 511 | 47% | +13.6% | -1.0% | 12% | 1% | 126 / 170 | 15.8 | 34 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -34.0% | 2026-12-21 | 1.11 | 486 | 50% | +12.8% | -0.1% | 12% | 1% | 124 / 165 | 14.6 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | drift | storm | +26.9% | -34.7% | 2026-11-20 | 1.09 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm | +26.1% | -32.9% | 2026-11-20 | 1.10 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.2% | 2025-04-08 | 1.09 | 565 | 51% | +17.8% | +0.7% | 13% | 1% | 151 / 188 | 19.4 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.6% | -30.4% | 2026-11-20 | 1.04 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.9% | -33.7% | 2019-10-02 | 0.92 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | trend half | +24.1% | -30.4% | 2026-11-20 | 1.07 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | none | +29.1% | -34.0% | 2020-03-18 | 1.10 | 555 | 52% | +19.7% | +0.8% | 14% | 2% | 153 / 206 | 20.9 | 34 |
| 22/35/24/6/7/6 | daily | Caution/Exit | drift | storm | +25.1% | -40.9% | 2026-11-20 | 1.07 | 1151 | 37% | +7.4% | -2.9% | 7% | 0% | 59 / 99 | 20.9 | 34 |
| 22/35/24/6/7/6 | daily | Caution/Exit | monthly EW | storm | +24.2% | -40.1% | 2026-11-20 | 1.06 | 1151 | 37% | +7.4% | -2.9% | 7% | 0% | 59 / 99 | 20.9 | 34 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -36.3% | 2025-04-08 | 1.05 | 1029 | 38% | +8.0% | -2.5% | 7% | 0% | 70 / 107 | 20.1 | 34 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -35.2% | 2025-04-21 | 1.14 | 685 | 43% | +11.6% | -2.8% | 11% | 0% | 97 / 146 | 18.3 | 34 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -33.0% | 2025-04-21 | 1.13 | 685 | 43% | +11.6% | -2.8% | 11% | 0% | 97 / 146 | 18.3 | 34 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -34.1% | 2025-04-21 | 1.10 | 616 | 43% | +10.2% | -3.0% | 10% | 0% | 99 / 147 | 16.6 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.2% | -33.8% | 2025-04-08 | 1.08 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -31.7% | 2025-04-08 | 1.07 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -33.5% | 2025-04-04 | 1.02 | 533 | 45% | +12.0% | -2.2% | 11% | 1% | 119 / 167 | 16.3 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.3% | -29.1% | 2018-12-24 | 1.04 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.4% | -34.0% | 2019-10-02 | 0.95 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -30.2% | 2018-12-24 | 1.05 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.1% | -35.6% | 2022-06-13 | 1.05 | 568 | 46% | +13.8% | -2.1% | 12% | 2% | 121 / 173 | 18.0 | 34 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -34.1% | 2025-04-21 | 1.04 | 525 | 46% | +12.2% | -1.8% | 11% | 1% | 126 / 172 | 16.5 | 34 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -32.7% | 2025-04-21 | 1.05 | 525 | 46% | +12.2% | -1.8% | 11% | 1% | 126 / 172 | 16.5 | 34 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -35.1% | 2019-01-14 | 1.03 | 509 | 48% | +11.6% | -1.1% | 11% | 1% | 125 / 166 | 15.5 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | drift | storm | +25.5% | -35.0% | 2026-11-20 | 1.07 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm | +24.6% | -33.5% | 2026-11-20 | 1.07 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -30.8% | 2025-04-08 | 1.03 | 593 | 50% | +15.8% | +0.0% | 13% | 1% | 149 / 188 | 20.4 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.5% | -31.1% | 2026-11-20 | 1.02 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.0% | -31.1% | 2019-10-02 | 0.91 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | trend half | +21.9% | -31.1% | 2026-11-20 | 1.01 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | none | +25.4% | -33.9% | 2022-12-28 | 1.02 | 580 | 50% | +17.7% | -0.1% | 14% | 2% | 153 / 204 | 21.6 | 34 |
| G20.Q50 | daily | Caution/Exit | drift | storm | +24.8% | -40.1% | 2026-11-20 | 1.10 | 1188 | 37% | +6.8% | -2.8% | 7% | 0% | 59 / 99 | 21.5 | 35 |
| G20.Q50 | daily | Caution/Exit | monthly EW | storm | +23.8% | -38.9% | 2026-11-20 | 1.10 | 1188 | 37% | +6.8% | -2.8% | 7% | 0% | 59 / 99 | 21.5 | 35 |
| G20.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -32.3% | 2025-04-08 | 1.10 | 1074 | 39% | +7.3% | -2.4% | 7% | 0% | 70 / 106 | 20.8 | 35 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.3% | -33.2% | 2026-11-20 | 1.19 | 711 | 43% | +11.4% | -2.8% | 10% | 0% | 100 / 149 | 19.3 | 35 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -31.1% | 2026-11-20 | 1.20 | 711 | 43% | +11.4% | -2.8% | 10% | 0% | 100 / 149 | 19.3 | 35 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -30.9% | 2025-04-21 | 1.12 | 650 | 43% | +9.5% | -2.9% | 9% | 0% | 102 / 148 | 17.5 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.9% | -32.1% | 2025-04-08 | 1.13 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -29.9% | 2025-04-08 | 1.14 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -31.2% | 2025-04-04 | 1.06 | 564 | 46% | +11.1% | -1.9% | 10% | 1% | 121 / 168 | 17.4 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -28.2% | 2018-12-24 | 1.12 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.5% | -30.4% | 2019-03-07 | 1.02 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.7% | -30.0% | 2018-12-24 | 1.13 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.7% | -32.8% | 2022-05-11 | 1.12 | 591 | 47% | +13.5% | -1.3% | 11% | 2% | 125 / 177 | 19.2 | 35 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -34.6% | 2026-11-20 | 1.11 | 523 | 46% | +12.2% | -2.3% | 11% | 0% | 133 / 173 | 16.6 | 35 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -31.3% | 2026-11-20 | 1.12 | 523 | 46% | +12.2% | -2.3% | 11% | 0% | 133 / 173 | 16.6 | 35 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -29.3% | 2026-11-20 | 1.12 | 504 | 47% | +11.5% | -1.6% | 11% | 0% | 126 / 167 | 15.4 | 35 |
| G20.Q50 | month-end | Caution/Exit | drift | storm | +26.0% | -32.5% | 2026-11-20 | 1.12 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm | +25.0% | -30.2% | 2026-11-20 | 1.13 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G20.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -28.9% | 2025-04-04 | 1.11 | 618 | 49% | +15.3% | -0.1% | 13% | 2% | 149 / 191 | 21.5 | 35 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -27.7% | 2026-11-20 | 1.07 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.2% | -28.2% | 2019-02-21 | 0.95 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -27.7% | 2026-11-20 | 1.10 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | none | +28.0% | -31.3% | 2020-03-18 | 1.13 | 601 | 50% | +17.7% | +0.1% | 14% | 2% | 153 / 210 | 23.0 | 35 |
| G15.Q50 | daily | Caution/Exit | drift | storm | +25.6% | -39.6% | 2026-11-20 | 1.07 | 912 | 36% | +7.0% | -3.0% | 7% | 0% | 59 / 98 | 16.4 | 26 |
| G15.Q50 | daily | Caution/Exit | monthly EW | storm | +24.3% | -38.9% | 2026-11-20 | 1.06 | 912 | 36% | +7.0% | -3.0% | 7% | 0% | 59 / 98 | 16.4 | 26 |
| G15.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.0% | 2025-04-08 | 1.08 | 814 | 38% | +7.5% | -2.6% | 7% | 0% | 70 / 105 | 15.7 | 26 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -33.8% | 2026-11-20 | 1.15 | 546 | 42% | +11.4% | -3.1% | 11% | 1% | 100 / 144 | 14.4 | 26 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -32.1% | 2026-11-20 | 1.13 | 546 | 42% | +11.4% | -3.1% | 11% | 1% | 100 / 144 | 14.4 | 26 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -33.3% | 2025-04-21 | 1.02 | 493 | 41% | +9.0% | -3.7% | 9% | 0% | 101 / 142 | 12.8 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.4% | -31.2% | 2025-04-08 | 1.08 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -28.9% | 2026-11-20 | 1.07 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -31.4% | 2025-04-04 | 0.98 | 431 | 44% | +10.7% | -2.6% | 10% | 1% | 118 / 164 | 12.9 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.2% | -29.0% | 2018-12-24 | 1.04 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -34.8% | 2019-10-02 | 0.94 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.6% | -30.9% | 2018-12-24 | 1.06 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.8% | -38.1% | 2022-06-13 | 1.07 | 452 | 46% | +13.7% | -2.1% | 12% | 2% | 123 / 175 | 14.4 | 26 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.7% | -34.9% | 2026-11-20 | 1.04 | 406 | 46% | +11.7% | -2.3% | 11% | 0% | 124 / 168 | 12.6 | 26 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.3% | 2026-11-20 | 1.04 | 406 | 46% | +11.7% | -2.3% | 11% | 0% | 124 / 168 | 12.6 | 26 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.8% | 2016-05-13 | 1.07 | 387 | 47% | +11.3% | -1.8% | 11% | 1% | 120 / 163 | 11.6 | 26 |
| G15.Q50 | month-end | Caution/Exit | drift | storm | +25.0% | -34.8% | 2026-11-20 | 1.04 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -33.5% | 2026-11-20 | 1.05 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G15.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -29.6% | 2025-04-04 | 1.03 | 476 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 188 | 16.3 | 26 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.2% | -31.1% | 2026-11-20 | 1.00 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.7% | -30.0% | 2026-07-29 | 0.88 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | trend half | +22.7% | -31.1% | 2026-11-20 | 1.02 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | none | +27.3% | -33.5% | 2026-11-20 | 1.06 | 459 | 51% | +17.8% | +0.6% | 15% | 3% | 153 / 208 | 17.4 | 26 |
| G10.Q50 | daily | Caution/Exit | drift | storm | +26.9% | -39.5% | 2026-11-23 | 1.05 | 650 | 37% | +7.2% | -2.9% | 7% | 0% | 56 / 95 | 11.3 | 18 |
| G10.Q50 | daily | Caution/Exit | monthly EW | storm | +25.3% | -38.2% | 2026-11-23 | 1.03 | 650 | 37% | +7.2% | -2.9% | 7% | 0% | 56 / 95 | 11.3 | 18 |
| G10.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -43.3% | 2025-05-06 | 0.97 | 572 | 39% | +7.8% | -2.5% | 7% | 0% | 69 / 104 | 10.9 | 18 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.4% | -34.1% | 2025-04-11 | 1.15 | 376 | 43% | +12.2% | -2.8% | 11% | 1% | 98 / 142 | 9.7 | 18 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -33.1% | 2025-04-11 | 1.13 | 376 | 43% | +12.2% | -2.8% | 11% | 1% | 98 / 142 | 9.7 | 18 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -38.3% | 2025-04-11 | 1.07 | 335 | 43% | +10.6% | -3.1% | 10% | 0% | 99 / 141 | 8.8 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.0% | -34.3% | 2026-11-20 | 1.07 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -31.2% | 2026-11-20 | 1.05 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -33.7% | 2025-04-08 | 1.02 | 291 | 45% | +11.8% | -2.4% | 11% | 1% | 112 / 161 | 8.6 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.0% | -28.8% | 2018-12-24 | 1.01 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.5% | -36.2% | 2019-10-08 | 0.90 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -29.9% | 2018-12-24 | 1.04 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.4% | -36.7% | 2020-03-20 | 1.07 | 307 | 47% | +14.6% | -1.4% | 12% | 3% | 125 / 173 | 9.7 | 18 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.5% | -35.4% | 2026-12-21 | 0.98 | 288 | 47% | +11.7% | -2.1% | 10% | 1% | 126 / 160 | 8.6 | 18 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -33.1% | 2025-04-11 | 0.96 | 288 | 47% | +11.7% | -2.1% | 10% | 1% | 126 / 160 | 8.6 | 18 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -34.7% | 2025-04-11 | 1.01 | 273 | 49% | +11.8% | -0.2% | 10% | 1% | 127 / 157 | 8.1 | 18 |
| G10.Q50 | month-end | Caution/Exit | drift | storm | +27.7% | -34.3% | 2026-11-20 | 1.05 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm | +26.4% | -33.6% | 2026-11-20 | 1.04 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G10.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -33.9% | 2025-05-07 | 0.99 | 342 | 49% | +14.8% | -0.4% | 12% | 1% | 123 / 177 | 11.1 | 18 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.9% | -31.0% | 2026-11-20 | 0.99 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.0% | -34.4% | 2019-10-23 | 0.87 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | trend half | +24.6% | -31.0% | 2026-11-20 | 1.02 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | none | +29.5% | -33.6% | 2026-11-20 | 1.06 | 331 | 49% | +17.5% | -0.4% | 13% | 2% | 152 / 196 | 11.8 | 18 |
| G20.Q33 | daily | Caution/Exit | drift | storm | +25.1% | -37.8% | 2026-11-20 | 1.08 | 822 | 37% | +7.3% | -2.8% | 6% | 0% | 62 / 98 | 14.8 | 23 |
| G20.Q33 | daily | Caution/Exit | monthly EW | storm | +23.9% | -37.3% | 2026-11-23 | 1.07 | 822 | 37% | +7.3% | -2.8% | 6% | 0% | 62 / 98 | 14.8 | 23 |
| G20.Q33 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -32.9% | 2025-04-08 | 1.05 | 747 | 39% | +7.6% | -2.5% | 7% | 0% | 71 / 104 | 14.2 | 23 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -33.4% | 2025-04-08 | 1.10 | 478 | 42% | +11.6% | -3.2% | 10% | 0% | 102 / 147 | 12.9 | 23 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -30.8% | 2025-04-08 | 1.09 | 478 | 42% | +11.6% | -3.2% | 10% | 0% | 102 / 147 | 12.9 | 23 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -33.0% | 2025-04-04 | 1.04 | 437 | 42% | +9.3% | -3.4% | 8% | 0% | 102 / 145 | 11.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.0% | -33.3% | 2025-04-08 | 1.04 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.6% | -31.2% | 2025-04-04 | 1.02 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -33.6% | 2025-04-04 | 1.00 | 380 | 43% | +10.6% | -2.7% | 9% | 0% | 116 / 164 | 11.5 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.7% | -28.5% | 2018-12-24 | 0.98 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +16.6% | -30.1% | 2019-03-07 | 0.88 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.9% | -29.7% | 2018-12-24 | 0.99 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.3% | -31.3% | 2018-12-24 | 1.02 | 401 | 45% | +12.8% | -2.7% | 10% | 1% | 121 / 173 | 12.7 | 23 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.7% | -36.6% | 2026-11-20 | 1.02 | 355 | 45% | +12.4% | -2.4% | 11% | 0% | 130 / 173 | 11.2 | 23 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -33.9% | 2026-11-20 | 1.04 | 355 | 45% | +12.4% | -2.4% | 11% | 0% | 130 / 173 | 11.2 | 23 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -34.8% | 2026-12-22 | 1.02 | 346 | 45% | +11.5% | -2.3% | 11% | 0% | 120 / 165 | 10.5 | 23 |
| G20.Q33 | month-end | Caution/Exit | drift | storm | +23.7% | -34.2% | 2026-11-20 | 1.04 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm | +22.9% | -32.3% | 2026-11-20 | 1.04 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20.Q33 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -29.7% | 2025-04-04 | 1.01 | 443 | 47% | +14.3% | -0.7% | 12% | 1% | 123 / 185 | 15.0 | 23 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.5% | -29.6% | 2026-11-20 | 0.97 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm + trend out | +15.9% | -29.0% | 2019-02-21 | 0.84 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | trend half | +20.7% | -29.6% | 2026-11-20 | 0.99 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | none | +24.9% | -32.3% | 2026-11-20 | 1.03 | 433 | 48% | +16.7% | -0.7% | 13% | 1% | 153 / 205 | 16.2 | 23 |
| G20+Q50 | daily | Caution/Exit | drift | storm | +24.7% | -38.8% | 2026-11-20 | 1.10 | 1310 | 38% | +7.1% | -2.7% | 7% | 0% | 61 / 100 | 23.9 | 40 |
| G20+Q50 | daily | Caution/Exit | monthly EW | storm | +23.8% | -37.4% | 2026-11-20 | 1.10 | 1310 | 38% | +7.1% | -2.7% | 7% | 0% | 61 / 100 | 23.9 | 40 |
| G20+Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -33.0% | 2025-04-08 | 1.10 | 1185 | 39% | +7.7% | -2.2% | 7% | 0% | 71 / 107 | 23.1 | 40 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.9% | -33.7% | 2026-11-20 | 1.17 | 799 | 44% | +11.8% | -2.6% | 10% | 1% | 102 / 148 | 21.6 | 40 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -31.0% | 2026-11-20 | 1.17 | 799 | 44% | +11.8% | -2.6% | 10% | 1% | 102 / 148 | 21.6 | 40 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -30.6% | 2025-04-04 | 1.13 | 729 | 45% | +10.1% | -2.5% | 9% | 0% | 104 / 148 | 19.7 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.9% | -31.9% | 2025-04-08 | 1.13 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -30.1% | 2025-04-08 | 1.13 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -30.5% | 2025-04-04 | 1.06 | 631 | 46% | +11.3% | -1.8% | 10% | 0% | 123 / 167 | 19.3 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.1% | -28.1% | 2018-12-24 | 1.11 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -30.5% | 2019-03-07 | 1.01 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.7% | -29.8% | 2018-12-24 | 1.13 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.7% | -33.5% | 2022-05-11 | 1.12 | 660 | 47% | +13.8% | -1.4% | 11% | 2% | 126 / 176 | 21.2 | 40 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -35.3% | 2026-11-20 | 1.11 | 593 | 46% | +12.5% | -2.3% | 11% | 0% | 131 / 172 | 18.6 | 40 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -32.1% | 2026-11-20 | 1.12 | 593 | 46% | +12.5% | -2.3% | 11% | 0% | 131 / 172 | 18.6 | 40 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -30.6% | 2026-11-20 | 1.12 | 565 | 48% | +11.9% | -1.3% | 11% | 0% | 126 / 167 | 17.2 | 40 |
| G20+Q50 | month-end | Caution/Exit | drift | storm | +25.5% | -31.8% | 2026-11-20 | 1.12 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm | +24.7% | -29.0% | 2026-11-20 | 1.13 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| G20+Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -27.5% | 2025-04-04 | 1.12 | 686 | 51% | +15.7% | +0.5% | 13% | 1% | 151 / 191 | 24.0 | 40 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.4% | -26.3% | 2026-11-20 | 1.08 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.9% | -28.2% | 2019-02-21 | 0.95 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -27.9% | 2022-06-13 | 1.09 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | none | +27.2% | -34.1% | 2022-06-13 | 1.12 | 672 | 51% | +17.9% | +0.6% | 14% | 2% | 153 / 209 | 25.6 | 40 |
| Q30.G33 | daily | Caution/Exit | drift | storm | +24.0% | -40.3% | 2026-11-20 | 1.09 | 1168 | 38% | +7.0% | -2.6% | 6% | 0% | 62 / 102 | 21.8 | 34 |
| Q30.G33 | daily | Caution/Exit | monthly EW | storm | +23.1% | -38.8% | 2026-11-20 | 1.08 | 1168 | 38% | +7.0% | -2.6% | 6% | 0% | 62 / 102 | 21.8 | 34 |
| Q30.G33 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -30.2% | 2026-11-20 | 1.08 | 1059 | 40% | +7.4% | -2.1% | 6% | 0% | 74 / 109 | 21.1 | 34 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.0% | -35.3% | 2026-11-20 | 1.16 | 698 | 43% | +10.8% | -2.5% | 9% | 0% | 104 / 149 | 19.0 | 34 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.9% | -32.1% | 2026-11-20 | 1.16 | 698 | 43% | +10.8% | -2.5% | 9% | 0% | 104 / 149 | 19.0 | 34 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -28.4% | 2025-04-04 | 1.07 | 640 | 43% | +8.5% | -2.7% | 8% | 0% | 104 / 147 | 17.2 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.9% | -32.7% | 2026-11-20 | 1.11 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.5% | -28.5% | 2026-11-20 | 1.10 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -29.6% | 2025-04-04 | 1.01 | 557 | 45% | +10.1% | -2.0% | 8% | 0% | 123 / 167 | 17.0 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.7% | -25.7% | 2018-12-24 | 1.06 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.7% | -27.9% | 2019-03-07 | 0.96 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.2% | -26.8% | 2018-12-24 | 1.09 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.4% | -29.8% | 2020-03-18 | 1.11 | 585 | 47% | +12.7% | -1.6% | 10% | 2% | 126 / 177 | 18.9 | 34 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.7% | -33.1% | 2026-11-20 | 1.13 | 499 | 48% | +12.9% | -1.1% | 10% | 0% | 138 / 179 | 16.4 | 34 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -29.2% | 2026-11-20 | 1.15 | 499 | 48% | +12.9% | -1.1% | 10% | 0% | 138 / 179 | 16.4 | 34 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -28.2% | 2025-04-04 | 1.13 | 485 | 49% | +11.7% | -0.5% | 10% | 0% | 133 / 172 | 15.3 | 34 |
| Q30.G33 | month-end | Caution/Exit | drift | storm | +25.7% | -31.2% | 2026-11-20 | 1.14 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm | +24.6% | -29.2% | 2026-11-20 | 1.14 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| Q30.G33 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -28.3% | 2025-04-04 | 1.12 | 601 | 51% | +15.9% | +0.7% | 13% | 1% | 153 / 200 | 22.0 | 34 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.5% | -26.7% | 2026-11-20 | 1.09 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.2% | -28.1% | 2019-03-07 | 0.98 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -26.7% | 2026-11-20 | 1.12 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | none | +27.1% | -31.2% | 2020-03-18 | 1.13 | 579 | 52% | +18.8% | +0.9% | 15% | 2% | 154 / 220 | 23.3 | 34 |
| G20 | daily | Caution/Exit | drift | storm | +25.3% | -36.6% | 2026-11-20 | 1.16 | 2014 | 38% | +7.8% | -2.8% | 7% | 0% | 58 / 100 | 36.9 | 68 |
| G20 | daily | Caution/Exit | monthly EW | storm | +24.3% | -34.9% | 2026-11-20 | 1.16 | 2014 | 38% | +7.8% | -2.8% | 7% | 0% | 58 / 100 | 36.9 | 68 |
| G20 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -31.2% | 2025-04-08 | 1.15 | 1789 | 40% | +8.3% | -2.3% | 7% | 0% | 71 / 109 | 35.5 | 68 |
| G20 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -32.5% | 2026-11-20 | 1.16 | 1254 | 43% | +11.9% | -2.6% | 10% | 1% | 104 / 149 | 34.2 | 68 |
| G20 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -30.0% | 2025-04-08 | 1.16 | 1254 | 43% | +11.9% | -2.6% | 10% | 1% | 104 / 149 | 34.2 | 68 |
| G20 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -28.9% | 2025-04-04 | 1.13 | 1146 | 44% | +10.6% | -2.6% | 10% | 0% | 105 / 149 | 31.2 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.5% | -31.2% | 2025-04-08 | 1.14 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -29.4% | 2025-04-08 | 1.15 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -28.7% | 2025-04-08 | 1.10 | 980 | 47% | +12.4% | -1.6% | 11% | 1% | 123 / 170 | 30.5 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.9% | -26.0% | 2023-04-26 | 1.13 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -27.5% | 2019-02-13 | 1.04 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.5% | -29.5% | 2022-06-13 | 1.16 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.7% | -34.7% | 2022-06-13 | 1.16 | 1023 | 47% | +14.6% | -1.5% | 11% | 2% | 127 / 178 | 33.4 | 68 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.5% | -34.1% | 2026-11-20 | 1.15 | 901 | 46% | +13.9% | -1.9% | 12% | 1% | 129 / 173 | 28.5 | 68 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -29.9% | 2026-11-20 | 1.16 | 901 | 46% | +13.9% | -1.9% | 12% | 1% | 129 / 173 | 28.5 | 68 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -28.2% | 2025-04-04 | 1.15 | 854 | 48% | +13.3% | -1.0% | 12% | 1% | 126 / 169 | 26.4 | 68 |
| G20 | month-end | Caution/Exit | drift | storm | +25.0% | -31.3% | 2026-11-20 | 1.12 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20 | month-end | Caution/Exit | monthly EW | storm | +24.1% | -28.1% | 2026-11-20 | 1.13 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -27.5% | 2025-04-08 | 1.11 | 1011 | 51% | +15.9% | +0.4% | 13% | 1% | 150 / 191 | 35.3 | 68 |
| G20 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.2% | -25.8% | 2026-11-20 | 1.09 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -27.0% | 2019-02-13 | 0.98 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20 | month-end | Caution/Exit | monthly EW | trend half | +22.4% | -28.9% | 2022-06-16 | 1.10 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20 | month-end | Caution/Exit | monthly EW | none | +26.4% | -34.5% | 2020-03-18 | 1.10 | 992 | 51% | +18.1% | +0.5% | 14% | 2% | 153 / 207 | 37.5 | 68 |
| G20.Q50.G50 | daily | Caution/Exit | drift | storm | +28.8% | -42.4% | 2026-11-20 | 1.11 | 665 | 36% | +7.1% | -3.0% | 7% | 0% | 54 / 94 | 11.5 | 18 |
| G20.Q50.G50 | daily | Caution/Exit | monthly EW | storm | +27.4% | -41.2% | 2026-11-20 | 1.09 | 665 | 36% | +7.1% | -3.0% | 7% | 0% | 54 / 94 | 11.5 | 18 |
| G20.Q50.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -43.1% | 2025-05-06 | 1.03 | 585 | 38% | +7.6% | -2.5% | 7% | 0% | 69 / 102 | 11.0 | 18 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.9% | -35.0% | 2026-11-20 | 1.22 | 383 | 43% | +12.4% | -2.3% | 11% | 0% | 98 / 143 | 10.0 | 18 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.4% | -31.8% | 2026-11-20 | 1.21 | 383 | 43% | +12.4% | -2.3% | 11% | 0% | 98 / 143 | 10.0 | 18 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -35.8% | 2025-04-11 | 1.10 | 343 | 41% | +9.7% | -3.1% | 10% | 0% | 99 / 141 | 8.9 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.9% | -35.6% | 2026-11-20 | 1.13 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -33.5% | 2026-11-20 | 1.12 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -33.2% | 2026-11-20 | 1.03 | 303 | 43% | +10.6% | -2.7% | 10% | 1% | 112 / 159 | 8.8 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.4% | -30.4% | 2026-11-20 | 1.08 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -33.9% | 2019-10-08 | 0.98 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.6% | -30.4% | 2026-11-20 | 1.10 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.0% | -35.3% | 2022-06-13 | 1.11 | 319 | 48% | +14.4% | -0.6% | 12% | 2% | 125 / 172 | 10.1 | 18 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -35.1% | 2026-12-21 | 1.01 | 297 | 46% | +11.2% | -2.3% | 10% | 0% | 124 / 159 | 8.8 | 18 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -32.1% | 2026-11-20 | 1.01 | 297 | 46% | +11.2% | -2.3% | 10% | 0% | 124 / 159 | 8.8 | 18 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -33.5% | 2025-04-11 | 1.03 | 284 | 48% | +11.1% | -1.0% | 10% | 1% | 120 / 156 | 8.3 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | drift | storm | +29.5% | -33.6% | 2026-11-20 | 1.10 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -33.2% | 2026-11-20 | 1.10 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -33.9% | 2025-05-07 | 1.04 | 341 | 49% | +15.2% | -0.4% | 11% | 1% | 123 / 179 | 11.1 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -30.2% | 2026-11-05 | 1.05 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.8% | -33.1% | 2019-10-23 | 0.93 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | trend half | +26.6% | -30.2% | 2026-11-05 | 1.08 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | none | +31.8% | -33.2% | 2026-11-20 | 1.12 | 327 | 51% | +18.3% | +0.4% | 13% | 2% | 152 / 199 | 11.9 | 18 |
| G25.Q50.G50 | daily | Caution/Exit | drift | storm | +25.2% | -46.2% | 2026-11-23 | 1.03 | 812 | 36% | +6.6% | -3.2% | 6% | 0% | 54 / 93 | 13.8 | 22 |
| G25.Q50.G50 | daily | Caution/Exit | monthly EW | storm | +23.9% | -45.3% | 2026-11-23 | 1.01 | 812 | 36% | +6.6% | -3.2% | 6% | 0% | 54 / 93 | 13.8 | 22 |
| G25.Q50.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -37.7% | 2025-05-06 | 1.00 | 715 | 37% | +7.2% | -2.7% | 7% | 0% | 69 / 101 | 13.3 | 22 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -41.6% | 2026-11-20 | 1.14 | 472 | 42% | +12.0% | -2.9% | 11% | 0% | 98 / 143 | 12.3 | 22 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -39.0% | 2026-11-20 | 1.14 | 472 | 42% | +12.0% | -2.9% | 11% | 0% | 98 / 143 | 12.3 | 22 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -44.1% | 2025-06-10 | 1.00 | 421 | 42% | +9.5% | -3.6% | 9% | 0% | 100 / 142 | 11.0 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.5% | -39.2% | 2026-11-20 | 1.07 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -37.1% | 2026-11-20 | 1.06 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -34.7% | 2025-04-08 | 0.96 | 372 | 43% | +10.4% | -2.9% | 10% | 1% | 110 / 159 | 10.8 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.1% | -34.2% | 2026-11-20 | 1.02 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.6% | -35.0% | 2019-10-08 | 0.92 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.2% | -34.2% | 2026-11-20 | 1.03 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.5% | -37.1% | 2026-11-20 | 1.05 | 390 | 46% | +13.7% | -2.3% | 12% | 2% | 121 / 171 | 12.2 | 22 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.7% | -36.4% | 2026-11-23 | 1.01 | 351 | 45% | +12.1% | -2.3% | 11% | 0% | 119 / 164 | 10.7 | 22 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -33.9% | 2026-11-23 | 1.02 | 351 | 45% | +12.1% | -2.3% | 11% | 0% | 119 / 164 | 10.7 | 22 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -35.4% | 2025-04-11 | 1.02 | 334 | 47% | +11.5% | -1.4% | 10% | 1% | 118 / 160 | 10.0 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | drift | storm | +25.8% | -35.7% | 2026-11-20 | 1.03 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm | +25.2% | -35.0% | 2026-11-20 | 1.03 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -34.0% | 2025-04-08 | 1.00 | 414 | 47% | +13.8% | -0.7% | 11% | 2% | 122 / 176 | 13.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -32.5% | 2026-11-20 | 0.98 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -32.4% | 2026-11-05 | 0.86 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -32.5% | 2026-11-20 | 1.01 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | none | +28.6% | -35.0% | 2026-11-20 | 1.06 | 398 | 49% | +16.5% | -0.5% | 13% | 3% | 149 / 196 | 14.3 | 22 |
| G20.Q50.B50 | daily | Caution/Exit | drift | storm | +28.0% | -41.5% | 2026-11-20 | 1.09 | 667 | 36% | +7.3% | -3.0% | 6% | 0% | 54 / 93 | 11.3 | 18 |
| G20.Q50.B50 | daily | Caution/Exit | monthly EW | storm | +26.1% | -40.3% | 2026-11-20 | 1.06 | 667 | 36% | +7.3% | -3.0% | 6% | 0% | 54 / 93 | 11.3 | 18 |
| G20.Q50.B50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -37.5% | 2026-12-31 | 1.04 | 585 | 37% | +7.8% | -2.6% | 7% | 0% | 69 / 101 | 10.8 | 18 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.5% | -33.8% | 2026-11-20 | 1.24 | 387 | 43% | +13.4% | -3.0% | 12% | 0% | 98 / 142 | 10.1 | 18 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.1% | -31.0% | 2025-04-21 | 1.22 | 387 | 43% | +13.4% | -3.0% | 12% | 0% | 98 / 142 | 10.1 | 18 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -33.3% | 2025-04-21 | 1.12 | 349 | 41% | +10.3% | -3.7% | 10% | 0% | 99 / 139 | 8.9 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.2% | -35.1% | 2026-11-20 | 1.13 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.7% | -32.7% | 2026-11-20 | 1.10 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -33.0% | 2025-04-04 | 1.02 | 299 | 42% | +11.8% | -2.9% | 11% | 1% | 111 / 160 | 8.8 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -31.0% | 2026-11-05 | 1.05 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.2% | -37.9% | 2019-10-22 | 0.94 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.1% | -31.8% | 2018-12-24 | 1.05 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.2% | -37.0% | 2020-03-23 | 1.09 | 316 | 47% | +15.8% | -2.1% | 13% | 3% | 123 / 173 | 10.0 | 18 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.2% | -33.1% | 2026-12-21 | 1.09 | 295 | 46% | +12.6% | -2.4% | 12% | 0% | 124 / 166 | 9.1 | 18 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.0% | -31.8% | 2018-12-24 | 1.08 | 295 | 46% | +12.6% | -2.4% | 12% | 0% | 124 / 166 | 9.1 | 18 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -32.3% | 2025-04-21 | 1.15 | 283 | 47% | +12.3% | -1.7% | 11% | 1% | 120 / 161 | 8.5 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | drift | storm | +27.0% | -35.2% | 2026-11-20 | 1.06 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -34.3% | 2026-11-20 | 1.05 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -32.4% | 2016-02-09 | 0.96 | 341 | 49% | +14.9% | -0.5% | 11% | 2% | 122 / 180 | 11.2 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.3% | -31.4% | 2026-11-05 | 1.00 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.6% | -34.3% | 2020-05-28 | 0.88 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -31.4% | 2026-11-05 | 1.02 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | none | +28.4% | -34.3% | 2026-11-20 | 1.06 | 329 | 50% | +18.0% | +0.0% | 13% | 2% | 151 / 200 | 12.0 | 18 |
| G10.Q75 | daily | Caution/Exit | drift | storm | +26.1% | -43.4% | 2026-11-23 | 1.06 | 887 | 37% | +7.7% | -2.8% | 7% | 0% | 56 / 97 | 15.7 | 26 |
| G10.Q75 | daily | Caution/Exit | monthly EW | storm | +25.3% | -42.1% | 2026-11-23 | 1.05 | 887 | 37% | +7.7% | -2.8% | 7% | 0% | 56 / 97 | 15.7 | 26 |
| G10.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -38.1% | 2025-04-10 | 1.06 | 784 | 39% | +8.5% | -2.4% | 8% | 0% | 70 / 105 | 15.1 | 26 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.2% | -36.7% | 2025-04-21 | 1.15 | 529 | 45% | +13.8% | -2.2% | 12% | 1% | 103 / 148 | 14.3 | 26 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -35.6% | 2025-04-21 | 1.15 | 529 | 45% | +13.8% | -2.2% | 12% | 1% | 103 / 148 | 14.3 | 26 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -39.4% | 2025-04-21 | 1.09 | 477 | 46% | +12.3% | -2.2% | 12% | 0% | 105 / 149 | 13.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.8% | -31.7% | 2025-04-08 | 1.15 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -30.9% | 2025-04-07 | 1.15 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -33.6% | 2025-04-08 | 1.08 | 408 | 48% | +14.1% | -0.9% | 12% | 0% | 123 / 168 | 12.6 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.4% | -28.7% | 2025-04-07 | 1.12 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.9% | -32.8% | 2019-10-02 | 1.02 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.8% | -28.9% | 2025-04-07 | 1.13 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.3% | -37.0% | 2020-03-20 | 1.15 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.4% | -26.3% | 2023-05-02 | 1.03 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.7% | -28.0% | 2025-04-04 | 1.09 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.3% | -28.1% | 2022-08-26 | 1.02 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.7% | -25.1% | 2026-11-05 | 1.06 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.9% | -31.3% | 2023-02-21 | 1.23 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.5% | -30.9% | 2025-04-07 | 1.16 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.3% | -30.9% | 2025-04-07 | 1.14 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.4% | -31.5% | 2020-04-03 | 1.13 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.6% | -31.6% | 2020-04-03 | 1.15 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.9% | -38.7% | 2020-04-03 | 1.19 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.8% | -31.6% | 2020-04-03 | 1.17 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.2% | -38.8% | 2020-04-03 | 1.21 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.8% | -39.7% | 2020-04-03 | 1.20 | 495 | 48% | +16.3% | -0.8% | 14% | 2% | 123 / 168 | 14.9 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.1% | -30.9% | 2025-04-07 | 1.16 | 506 | 50% | +15.9% | -0.2% | 12% | 2% | 106 / 157 | 14.4 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.6% | -34.6% | 2020-04-03 | 1.21 | 506 | 50% | +15.9% | -0.2% | 12% | 2% | 106 / 157 | 14.4 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +33.3% | -34.7% | 2020-04-03 | 1.22 | 506 | 50% | +15.9% | -0.2% | 12% | 2% | 106 / 157 | 14.4 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.4% | -35.6% | 2020-04-03 | 1.22 | 506 | 50% | +15.9% | -0.2% | 12% | 2% | 106 / 157 | 14.4 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.0% | -30.9% | 2025-04-07 | 1.14 | 438 | 48% | +16.6% | -0.8% | 13% | 2% | 134 / 180 | 14.2 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.7% | -30.9% | 2025-04-07 | 1.27 | 438 | 48% | +16.6% | -0.8% | 13% | 2% | 134 / 180 | 14.2 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.3% | -30.9% | 2025-04-07 | 1.28 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.1% | -31.3% | 2023-02-21 | 1.11 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.1% | -32.2% | 2023-10-26 | 1.16 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.5% | -31.3% | 2023-02-21 | 1.14 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.1% | -31.3% | 2023-02-21 | 1.11 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.9% | -31.3% | 2023-02-21 | 1.15 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.6% | -31.0% | 2023-10-26 | 1.13 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.4% | -31.0% | 2023-10-26 | 1.26 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.5% | -32.2% | 2023-10-26 | 1.30 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.5% | -30.9% | 2025-04-07 | 1.28 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.4% | -31.0% | 2023-10-26 | 1.26 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.3% | -31.0% | 2023-10-26 | 1.30 | 430 | 49% | +16.8% | -0.4% | 13% | 2% | 132 / 178 | 14.0 | 26 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -35.6% | 2026-11-23 | 1.00 | 419 | 47% | +12.5% | -1.4% | 11% | 1% | 126 / 163 | 12.6 | 26 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -34.1% | 2025-04-11 | 1.00 | 419 | 47% | +12.5% | -1.4% | 11% | 1% | 126 / 163 | 12.6 | 26 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -35.4% | 2025-04-11 | 1.04 | 398 | 50% | +12.6% | +0.1% | 11% | 1% | 124 / 162 | 11.8 | 26 |
| G10.Q75 | month-end | Caution/Exit | drift | storm | +27.8% | -33.4% | 2026-11-20 | 1.09 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm | +26.8% | -32.0% | 2026-11-20 | 1.08 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -33.1% | 2025-04-08 | 1.05 | 456 | 51% | +16.1% | +0.3% | 12% | 1% | 151 / 183 | 15.3 | 26 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -29.4% | 2026-11-20 | 1.04 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -34.4% | 2019-10-02 | 0.93 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | trend half | +24.7% | -29.4% | 2026-11-20 | 1.06 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | none | +29.5% | -34.5% | 2020-03-18 | 1.08 | 449 | 51% | +18.1% | +0.4% | 13% | 2% | 153 / 198 | 16.2 | 26 |
| G10.Q67 | daily | Caution/Exit | drift | storm | +26.6% | -43.3% | 2026-11-23 | 1.07 | 810 | 37% | +7.7% | -2.7% | 7% | 0% | 56 / 97 | 14.4 | 24 |
| G10.Q67 | daily | Caution/Exit | monthly EW | storm | +25.6% | -41.7% | 2026-11-23 | 1.06 | 810 | 37% | +7.7% | -2.7% | 7% | 0% | 56 / 97 | 14.4 | 24 |
| G10.Q67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -37.8% | 2025-04-10 | 1.07 | 718 | 39% | +8.3% | -2.3% | 8% | 0% | 70 / 105 | 13.8 | 24 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -36.7% | 2025-04-21 | 1.16 | 488 | 45% | +13.4% | -2.2% | 12% | 1% | 100 / 148 | 13.2 | 24 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -35.7% | 2025-04-21 | 1.15 | 488 | 45% | +13.4% | -2.2% | 12% | 1% | 100 / 148 | 13.2 | 24 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -39.8% | 2025-04-21 | 1.14 | 439 | 46% | +12.0% | -2.2% | 11% | 0% | 104 / 149 | 12.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.1% | -33.7% | 2026-11-20 | 1.13 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -31.8% | 2026-11-20 | 1.12 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -34.2% | 2025-04-08 | 1.08 | 376 | 48% | +13.7% | -1.1% | 12% | 1% | 123 / 169 | 11.7 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -29.3% | 2026-11-20 | 1.07 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.7% | -31.7% | 2019-10-08 | 0.96 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.8% | -29.3% | 2026-11-20 | 1.09 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.6% | -36.0% | 2020-03-20 | 1.12 | 397 | 49% | +16.2% | -0.4% | 14% | 3% | 128 / 179 | 13.0 | 24 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.5% | -35.0% | 2025-04-11 | 1.00 | 374 | 48% | +12.5% | -0.9% | 11% | 1% | 126 / 164 | 11.4 | 24 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.7% | -33.9% | 2025-04-11 | 1.00 | 374 | 48% | +12.5% | -0.9% | 11% | 1% | 126 / 164 | 11.4 | 24 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -35.5% | 2025-04-11 | 1.05 | 353 | 51% | +12.9% | +0.3% | 11% | 1% | 126 / 164 | 10.7 | 24 |
| G10.Q67 | month-end | Caution/Exit | drift | storm | +27.6% | -34.0% | 2026-11-20 | 1.08 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -32.9% | 2026-11-20 | 1.07 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G10.Q67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.0% | 2025-05-07 | 1.04 | 417 | 50% | +15.5% | +0.0% | 12% | 1% | 123 / 183 | 13.9 | 24 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.0% | -30.3% | 2026-11-20 | 1.02 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.1% | -33.6% | 2019-10-02 | 0.90 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | trend half | +24.5% | -30.3% | 2026-11-20 | 1.04 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | none | +29.3% | -32.9% | 2026-11-20 | 1.08 | 407 | 50% | +17.8% | +0.0% | 13% | 2% | 152 / 199 | 14.8 | 24 |
| G15.Q75 | daily | Caution/Exit | drift | storm | +26.4% | -39.5% | 2026-11-20 | 1.13 | 1245 | 37% | +7.9% | -2.8% | 7% | 0% | 60 / 99 | 22.6 | 39 |
| G15.Q75 | daily | Caution/Exit | monthly EW | storm | +25.5% | -38.5% | 2026-11-20 | 1.13 | 1245 | 37% | +7.9% | -2.8% | 7% | 0% | 60 / 99 | 22.6 | 39 |
| G15.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -32.9% | 2025-04-08 | 1.13 | 1108 | 39% | +8.6% | -2.4% | 8% | 0% | 72 / 107 | 21.7 | 39 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -33.9% | 2026-11-20 | 1.17 | 765 | 44% | +12.9% | -2.8% | 11% | 1% | 102 / 149 | 20.9 | 39 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -31.6% | 2026-11-20 | 1.16 | 765 | 44% | +12.9% | -2.8% | 11% | 1% | 102 / 149 | 20.9 | 39 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -31.4% | 2025-04-04 | 1.11 | 697 | 44% | +10.8% | -3.1% | 10% | 0% | 104 / 149 | 18.9 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.6% | -32.3% | 2025-04-04 | 1.16 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -30.1% | 2025-04-04 | 1.16 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -30.6% | 2025-04-04 | 1.11 | 598 | 46% | +13.0% | -2.1% | 11% | 1% | 121 / 169 | 18.4 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -27.4% | 2025-04-04 | 1.14 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.3% | -35.8% | 2019-10-02 | 1.04 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.1% | -30.5% | 2022-06-13 | 1.16 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.4% | -37.7% | 2022-06-13 | 1.16 | 621 | 47% | +16.2% | -2.0% | 12% | 2% | 126 / 179 | 20.3 | 39 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.1% | -36.9% | 2026-11-20 | 1.11 | 574 | 46% | +13.7% | -1.9% | 11% | 1% | 126 / 172 | 18.0 | 39 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.4% | -33.8% | 2026-11-20 | 1.12 | 574 | 46% | +13.7% | -1.9% | 11% | 1% | 126 / 172 | 18.0 | 39 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.6% | 2026-11-23 | 1.14 | 544 | 48% | +13.3% | -1.0% | 12% | 1% | 125 / 169 | 16.8 | 39 |
| G15.Q75 | month-end | Caution/Exit | drift | storm | +26.4% | -32.7% | 2026-11-20 | 1.10 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm | +25.3% | -30.4% | 2026-11-20 | 1.10 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -29.9% | 2025-04-04 | 1.08 | 638 | 49% | +16.5% | -0.0% | 13% | 1% | 150 / 189 | 22.0 | 39 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.3% | -27.8% | 2026-11-20 | 1.06 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.0% | -28.4% | 2019-10-02 | 0.95 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | trend half | +23.5% | -30.2% | 2022-09-26 | 1.07 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | none | +27.8% | -36.1% | 2020-03-18 | 1.09 | 628 | 50% | +18.5% | +0.0% | 14% | 2% | 152 / 204 | 23.3 | 39 |
| G15.Q67 | daily | Caution/Exit | drift | storm | +25.9% | -41.1% | 2026-11-20 | 1.10 | 1136 | 36% | +7.6% | -2.9% | 7% | 0% | 58 / 99 | 20.5 | 35 |
| G15.Q67 | daily | Caution/Exit | monthly EW | storm | +24.7% | -40.2% | 2026-11-20 | 1.09 | 1136 | 36% | +7.6% | -2.9% | 7% | 0% | 58 / 99 | 20.5 | 35 |
| G15.Q67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -33.0% | 2025-04-08 | 1.11 | 1016 | 38% | +8.3% | -2.5% | 7% | 0% | 70 / 106 | 19.7 | 35 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.8% | -34.5% | 2026-11-20 | 1.15 | 698 | 43% | +12.3% | -2.8% | 11% | 1% | 102 / 148 | 18.8 | 35 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -32.5% | 2026-11-20 | 1.13 | 698 | 43% | +12.3% | -2.8% | 11% | 1% | 102 / 148 | 18.8 | 35 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -31.3% | 2025-04-04 | 1.09 | 631 | 44% | +10.4% | -2.9% | 10% | 0% | 104 / 148 | 17.0 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.7% | -31.3% | 2025-04-04 | 1.13 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -29.3% | 2025-04-04 | 1.12 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -30.6% | 2025-04-04 | 1.07 | 543 | 46% | +12.4% | -2.1% | 11% | 1% | 121 / 168 | 16.7 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -27.3% | 2018-12-24 | 1.10 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.2% | -35.3% | 2019-10-02 | 1.00 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.0% | -29.9% | 2022-06-13 | 1.12 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.2% | -37.2% | 2022-06-13 | 1.12 | 570 | 46% | +15.1% | -2.1% | 12% | 2% | 125 / 177 | 18.4 | 35 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.0% | -36.2% | 2026-11-20 | 1.11 | 520 | 47% | +13.4% | -1.7% | 11% | 1% | 126 / 172 | 16.4 | 35 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -33.4% | 2026-11-20 | 1.11 | 520 | 47% | +13.4% | -1.7% | 11% | 1% | 126 / 172 | 16.4 | 35 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.5% | 2025-04-04 | 1.15 | 490 | 49% | +13.4% | -0.5% | 11% | 1% | 125 / 171 | 15.3 | 35 |
| G15.Q67 | month-end | Caution/Exit | drift | storm | +26.4% | -32.5% | 2026-11-20 | 1.10 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm | +25.2% | -30.5% | 2026-11-20 | 1.09 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G15.Q67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -29.8% | 2025-04-04 | 1.09 | 583 | 50% | +16.4% | +0.0% | 13% | 1% | 123 / 188 | 20.0 | 35 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.1% | -28.0% | 2026-11-20 | 1.05 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.7% | -27.6% | 2019-02-13 | 0.94 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -28.7% | 2022-06-13 | 1.05 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | none | +27.1% | -34.8% | 2020-03-18 | 1.06 | 574 | 50% | +18.2% | +0.1% | 13% | 2% | 152 / 203 | 21.3 | 35 |
| G20.Q75.G50 | daily | Caution/Exit | drift | storm | +27.3% | -43.9% | 2026-11-23 | 1.10 | 898 | 38% | +8.1% | -2.7% | 8% | 0% | 57 / 97 | 16.0 | 27 |
| G20.Q75.G50 | daily | Caution/Exit | monthly EW | storm | +26.5% | -43.1% | 2026-11-23 | 1.10 | 898 | 38% | +8.1% | -2.7% | 8% | 0% | 57 / 97 | 16.0 | 27 |
| G20.Q75.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -37.9% | 2025-04-10 | 1.10 | 793 | 39% | +8.8% | -2.2% | 8% | 0% | 71 / 106 | 15.3 | 27 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -35.3% | 2025-04-21 | 1.13 | 539 | 44% | +12.5% | -2.2% | 11% | 1% | 101 / 145 | 14.3 | 27 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -34.4% | 2025-04-21 | 1.13 | 539 | 44% | +12.5% | -2.2% | 11% | 1% | 101 / 145 | 14.3 | 27 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -38.2% | 2025-04-21 | 1.11 | 484 | 45% | +11.4% | -2.2% | 11% | 0% | 102 / 146 | 12.9 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.9% | -31.7% | 2025-04-08 | 1.13 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -30.2% | 2025-04-07 | 1.14 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -32.6% | 2025-04-08 | 1.10 | 415 | 47% | +13.3% | -1.7% | 12% | 0% | 123 / 165 | 12.5 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.6% | 2025-04-07 | 1.10 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.1% | -32.8% | 2019-10-02 | 0.99 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.2% | -28.3% | 2022-06-13 | 1.12 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.9% | -34.2% | 2020-03-20 | 1.14 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.9% | -26.5% | 2026-11-05 | 1.02 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.1% | -27.8% | 2026-11-20 | 1.07 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.9% | -27.5% | 2022-08-26 | 1.01 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.2% | -24.5% | 2026-11-05 | 1.05 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.4% | -31.5% | 2023-05-02 | 1.22 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.1% | -30.2% | 2025-04-07 | 1.16 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +28.9% | -30.2% | 2025-04-07 | 1.13 | 438 | 47% | +15.7% | -1.2% | 13% | 2% | 128 / 175 | 14.0 | 27 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -34.8% | 2025-04-11 | 1.05 | 423 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 164 | 12.8 | 27 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -33.2% | 2025-04-11 | 1.05 | 423 | 47% | +13.5% | -1.5% | 11% | 1% | 126 / 164 | 12.8 | 27 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -34.5% | 2025-04-11 | 1.09 | 402 | 50% | +13.7% | -0.0% | 11% | 0% | 125 / 163 | 12.0 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | drift | storm | +28.1% | -33.8% | 2026-11-20 | 1.10 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm | +27.1% | -32.8% | 2026-11-20 | 1.10 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -33.0% | 2025-04-08 | 1.10 | 450 | 51% | +17.3% | +0.3% | 13% | 1% | 151 / 187 | 15.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -30.2% | 2026-11-20 | 1.05 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.6% | -33.7% | 2019-10-02 | 0.93 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | trend half | +24.9% | -30.2% | 2026-11-20 | 1.07 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | none | +29.8% | -33.5% | 2020-03-18 | 1.10 | 445 | 51% | +19.0% | +0.4% | 14% | 2% | 153 / 202 | 16.4 | 27 |
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.9% | -42.8% | 2026-11-23 | 1.12 | 900 | 37% | +8.1% | -2.7% | 8% | 0% | 56 / 98 | 16.1 | 27 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -41.8% | 2026-11-23 | 1.11 | 900 | 37% | +8.1% | -2.7% | 8% | 0% | 56 / 98 | 16.1 | 27 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -38.1% | 2025-04-10 | 1.12 | 793 | 39% | +9.0% | -2.3% | 8% | 0% | 75 / 107 | 15.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.5% | -36.1% | 2025-04-21 | 1.16 | 536 | 44% | +13.4% | -2.2% | 12% | 1% | 103 / 148 | 14.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -35.1% | 2025-04-21 | 1.17 | 536 | 44% | +13.4% | -2.2% | 12% | 1% | 103 / 148 | 14.5 | 27 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -39.3% | 2025-04-21 | 1.13 | 481 | 45% | +12.1% | -2.2% | 11% | 0% | 105 / 149 | 13.1 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -32.6% | 2025-04-08 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -31.1% | 2025-04-07 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -33.5% | 2025-04-08 | 1.13 | 409 | 48% | +14.3% | -0.6% | 13% | 0% | 125 / 170 | 12.7 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.0% | -28.8% | 2025-04-07 | 1.14 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.8% | 2019-10-02 | 1.04 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.5% | -29.0% | 2025-04-07 | 1.16 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.4% | -34.2% | 2020-03-20 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.9% | -26.5% | 2026-11-05 | 1.05 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.2% | -28.0% | 2025-04-04 | 1.11 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.9% | -27.0% | 2022-08-26 | 1.04 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.3% | -24.5% | 2026-11-05 | 1.12 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.9% | -31.1% | 2025-04-07 | 1.26 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.3% | -31.1% | 2025-04-07 | 1.19 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.1% | -31.1% | 2025-04-07 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.9% | -31.1% | 2025-04-07 | 1.15 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.3% | -31.1% | 2025-04-07 | 1.18 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +32.3% | -32.1% | 2020-04-03 | 1.22 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +30.7% | -31.2% | 2025-04-21 | 1.21 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.7% | -32.6% | 2025-04-21 | 1.24 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +33.2% | -33.1% | 2020-04-03 | 1.22 | 490 | 49% | +16.5% | -0.4% | 13% | 2% | 126 / 172 | 15.0 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.8% | -31.1% | 2025-04-07 | 1.18 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.9% | -31.8% | 2025-04-21 | 1.23 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +33.8% | -32.6% | 2025-04-21 | 1.24 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.7% | -32.8% | 2025-04-21 | 1.24 | 501 | 50% | +16.1% | +0.2% | 12% | 2% | 108 / 161 | 14.6 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.7% | -31.1% | 2025-04-07 | 1.17 | 439 | 49% | +17.0% | -0.4% | 13% | 2% | 137 / 182 | 14.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.7% | -31.1% | 2025-04-07 | 1.30 | 439 | 49% | +17.0% | -0.4% | 13% | 2% | 137 / 182 | 14.4 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +36.3% | -31.1% | 2025-04-07 | 1.31 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.0% | -31.1% | 2025-04-07 | 1.13 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.0% | -31.7% | 2023-10-26 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.3% | -31.1% | 2025-04-07 | 1.17 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.0% | -31.1% | 2025-04-07 | 1.13 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.8% | -31.1% | 2025-04-07 | 1.18 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.5% | -31.1% | 2025-04-07 | 1.16 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.5% | -31.1% | 2025-04-07 | 1.28 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.6% | -31.7% | 2023-10-26 | 1.33 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +36.6% | -31.1% | 2025-04-07 | 1.31 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +37.5% | -31.1% | 2025-04-07 | 1.28 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.4% | -31.1% | 2025-04-07 | 1.33 | 430 | 49% | +17.2% | -0.3% | 13% | 2% | 132 / 180 | 14.2 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -35.5% | 2026-11-23 | 1.06 | 420 | 48% | +13.8% | -1.0% | 11% | 1% | 126 / 166 | 12.8 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -34.1% | 2025-04-11 | 1.06 | 420 | 48% | +13.8% | -1.0% | 11% | 1% | 126 / 166 | 12.8 | 27 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -35.4% | 2025-04-11 | 1.09 | 398 | 51% | +14.0% | +0.3% | 12% | 1% | 126 / 165 | 12.1 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.7% | -33.1% | 2025-04-08 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.7% | -31.3% | 2025-04-07 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -33.0% | 2025-04-08 | 1.11 | 455 | 51% | +17.3% | +0.4% | 13% | 1% | 151 / 188 | 15.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.2% | -28.5% | 2026-11-20 | 1.07 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -35.0% | 2019-10-02 | 0.96 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.5% | -29.1% | 2018-12-24 | 1.09 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +30.4% | -33.9% | 2020-03-18 | 1.12 | 450 | 51% | +19.0% | +0.5% | 13% | 2% | 153 / 202 | 16.6 | 27 |
| G15.Q75.G50 | daily | Caution/Exit | drift | storm | +30.2% | -48.1% | 2026-11-20 | 1.13 | 727 | 37% | +8.7% | -2.8% | 8% | 0% | 58 / 97 | 12.9 | 20 |
| G15.Q75.G50 | daily | Caution/Exit | monthly EW | storm | +28.9% | -47.2% | 2026-11-20 | 1.12 | 727 | 37% | +8.7% | -2.8% | 8% | 0% | 58 / 97 | 12.9 | 20 |
| G15.Q75.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.0% | -44.3% | 2026-11-20 | 1.12 | 634 | 39% | +9.8% | -2.3% | 9% | 0% | 77 / 106 | 12.3 | 20 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.3% | -37.8% | 2025-04-21 | 1.16 | 428 | 44% | +13.8% | -2.3% | 13% | 1% | 98 / 143 | 11.2 | 20 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.0% | -36.5% | 2025-04-21 | 1.15 | 428 | 44% | +13.8% | -2.3% | 13% | 1% | 98 / 143 | 11.2 | 20 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -39.3% | 2025-04-21 | 1.08 | 377 | 44% | +12.1% | -2.8% | 12% | 0% | 99 / 144 | 9.9 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.7% | -37.0% | 2026-11-20 | 1.13 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.5% | -35.0% | 2026-11-20 | 1.13 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -37.0% | 2026-03-30 | 1.01 | 324 | 45% | +14.0% | -2.5% | 14% | 1% | 119 / 161 | 9.6 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.2% | -32.0% | 2026-11-20 | 1.09 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.5% | -33.5% | 2019-10-08 | 0.99 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.6% | -32.0% | 2026-11-20 | 1.11 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.6% | -36.6% | 2020-03-23 | 1.14 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +23.1% | -32.3% | 2026-03-30 | 1.01 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.4% | -34.7% | 2026-03-30 | 1.05 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +23.1% | -32.3% | 2026-03-30 | 1.00 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.6% | -30.7% | 2026-11-02 | 1.04 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.4% | -35.0% | 2026-11-20 | 1.21 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.6% | -35.0% | 2026-11-20 | 1.14 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.4% | -35.0% | 2026-11-20 | 1.12 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +28.4% | -35.0% | 2026-11-20 | 1.10 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.8% | -35.0% | 2026-11-20 | 1.13 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +32.7% | -35.0% | 2026-11-20 | 1.18 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +31.2% | -35.0% | 2026-11-20 | 1.16 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +34.0% | -35.0% | 2026-11-20 | 1.20 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +33.6% | -35.0% | 2026-11-20 | 1.19 | 395 | 47% | +15.9% | -1.7% | 14% | 3% | 115 / 161 | 11.5 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +30.2% | -35.0% | 2026-11-20 | 1.14 | 403 | 47% | +16.0% | -1.6% | 13% | 2% | 100 / 154 | 11.3 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +33.2% | -35.0% | 2026-11-20 | 1.19 | 403 | 47% | +16.0% | -1.6% | 13% | 2% | 100 / 154 | 11.3 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +34.0% | -35.0% | 2026-11-20 | 1.20 | 403 | 47% | +16.0% | -1.6% | 13% | 2% | 100 / 154 | 11.3 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +34.2% | -35.0% | 2026-11-20 | 1.20 | 403 | 47% | +16.0% | -1.6% | 13% | 2% | 100 / 154 | 11.3 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.9% | -35.0% | 2026-11-20 | 1.12 | 357 | 47% | +17.1% | -1.6% | 14% | 3% | 132 / 174 | 11.2 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +37.0% | -35.0% | 2026-11-20 | 1.25 | 357 | 47% | +17.1% | -1.6% | 14% | 3% | 132 / 174 | 11.2 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +36.6% | -35.0% | 2026-11-20 | 1.26 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.3% | -35.0% | 2026-11-20 | 1.08 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.4% | -35.0% | 2026-11-20 | 1.13 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.4% | -35.0% | 2026-11-20 | 1.11 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.3% | -35.0% | 2026-11-20 | 1.08 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.2% | -35.0% | 2026-11-20 | 1.13 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.9% | -35.0% | 2026-11-20 | 1.11 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +38.1% | -35.0% | 2026-11-20 | 1.24 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.3% | -35.0% | 2026-11-20 | 1.28 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +36.9% | -35.0% | 2026-11-20 | 1.26 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +38.1% | -35.0% | 2026-11-20 | 1.24 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -35.0% | 2026-11-20 | 1.28 | 350 | 47% | +17.2% | -1.6% | 14% | 3% | 127 / 172 | 11.0 | 20 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -37.7% | 2026-12-21 | 1.01 | 347 | 48% | +14.8% | -0.9% | 12% | 1% | 118 / 164 | 10.6 | 20 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.9% | -35.3% | 2026-11-20 | 1.00 | 347 | 48% | +14.8% | -0.9% | 12% | 1% | 118 / 164 | 10.6 | 20 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -36.0% | 2025-04-11 | 1.05 | 324 | 52% | +15.3% | +0.6% | 13% | 1% | 124 / 164 | 9.8 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | drift | storm | +30.5% | -35.5% | 2026-11-20 | 1.13 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm | +29.3% | -34.4% | 2026-11-20 | 1.12 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -33.5% | 2025-04-08 | 1.09 | 364 | 49% | +18.1% | +0.0% | 13% | 1% | 124 / 182 | 12.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -31.4% | 2026-11-20 | 1.08 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -31.8% | 2019-03-04 | 0.97 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | trend half | +26.4% | -35.5% | 2022-06-14 | 1.07 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | none | +30.6% | -40.9% | 2022-06-14 | 1.08 | 359 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 199 | 13.2 | 20 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | -3.1% | +11.0% | -3.2% | +0.2% | +6.4% | -2.1% | +12.4% | +5.0% | +4.2% | +6.9% | +6.5% | +1.2% | +9.0% | +8.8% | +7.7% | +9.0% | +8.9% | +6.5% | +13.0% | +7.7% | +6.8% | +12.8% | +8.0% | +13.4% |
| 2013 | +57.1% | +57.3% | +62.4% | +60.0% | +55.7% | +58.3% | +54.6% | +53.4% | +52.5% | +62.5% | +55.2% | +61.7% | +50.0% | +60.4% | +57.3% | +55.2% | +56.3% | +58.4% | +52.3% | +51.9% | +55.8% | +56.3% | +56.5% | +29.6% |
| 2014 | +21.5% | +18.2% | +17.7% | +19.7% | +16.1% | +24.0% | +25.8% | +23.5% | +26.7% | +24.3% | +23.9% | +20.8% | +19.7% | +24.4% | +23.5% | +28.6% | +18.5% | +21.1% | +19.5% | +21.8% | +19.1% | +18.0% | +25.0% | +11.4% |
| 2015 | +6.5% | +16.2% | +5.3% | +9.7% | +10.5% | +11.5% | +8.6% | +5.0% | +12.5% | +10.6% | +7.7% | +9.8% | +13.2% | +13.0% | +4.4% | +6.9% | +17.6% | +12.3% | +13.7% | +9.7% | +16.7% | +16.2% | +16.6% | -0.7% |
| 2016 | +15.9% | +10.7% | +1.6% | +5.5% | +6.5% | +2.7% | +3.6% | +8.3% | +6.2% | +4.9% | +4.1% | +9.7% | +3.6% | +9.6% | +7.3% | +10.1% | +6.1% | +7.2% | +9.3% | +7.8% | +11.1% | +12.2% | +8.6% | +9.5% |
| 2017 | +54.1% | +61.8% | +60.9% | +65.5% | +63.7% | +64.5% | +57.6% | +52.4% | +60.4% | +58.8% | +57.8% | +52.1% | +55.6% | +56.1% | +55.6% | +61.6% | +65.2% | +65.2% | +57.2% | +57.5% | +67.2% | +65.0% | +76.1% | +19.4% |
| 2018 | +4.3% | +21.9% | +13.9% | +9.9% | +17.3% | +10.0% | +3.4% | +7.7% | +13.5% | -4.7% | +4.7% | -0.4% | +8.3% | +14.3% | +8.6% | +9.7% | +18.0% | +18.9% | +9.3% | +9.8% | +19.2% | +21.2% | +23.9% | -6.2% |
| 2019 | +40.4% | +56.9% | +39.4% | +28.9% | +46.0% | +31.1% | +40.2% | +30.5% | +31.1% | +39.6% | +41.7% | +42.6% | +38.0% | +38.2% | +34.3% | +37.3% | +35.3% | +36.0% | +27.9% | +28.7% | +44.4% | +44.4% | +49.5% | +28.9% |
| 2020 | +37.8% | +91.9% | +72.8% | +72.2% | +85.7% | +67.4% | +56.4% | +68.3% | +65.5% | +34.6% | +56.2% | +32.7% | +62.4% | +73.0% | +69.1% | +67.0% | +90.8% | +81.1% | +84.9% | +71.5% | +80.5% | +93.0% | +111.3% | +16.3% |
| 2021 | +38.1% | +27.9% | +36.1% | +35.8% | +37.1% | +35.4% | +40.3% | +41.3% | +30.9% | +39.2% | +34.9% | +39.0% | +25.7% | +33.2% | +35.5% | +42.9% | +32.8% | +31.4% | +35.2% | +35.8% | +27.0% | +26.4% | +25.7% | +26.9% |
| 2022 | -14.4% | -16.1% | -15.2% | -15.3% | -15.6% | -15.3% | -14.0% | -14.3% | -15.0% | -13.7% | -14.1% | -13.6% | -14.8% | -13.7% | -13.3% | -13.2% | -15.4% | -15.4% | -15.2% | -14.7% | -15.2% | -15.4% | -15.8% | -19.4% |
| 2023 | +32.4% | +38.2% | +37.5% | +34.8% | +37.1% | +34.3% | +35.0% | +38.4% | +46.7% | +23.2% | +32.4% | +37.1% | +31.7% | +44.7% | +45.0% | +46.5% | +40.7% | +39.4% | +32.7% | +30.0% | +37.5% | +41.7% | +47.1% | +24.2% |
| 2024 | +50.2% | +49.5% | +56.2% | +45.4% | +58.5% | +47.3% | +49.2% | +56.1% | +35.4% | +58.8% | +48.5% | +47.6% | +54.4% | +30.7% | +49.8% | +65.6% | +38.9% | +37.6% | +56.8% | +50.5% | +44.8% | +41.2% | +35.8% | +23.3% |
| 2025 | +17.6% | +21.3% | +10.1% | +15.4% | +17.1% | +5.6% | +16.2% | +12.8% | +27.9% | +9.6% | +18.7% | +22.3% | +15.2% | +37.0% | +22.5% | +15.6% | +28.1% | +29.4% | +19.0% | +24.7% | +27.5% | +25.0% | +11.5% | +16.4% |
| 2026 | +15.5% | +34.2% | +13.2% | +9.6% | +13.4% | +20.2% | +17.2% | +21.0% | +23.6% | +15.3% | +21.3% | +17.6% | +21.3% | +29.7% | +18.0% | +22.3% | +21.6% | +20.9% | +26.4% | +28.5% | +13.0% | +17.9% | +11.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +7.0% | +4.6% | +0.9% | +3.7% | -3.6% | +2.5% | +7.9% | -4.2% | -9.8% | +1.9% | +9.6% | +9.1% | +9.3% | -4.8% | -2.0% | -1.9% | -0.7% | -3.9% | +6.9% | +0.3% | +3.1% | +5.3% | -1.6% | +13.4% |
| 2013 | +50.0% | +65.1% | +55.4% | +55.3% | +55.5% | +53.6% | +48.6% | +51.4% | +52.6% | +54.5% | +47.7% | +55.8% | +51.5% | +53.4% | +51.3% | +53.6% | +54.1% | +54.2% | +50.8% | +50.3% | +53.8% | +56.0% | +53.1% | +29.6% |
| 2014 | +24.3% | +22.6% | +21.9% | +25.8% | +21.0% | +25.1% | +26.1% | +25.1% | +22.2% | +26.2% | +25.4% | +25.9% | +21.9% | +25.5% | +23.1% | +28.1% | +21.3% | +22.4% | +23.5% | +23.7% | +22.7% | +22.7% | +19.3% | +11.4% |
| 2015 | +5.1% | +11.7% | +9.3% | +6.6% | +9.3% | +7.8% | +8.0% | +7.6% | +8.1% | +2.8% | +7.2% | +8.3% | +9.3% | +8.2% | +6.5% | +2.2% | +14.1% | +11.7% | +10.9% | +8.4% | +13.3% | +13.8% | +15.7% | -0.7% |
| 2016 | +6.5% | +2.4% | +6.6% | +0.1% | +3.4% | +3.9% | -0.7% | -8.6% | +1.8% | +8.7% | +3.6% | +9.1% | +1.6% | +2.4% | -3.3% | +3.5% | +4.6% | +1.7% | -4.3% | -2.3% | +6.3% | +6.1% | +2.9% | +9.5% |
| 2017 | +49.1% | +56.4% | +57.3% | +61.8% | +57.3% | +58.6% | +53.2% | +51.7% | +58.9% | +53.0% | +51.8% | +49.6% | +52.0% | +58.0% | +56.8% | +55.9% | +57.2% | +57.1% | +55.1% | +55.4% | +58.8% | +56.3% | +68.0% | +19.4% |
| 2018 | +5.5% | +19.1% | +13.9% | +10.9% | +17.2% | +8.6% | +11.0% | +17.7% | +22.0% | +5.7% | +11.4% | +2.0% | +8.0% | +19.0% | +14.3% | +15.6% | +17.6% | +19.3% | +16.5% | +14.1% | +18.0% | +18.8% | +24.4% | -6.2% |
| 2019 | +40.5% | +49.2% | +42.6% | +41.0% | +41.2% | +39.1% | +40.9% | +34.9% | +41.5% | +41.5% | +42.7% | +43.5% | +42.5% | +44.8% | +42.1% | +39.3% | +37.1% | +38.8% | +37.4% | +36.4% | +47.5% | +41.9% | +56.6% | +28.9% |
| 2020 | +42.5% | +83.9% | +72.9% | +64.3% | +73.9% | +68.7% | +59.1% | +73.4% | +75.3% | +46.1% | +59.7% | +40.2% | +57.9% | +78.8% | +75.5% | +68.8% | +87.8% | +78.4% | +71.8% | +74.9% | +80.3% | +83.4% | +88.4% | +16.3% |
| 2021 | +32.9% | +26.8% | +32.1% | +27.1% | +30.4% | +28.3% | +30.5% | +35.1% | +24.5% | +31.8% | +27.1% | +35.5% | +26.6% | +27.4% | +25.3% | +28.8% | +26.4% | +23.6% | +31.2% | +28.7% | +23.6% | +24.6% | +29.4% | +26.9% |
| 2022 | -14.0% | -16.0% | -15.9% | -16.3% | -16.0% | -15.5% | -13.8% | -14.4% | -14.0% | -14.1% | -14.4% | -14.4% | -15.0% | -13.1% | -14.7% | -13.8% | -16.0% | -15.5% | -15.6% | -15.0% | -14.5% | -15.3% | -16.4% | -19.4% |
| 2023 | +34.4% | +52.9% | +38.6% | +39.6% | +40.3% | +35.2% | +36.7% | +41.0% | +53.3% | +23.0% | +32.5% | +33.5% | +30.7% | +57.9% | +55.0% | +46.8% | +47.7% | +48.6% | +31.9% | +37.4% | +46.4% | +46.3% | +57.1% | +24.2% |
| 2024 | +41.5% | +48.8% | +55.3% | +55.3% | +61.5% | +46.9% | +42.0% | +44.3% | +35.5% | +49.4% | +48.5% | +45.8% | +55.5% | +37.2% | +33.1% | +47.3% | +37.0% | +33.4% | +57.2% | +49.5% | +55.1% | +52.1% | +52.7% | +23.3% |
| 2025 | +21.8% | +19.8% | +13.8% | +15.7% | +13.5% | +13.4% | +23.5% | +16.5% | +31.9% | +19.7% | +17.2% | +25.4% | +15.4% | +33.3% | +15.7% | +22.8% | +25.8% | +32.5% | +14.4% | +19.5% | +23.2% | +23.9% | +19.6% | +16.4% |
| 2026 | +21.6% | +29.1% | +14.8% | +14.4% | +24.0% | +25.2% | +28.2% | +29.4% | +29.5% | +18.8% | +25.3% | +23.4% | +21.6% | +39.5% | +36.2% | +21.3% | +24.1% | +30.3% | +24.9% | +30.4% | +6.1% | +14.6% | +15.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | -3.2% | +11.3% | -3.8% | -0.5% | +5.5% | -2.2% | +11.3% | +4.5% | +4.4% | +6.1% | +5.5% | +0.5% | +8.4% | +8.8% | +7.9% | +9.1% | +9.1% | +6.7% | +12.4% | +7.0% | +7.0% | +12.8% | +8.2% | +13.4% |
| 2013 | +57.4% | +57.0% | +62.7% | +60.2% | +56.0% | +58.8% | +55.6% | +54.7% | +53.4% | +63.9% | +56.1% | +62.7% | +50.3% | +61.8% | +58.8% | +56.1% | +56.6% | +59.0% | +52.8% | +52.8% | +56.3% | +56.5% | +57.0% | +29.6% |
| 2014 | +25.8% | +25.3% | +22.4% | +23.3% | +22.1% | +28.8% | +30.5% | +28.8% | +37.0% | +30.1% | +28.4% | +26.7% | +22.5% | +32.8% | +29.7% | +37.6% | +26.8% | +29.4% | +23.6% | +26.1% | +27.3% | +26.1% | +34.5% | +11.4% |
| 2015 | +5.8% | +15.1% | +4.8% | +8.9% | +9.9% | +10.9% | +8.1% | +4.8% | +11.6% | +10.4% | +7.2% | +9.1% | +12.7% | +12.4% | +4.2% | +6.5% | +16.5% | +11.3% | +13.5% | +9.2% | +15.6% | +15.1% | +16.2% | -0.7% |
| 2016 | +14.9% | +10.0% | +1.1% | +5.3% | +6.0% | +2.2% | +3.8% | +7.9% | +5.3% | +4.8% | +4.2% | +9.2% | +3.2% | +9.6% | +6.9% | +9.4% | +5.7% | +6.9% | +8.4% | +7.5% | +10.5% | +11.6% | +8.0% | +9.5% |
| 2017 | +55.3% | +64.2% | +62.4% | +66.4% | +65.9% | +66.0% | +59.3% | +55.3% | +62.8% | +62.5% | +59.6% | +53.8% | +57.0% | +58.6% | +58.3% | +64.2% | +66.8% | +66.8% | +59.8% | +59.9% | +69.1% | +67.1% | +76.6% | +19.4% |
| 2018 | +2.6% | +23.4% | +13.4% | +9.1% | +16.8% | +9.3% | +2.0% | +6.8% | +13.2% | -7.1% | +3.6% | -3.0% | +8.5% | +13.5% | +7.4% | +9.8% | +18.1% | +19.1% | +9.1% | +9.6% | +19.2% | +21.1% | +24.1% | -6.2% |
| 2019 | +41.5% | +56.3% | +39.4% | +28.6% | +44.9% | +30.7% | +40.7% | +29.6% | +30.7% | +38.8% | +42.0% | +42.6% | +39.4% | +37.0% | +33.0% | +36.0% | +34.5% | +34.8% | +26.8% | +27.5% | +43.0% | +43.0% | +47.9% | +28.9% |
| 2020 | +42.4% | +100.0% | +79.4% | +78.5% | +95.0% | +73.8% | +58.5% | +74.0% | +72.2% | +40.8% | +59.2% | +37.5% | +67.1% | +79.1% | +75.8% | +74.1% | +97.9% | +87.1% | +92.1% | +77.3% | +86.2% | +100.6% | +119.7% | +16.3% |
| 2021 | +38.2% | +31.0% | +37.6% | +36.9% | +38.6% | +36.3% | +40.1% | +42.0% | +35.1% | +41.1% | +35.1% | +39.1% | +25.7% | +36.7% | +38.3% | +47.4% | +35.5% | +35.1% | +36.3% | +36.8% | +30.7% | +30.0% | +28.4% | +26.9% |
| 2022 | -14.7% | -16.6% | -15.6% | -15.8% | -16.1% | -15.8% | -14.3% | -14.7% | -15.3% | -14.0% | -14.4% | -14.0% | -15.2% | -13.9% | -13.6% | -13.4% | -15.8% | -15.8% | -15.5% | -15.0% | -15.5% | -15.8% | -16.2% | -19.4% |
| 2023 | +31.8% | +38.9% | +36.7% | +34.0% | +36.4% | +33.6% | +34.7% | +37.5% | +47.2% | +21.8% | +31.6% | +35.7% | +31.9% | +45.2% | +44.9% | +47.1% | +40.4% | +39.4% | +31.3% | +29.1% | +36.9% | +41.2% | +46.8% | +24.2% |
| 2024 | +59.5% | +48.3% | +61.2% | +50.3% | +63.6% | +52.4% | +54.5% | +62.6% | +36.3% | +66.1% | +53.0% | +52.4% | +57.9% | +29.6% | +54.7% | +77.1% | +39.2% | +38.1% | +60.7% | +55.1% | +44.0% | +40.5% | +36.6% | +23.3% |
| 2025 | +18.5% | +22.0% | +11.3% | +17.2% | +18.0% | +7.5% | +17.9% | +15.6% | +30.2% | +12.7% | +21.0% | +26.3% | +16.0% | +37.2% | +25.3% | +18.4% | +29.4% | +30.4% | +21.6% | +28.4% | +25.6% | +23.3% | +10.0% | +16.4% |
| 2026 | +16.1% | +29.5% | +16.0% | +11.9% | +14.4% | +24.5% | +16.9% | +22.1% | +27.2% | +17.6% | +26.7% | +24.1% | +27.4% | +31.7% | +16.2% | +27.2% | +23.5% | +23.6% | +33.0% | +36.7% | +13.7% | +19.1% | +14.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | drift | storm | +56.3% | +54.0% | +26.5% | +80.7% |  | +54.4% |
| 20/15/15/10/15/10 | daily | monthly EW | storm | +56.5% | +52.7% | +27.5% | +78.1% |  | +53.7% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | storm | +54.6% | +62.9% | +30.6% | +66.0% |  | +53.5% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | storm | +54.2% | +58.7% | +31.0% | +63.7% |  | +51.9% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | storm | +50.9% | +65.7% | +32.4% | +63.0% |  | +53.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm | +49.5% | +60.6% | +33.0% | +61.1% |  | +51.0% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.3% | +47.0% | +29.3% | +44.9% |  | +38.4% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.6% | +34.1% | +25.7% | +29.9% |  | +26.6% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | trend half | +36.2% | +57.5% | +34.2% | +48.4% |  | +44.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | none | +58.2% | +83.3% | +44.8% | +68.4% |  | +63.7% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +23.7% | +34.3% | +31.6% | +36.5% |  | +31.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +29.2% | +45.7% | +35.4% | +34.7% |  | +36.3% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +23.7% | +29.5% | +32.5% | +36.5% |  | +30.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +32.3% | +46.3% | +33.0% | +39.7% |  | +37.8% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +78.6% | +95.1% | +40.0% | +97.2% |  | +77.7% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +69.0% | +81.9% | +31.4% | +71.3% |  | +63.4% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +67.7% | +71.9% | +32.5% | +63.8% |  | +59.0% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.3% | +59.9% | +31.5% | +87.6% |  | +56.1% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.9% | +54.9% | +32.3% | +86.6% |  | +54.9% |
| 20/15/15/10/15/10 | month-end | drift | storm | +48.8% | +69.4% | +34.1% | +79.4% |  | +57.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm | +47.8% | +67.5% | +35.0% | +76.2% |  | +56.6% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend half | +30.4% | +51.6% | +30.6% | +57.5% |  | +42.5% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend out | +14.7% | +36.9% | +26.3% | +40.2% |  | +29.5% |
| 20/15/15/10/15/10 | month-end | monthly EW | trend half | +33.3% | +62.0% | +38.0% | +62.2% |  | +48.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | none | +54.3% | +90.2% | +46.7% | +86.1% |  | +69.3% |
| 50/50/0/0/0/0 | daily | drift | storm | +62.9% | +111.9% | +40.6% | +75.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +64.5% | +110.5% | +40.6% | +73.3% |  | +72.2% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +66.1% | +126.1% | +42.2% | +63.7% |  | +74.5% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +67.3% | +120.5% | +40.5% | +62.0% |  | +72.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +68.8% | +129.0% | +40.4% | +66.6% |  | +76.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +69.2% | +123.0% | +39.7% | +65.2% |  | +74.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +48.7% | +96.0% | +33.4% | +50.4% |  | +57.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.1% | +71.6% | +27.2% | +35.8% |  | +41.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +53.3% | +108.1% | +31.6% | +55.0% |  | +62.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +79.4% | +150.5% | +47.8% | +75.0% |  | +88.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +35.7% | +74.4% | +33.2% | +37.7% |  | +45.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +43.7% | +93.2% | +41.3% | +34.0% |  | +53.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +35.7% | +67.4% | +30.1% | +37.7% |  | +42.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +39.8% | +90.0% | +29.1% | +24.5% |  | +45.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +113.1% | +194.3% | +37.6% | +113.3% |  | +114.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +77.9% | +139.7% | +32.9% | +84.1% |  | +83.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +79.4% | +130.5% | +36.4% | +65.6% |  | +78.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +61.5% | +104.4% | +39.7% | +57.9% |  | +65.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +67.7% | +118.5% | +39.7% | +61.6% |  | +71.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +83.6% | +144.0% | +39.7% | +93.0% |  | +90.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +74.3% | +133.2% | +39.7% | +65.2% |  | +78.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +90.7% | +159.4% | +39.7% | +96.9% |  | +96.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +93.9% | +145.8% | +39.7% | +99.9% |  | +94.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +95.2% | +119.1% | +39.7% | +55.7% |  | +77.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +124.3% | +146.4% | +39.7% | +81.1% |  | +97.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +136.1% | +157.1% | +39.7% | +80.0% |  | +103.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +135.1% | +148.5% | +39.7% | +88.2% |  | +102.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +69.2% | +123.0% | +48.6% | +65.2% |  | +76.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +113.1% | +194.3% | +48.6% | +113.3% |  | +117.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +113.1% | +194.3% | +39.7% | +113.3% |  | +115.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +69.2% | +123.0% | +37.6% | +65.2% |  | +73.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +69.2% | +123.0% | +82.5% | +65.2% |  | +85.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +69.2% | +123.0% | +35.5% | +65.2% |  | +73.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +69.2% | +123.0% | +37.6% | +65.2% |  | +73.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +69.2% | +123.0% | +78.3% | +65.2% |  | +83.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +69.2% | +123.0% | +45.4% | +65.2% |  | +75.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +113.1% | +194.3% | +45.4% | +113.3% |  | +116.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +113.1% | +194.3% | +92.8% | +113.3% |  | +128.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +113.1% | +194.3% | +39.9% | +113.3% |  | +115.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +113.1% | +194.3% | +45.4% | +113.3% |  | +116.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +113.1% | +194.3% | +88.3% | +113.3% |  | +127.3% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +64.7% | +124.8% | +36.1% | +42.7% |  | +67.1% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +64.8% | +122.4% | +35.6% | +40.2% |  | +65.8% |
| 50/50/0/0/0/0 | month-end | drift | storm | +59.6% | +123.0% | +53.4% | +68.2% |  | +76.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +60.1% | +115.9% | +54.5% | +65.5% |  | +74.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +39.9% | +90.1% | +47.1% | +48.9% |  | +56.5% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +21.7% | +66.7% | +39.9% | +33.0% |  | +40.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +43.7% | +102.4% | +51.8% | +53.7% |  | +62.9% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +68.6% | +143.6% | +64.1% | +76.0% |  | +88.0% |
| 30/30/25/5/5/0 | daily | drift | storm | +49.6% | +93.5% | +34.8% | +65.7% |  | +60.9% |
| 30/30/25/5/5/0 | daily | monthly EW | storm | +51.3% | +89.6% | +36.5% | +63.6% |  | +60.2% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | drift | storm | +47.3% | +104.4% | +38.8% | +56.0% |  | +61.6% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | monthly EW | storm | +48.1% | +96.4% | +39.2% | +51.3% |  | +58.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | drift | storm | +50.2% | +107.6% | +37.7% | +47.3% |  | +60.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm | +50.1% | +100.7% | +38.5% | +41.9% |  | +57.8% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.4% | +77.3% | +33.6% | +27.1% |  | +42.6% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.3% | +56.0% | +28.8% | +13.0% |  | +28.5% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | trend half | +36.4% | +88.4% | +37.1% | +30.6% |  | +48.1% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | none | +58.8% | +125.8% | +51.7% | +49.4% |  | +71.4% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +43.9% | +94.2% | +34.9% | +77.0% |  | +62.5% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.0% | +90.0% | +35.8% | +72.6% |  | +60.9% |
| 30/30/25/5/5/0 | month-end | drift | storm | +51.7% | +105.1% | +38.1% | +59.6% |  | +63.6% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm | +51.9% | +100.7% | +39.4% | +56.4% |  | +62.1% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm + trend half | +32.8% | +76.9% | +34.6% | +37.2% |  | +45.4% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm + trend out | +15.6% | +55.4% | +30.0% | +19.6% |  | +30.1% |
| 30/30/25/5/5/0 | month-end | monthly EW | trend half | +36.1% | +88.7% | +43.6% | +41.6% |  | +52.5% |
| 30/30/25/5/5/0 | month-end | monthly EW | none | +59.2% | +127.3% | +54.0% | +66.1% |  | +76.6% |
| 30/30/20/10/10/0 | daily | drift | storm | +48.1% | +94.3% | +33.0% | +82.7% |  | +64.5% |
| 30/30/20/10/10/0 | daily | monthly EW | storm | +49.8% | +90.9% | +33.9% | +81.8% |  | +64.1% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | drift | storm | +40.0% | +107.4% | +37.0% | +66.5% |  | +62.7% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | monthly EW | storm | +40.5% | +99.8% | +37.4% | +63.4% |  | +60.3% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | drift | storm | +38.1% | +104.9% | +34.8% | +58.2% |  | +59.0% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm | +38.3% | +98.1% | +35.6% | +55.2% |  | +56.8% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.1% | +75.7% | +32.1% | +38.8% |  | +42.4% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.1% | +55.3% | +28.6% | +23.3% |  | +29.1% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | trend half | +26.6% | +87.7% | +38.8% | +42.5% |  | +48.9% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | none | +46.1% | +124.9% | +53.7% | +63.1% |  | +71.9% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +39.5% | +96.7% | +34.2% | +89.3% |  | +64.9% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +40.5% | +92.7% | +34.8% | +88.3% |  | +64.1% |
| 30/30/20/10/10/0 | month-end | drift | storm | +50.1% | +98.6% | +38.9% | +66.6% |  | +63.6% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm | +50.0% | +94.0% | +40.3% | +64.5% |  | +62.2% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm + trend half | +31.8% | +73.3% | +36.0% | +44.5% |  | +46.4% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm + trend out | +15.3% | +54.3% | +31.7% | +26.1% |  | +31.8% |
| 30/30/20/10/10/0 | month-end | monthly EW | trend half | +35.0% | +84.9% | +47.1% | +49.0% |  | +54.0% |
| 30/30/20/10/10/0 | month-end | monthly EW | none | +57.1% | +120.1% | +57.7% | +74.4% |  | +77.3% |
| 35/35/25/2.5/2.5/0 | daily | drift | storm | +53.4% | +102.7% | +36.5% | +74.4% |  | +66.8% |
| 35/35/25/2.5/2.5/0 | daily | monthly EW | storm | +55.7% | +99.3% | +38.3% | +73.0% |  | +66.5% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | drift | storm | +54.0% | +120.4% | +37.8% | +58.3% |  | +67.6% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | monthly EW | storm | +56.0% | +112.0% | +38.1% | +54.4% |  | +65.2% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | drift | storm | +56.9% | +121.4% | +37.4% | +55.2% |  | +67.7% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm | +58.0% | +113.8% | +38.2% | +51.5% |  | +65.4% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.8% | +87.7% | +33.2% | +36.1% |  | +48.9% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.5% | +64.0% | +28.3% | +21.3% |  | +33.8% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | trend half | +43.4% | +99.5% | +36.6% | +40.0% |  | +54.9% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | none | +68.0% | +140.6% | +51.4% | +60.0% |  | +80.0% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.6% | +107.8% | +31.3% | +82.0% |  | +68.4% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +54.1% | +103.6% | +32.2% | +78.2% |  | +67.0% |
| 35/35/25/2.5/2.5/0 | month-end | drift | storm | +50.2% | +112.6% | +39.6% | +62.1% |  | +66.1% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm | +50.8% | +105.9% | +41.2% | +58.7% |  | +64.1% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm + trend half | +31.9% | +82.0% | +35.8% | +39.2% |  | +47.2% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm + trend out | +14.9% | +60.2% | +30.5% | +21.3% |  | +31.8% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | trend half | +35.2% | +94.3% | +44.9% | +43.7% |  | +54.5% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | none | +58.1% | +133.7% | +56.2% | +68.6% |  | +79.1% |
| 22/35/24/6/7/6 | daily | drift | storm | +50.9% | +89.3% | +30.5% | +80.0% |  | +62.7% |
| 22/35/24/6/7/6 | daily | monthly EW | storm | +52.3% | +85.9% | +31.9% | +77.5% |  | +61.9% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | drift | storm | +43.7% | +99.1% | +33.3% | +57.4% |  | +58.4% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | monthly EW | storm | +44.1% | +91.5% | +33.7% | +53.0% |  | +55.6% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | drift | storm | +40.1% | +98.0% | +34.4% | +48.7% |  | +55.3% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm | +40.5% | +91.3% | +35.1% | +43.8% |  | +52.7% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.3% | +69.8% | +30.6% | +28.8% |  | +38.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm + trend out | +7.9% | +50.1% | +26.2% | +14.6% |  | +24.7% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | trend half | +27.4% | +81.3% | +35.7% | +32.2% |  | +44.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | none | +49.5% | +117.2% | +51.9% | +51.1% |  | +67.4% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.4% | +95.1% | +28.9% | +86.3% |  | +61.2% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.9% | +90.5% | +29.7% | +82.4% |  | +59.6% |
| 22/35/24/6/7/6 | month-end | drift | storm | +47.9% | +99.5% | +35.2% | +72.0% |  | +63.7% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm | +47.4% | +94.9% | +35.9% | +68.0% |  | +61.5% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm + trend half | +28.8% | +72.9% | +31.6% | +47.2% |  | +45.1% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm + trend out | +12.2% | +52.9% | +27.4% | +28.0% |  | +30.1% |
| 22/35/24/6/7/6 | month-end | monthly EW | trend half | +32.0% | +83.4% | +41.1% | +51.9% |  | +52.1% |
| 22/35/24/6/7/6 | month-end | monthly EW | none | +54.4% | +118.3% | +50.4% | +78.5% |  | +75.4% |
| G20.Q50 | daily | drift | storm | +54.9% | +67.8% | +31.5% | +83.3% |  | +59.4% |
| G20.Q50 | daily | monthly EW | storm | +54.9% | +66.1% | +32.5% | +79.8% |  | +58.3% |
| G20.Q50 | daily, 3-day confirmation | drift | storm | +50.8% | +83.0% | +36.8% | +70.6% |  | +60.3% |
| G20.Q50 | daily, 3-day confirmation | monthly EW | storm | +50.3% | +80.6% | +36.6% | +68.4% |  | +59.0% |
| G20.Q50 | daily, 5-day confirmation | drift | storm | +50.1% | +80.3% | +35.4% | +60.7% |  | +56.6% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm | +49.4% | +79.5% | +35.8% | +57.4% |  | +55.5% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.7% | +60.0% | +32.0% | +41.5% |  | +41.1% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.0% | +42.1% | +28.2% | +26.6% |  | +27.7% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | trend half | +34.2% | +69.7% | +38.1% | +45.2% |  | +46.8% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | none | +57.1% | +100.9% | +53.3% | +65.2% |  | +69.1% |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.6% | +75.1% | +27.4% | +102.4% |  | +59.1% |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.2% | +70.7% | +27.7% | +100.6% |  | +57.8% |
| G20.Q50 | month-end | drift | storm | +49.6% | +86.3% | +36.6% | +76.9% |  | +62.4% |
| G20.Q50 | month-end | monthly EW | storm | +48.8% | +84.5% | +37.5% | +73.3% |  | +61.0% |
| G20.Q50 | month-end | monthly EW | storm + trend half | +30.4% | +62.2% | +33.3% | +53.9% |  | +45.0% |
| G20.Q50 | month-end | monthly EW | storm + trend out | +14.0% | +42.1% | +29.1% | +35.8% |  | +30.3% |
| G20.Q50 | month-end | monthly EW | trend half | +33.3% | +72.2% | +44.8% | +59.0% |  | +52.3% |
| G20.Q50 | month-end | monthly EW | none | +55.2% | +107.0% | +55.3% | +84.4% |  | +75.5% |
| G15.Q50 | daily | drift | storm | +45.4% | +93.4% | +36.1% | +73.2% |  | +62.0% |
| G15.Q50 | daily | monthly EW | storm | +46.1% | +89.4% | +38.1% | +68.8% |  | +60.6% |
| G15.Q50 | daily, 3-day confirmation | drift | storm | +43.5% | +105.8% | +40.0% | +62.2% |  | +62.9% |
| G15.Q50 | daily, 3-day confirmation | monthly EW | storm | +44.2% | +99.8% | +40.3% | +57.2% |  | +60.4% |
| G15.Q50 | daily, 5-day confirmation | drift | storm | +38.5% | +98.3% | +38.4% | +41.3% |  | +54.1% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm | +39.4% | +93.0% | +39.3% | +35.0% |  | +51.7% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.7% | +68.9% | +35.5% | +22.4% |  | +36.9% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +4.2% | +47.2% | +31.6% | +10.3% |  | +23.3% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | trend half | +24.6% | +81.4% | +42.0% | +25.9% |  | +43.5% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | none | +48.0% | +121.4% | +56.9% | +42.4% |  | +67.2% |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.2% | +89.2% | +33.3% | +77.8% |  | +57.1% |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.6% | +84.0% | +33.8% | +74.3% |  | +55.4% |
| G15.Q50 | month-end | drift | storm | +42.6% | +112.5% | +40.0% | +54.3% |  | +62.4% |
| G15.Q50 | month-end | monthly EW | storm | +43.0% | +106.7% | +41.8% | +51.4% |  | +60.7% |
| G15.Q50 | month-end | monthly EW | storm + trend half | +25.6% | +78.6% | +37.5% | +36.2% |  | +44.5% |
| G15.Q50 | month-end | monthly EW | storm + trend out | +10.0% | +53.6% | +33.3% | +21.7% |  | +29.7% |
| G15.Q50 | month-end | monthly EW | trend half | +28.5% | +88.5% | +48.1% | +40.2% |  | +51.3% |
| G15.Q50 | month-end | monthly EW | none | +49.5% | +129.2% | +58.9% | +60.1% |  | +74.4% |
| G10.Q50 | daily | drift | storm | +62.0% | +92.8% | +42.6% | +90.6% |  | +72.0% |
| G10.Q50 | daily | monthly EW | storm | +62.7% | +86.7% | +43.7% | +84.2% |  | +69.3% |
| G10.Q50 | daily, 3-day confirmation | drift | storm | +45.2% | +97.8% | +50.2% | +72.1% |  | +66.3% |
| G10.Q50 | daily, 3-day confirmation | monthly EW | storm | +45.3% | +91.4% | +48.8% | +64.8% |  | +62.6% |
| G10.Q50 | daily, 5-day confirmation | drift | storm | +40.7% | +92.3% | +48.2% | +65.6% |  | +61.7% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm | +41.2% | +86.5% | +47.7% | +56.1% |  | +57.9% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.2% | +67.7% | +42.0% | +38.7% |  | +42.7% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +5.4% | +50.1% | +36.4% | +22.6% |  | +28.6% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | trend half | +26.4% | +84.0% | +41.4% | +43.1% |  | +48.7% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | none | +50.6% | +123.6% | +60.8% | +65.6% |  | +75.1% |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.9% | +111.3% | +34.4% | +63.3% |  | +62.0% |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +40.7% | +105.9% | +34.1% | +58.9% |  | +59.9% |
| G10.Q50 | month-end | drift | storm | +50.1% | +111.2% | +54.4% | +80.0% |  | +73.9% |
| G10.Q50 | month-end | monthly EW | storm | +51.5% | +102.2% | +54.2% | +75.2% |  | +70.8% |
| G10.Q50 | month-end | monthly EW | storm + trend half | +31.0% | +74.9% | +48.3% | +56.1% |  | +52.6% |
| G10.Q50 | month-end | monthly EW | storm + trend out | +12.8% | +50.7% | +42.4% | +37.9% |  | +36.0% |
| G10.Q50 | month-end | monthly EW | trend half | +34.6% | +84.4% | +56.2% | +61.1% |  | +59.1% |
| G10.Q50 | month-end | monthly EW | none | +59.7% | +123.7% | +68.7% | +86.3% |  | +84.6% |
| G20.Q33 | daily | drift | storm | +49.5% | +68.3% | +22.6% | +85.5% |  | +56.5% |
| G20.Q33 | daily | monthly EW | storm | +50.6% | +65.0% | +23.0% | +83.2% |  | +55.5% |
| G20.Q33 | daily, 3-day confirmation | drift | storm | +53.1% | +70.1% | +25.4% | +66.0% |  | +53.6% |
| G20.Q33 | daily, 3-day confirmation | monthly EW | storm | +54.5% | +65.9% | +26.2% | +63.5% |  | +52.5% |
| G20.Q33 | daily, 5-day confirmation | drift | storm | +48.0% | +65.1% | +22.3% | +50.7% |  | +46.5% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm | +48.9% | +57.3% | +23.6% | +45.7% |  | +43.9% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.8% | +41.2% | +19.8% | +28.9% |  | +29.9% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.8% | +26.0% | +16.0% | +13.5% |  | +17.1% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | trend half | +33.8% | +51.3% | +20.8% | +32.4% |  | +34.6% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | none | +57.8% | +79.7% | +37.4% | +53.4% |  | +57.1% |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.5% | +74.8% | +15.6% | +98.0% |  | +56.7% |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +39.6% | +68.2% | +16.4% | +96.9% |  | +55.3% |
| G20.Q33 | month-end | drift | storm | +48.7% | +69.2% | +22.1% | +73.4% |  | +53.4% |
| G20.Q33 | month-end | monthly EW | storm | +48.8% | +65.1% | +23.5% | +71.0% |  | +52.1% |
| G20.Q33 | month-end | monthly EW | storm + trend half | +30.6% | +47.4% | +20.3% | +50.2% |  | +37.1% |
| G20.Q33 | month-end | monthly EW | storm + trend out | +14.2% | +31.1% | +17.0% | +31.3% |  | +23.4% |
| G20.Q33 | month-end | monthly EW | trend half | +33.6% | +56.3% | +30.4% | +54.2% |  | +43.7% |
| G20.Q33 | month-end | monthly EW | none | +55.6% | +84.9% | +40.2% | +79.8% |  | +65.2% |
| G20+Q50 | daily | drift | storm | +57.5% | +68.1% | +31.2% | +80.2% |  | +59.3% |
| G20+Q50 | daily | monthly EW | storm | +57.6% | +66.6% | +32.4% | +76.5% |  | +58.3% |
| G20+Q50 | daily, 3-day confirmation | drift | storm | +50.7% | +83.1% | +33.9% | +75.9% |  | +60.9% |
| G20+Q50 | daily, 3-day confirmation | monthly EW | storm | +50.2% | +79.9% | +34.2% | +71.9% |  | +59.1% |
| G20+Q50 | daily, 5-day confirmation | drift | storm | +51.5% | +80.0% | +32.4% | +65.3% |  | +57.3% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm | +51.0% | +78.0% | +33.2% | +60.5% |  | +55.7% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.1% | +62.7% | +29.6% | +44.0% |  | +42.1% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.3% | +48.1% | +26.0% | +28.6% |  | +29.5% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | trend half | +35.6% | +75.2% | +36.5% | +48.1% |  | +48.9% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | none | +58.8% | +105.5% | +50.8% | +69.2% |  | +71.1% |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.0% | +73.4% | +25.2% | +99.6% |  | +58.3% |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.8% | +69.2% | +25.8% | +97.2% |  | +57.0% |
| G20+Q50 | month-end | drift | storm | +51.5% | +86.2% | +32.3% | +70.5% |  | +60.1% |
| G20+Q50 | month-end | monthly EW | storm | +50.8% | +84.1% | +33.3% | +64.8% |  | +58.2% |
| G20+Q50 | month-end | monthly EW | storm + trend half | +32.1% | +64.1% | +29.4% | +45.4% |  | +42.8% |
| G20+Q50 | month-end | monthly EW | storm + trend out | +15.4% | +45.8% | +25.5% | +27.6% |  | +28.6% |
| G20+Q50 | month-end | monthly EW | trend half | +35.1% | +74.0% | +40.9% | +50.3% |  | +50.1% |
| G20+Q50 | month-end | monthly EW | none | +57.3% | +106.1% | +51.0% | +75.5% |  | +72.5% |
| Q30.G33 | daily | drift | storm | +55.4% | +62.2% | +32.5% | +79.6% |  | +57.4% |
| Q30.G33 | daily | monthly EW | storm | +56.0% | +59.9% | +33.6% | +76.1% |  | +56.4% |
| Q30.G33 | daily, 3-day confirmation | drift | storm | +56.7% | +61.8% | +28.9% | +79.8% |  | +56.8% |
| Q30.G33 | daily, 3-day confirmation | monthly EW | storm | +57.2% | +58.1% | +30.4% | +75.9% |  | +55.4% |
| Q30.G33 | daily, 5-day confirmation | drift | storm | +51.4% | +59.0% | +36.4% | +67.7% |  | +53.6% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm | +51.5% | +53.7% | +37.8% | +61.4% |  | +51.1% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.2% | +38.4% | +33.2% | +46.1% |  | +37.7% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.8% | +24.1% | +28.7% | +31.7% |  | +25.3% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | trend half | +37.2% | +47.8% | +40.1% | +50.0% |  | +43.8% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | none | +60.2% | +74.6% | +55.6% | +69.8% |  | +65.1% |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | drift | storm | +44.5% | +67.9% | +32.9% | +105.3% |  | +62.6% |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.8% | +66.6% | +33.9% | +102.2% |  | +61.9% |
| Q30.G33 | month-end | drift | storm | +50.7% | +64.6% | +33.4% | +76.1% |  | +56.2% |
| Q30.G33 | month-end | monthly EW | storm | +50.5% | +64.0% | +34.1% | +70.3% |  | +54.7% |
| Q30.G33 | month-end | monthly EW | storm + trend half | +32.5% | +47.3% | +30.2% | +51.2% |  | +40.3% |
| Q30.G33 | month-end | monthly EW | storm + trend out | +16.3% | +31.9% | +26.3% | +33.5% |  | +27.0% |
| Q30.G33 | month-end | monthly EW | trend half | +35.5% | +58.9% | +42.3% | +56.4% |  | +48.3% |
| Q30.G33 | month-end | monthly EW | none | +57.2% | +89.6% | +53.9% | +81.8% |  | +70.6% |
| G20 | daily | drift | storm | +56.0% | +83.2% | +33.3% | +75.9% |  | +62.1% |
| G20 | daily | monthly EW | storm | +55.8% | +82.6% | +31.0% | +73.4% |  | +60.7% |
| G20 | daily, 3-day confirmation | drift | storm | +48.6% | +90.1% | +33.3% | +72.7% |  | +61.2% |
| G20 | daily, 3-day confirmation | monthly EW | storm | +47.4% | +86.7% | +31.2% | +69.8% |  | +58.8% |
| G20 | daily, 5-day confirmation | drift | storm | +48.6% | +94.4% | +33.2% | +64.6% |  | +60.2% |
| G20 | daily, 5-day confirmation | monthly EW | storm | +46.7% | +91.1% | +32.9% | +60.9% |  | +57.9% |
| G20 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.6% | +72.3% | +28.6% | +45.4% |  | +44.5% |
| G20 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.7% | +54.8% | +24.4% | +30.7% |  | +31.9% |
| G20 | daily, 5-day confirmation | monthly EW | trend half | +34.7% | +83.1% | +32.1% | +49.2% |  | +49.8% |
| G20 | daily, 5-day confirmation | monthly EW | none | +53.4% | +115.0% | +42.1% | +68.9% |  | +69.8% |
| G20 | daily, Breakout/Pullback/Ignition events only | drift | storm | +50.7% | +91.7% | +28.6% | +82.3% |  | +63.3% |
| G20 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.0% | +89.0% | +27.3% | +79.8% |  | +61.3% |
| G20 | month-end | drift | storm | +51.3% | +93.8% | +32.7% | +64.5% |  | +60.6% |
| G20 | month-end | monthly EW | storm | +50.1% | +90.9% | +31.7% | +59.9% |  | +58.2% |
| G20 | month-end | monthly EW | storm + trend half | +33.7% | +71.5% | +27.0% | +42.5% |  | +43.7% |
| G20 | month-end | monthly EW | storm + trend out | +18.7% | +53.6% | +22.4% | +26.2% |  | +30.2% |
| G20 | month-end | monthly EW | trend half | +36.3% | +84.2% | +34.5% | +47.0% |  | +50.5% |
| G20 | month-end | monthly EW | none | +55.8% | +119.1% | +43.2% | +69.7% |  | +72.0% |
| G20.Q50.G50 | daily | drift | storm | +64.0% | +94.2% | +40.6% | +112.4% |  | +77.8% |
| G20.Q50.G50 | daily | monthly EW | storm | +64.6% | +88.4% | +41.5% | +107.7% |  | +75.5% |
| G20.Q50.G50 | daily, 3-day confirmation | drift | storm | +53.4% | +100.9% | +47.7% | +111.5% |  | +78.4% |
| G20.Q50.G50 | daily, 3-day confirmation | monthly EW | storm | +54.3% | +94.3% | +46.5% | +107.0% |  | +75.5% |
| G20.Q50.G50 | daily, 5-day confirmation | drift | storm | +46.6% | +96.6% | +46.3% | +90.5% |  | +70.0% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm | +47.9% | +90.7% | +45.9% | +84.5% |  | +67.2% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.3% | +67.0% | +40.3% | +64.4% |  | +49.7% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.1% | +45.5% | +34.7% | +45.4% |  | +33.7% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | trend half | +31.3% | +77.9% | +39.7% | +69.6% |  | +54.6% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | none | +57.1% | +115.7% | +58.8% | +95.7% |  | +81.8% |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.5% | +105.6% | +37.0% | +83.6% |  | +65.7% |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.1% | +100.4% | +36.8% | +79.8% |  | +63.8% |
| G20.Q50.G50 | month-end | drift | storm | +54.1% | +107.4% | +59.2% | +95.7% |  | +79.1% |
| G20.Q50.G50 | month-end | monthly EW | storm | +55.0% | +100.1% | +59.2% | +92.2% |  | +76.6% |
| G20.Q50.G50 | month-end | monthly EW | storm + trend half | +33.7% | +71.6% | +52.4% | +71.7% |  | +57.4% |
| G20.Q50.G50 | month-end | monthly EW | storm + trend out | +14.9% | +46.5% | +45.7% | +52.2% |  | +39.8% |
| G20.Q50.G50 | month-end | monthly EW | trend half | +37.7% | +80.7% | +60.5% | +77.3% |  | +64.0% |
| G20.Q50.G50 | month-end | monthly EW | none | +63.9% | +121.0% | +74.1% | +104.4% |  | +90.9% |
| G25.Q50.G50 | daily | drift | storm | +52.3% | +87.1% | +41.2% | +78.5% |  | +64.8% |
| G25.Q50.G50 | daily | monthly EW | storm | +52.9% | +81.2% | +43.4% | +75.3% |  | +63.2% |
| G25.Q50.G50 | daily, 3-day confirmation | drift | storm | +49.5% | +98.2% | +48.3% | +79.5% |  | +68.9% |
| G25.Q50.G50 | daily, 3-day confirmation | monthly EW | storm | +50.4% | +91.1% | +47.6% | +76.3% |  | +66.3% |
| G25.Q50.G50 | daily, 5-day confirmation | drift | storm | +42.4% | +94.2% | +46.0% | +66.1% |  | +62.2% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm | +43.8% | +87.4% | +46.1% | +59.9% |  | +59.3% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.8% | +64.0% | +40.4% | +43.9% |  | +43.0% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +6.2% | +42.9% | +34.8% | +28.5% |  | +28.1% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | trend half | +27.7% | +75.2% | +41.6% | +48.4% |  | +48.2% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | none | +52.7% | +112.8% | +59.3% | +69.6% |  | +73.6% |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.2% | +99.6% | +37.1% | +66.9% |  | +59.2% |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +34.5% | +94.8% | +37.6% | +63.9% |  | +57.7% |
| G25.Q50.G50 | month-end | drift | storm | +50.7% | +104.9% | +53.8% | +68.6% |  | +69.5% |
| G25.Q50.G50 | month-end | monthly EW | storm | +51.7% | +98.2% | +56.0% | +64.7% |  | +67.6% |
| G25.Q50.G50 | month-end | monthly EW | storm + trend half | +30.9% | +69.9% | +48.9% | +48.2% |  | +49.4% |
| G25.Q50.G50 | month-end | monthly EW | storm + trend out | +12.5% | +45.0% | +41.9% | +32.4% |  | +33.0% |
| G25.Q50.G50 | month-end | monthly EW | trend half | +34.6% | +79.0% | +57.4% | +53.0% |  | +56.0% |
| G25.Q50.G50 | month-end | monthly EW | none | +60.2% | +119.0% | +71.3% | +75.2% |  | +81.4% |
| G20.Q50.B50 | daily | drift | storm | +60.6% | +92.6% | +34.0% | +75.4% |  | +65.7% |
| G20.Q50.B50 | daily | monthly EW | storm | +61.5% | +86.7% | +36.1% | +68.6% |  | +63.2% |
| G20.Q50.B50 | daily, 3-day confirmation | drift | storm | +64.2% | +102.6% | +48.2% | +63.3% |  | +69.6% |
| G20.Q50.B50 | daily, 3-day confirmation | monthly EW | storm | +65.2% | +96.4% | +46.8% | +54.9% |  | +65.8% |
| G20.Q50.B50 | daily, 5-day confirmation | drift | storm | +46.5% | +94.6% | +48.2% | +48.5% |  | +59.4% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm | +47.8% | +87.9% | +47.6% | +37.9% |  | +55.3% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.6% | +67.2% | +41.4% | +22.8% |  | +39.5% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm + trend out | +8.0% | +48.0% | +35.2% | +8.7% |  | +25.0% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | trend half | +30.9% | +82.8% | +40.8% | +26.3% |  | +45.2% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | none | +57.7% | +123.5% | +62.2% | +45.5% |  | +72.2% |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +54.2% | +92.1% | +36.1% | +87.8% |  | +67.5% |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +55.7% | +85.3% | +36.0% | +80.9% |  | +64.5% |
| G20.Q50.B50 | month-end | drift | storm | +48.5% | +101.8% | +47.1% | +65.0% |  | +65.6% |
| G20.Q50.B50 | month-end | monthly EW | storm | +48.9% | +94.2% | +48.0% | +61.8% |  | +63.2% |
| G20.Q50.B50 | month-end | monthly EW | storm + trend half | +28.1% | +68.8% | +43.3% | +43.1% |  | +45.8% |
| G20.Q50.B50 | month-end | monthly EW | storm + trend out | +9.8% | +46.0% | +38.7% | +25.9% |  | +30.1% |
| G20.Q50.B50 | month-end | monthly EW | trend half | +31.8% | +78.5% | +51.1% | +47.3% |  | +52.2% |
| G20.Q50.B50 | month-end | monthly EW | none | +57.2% | +116.2% | +60.8% | +70.8% |  | +76.2% |
| G10.Q75 | daily | drift | storm | +41.1% | +116.5% | +41.8% | +72.1% |  | +67.9% |
| G10.Q75 | daily | monthly EW | storm | +42.8% | +113.2% | +43.5% | +68.3% |  | +66.9% |
| G10.Q75 | daily, 3-day confirmation | drift | storm | +42.7% | +128.4% | +46.8% | +63.1% |  | +70.2% |
| G10.Q75 | daily, 3-day confirmation | monthly EW | storm | +43.8% | +121.0% | +46.4% | +57.6% |  | +67.2% |
| G10.Q75 | daily, 5-day confirmation | drift | storm | +44.9% | +130.3% | +41.5% | +66.3% |  | +70.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm | +45.8% | +123.1% | +41.9% | +61.4% |  | +68.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.3% | +96.1% | +37.4% | +43.6% |  | +51.6% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.2% | +71.6% | +32.9% | +26.8% |  | +36.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | trend half | +33.1% | +108.9% | +35.5% | +48.2% |  | +56.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | none | +54.0% | +152.3% | +50.1% | +71.5% |  | +82.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +18.6% | +75.2% | +33.6% | +33.4% |  | +40.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +25.7% | +94.8% | +41.5% | +29.7% |  | +47.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +18.6% | +66.8% | +30.5% | +33.4% |  | +37.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +20.1% | +89.3% | +33.2% | +20.2% |  | +40.7% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +77.9% | +195.0% | +51.8% | +114.6% |  | +109.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +54.7% | +143.1% | +33.6% | +85.5% |  | +79.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +56.4% | +132.7% | +38.0% | +62.1% |  | +72.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +39.7% | +107.0% | +41.9% | +57.5% |  | +61.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +42.3% | +126.1% | +41.9% | +63.6% |  | +68.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +51.9% | +151.3% | +41.9% | +101.8% |  | +86.7% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +45.1% | +146.5% | +41.9% | +69.7% |  | +75.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +54.8% | +173.0% | +41.9% | +108.9% |  | +94.7% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +55.6% | +155.2% | +41.9% | +113.3% |  | +91.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +63.4% | +125.6% | +41.9% | +52.2% |  | +70.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +87.0% | +149.3% | +41.9% | +78.9% |  | +89.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +90.7% | +166.3% | +41.9% | +78.7% |  | +94.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +90.8% | +153.3% | +41.9% | +89.7% |  | +93.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +45.8% | +123.1% | +48.7% | +61.4% |  | +69.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +77.9% | +195.0% | +48.7% | +114.6% |  | +109.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +77.9% | +195.0% | +41.9% | +114.6% |  | +107.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +45.8% | +123.1% | +51.8% | +61.4% |  | +70.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +45.8% | +123.1% | +90.6% | +61.4% |  | +80.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +45.8% | +123.1% | +41.3% | +61.4% |  | +67.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +45.8% | +123.1% | +51.8% | +61.4% |  | +70.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +45.8% | +123.1% | +86.8% | +61.4% |  | +79.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +45.8% | +123.1% | +61.1% | +61.4% |  | +72.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +77.9% | +195.0% | +61.1% | +114.6% |  | +112.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +77.9% | +195.0% | +102.3% | +114.6% |  | +122.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +77.9% | +195.0% | +46.1% | +114.6% |  | +108.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +77.9% | +195.0% | +61.1% | +114.6% |  | +112.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +77.9% | +195.0% | +98.3% | +114.6% |  | +121.4% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +40.3% | +124.7% | +37.3% | +55.0% |  | +64.3% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +41.4% | +120.3% | +37.5% | +50.3% |  | +62.4% |
| G10.Q75 | month-end | drift | storm | +46.3% | +129.3% | +47.5% | +74.0% |  | +74.3% |
| G10.Q75 | month-end | monthly EW | storm | +46.8% | +120.5% | +48.7% | +70.1% |  | +71.5% |
| G10.Q75 | month-end | monthly EW | storm + trend half | +29.2% | +91.9% | +42.9% | +49.2% |  | +53.3% |
| G10.Q75 | month-end | monthly EW | storm + trend out | +13.3% | +66.4% | +37.2% | +29.7% |  | +36.6% |
| G10.Q75 | month-end | monthly EW | trend half | +32.5% | +104.7% | +48.5% | +54.6% |  | +60.1% |
| G10.Q75 | month-end | monthly EW | none | +54.2% | +149.6% | +59.8% | +82.0% |  | +86.4% |
| G10.Q67 | daily | drift | storm | +51.8% | +110.1% | +41.8% | +87.9% |  | +72.9% |
| G10.Q67 | daily | monthly EW | storm | +53.4% | +104.9% | +43.4% | +83.5% |  | +71.3% |
| G10.Q67 | daily, 3-day confirmation | drift | storm | +44.9% | +115.9% | +45.1% | +72.3% |  | +69.5% |
| G10.Q67 | daily, 3-day confirmation | monthly EW | storm | +45.6% | +109.1% | +44.7% | +67.5% |  | +66.7% |
| G10.Q67 | daily, 5-day confirmation | drift | storm | +44.9% | +116.7% | +40.5% | +70.8% |  | +68.2% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm | +46.1% | +110.2% | +40.5% | +66.1% |  | +65.7% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.3% | +83.5% | +35.3% | +47.9% |  | +48.8% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.2% | +59.5% | +30.1% | +30.7% |  | +33.1% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | trend half | +32.4% | +95.5% | +33.5% | +52.5% |  | +53.5% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | none | +55.1% | +137.7% | +48.7% | +76.2% |  | +79.4% |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.6% | +112.7% | +35.2% | +70.9% |  | +63.9% |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.5% | +108.6% | +35.5% | +66.8% |  | +62.1% |
| G10.Q67 | month-end | drift | storm | +48.6% | +113.9% | +48.8% | +85.1% |  | +74.1% |
| G10.Q67 | month-end | monthly EW | storm | +48.2% | +105.9% | +49.7% | +80.9% |  | +71.2% |
| G10.Q67 | month-end | monthly EW | storm + trend half | +28.4% | +78.7% | +44.0% | +58.5% |  | +52.4% |
| G10.Q67 | month-end | monthly EW | storm + trend out | +10.7% | +54.5% | +38.4% | +37.8% |  | +35.4% |
| G10.Q67 | month-end | monthly EW | trend half | +32.0% | +88.9% | +49.7% | +63.9% |  | +58.6% |
| G10.Q67 | month-end | monthly EW | none | +56.3% | +129.0% | +60.8% | +92.9% |  | +84.7% |
| G15.Q75 | daily | drift | storm | +48.0% | +104.7% | +33.5% | +66.4% |  | +63.1% |
| G15.Q75 | daily | monthly EW | storm | +49.1% | +102.3% | +34.3% | +63.1% |  | +62.2% |
| G15.Q75 | daily, 3-day confirmation | drift | storm | +38.9% | +121.3% | +35.2% | +69.2% |  | +66.2% |
| G15.Q75 | daily, 3-day confirmation | monthly EW | storm | +39.9% | +114.0% | +35.2% | +64.0% |  | +63.3% |
| G15.Q75 | daily, 5-day confirmation | drift | storm | +36.5% | +123.1% | +32.2% | +63.0% |  | +63.7% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm | +37.7% | +115.9% | +33.6% | +56.2% |  | +60.8% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.6% | +88.5% | +30.8% | +40.8% |  | +45.4% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +6.9% | +64.0% | +28.0% | +25.9% |  | +31.2% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | trend half | +25.4% | +100.4% | +36.8% | +45.0% |  | +51.9% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | none | +46.2% | +142.9% | +47.0% | +65.3% |  | +75.3% |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +39.1% | +108.9% | +31.9% | +82.7% |  | +65.6% |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +39.8% | +105.2% | +32.7% | +77.8% |  | +63.9% |
| G15.Q75 | month-end | drift | storm | +45.4% | +115.8% | +32.2% | +60.1% |  | +63.4% |
| G15.Q75 | month-end | monthly EW | storm | +46.1% | +110.1% | +32.7% | +52.6% |  | +60.4% |
| G15.Q75 | month-end | monthly EW | storm + trend half | +28.4% | +83.3% | +28.4% | +35.8% |  | +44.0% |
| G15.Q75 | month-end | monthly EW | storm + trend out | +12.5% | +59.2% | +24.1% | +19.9% |  | +28.9% |
| G15.Q75 | month-end | monthly EW | trend half | +31.3% | +95.2% | +36.4% | +40.2% |  | +50.7% |
| G15.Q75 | month-end | monthly EW | none | +52.4% | +137.2% | +46.0% | +62.2% |  | +74.5% |
| G15.Q67 | daily | drift | storm | +47.4% | +98.0% | +32.7% | +78.8% |  | +64.2% |
| G15.Q67 | daily | monthly EW | storm | +48.5% | +94.2% | +34.4% | +72.7% |  | +62.5% |
| G15.Q67 | daily, 3-day confirmation | drift | storm | +38.6% | +106.0% | +34.1% | +74.8% |  | +63.4% |
| G15.Q67 | daily, 3-day confirmation | monthly EW | storm | +39.5% | +99.6% | +34.6% | +68.2% |  | +60.5% |
| G15.Q67 | daily, 5-day confirmation | drift | storm | +37.2% | +106.5% | +30.0% | +65.6% |  | +59.8% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm | +38.4% | +100.6% | +30.9% | +57.9% |  | +56.9% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.2% | +75.8% | +27.5% | +44.1% |  | +42.4% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm + trend out | +7.5% | +53.4% | +24.1% | +30.6% |  | +28.9% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | trend half | +26.1% | +87.7% | +33.1% | +48.4% |  | +48.8% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | none | +47.0% | +127.8% | +45.5% | +67.0% |  | +71.8% |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.9% | +95.1% | +30.6% | +88.8% |  | +63.1% |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.4% | +91.6% | +31.6% | +82.2% |  | +61.0% |
| G15.Q67 | month-end | drift | storm | +44.3% | +111.0% | +36.6% | +68.3% |  | +65.0% |
| G15.Q67 | month-end | monthly EW | storm | +44.5% | +106.1% | +38.3% | +60.5% |  | +62.3% |
| G15.Q67 | month-end | monthly EW | storm + trend half | +27.1% | +78.6% | +33.7% | +42.6% |  | +45.5% |
| G15.Q67 | month-end | monthly EW | storm + trend out | +11.4% | +54.2% | +29.2% | +26.0% |  | +30.2% |
| G15.Q67 | month-end | monthly EW | trend half | +30.0% | +89.1% | +42.1% | +47.3% |  | +52.1% |
| G15.Q67 | month-end | monthly EW | none | +50.8% | +129.9% | +52.2% | +70.6% |  | +75.9% |
| G20.Q75.G50 | daily | drift | storm | +56.0% | +111.8% | +38.6% | +71.5% |  | +69.5% |
| G20.Q75.G50 | daily | monthly EW | storm | +58.4% | +108.3% | +40.5% | +67.9% |  | +68.8% |
| G20.Q75.G50 | daily, 3-day confirmation | drift | storm | +52.5% | +110.4% | +40.0% | +66.1% |  | +67.2% |
| G20.Q75.G50 | daily, 3-day confirmation | monthly EW | storm | +53.9% | +104.4% | +39.6% | +61.6% |  | +64.9% |
| G20.Q75.G50 | daily, 5-day confirmation | drift | storm | +54.5% | +114.5% | +38.0% | +70.6% |  | +69.4% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm | +55.9% | +108.1% | +38.7% | +66.3% |  | +67.3% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.0% | +81.7% | +33.5% | +47.6% |  | +49.9% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.8% | +57.9% | +28.3% | +30.1% |  | +34.0% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | trend half | +41.3% | +92.9% | +31.7% | +52.4% |  | +54.6% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | none | +65.6% | +133.8% | +46.7% | +76.7% |  | +80.7% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.5% | +62.6% | +32.5% | +37.7% |  | +39.6% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.0% | +80.4% | +39.1% | +34.1% |  | +46.7% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +25.5% | +56.0% | +29.4% | +37.7% |  | +37.2% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +28.9% | +78.5% | +29.9% | +22.4% |  | +39.9% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +93.0% | +177.1% | +44.4% | +121.1% |  | +108.9% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +66.5% | +125.3% | +31.3% | +91.1% |  | +78.6% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.4% | +115.9% | +34.2% | +66.9% |  | +71.3% |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.0% | +124.4% | +34.1% | +52.1% |  | +63.9% |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +46.3% | +119.9% | +34.6% | +47.4% |  | +62.0% |
| G20.Q75.G50 | month-end | drift | storm | +57.1% | +120.1% | +45.7% | +71.2% |  | +73.5% |
| G20.Q75.G50 | month-end | monthly EW | storm | +58.3% | +110.9% | +47.5% | +67.1% |  | +71.0% |
| G20.Q75.G50 | month-end | monthly EW | storm + trend half | +37.0% | +83.5% | +41.3% | +47.0% |  | +52.2% |
| G20.Q75.G50 | month-end | monthly EW | storm + trend out | +18.1% | +59.0% | +35.2% | +28.3% |  | +35.1% |
| G20.Q75.G50 | month-end | monthly EW | trend half | +40.9% | +95.1% | +46.8% | +52.3% |  | +58.8% |
| G20.Q75.G50 | month-end | monthly EW | none | +66.9% | +137.5% | +58.5% | +78.8% |  | +85.4% |
| G15.Q75.G67 | daily | drift | storm | +51.7% | +115.5% | +43.8% | +72.0% |  | +70.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.5% | +112.3% | +44.7% | +68.2% |  | +69.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +52.6% | +127.2% | +46.0% | +63.1% |  | +72.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +53.9% | +120.0% | +45.4% | +57.6% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +54.5% | +129.8% | +42.4% | +66.4% |  | +73.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +55.9% | +122.0% | +42.9% | +61.4% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.0% | +94.3% | +38.3% | +43.6% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.8% | +69.3% | +33.7% | +26.8% |  | +37.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.3% | +106.3% | +36.4% | +48.2% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +65.6% | +149.4% | +51.2% | +71.5% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.5% | +73.0% | +34.3% | +33.4% |  | +41.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.0% | +92.4% | +42.5% | +29.7% |  | +49.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +25.5% | +66.1% | +31.2% | +33.4% |  | +39.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +28.9% | +89.4% | +33.8% | +20.2% |  | +43.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +93.0% | +195.2% | +52.8% | +114.6% |  | +113.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +66.5% | +139.7% | +35.0% | +85.5% |  | +81.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.4% | +130.1% | +38.5% | +62.1% |  | +74.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +47.5% | +105.4% | +42.9% | +53.6% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +50.4% | +127.9% | +42.9% | +59.7% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +62.5% | +148.2% | +42.9% | +90.9% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +53.6% | +152.1% | +42.9% | +65.7% |  | +78.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +65.8% | +174.0% | +42.9% | +97.7% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +66.5% | +151.5% | +42.9% | +101.8% |  | +90.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +74.5% | +126.7% | +42.9% | +48.0% |  | +73.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +101.7% | +146.5% | +42.9% | +67.8% |  | +89.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +106.0% | +167.1% | +42.9% | +67.8% |  | +95.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +105.9% | +149.9% | +42.9% | +78.2% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +55.9% | +122.0% | +48.2% | +61.4% |  | +71.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +93.0% | +195.2% | +48.2% | +114.6% |  | +112.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +93.0% | +195.2% | +42.9% | +114.6% |  | +111.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +55.9% | +122.0% | +52.8% | +61.4% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +55.9% | +122.0% | +92.8% | +61.4% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +55.9% | +122.0% | +42.3% | +61.4% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +55.9% | +122.0% | +52.8% | +61.4% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +55.9% | +122.0% | +89.3% | +61.4% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +55.9% | +122.0% | +62.2% | +61.4% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +93.0% | +195.2% | +62.2% | +114.6% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +93.0% | +195.2% | +104.6% | +114.6% |  | +126.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +93.0% | +195.2% | +47.1% | +114.6% |  | +112.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +93.0% | +195.2% | +62.2% | +114.6% |  | +116.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +93.0% | +195.2% | +100.8% | +114.6% |  | +125.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.4% | +124.7% | +38.5% | +55.1% |  | +66.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +48.5% | +120.3% | +38.3% | +50.5% |  | +64.4% |
| G15.Q75.G67 | month-end | drift | storm | +51.6% | +121.7% | +46.1% | +73.5% |  | +73.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +52.1% | +112.7% | +47.4% | +69.7% |  | +70.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +31.6% | +85.7% | +41.2% | +48.9% |  | +51.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +13.4% | +61.5% | +35.2% | +29.4% |  | +34.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +35.3% | +97.7% | +46.8% | +54.3% |  | +58.5% |
| G15.Q75.G67 | month-end | monthly EW | none | +60.4% | +140.0% | +58.4% | +81.6% |  | +85.1% |
| G15.Q75.G50 | daily | drift | storm | +56.2% | +129.2% | +45.2% | +74.6% |  | +76.3% |
| G15.Q75.G50 | daily | monthly EW | storm | +57.7% | +127.7% | +45.8% | +69.2% |  | +75.1% |
| G15.Q75.G50 | daily, 3-day confirmation | drift | storm | +54.7% | +149.5% | +49.1% | +39.4% |  | +73.2% |
| G15.Q75.G50 | daily, 3-day confirmation | monthly EW | storm | +56.1% | +142.4% | +48.0% | +35.3% |  | +70.5% |
| G15.Q75.G50 | daily, 5-day confirmation | drift | storm | +60.1% | +150.0% | +48.2% | +41.0% |  | +74.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm | +61.7% | +142.5% | +48.5% | +35.3% |  | +72.0% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +41.7% | +111.6% | +43.6% | +20.8% |  | +54.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.6% | +83.8% | +38.8% | +6.9% |  | +38.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | trend half | +46.5% | +124.7% | +38.1% | +24.6% |  | +58.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | none | +72.4% | +172.5% | +52.8% | +43.5% |  | +85.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +29.5% | +86.5% | +39.7% | +11.4% |  | +41.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +37.3% | +108.7% | +49.1% | +7.4% |  | +50.6% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +29.5% | +79.0% | +35.0% | +11.4% |  | +38.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +27.1% | +105.9% | +42.1% | +6.1% |  | +45.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +100.1% | +226.9% | +62.0% | +80.1% |  | +117.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +72.7% | +164.1% | +41.0% | +55.6% |  | +83.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +74.5% | +152.1% | +45.2% | +35.8% |  | +76.9% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +59.5% | +122.6% | +48.5% | +31.2% |  | +65.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +63.2% | +146.8% | +48.5% | +36.1% |  | +73.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +84.3% | +167.5% | +48.5% | +53.6% |  | +88.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +67.3% | +172.9% | +48.5% | +40.5% |  | +82.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +88.7% | +195.2% | +48.5% | +58.4% |  | +97.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +87.1% | +174.2% | +48.5% | +63.6% |  | +93.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +85.3% | +146.4% | +48.5% | +25.1% |  | +76.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +114.5% | +167.7% | +48.5% | +40.9% |  | +92.9% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +119.9% | +189.5% | +48.5% | +39.4% |  | +99.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +118.1% | +174.2% | +48.5% | +51.0% |  | +98.0% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +61.7% | +142.5% | +55.2% | +35.3% |  | +73.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +100.1% | +226.9% | +55.2% | +80.1% |  | +115.6% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +100.1% | +226.9% | +48.5% | +80.1% |  | +113.9% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +61.7% | +142.5% | +62.0% | +35.3% |  | +75.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +61.7% | +142.5% | +107.5% | +35.3% |  | +86.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +61.7% | +142.5% | +46.0% | +35.3% |  | +71.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +61.7% | +142.5% | +62.0% | +35.3% |  | +75.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +61.7% | +142.5% | +102.8% | +35.3% |  | +85.6% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +61.7% | +142.5% | +74.2% | +35.3% |  | +78.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +100.1% | +226.9% | +74.2% | +80.1% |  | +120.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +100.1% | +226.9% | +123.1% | +80.1% |  | +132.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +100.1% | +226.9% | +53.7% | +80.1% |  | +115.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +100.1% | +226.9% | +74.2% | +80.1% |  | +120.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +100.1% | +226.9% | +118.1% | +80.1% |  | +131.3% |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.6% | +134.6% | +43.0% | +54.4% |  | +69.4% |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +48.3% | +130.0% | +42.8% | +49.4% |  | +67.6% |
| G15.Q75.G50 | month-end | drift | storm | +65.6% | +129.4% | +56.8% | +67.1% |  | +79.7% |
| G15.Q75.G50 | month-end | monthly EW | storm | +67.5% | +118.9% | +58.4% | +61.9% |  | +76.7% |
| G15.Q75.G50 | month-end | monthly EW | storm + trend half | +44.3% | +90.5% | +52.6% | +43.5% |  | +57.7% |
| G15.Q75.G50 | month-end | monthly EW | storm + trend out | +23.9% | +65.1% | +46.9% | +26.0% |  | +40.5% |
| G15.Q75.G50 | month-end | monthly EW | trend half | +48.4% | +102.6% | +59.6% | +48.6% |  | +64.8% |
| G15.Q75.G50 | month-end | monthly EW | none | +76.6% | +146.5% | +68.0% | +73.2% |  | +91.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | storm | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm + trend half | -27.0% | -19.7% | -15.1% | -23.8% | -19.5% |
| 20/15/15/10/15/10 | storm + trend out | -28.2% | -17.3% | -15.1% | -19.3% | -18.3% |
| 20/15/15/10/15/10 | trend half | -28.1% | -24.5% | -24.9% | -24.0% | -19.5% |
| 20/15/15/10/15/10 | none | -28.4% | -31.9% | -33.3% | -28.7% | -22.3% |
| 20/15/15/10/15/10 | storm + NDX ladder -10/-15 | -19.9% | -15.6% | -14.2% | -20.1% | -15.2% |
| 20/15/15/10/15/10 | storm + NDX ladder -12/-20 | -22.6% | -17.7% | -15.1% | -23.1% | -20.3% |
| 20/15/15/10/15/10 | NDX ladder -10/-15 alone | -19.9% | -15.6% | -19.9% | -20.1% | -15.2% |
| 20/15/15/10/15/10 | storm + book ladder -15/-20 | -24.4% | -20.3% | -15.1% | -22.8% | -15.2% |
| 20/15/15/10/15/10 | storm, V-shape 2x all | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm, V-shape 2x quality top quintile | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm, V-shape 2x quality top decile | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 50/50/0/0/0/0 | storm | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | -26.8% | -20.9% | -24.2% | -26.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | -30.3% | -17.0% | -24.2% | -24.1% | -24.1% |
| 50/50/0/0/0/0 | trend half | -28.6% | -25.9% | -29.4% | -26.6% | -25.4% |
| 50/50/0/0/0/0 | none | -27.7% | -34.8% | -34.4% | -29.2% | -27.9% |
| 50/50/0/0/0/0 | storm + NDX ladder -10/-15 | -19.7% | -16.4% | -23.0% | -22.5% | -20.3% |
| 50/50/0/0/0/0 | storm + NDX ladder -12/-20 | -20.2% | -18.5% | -24.2% | -25.3% | -25.9% |
| 50/50/0/0/0/0 | NDX ladder -10/-15 alone | -19.7% | -16.4% | -28.7% | -22.5% | -20.3% |
| 50/50/0/0/0/0 | storm + book ladder -15/-20 | -22.6% | -20.9% | -18.8% | -18.3% | -20.3% |
| 50/50/0/0/0/0 | storm, V-shape 2x all | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, V-shape 2x quality top quintile | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, V-shape 2x quality top decile | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 1x all | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x top-quartile | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x all | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile, 2x rest | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V stop-sized all | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x top-quartile, index exit | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x all, index exit | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile, 2x rest, index exit | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V stop-sized all, index exit | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + stock V 2x in bear recoveries | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + stock V 2x in bear recoveries | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in V windows | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until below 50-day | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak or 150-day break | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + 2x fresh confirmations in bear recoveries | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 30/30/25/5/5/0 | storm | -27.4% | -25.2% | -21.4% | -30.8% | -26.8% |
| 30/30/25/5/5/0 | storm + trend half | -28.6% | -21.7% | -21.4% | -27.2% | -24.2% |
| 30/30/25/5/5/0 | storm + trend out | -30.5% | -18.3% | -21.4% | -23.6% | -23.3% |
| 30/30/25/5/5/0 | trend half | -29.8% | -25.6% | -31.2% | -27.3% | -24.2% |
| 30/30/25/5/5/0 | none | -29.9% | -33.0% | -38.9% | -31.2% | -26.8% |
| 30/30/20/10/10/0 | storm | -29.7% | -24.9% | -19.7% | -30.6% | -23.4% |
| 30/30/20/10/10/0 | storm + trend half | -29.9% | -21.4% | -19.7% | -26.6% | -20.4% |
| 30/30/20/10/10/0 | storm + trend out | -30.7% | -18.1% | -19.7% | -22.7% | -19.2% |
| 30/30/20/10/10/0 | trend half | -31.0% | -26.1% | -28.0% | -26.9% | -20.4% |
| 30/30/20/10/10/0 | none | -31.9% | -34.2% | -34.1% | -31.0% | -23.4% |
| 35/35/25/2.5/2.5/0 | storm | -26.4% | -24.3% | -23.4% | -29.9% | -28.1% |
| 35/35/25/2.5/2.5/0 | storm + trend half | -28.7% | -20.5% | -23.4% | -26.7% | -25.4% |
| 35/35/25/2.5/2.5/0 | storm + trend out | -31.9% | -16.8% | -23.4% | -23.6% | -24.5% |
| 35/35/25/2.5/2.5/0 | trend half | -30.0% | -24.7% | -32.9% | -26.7% | -25.4% |
| 35/35/25/2.5/2.5/0 | none | -28.9% | -32.5% | -40.4% | -30.0% | -28.1% |
| 22/35/24/6/7/6 | storm | -28.5% | -23.7% | -20.0% | -30.1% | -24.4% |
| 22/35/24/6/7/6 | storm + trend half | -29.1% | -20.4% | -20.0% | -26.1% | -21.9% |
| 22/35/24/6/7/6 | storm + trend out | -30.4% | -17.3% | -20.0% | -22.1% | -21.1% |
| 22/35/24/6/7/6 | trend half | -30.2% | -25.2% | -29.0% | -26.3% | -21.9% |
| 22/35/24/6/7/6 | none | -30.6% | -33.1% | -35.6% | -30.5% | -24.4% |
| G20.Q50 | storm | -27.8% | -21.8% | -17.7% | -28.7% | -23.3% |
| G20.Q50 | storm + trend half | -28.2% | -18.9% | -17.7% | -24.9% | -20.3% |
| G20.Q50 | storm + trend out | -29.3% | -16.1% | -17.7% | -21.1% | -18.7% |
| G20.Q50 | trend half | -30.0% | -23.9% | -26.7% | -25.0% | -20.3% |
| G20.Q50 | none | -31.4% | -31.9% | -32.8% | -29.0% | -23.3% |
| G15.Q50 | storm | -28.6% | -22.9% | -19.4% | -27.2% | -22.8% |
| G15.Q50 | storm + trend half | -29.0% | -19.7% | -19.4% | -24.5% | -19.6% |
| G15.Q50 | storm + trend out | -30.0% | -16.7% | -19.4% | -22.0% | -18.3% |
| G15.Q50 | trend half | -30.9% | -25.9% | -30.1% | -24.6% | -19.6% |
| G15.Q50 | none | -32.5% | -34.8% | -38.1% | -27.3% | -22.8% |
| G10.Q50 | storm | -27.2% | -22.7% | -22.7% | -27.7% | -25.2% |
| G10.Q50 | storm + trend half | -28.8% | -19.7% | -22.7% | -25.8% | -21.7% |
| G10.Q50 | storm + trend out | -31.1% | -17.0% | -22.7% | -24.2% | -20.2% |
| G10.Q50 | trend half | -29.9% | -26.3% | -27.6% | -26.0% | -21.7% |
| G10.Q50 | none | -29.4% | -35.3% | -35.0% | -28.1% | -25.2% |
| G20.Q33 | storm | -29.0% | -24.9% | -16.3% | -29.9% | -21.2% |
| G20.Q33 | storm + trend half | -28.5% | -22.4% | -16.3% | -25.8% | -18.0% |
| G20.Q33 | storm + trend out | -28.8% | -20.2% | -16.3% | -21.8% | -14.8% |
| G20.Q33 | trend half | -29.7% | -24.8% | -24.0% | -25.8% | -18.0% |
| G20.Q33 | none | -31.3% | -29.8% | -30.0% | -29.9% | -21.2% |
| G20+Q50 | storm | -27.4% | -21.6% | -18.4% | -29.0% | -26.3% |
| G20+Q50 | storm + trend half | -28.1% | -18.9% | -18.4% | -25.6% | -23.9% |
| G20+Q50 | storm + trend out | -29.3% | -16.3% | -18.4% | -22.3% | -22.6% |
| G20+Q50 | trend half | -29.8% | -23.2% | -27.3% | -25.7% | -23.9% |
| G20+Q50 | none | -31.0% | -30.5% | -33.4% | -29.1% | -26.3% |
| Q30.G33 | storm | -25.4% | -24.1% | -15.0% | -26.7% | -26.1% |
| Q30.G33 | storm + trend half | -25.7% | -20.9% | -15.0% | -23.2% | -23.1% |
| Q30.G33 | storm + trend out | -26.5% | -18.0% | -15.0% | -19.7% | -21.6% |
| Q30.G33 | trend half | -26.8% | -23.7% | -22.6% | -23.3% | -23.1% |
| Q30.G33 | none | -27.5% | -29.8% | -28.3% | -27.0% | -26.1% |
| G20 | storm | -23.6% | -22.9% | -20.3% | -28.4% | -25.8% |
| G20 | storm + trend half | -24.9% | -19.4% | -20.3% | -24.6% | -23.7% |
| G20 | storm + trend out | -26.7% | -16.0% | -20.3% | -20.8% | -22.0% |
| G20 | trend half | -26.4% | -25.0% | -29.3% | -24.7% | -23.7% |
| G20 | none | -26.7% | -33.9% | -34.5% | -28.6% | -25.8% |
| G20.Q50.G50 | storm | -27.0% | -21.6% | -20.6% | -25.3% | -26.1% |
| G20.Q50.G50 | storm + trend half | -28.0% | -18.4% | -20.6% | -23.2% | -22.7% |
| G20.Q50.G50 | storm + trend out | -29.6% | -15.4% | -20.6% | -21.3% | -21.2% |
| G20.Q50.G50 | trend half | -29.9% | -24.6% | -26.9% | -23.4% | -22.7% |
| G20.Q50.G50 | none | -31.0% | -33.7% | -35.3% | -25.7% | -26.1% |
| G25.Q50.G50 | storm | -29.1% | -22.5% | -18.5% | -29.5% | -27.7% |
| G25.Q50.G50 | storm + trend half | -29.4% | -19.5% | -18.5% | -27.6% | -24.4% |
| G25.Q50.G50 | storm + trend out | -30.4% | -16.5% | -18.5% | -25.9% | -22.9% |
| G25.Q50.G50 | trend half | -31.4% | -24.5% | -27.9% | -27.8% | -24.4% |
| G25.Q50.G50 | none | -33.0% | -32.5% | -36.3% | -29.8% | -27.7% |
| G20.Q50.B50 | storm | -29.3% | -23.6% | -18.5% | -28.8% | -26.0% |
| G20.Q50.B50 | storm + trend half | -30.7% | -20.7% | -18.5% | -25.9% | -24.1% |
| G20.Q50.B50 | storm + trend out | -33.0% | -18.0% | -18.5% | -23.2% | -24.1% |
| G20.Q50.B50 | trend half | -31.8% | -26.3% | -27.2% | -25.9% | -24.1% |
| G20.Q50.B50 | none | -31.5% | -34.6% | -34.4% | -28.9% | -26.0% |
| G10.Q75 | storm | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + trend half | -26.5% | -21.4% | -23.2% | -26.7% | -25.4% |
| G10.Q75 | storm + trend out | -28.4% | -17.4% | -23.2% | -24.6% | -24.5% |
| G10.Q75 | trend half | -28.4% | -27.4% | -28.6% | -26.8% | -25.4% |
| G10.Q75 | none | -29.1% | -37.0% | -33.6% | -29.2% | -28.1% |
| G10.Q75 | storm + NDX ladder -10/-15 | -19.3% | -16.9% | -22.0% | -23.5% | -20.6% |
| G10.Q75 | storm + NDX ladder -12/-20 | -20.4% | -18.9% | -23.2% | -25.9% | -26.2% |
| G10.Q75 | NDX ladder -10/-15 alone | -19.3% | -16.9% | -27.8% | -23.5% | -20.6% |
| G10.Q75 | storm + book ladder -15/-20 | -22.9% | -21.5% | -18.2% | -17.5% | -20.6% |
| G10.Q75 | storm, V-shape 2x all | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, V-shape 2x quality top quintile | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, V-shape 2x quality top decile | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 1x all | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x top-quartile | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x all | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile, 2x rest | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V stop-sized all | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x top-quartile, index exit | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x all, index exit | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile, 2x rest, index exit | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V stop-sized all, index exit | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + stock V 2x in bear recoveries | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + stock V 2x in bear recoveries | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in V windows | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until below 50-day | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak or 150-day break | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + 2x fresh confirmations in bear recoveries | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q67 | storm | -24.8% | -24.3% | -21.6% | -28.6% | -28.1% |
| G10.Q67 | storm + trend half | -26.3% | -20.6% | -21.6% | -26.8% | -25.4% |
| G10.Q67 | storm + trend out | -28.4% | -17.1% | -21.6% | -25.2% | -24.5% |
| G10.Q67 | trend half | -28.2% | -26.7% | -27.0% | -27.0% | -25.4% |
| G10.Q67 | none | -28.8% | -36.0% | -32.2% | -29.0% | -28.1% |
| G15.Q75 | storm | -26.9% | -24.3% | -20.3% | -28.6% | -26.8% |
| G15.Q75 | storm + trend half | -27.0% | -20.3% | -20.3% | -25.9% | -24.2% |
| G15.Q75 | storm + trend out | -27.8% | -16.4% | -20.3% | -23.3% | -23.6% |
| G15.Q75 | trend half | -28.9% | -24.9% | -30.5% | -25.9% | -24.2% |
| G15.Q75 | none | -30.7% | -33.4% | -37.7% | -28.6% | -26.8% |
| G15.Q67 | storm | -26.2% | -24.8% | -19.6% | -27.8% | -26.0% |
| G15.Q67 | storm + trend half | -27.3% | -21.0% | -19.6% | -25.3% | -23.4% |
| G15.Q67 | storm + trend out | -29.1% | -17.3% | -19.6% | -23.0% | -22.5% |
| G15.Q67 | trend half | -29.2% | -26.4% | -29.9% | -25.3% | -23.4% |
| G15.Q67 | none | -30.1% | -35.3% | -37.2% | -27.8% | -26.0% |
| G20.Q75.G50 | storm | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm + trend half | -26.3% | -20.6% | -21.4% | -26.0% | -25.4% |
| G20.Q75.G50 | storm + trend out | -28.4% | -16.6% | -21.4% | -23.5% | -24.5% |
| G20.Q75.G50 | trend half | -28.2% | -25.5% | -27.9% | -26.2% | -25.4% |
| G20.Q75.G50 | none | -28.8% | -34.2% | -33.7% | -29.0% | -28.1% |
| G20.Q75.G50 | storm + NDX ladder -10/-15 | -19.3% | -16.1% | -20.3% | -22.3% | -20.6% |
| G20.Q75.G50 | storm + NDX ladder -12/-20 | -20.1% | -18.3% | -21.4% | -25.2% | -26.2% |
| G20.Q75.G50 | NDX ladder -10/-15 alone | -19.3% | -16.1% | -27.1% | -22.3% | -20.6% |
| G20.Q75.G50 | storm + book ladder -15/-20 | -22.5% | -20.6% | -18.0% | -17.9% | -19.0% |
| G20.Q75.G50 | storm, V-shape 2x all | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm, V-shape 2x quality top quintile | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm, V-shape 2x quality top decile | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G15.Q75.G67 | storm | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + trend half | -26.3% | -20.6% | -22.0% | -26.9% | -25.4% |
| G15.Q75.G67 | storm + trend out | -28.4% | -16.6% | -22.0% | -24.8% | -24.5% |
| G15.Q75.G67 | trend half | -28.2% | -25.5% | -27.4% | -27.1% | -25.4% |
| G15.Q75.G67 | none | -28.8% | -34.2% | -32.5% | -29.6% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.3% | -16.1% | -20.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.1% | -18.3% | -22.0% | -26.2% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.3% | -16.1% | -26.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.5% | -20.6% | -18.7% | -16.7% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G50 | storm | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + trend half | -27.6% | -20.9% | -22.7% | -27.0% | -27.1% |
| G15.Q75.G50 | storm + trend out | -30.3% | -16.8% | -22.7% | -25.1% | -25.3% |
| G15.Q75.G50 | trend half | -28.8% | -26.5% | -26.9% | -27.1% | -27.1% |
| G15.Q75.G50 | none | -28.1% | -35.8% | -29.9% | -29.5% | -30.3% |
| G15.Q75.G50 | storm + NDX ladder -10/-15 | -20.9% | -16.4% | -21.7% | -23.5% | -21.5% |
| G15.Q75.G50 | storm + NDX ladder -12/-20 | -21.5% | -18.6% | -22.7% | -26.0% | -27.8% |
| G15.Q75.G50 | NDX ladder -10/-15 alone | -20.9% | -16.4% | -26.9% | -23.5% | -21.5% |
| G15.Q75.G50 | storm + book ladder -15/-20 | -23.6% | -20.9% | -21.2% | -18.5% | -14.7% |
| G15.Q75.G50 | storm, V-shape 2x all | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, V-shape 2x quality top quintile | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, V-shape 2x quality top decile | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 1x all | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x top-quartile | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x all | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile, 2x rest | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V stop-sized all | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x top-quartile, index exit | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x all, index exit | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile, 2x rest, index exit | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V stop-sized all, index exit | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + stock V 2x in bear recoveries | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + stock V 2x in bear recoveries | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in V windows | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until below 50-day | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak or 150-day break | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + 2x fresh confirmations in bear recoveries | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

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
| 2018-08-29 | 0700.HK | 415.27 (2018-01-23) | 221.18 (2018-10-30) | 47% | third | 2019-01-10, 288.54 | 0.9% | 2019-01-14, 282.23 | stop | -2.2% |  | 1x |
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
