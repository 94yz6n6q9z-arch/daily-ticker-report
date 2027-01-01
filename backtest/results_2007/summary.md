# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 02:33 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7237 | +0.8% | +2.6% | +5.7% | +11.8% | 56% | +23.8% | +2.8% |
| 2 | 7444 | +0.5% | +1.5% | +3.0% | +6.3% | 56% | +18.1% | -2.7% |
| 3 | 7536 | +0.5% | +1.3% | +2.7% | +5.7% | 55% | +17.5% | -3.3% |
| 4 | 7508 | +0.5% | +1.7% | +3.4% | +7.3% | 57% | +19.2% | -1.7% |
| 5 | 7531 | +0.7% | +1.8% | +3.4% | +6.9% | 57% | +18.7% | -2.1% |
| 6 | 7425 | +0.7% | +2.2% | +4.3% | +8.7% | 59% | +20.5% | -0.3% |
| 7 | 7442 | +0.7% | +2.0% | +4.2% | +8.9% | 58% | +20.8% | -0.1% |
| 8 | 7431 | +0.8% | +2.7% | +5.2% | +9.6% | 56% | +21.5% | +0.6% |
| 9 | 7338 | +0.8% | +2.0% | +4.9% | +10.0% | 59% | +21.8% | +1.0% |
| 10 | 7104 | +1.1% | +3.5% | +7.2% | +15.3% | 60% | +27.0% | +6.3% |

Top decile minus bottom decile, 12M excess return: **+3.5 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 69425 | 14.9% | 3.5% | 5.1% |
| Score decile 10 | 6649 | 23.4% | 6.5% | 7.5% |
| Score decile 1 | 6803 | 17.6% | 5.4% | 6.0% |
| Score top quintile ∩ buy state | 5424 | 19.8% | 5.0% | 6.5% |
| Score top decile ∩ buy state | 2801 | 22.4% | 6.5% | 7.9% |
| Financials lane top decile ∩ buy state | 331 | 8.8% | 1.2% | 4.8% |
| Current gates proxy | 8467 | 16.8% | 4.9% | 9.7% |
| Inflection (buy state + accelerating growth) | 9512 | 16.4% | 4.2% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 11781 | 16.5% | 4.0% | 5.3% |
| Buy state, any score (all tickers) | 87487 | 15.3% | 4.1% | 5.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.7% / 63% (n=4077)
- 2020–22: +3.7% / 50% (n=1220)
- 2023–26: +18.3% / 58% (n=1352)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 123954 | +0.6% / +0.1% | 50% | +1.8% / +0.4% | 51% | +8.3% / +1.1% | 51% | +0.0% | -0.2% |
| Caution | 58706 | +0.3% / +0.0% | 50% | +1.0% / +0.0% | 50% | +4.8% / +0.0% | 50% | -0.1% | -1.4% |
| Ignition | 67 | +2.0% / +0.6% | 57% | +6.1% / +1.4% | 54% | +18.5% / +2.1% | 53% | +1.2% | +11.5% |
| Pullback-buy | 950 | +0.5% / -0.9% | 45% | +2.6% / -0.1% | 50% | +11.9% / +1.8% | 53% | +0.1% | +5.7% |
| Breakout | 12274 | +0.6% / -0.0% | 50% | +1.8% / +0.2% | 50% | +8.4% / +1.8% | 53% | +0.0% | +2.6% |
| Confirmed trend | 80390 | +0.6% / +0.1% | 51% | +1.9% / +0.4% | 51% | +8.3% / +2.2% | 53% | +0.2% | +2.6% |
| Base | 84296 | +0.3% / -0.0% | 50% | +0.8% / -0.0% | 50% | +4.2% / +0.5% | 51% | -0.2% | -1.6% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3882 | +1.3% | +3.8% | +15.2% | 61% |
| Caution | 2207 | +0.5% | +2.3% | +11.6% | 58% |
| Pullback-buy | 36 | +3.5% | +4.3% | +9.3% | 71% |
| Breakout | 699 | +0.5% | +0.6% | +9.8% | 55% |
| Confirmed trend | 4950 | +0.9% | +2.7% | +12.7% | 58% |
| Base | 2702 | +0.8% | +2.2% | +10.1% | 59% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.3% | +25.6% | 0.63 | -24.4% | 41% | 2 |
| Financials lane: top quintile ∩ Buy state | +12.2% | +21.0% | 0.65 | -37.1% | 51% | 3 |
| Score top decile | +22.3% | +21.5% | 1.05 | -48.6% | 65% | 31 |
| Score top quintile ∩ Buy state | +18.8% | +20.5% | 0.95 | -42.5% | 62% | 25 |
| Score top decile ∩ Buy state | +21.0% | +22.0% | 0.98 | -50.0% | 63% | 13 |
| Score top decile ∩ Confirmed trend | +23.1% | +23.0% | 1.03 | -49.9% | 64% | 12 |
| Buy state only (all tickers) | +16.1% | +14.0% | 1.14 | -38.6% | 72% | 409 |
| Inflection (buy state + accelerating growth) | +17.5% | +18.7% | 0.96 | -43.1% | 62% | 44 |
| Score top quintile ∩ Buy state OR Inflection | +17.2% | +18.3% | 0.96 | -44.0% | 61% | 54 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.3% | +23.0% | 1.00 | -58.0% | 64% | 41 |
| 12-1 momentum top decile (all) | +24.1% | +19.6% | 1.21 | -44.7% | 69% | 157 |
| Scored universe (equal weight) | +18.0% | +17.8% | 1.02 | -43.8% | 65% | 323 |
| All tickers (equal weight) | +15.3% | +15.1% | 1.02 | -42.4% | 71% | 1574 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +19.8% | 1.19 | -24.8% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.0% | +20.8% | 1.22 | -27.7% | 59% | 12 |
| Score top decile + NDX storm-warning regime | +23.6% | +18.3% | 1.26 | -19.8% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.4% | +16.8% | 1.14 | -21.7% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.5% | +14.5% | 1.25 | -18.5% | 59% | 323 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.3% | +19.8% | 1.21 | -23.3% | 59% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.4% | +20.7% | 1.24 | -24.3% | 60% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.1% | +18.4% | 1.28 | -19.4% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.4% | +16.9% | 1.14 | -21.6% | 57% | 44 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.6% | +14.7% | 1.24 | -23.0% | 59% | 323 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3384** across 1345 tickers (741 episodes in names with fundamentals). Median gain 183%, median length 502 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3384 | 89% | **71%** | 43% | 44% |
| Technical buy state (any) | with fundamentals | 741 | 90% | **70%** | 38% | 41% |
| Score top quintile | with fundamentals | 741 | 51% | **40%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 741 | 43% | **28%** | 16% | 33% |
| Current gates proxy | with fundamentals | 741 | 46% | **30%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 741 | 76% | **53%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 741 | 80% | **57%** | 29% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3319): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 111 | 20% | 37% | 41% | 51% |
| 2009 | 61 | 11% | 43% | 46% | 56% |
| 2010 | 16 | 56% | 50% | 62% | 69% |
| 2011 | 18 | 22% | 56% | 61% | 67% |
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
| REGN | 2010-06-28 | 2015-08-05 | +2341% | 2012-10-31 | 14% | 2011-02-28 | 66% | yes | -21% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
| MPWR | 2011-09-28 | 2018-09-04 | +1494% | 2014-07-31 | 19% | 2012-03-30 | 50% | yes | -17% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |
| DXCM | 2011-11-17 | 2015-09-17 | +1356% | – |  | 2013-05-31 | 29% | yes | -17% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | storm | +22.0% | -36.1% | 2026-11-20 | 1.06 | 1386 | 37% | +6.9% | -2.5% | 6% | 0% | 62 / 102 | 20.8 | 33 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | storm | +21.6% | -35.0% | 2026-11-20 | 1.06 | 1386 | 37% | +6.9% | -2.5% | 6% | 0% | 62 / 102 | 20.8 | 33 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -35.5% | 2025-04-08 | 1.04 | 1266 | 39% | +7.2% | -2.3% | 6% | 0% | 71 / 108 | 20.2 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.3% | -32.7% | 2025-04-21 | 1.16 | 821 | 45% | +11.6% | -2.2% | 9% | 0% | 104 / 153 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.7% | -30.8% | 2025-04-21 | 1.17 | 821 | 45% | +11.6% | -2.2% | 9% | 0% | 104 / 153 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -33.4% | 2025-04-21 | 1.13 | 756 | 44% | +10.7% | -2.5% | 9% | 0% | 104 / 152 | 17.2 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.9% | -31.5% | 2025-04-08 | 1.14 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -28.9% | 2025-04-08 | 1.14 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -31.0% | 2025-04-04 | 1.12 | 651 | 47% | +12.6% | -1.7% | 11% | 0% | 126 / 176 | 17.0 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.3% | -27.0% | 2018-12-24 | 1.13 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.2% | -30.0% | 2019-03-07 | 1.02 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.3% | -28.2% | 2009-07-07 | 1.02 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.7% | -47.3% | 2008-10-09 | 0.91 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +17.0% | -29.2% | 2011-10-03 | 0.99 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +19.3% | -28.5% | 2011-10-03 | 1.06 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +16.2% | -29.2% | 2011-10-03 | 0.93 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.2% | -25.1% | 2012-11-15 | 1.10 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.1% | -28.9% | 2025-04-08 | 1.25 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +27.2% | -28.9% | 2025-04-08 | 1.20 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +25.7% | -28.9% | 2025-04-08 | 1.18 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.0% | -34.7% | 2026-11-20 | 1.02 | 605 | 47% | +12.2% | -1.5% | 10% | 0% | 127 / 174 | 15.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.7% | -31.6% | 2026-11-20 | 1.03 | 605 | 47% | +12.2% | -1.5% | 10% | 0% | 127 / 174 | 15.5 | 33 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -32.2% | 2025-04-21 | 1.03 | 581 | 48% | +12.1% | -1.3% | 10% | 1% | 121 / 170 | 14.7 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | storm | +23.3% | -33.4% | 2026-11-20 | 1.10 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm | +22.7% | -30.5% | 2026-11-20 | 1.11 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -30.3% | 2025-04-08 | 1.13 | 709 | 50% | +16.1% | +0.0% | 13% | 1% | 151 / 197 | 20.7 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.6% | -27.8% | 2026-11-20 | 1.08 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.3% | -27.8% | 2019-02-21 | 0.96 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | trend half | +18.8% | -29.1% | 2008-10-27 | 0.99 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | none | +20.8% | -51.2% | 2008-10-27 | 0.91 | 692 | 50% | +17.8% | +0.0% | 14% | 2% | 153 / 214 | 21.9 | 33 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +26.2% | -41.7% | 2026-11-25 | 1.10 | 1303 | 35% | +7.9% | -3.0% | 7% | 0% | 49 / 94 | 17.9 | 33 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +25.5% | -40.7% | 2026-11-25 | 1.09 | 1303 | 35% | +7.9% | -3.0% | 7% | 0% | 49 / 94 | 17.9 | 33 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -34.8% | 2025-04-08 | 1.10 | 1141 | 37% | +8.5% | -2.7% | 8% | 0% | 64 / 102 | 17.2 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -36.1% | 2025-04-21 | 1.16 | 768 | 43% | +13.2% | -2.6% | 11% | 1% | 100 / 145 | 16.4 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -35.0% | 2025-04-21 | 1.17 | 768 | 43% | +13.2% | -2.6% | 11% | 1% | 100 / 145 | 16.4 | 33 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -36.9% | 2025-04-21 | 1.14 | 696 | 43% | +12.0% | -2.8% | 11% | 0% | 100 / 143 | 14.9 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.5% | -31.5% | 2025-04-08 | 1.19 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -30.5% | 2025-04-08 | 1.20 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -31.9% | 2025-04-08 | 1.16 | 588 | 47% | +14.1% | -1.4% | 12% | 1% | 122 / 166 | 14.5 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.3% | -29.3% | 2023-02-21 | 1.17 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.5% | -31.5% | 2019-02-13 | 1.05 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.2% | -29.7% | 2022-06-13 | 1.12 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.1% | -45.7% | 2009-07-07 | 1.05 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.2% | -31.7% | 2011-12-19 | 1.03 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.0% | -31.1% | 2011-11-25 | 1.11 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.0% | -31.7% | 2011-12-19 | 1.00 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.6% | -29.2% | 2011-12-19 | 1.12 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.0% | -34.5% | 2023-05-02 | 1.29 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +32.1% | -31.0% | 2023-02-21 | 1.24 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +31.0% | -31.2% | 2023-05-02 | 1.23 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.7% | -30.5% | 2025-04-08 | 1.17 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.6% | -31.5% | 2020-04-03 | 1.19 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.4% | -35.7% | 2020-04-03 | 1.23 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.4% | -32.7% | 2020-04-03 | 1.20 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.2% | -36.9% | 2020-04-03 | 1.23 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.1% | -36.5% | 2020-04-03 | 1.23 | 707 | 48% | +16.4% | -1.3% | 14% | 2% | 117 / 166 | 17.0 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.3% | -31.5% | 2020-04-03 | 1.20 | 714 | 48% | +16.1% | -1.0% | 12% | 2% | 105 / 159 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.1% | -35.7% | 2020-04-03 | 1.25 | 714 | 48% | +16.1% | -1.0% | 12% | 2% | 105 / 159 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.7% | -36.9% | 2020-04-03 | 1.25 | 714 | 48% | +16.1% | -1.0% | 12% | 2% | 105 / 159 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.7% | -36.5% | 2020-04-03 | 1.25 | 714 | 48% | +16.1% | -1.0% | 12% | 2% | 105 / 159 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +30.4% | -30.5% | 2025-04-08 | 1.21 | 639 | 47% | +16.6% | -1.3% | 13% | 2% | 131 / 178 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.8% | -30.5% | 2025-04-08 | 1.31 | 639 | 47% | +16.6% | -1.3% | 13% | 2% | 131 / 178 | 16.6 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +34.1% | -30.5% | 2025-04-08 | 1.30 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.6% | -34.5% | 2023-05-02 | 1.19 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +35.8% | -34.5% | 2023-05-02 | 1.25 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.2% | -34.1% | 2023-02-21 | 1.16 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.9% | -34.5% | 2023-05-02 | 1.15 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.7% | -34.5% | 2023-05-02 | 1.21 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +32.0% | -32.1% | 2023-10-26 | 1.21 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.4% | -32.1% | 2023-10-26 | 1.30 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +41.7% | -33.1% | 2023-10-26 | 1.36 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.7% | -31.1% | 2023-02-21 | 1.27 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.6% | -32.1% | 2023-10-26 | 1.27 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.5% | -32.1% | 2023-10-26 | 1.32 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -34.8% | 2025-04-11 | 1.06 | 607 | 46% | +13.8% | -1.6% | 12% | 1% | 118 / 162 | 14.5 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -33.5% | 2025-04-11 | 1.06 | 607 | 46% | +13.8% | -1.6% | 12% | 1% | 118 / 162 | 14.5 | 33 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -34.8% | 2025-04-11 | 1.07 | 566 | 49% | +13.9% | -0.2% | 12% | 1% | 120 / 161 | 13.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +27.9% | -31.9% | 2026-11-20 | 1.13 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +27.1% | -30.0% | 2025-04-08 | 1.13 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -30.6% | 2025-04-08 | 1.16 | 646 | 49% | +17.4% | -0.1% | 13% | 1% | 123 / 181 | 17.3 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -27.9% | 2018-12-24 | 1.11 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.4% | -34.1% | 2019-10-02 | 1.01 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +23.5% | -30.1% | 2008-10-27 | 1.05 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +25.9% | -52.8% | 2008-10-27 | 0.98 | 634 | 50% | +19.3% | -0.2% | 14% | 2% | 151 / 197 | 18.5 | 33 |
| 30/30/25/5/5/0 | daily | Caution/Exit | drift | storm | +24.0% | -44.5% | 2026-12-14 | 1.05 | 1337 | 35% | +7.4% | -3.1% | 7% | 0% | 53 / 97 | 18.9 | 33 |
| 30/30/25/5/5/0 | daily | Caution/Exit | monthly EW | storm | +23.4% | -43.5% | 2026-12-14 | 1.05 | 1337 | 35% | +7.4% | -3.1% | 7% | 0% | 53 / 97 | 18.9 | 33 |
| 30/30/25/5/5/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -36.9% | 2025-04-08 | 1.04 | 1191 | 36% | +7.9% | -2.8% | 8% | 0% | 67 / 104 | 18.2 | 33 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.3% | -35.7% | 2026-11-20 | 1.09 | 796 | 42% | +12.4% | -2.9% | 11% | 1% | 99 / 145 | 17.0 | 33 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.5% | -33.4% | 2025-04-21 | 1.09 | 796 | 42% | +12.4% | -2.9% | 11% | 1% | 99 / 145 | 17.0 | 33 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -34.8% | 2025-04-21 | 1.07 | 716 | 42% | +11.2% | -3.4% | 11% | 0% | 99 / 145 | 15.5 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.2% | -34.5% | 2025-04-08 | 1.08 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -32.5% | 2025-04-08 | 1.08 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -33.6% | 2025-04-04 | 1.04 | 619 | 45% | +13.2% | -2.5% | 11% | 0% | 118 / 165 | 15.1 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.1% | -28.9% | 2025-04-08 | 1.05 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.6% | -32.9% | 2019-03-06 | 0.93 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.5% | -31.2% | 2022-06-13 | 0.98 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.7% | -45.8% | 2009-07-10 | 0.91 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 | 33 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -35.0% | 2026-11-20 | 1.03 | 606 | 45% | +12.9% | -1.9% | 11% | 1% | 124 / 167 | 14.9 | 33 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.2% | -33.0% | 2025-04-21 | 1.05 | 606 | 45% | +12.9% | -1.9% | 11% | 1% | 124 / 167 | 14.9 | 33 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -34.0% | 2025-04-21 | 1.07 | 574 | 47% | +12.7% | -1.0% | 11% | 1% | 119 / 164 | 13.9 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | drift | storm | +25.8% | -35.5% | 2026-11-20 | 1.10 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm | +25.2% | -34.6% | 2026-11-20 | 1.11 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -31.5% | 2025-04-08 | 1.10 | 678 | 49% | +16.7% | -0.4% | 14% | 2% | 123 / 186 | 18.6 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -32.1% | 2026-11-20 | 1.07 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -31.3% | 2019-02-13 | 0.95 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | trend half | +21.4% | -32.1% | 2026-11-20 | 1.01 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | none | +23.9% | -44.4% | 2008-10-27 | 0.96 | 661 | 49% | +18.4% | -0.4% | 15% | 2% | 151 / 202 | 19.8 | 33 |
| 30/30/20/10/10/0 | daily | Caution/Exit | drift | storm | +24.2% | -42.2% | 2026-11-20 | 1.07 | 1365 | 37% | +7.7% | -2.8% | 7% | 0% | 55 / 98 | 19.6 | 33 |
| 30/30/20/10/10/0 | daily | Caution/Exit | monthly EW | storm | +23.7% | -41.6% | 2026-11-20 | 1.07 | 1365 | 37% | +7.7% | -2.8% | 7% | 0% | 55 / 98 | 19.6 | 33 |
| 30/30/20/10/10/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -37.0% | 2025-04-08 | 1.05 | 1220 | 38% | +8.2% | -2.5% | 7% | 0% | 69 / 105 | 18.8 | 33 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.8% | -34.9% | 2025-04-21 | 1.12 | 798 | 44% | +13.1% | -2.4% | 11% | 0% | 99 / 149 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.9% | -32.8% | 2025-04-21 | 1.12 | 798 | 44% | +13.1% | -2.4% | 11% | 0% | 99 / 149 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -35.5% | 2018-12-24 | 1.06 | 720 | 43% | +11.6% | -2.9% | 11% | 0% | 100 / 147 | 15.9 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.7% | -34.1% | 2025-04-08 | 1.08 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.9% | -32.2% | 2025-04-08 | 1.08 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -36.2% | 2018-12-24 | 1.01 | 632 | 46% | +13.5% | -2.1% | 11% | 0% | 119 / 169 | 15.8 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.1% | -29.9% | 2018-12-24 | 1.07 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.9% | -35.1% | 2019-10-02 | 0.97 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.8% | -33.1% | 2009-07-10 | 0.96 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.9% | -52.7% | 2009-07-10 | 0.86 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 | 33 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.9% | -35.1% | 2026-11-20 | 1.03 | 619 | 46% | +12.9% | -1.7% | 11% | 1% | 128 / 170 | 15.4 | 33 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.6% | -33.4% | 2025-04-21 | 1.04 | 619 | 46% | +12.9% | -1.7% | 11% | 1% | 128 / 170 | 15.4 | 33 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -35.2% | 2019-01-14 | 1.04 | 588 | 48% | +13.0% | -0.9% | 11% | 1% | 124 / 166 | 14.5 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | drift | storm | +24.9% | -36.9% | 2026-11-20 | 1.08 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -35.3% | 2026-11-20 | 1.09 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.9% | 2026-11-20 | 1.09 | 690 | 50% | +17.0% | +0.3% | 13% | 1% | 150 / 187 | 19.1 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.3% | -32.7% | 2026-11-20 | 1.06 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.8% | -30.9% | 2019-02-13 | 0.95 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | trend half | +20.3% | -32.7% | 2026-11-20 | 0.98 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | none | +22.1% | -48.0% | 2008-10-27 | 0.91 | 672 | 50% | +18.4% | +0.0% | 14% | 2% | 153 / 204 | 20.3 | 33 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | drift | storm | +25.6% | -45.1% | 2026-11-23 | 1.09 | 1327 | 36% | +7.6% | -3.0% | 7% | 0% | 53 / 96 | 18.7 | 33 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | monthly EW | storm | +25.2% | -43.9% | 2026-11-23 | 1.09 | 1327 | 36% | +7.6% | -3.0% | 7% | 0% | 53 / 96 | 18.7 | 33 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -36.6% | 2026-11-23 | 1.08 | 1174 | 37% | +8.1% | -2.7% | 7% | 0% | 67 / 103 | 17.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -37.4% | 2026-11-20 | 1.11 | 790 | 43% | +13.0% | -2.7% | 11% | 1% | 99 / 146 | 17.0 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -35.0% | 2026-11-20 | 1.10 | 790 | 43% | +13.0% | -2.7% | 11% | 1% | 99 / 146 | 17.0 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -34.8% | 2025-04-21 | 1.07 | 712 | 42% | +11.3% | -3.2% | 11% | 0% | 99 / 144 | 15.3 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.9% | -33.6% | 2025-04-08 | 1.11 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -31.6% | 2025-04-07 | 1.12 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.6% | 2025-04-04 | 1.07 | 612 | 46% | +13.6% | -2.6% | 11% | 0% | 118 / 166 | 15.0 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.6% | -28.7% | 2018-12-24 | 1.08 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.8% | -34.8% | 2019-10-02 | 0.96 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -33.2% | 2022-06-13 | 1.04 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.6% | -45.2% | 2009-07-08 | 0.99 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.5% | -38.0% | 2026-11-23 | 1.05 | 606 | 46% | +13.5% | -1.5% | 11% | 1% | 124 / 168 | 14.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -35.0% | 2026-11-23 | 1.06 | 606 | 46% | +13.5% | -1.5% | 11% | 1% | 124 / 168 | 14.9 | 33 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -34.0% | 2026-12-21 | 1.06 | 570 | 49% | +13.0% | -0.4% | 11% | 1% | 119 / 164 | 13.8 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | drift | storm | +26.3% | -34.7% | 2026-11-20 | 1.10 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -32.9% | 2026-11-20 | 1.11 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -32.2% | 2025-04-08 | 1.12 | 662 | 50% | +17.7% | -0.2% | 13% | 2% | 123 / 186 | 18.3 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.2% | -30.4% | 2026-11-20 | 1.07 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.3% | -33.7% | 2019-10-02 | 0.95 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | trend half | +22.2% | -30.4% | 2026-11-20 | 1.03 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | none | +25.5% | -47.8% | 2008-10-27 | 0.99 | 648 | 50% | +19.2% | -0.1% | 15% | 2% | 152 / 204 | 19.6 | 33 |
| 22/35/24/6/7/6 | daily | Caution/Exit | drift | storm | +23.9% | -40.9% | 2026-11-20 | 1.06 | 1353 | 35% | +7.2% | -2.9% | 7% | 0% | 55 / 98 | 19.4 | 33 |
| 22/35/24/6/7/6 | daily | Caution/Exit | monthly EW | storm | +23.2% | -40.1% | 2026-11-20 | 1.05 | 1353 | 35% | +7.2% | -2.9% | 7% | 0% | 55 / 98 | 19.4 | 33 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -36.3% | 2025-04-08 | 1.04 | 1208 | 37% | +7.8% | -2.6% | 7% | 0% | 68 / 105 | 18.7 | 33 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.2% | -35.2% | 2025-04-21 | 1.11 | 803 | 43% | +11.9% | -2.9% | 11% | 0% | 96 / 145 | 17.2 | 33 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.1% | -33.0% | 2025-04-21 | 1.10 | 803 | 43% | +11.9% | -2.9% | 11% | 0% | 96 / 145 | 17.2 | 33 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -34.1% | 2025-04-21 | 1.09 | 720 | 42% | +10.8% | -3.5% | 10% | 0% | 98 / 146 | 15.7 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -33.8% | 2025-04-08 | 1.09 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.6% | -31.7% | 2025-04-08 | 1.08 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -33.5% | 2025-04-04 | 1.05 | 623 | 45% | +12.7% | -2.5% | 11% | 0% | 118 / 167 | 15.4 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.5% | -29.1% | 2018-12-24 | 1.05 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.1% | -34.0% | 2019-10-02 | 0.94 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.0% | -30.2% | 2018-12-24 | 0.98 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.3% | -44.5% | 2009-07-10 | 0.92 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 | 33 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.5% | -34.1% | 2025-04-21 | 1.01 | 615 | 45% | +12.4% | -1.8% | 10% | 1% | 124 / 170 | 15.3 | 33 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.1% | -32.7% | 2025-04-21 | 1.02 | 615 | 45% | +12.4% | -1.8% | 10% | 1% | 124 / 170 | 15.3 | 33 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -35.1% | 2019-01-14 | 1.01 | 590 | 47% | +12.0% | -1.4% | 11% | 1% | 119 / 165 | 14.5 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | drift | storm | +25.3% | -35.0% | 2026-11-20 | 1.09 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm | +24.5% | -33.5% | 2026-11-20 | 1.09 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -30.8% | 2025-04-08 | 1.07 | 686 | 49% | +16.2% | -0.5% | 13% | 1% | 123 / 186 | 18.8 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.2% | -31.1% | 2026-11-20 | 1.05 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.5% | -31.5% | 2019-10-02 | 0.93 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | trend half | +20.5% | -31.1% | 2026-11-20 | 0.98 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | none | +22.7% | -45.4% | 2008-10-27 | 0.92 | 671 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 | 33 |
| G20.Q50 | daily | Caution/Exit | drift | storm | +23.2% | -40.1% | 2026-11-20 | 1.07 | 1389 | 36% | +6.9% | -2.8% | 7% | 0% | 56 / 98 | 20.1 | 33 |
| G20.Q50 | daily | Caution/Exit | monthly EW | storm | +22.4% | -38.9% | 2026-11-20 | 1.06 | 1389 | 36% | +6.9% | -2.8% | 7% | 0% | 56 / 98 | 20.1 | 33 |
| G20.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -32.3% | 2025-04-08 | 1.05 | 1262 | 38% | +7.2% | -2.4% | 7% | 0% | 67 / 105 | 19.5 | 33 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.1% | -33.2% | 2026-11-20 | 1.14 | 827 | 43% | +12.0% | -2.8% | 10% | 0% | 98 / 149 | 18.2 | 33 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.2% | -31.1% | 2026-11-20 | 1.14 | 827 | 43% | +12.0% | -2.8% | 10% | 0% | 98 / 149 | 18.2 | 33 |
| G20.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -30.9% | 2025-04-21 | 1.08 | 755 | 42% | +10.2% | -3.1% | 9% | 0% | 100 / 147 | 16.6 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.9% | -32.1% | 2025-04-08 | 1.08 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.3% | -29.9% | 2025-04-08 | 1.09 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -31.2% | 2025-04-04 | 1.04 | 651 | 45% | +12.0% | -2.1% | 10% | 1% | 121 / 170 | 16.4 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.4% | -28.2% | 2018-12-24 | 1.07 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.3% | -30.4% | 2019-03-07 | 0.97 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.5% | -30.0% | 2018-12-24 | 1.02 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.0% | -42.6% | 2009-07-08 | 0.94 | 683 | 47% | +14.2% | -1.6% | 12% | 2% | 126 / 180 | 18.1 | 33 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.0% | -34.6% | 2026-11-20 | 1.06 | 607 | 46% | +13.0% | -1.9% | 11% | 0% | 130 / 175 | 15.5 | 33 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.4% | -31.3% | 2026-11-20 | 1.07 | 607 | 46% | +13.0% | -1.9% | 11% | 0% | 130 / 175 | 15.5 | 33 |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -29.3% | 2026-11-20 | 1.07 | 581 | 47% | +12.4% | -1.3% | 11% | 1% | 125 / 169 | 14.5 | 33 |
| G20.Q50 | month-end | Caution/Exit | drift | storm | +25.7% | -32.5% | 2026-11-20 | 1.14 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm | +24.9% | -30.2% | 2026-11-20 | 1.15 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G20.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -28.9% | 2025-04-04 | 1.14 | 717 | 49% | +15.9% | -0.4% | 13% | 2% | 123 / 190 | 20.1 | 33 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.4% | -27.7% | 2026-11-20 | 1.10 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.7% | -28.2% | 2019-02-21 | 0.97 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | trend half | +21.7% | -27.7% | 2026-11-20 | 1.05 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G20.Q50 | month-end | Caution/Exit | monthly EW | none | +24.9% | -45.5% | 2008-10-27 | 0.99 | 696 | 49% | +17.9% | -0.5% | 15% | 2% | 152 / 209 | 21.4 | 33 |
| G15.Q50 | daily | Caution/Exit | drift | storm | +24.8% | -39.6% | 2026-11-20 | 1.08 | 1064 | 36% | +7.3% | -3.0% | 7% | 0% | 56 / 98 | 15.4 | 25 |
| G15.Q50 | daily | Caution/Exit | monthly EW | storm | +23.9% | -38.9% | 2026-11-20 | 1.07 | 1064 | 36% | +7.3% | -3.0% | 7% | 0% | 56 / 98 | 15.4 | 25 |
| G15.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -32.0% | 2025-04-08 | 1.07 | 956 | 37% | +7.7% | -2.8% | 8% | 0% | 68 / 105 | 14.8 | 25 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -33.8% | 2026-11-20 | 1.13 | 638 | 42% | +12.3% | -3.1% | 11% | 0% | 99 / 146 | 13.8 | 25 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -32.1% | 2026-11-20 | 1.12 | 638 | 42% | +12.3% | -3.1% | 11% | 0% | 99 / 146 | 13.8 | 25 |
| G15.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -33.3% | 2025-04-21 | 1.04 | 576 | 41% | +10.3% | -3.8% | 10% | 0% | 100 / 143 | 12.4 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -31.2% | 2025-04-08 | 1.09 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -28.9% | 2026-11-20 | 1.09 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -31.4% | 2025-04-04 | 1.02 | 498 | 45% | +12.3% | -2.8% | 11% | 1% | 118 / 166 | 12.3 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.4% | -29.0% | 2018-12-24 | 1.05 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.7% | -34.8% | 2019-10-02 | 0.93 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.2% | -30.9% | 2018-12-24 | 0.99 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -44.3% | 2009-07-08 | 0.94 | 524 | 46% | +15.0% | -2.1% | 13% | 2% | 123 / 178 | 13.8 | 25 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -34.9% | 2026-11-20 | 1.00 | 479 | 46% | +12.7% | -2.2% | 11% | 0% | 121 / 169 | 12.0 | 25 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.3% | -32.3% | 2026-11-20 | 1.01 | 479 | 46% | +12.7% | -2.2% | 11% | 0% | 121 / 169 | 12.0 | 25 |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -31.8% | 2016-05-13 | 1.04 | 456 | 46% | +12.3% | -1.6% | 11% | 0% | 118 / 165 | 11.2 | 25 |
| G15.Q50 | month-end | Caution/Exit | drift | storm | +26.2% | -34.8% | 2026-11-20 | 1.11 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -33.5% | 2026-11-20 | 1.12 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G15.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -29.6% | 2025-04-04 | 1.12 | 552 | 49% | +16.5% | -0.3% | 14% | 2% | 123 / 189 | 15.4 | 25 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.1% | -31.1% | 2026-11-20 | 1.07 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.3% | -30.0% | 2026-07-29 | 0.94 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | trend half | +21.9% | -31.1% | 2026-11-20 | 1.01 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G15.Q50 | month-end | Caution/Exit | monthly EW | none | +24.7% | -52.8% | 2008-10-27 | 0.95 | 531 | 50% | +18.7% | +0.1% | 15% | 3% | 152 / 209 | 16.3 | 25 |
| G10.Q50 | daily | Caution/Exit | drift | storm | +26.8% | -39.5% | 2026-11-23 | 1.08 | 749 | 36% | +7.7% | -2.9% | 7% | 0% | 54 / 96 | 10.6 | 17 |
| G10.Q50 | daily | Caution/Exit | monthly EW | storm | +25.6% | -38.2% | 2026-11-23 | 1.07 | 749 | 36% | +7.7% | -2.9% | 7% | 0% | 54 / 96 | 10.6 | 17 |
| G10.Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -43.3% | 2025-05-06 | 1.00 | 664 | 38% | +8.2% | -2.6% | 8% | 0% | 67 / 104 | 10.2 | 17 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.5% | -34.1% | 2025-04-11 | 1.16 | 433 | 43% | +13.7% | -2.8% | 12% | 0% | 98 / 146 | 9.4 | 17 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -33.1% | 2025-04-11 | 1.15 | 433 | 43% | +13.7% | -2.8% | 12% | 0% | 98 / 146 | 9.4 | 17 |
| G10.Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -38.3% | 2025-04-11 | 1.11 | 385 | 43% | +12.2% | -3.1% | 11% | 0% | 99 / 144 | 8.5 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.6% | -34.3% | 2026-11-20 | 1.09 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -31.2% | 2026-11-20 | 1.08 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -33.7% | 2025-04-08 | 1.07 | 333 | 45% | +13.8% | -2.4% | 12% | 1% | 118 / 167 | 8.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -28.8% | 2018-12-24 | 1.03 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.7% | -36.2% | 2019-10-08 | 0.91 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -29.9% | 2018-12-24 | 0.99 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.3% | -46.3% | 2009-07-07 | 0.95 | 353 | 47% | +16.4% | -1.5% | 14% | 2% | 126 / 179 | 9.4 | 17 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -35.4% | 2026-12-21 | 0.99 | 335 | 47% | +13.2% | -1.4% | 11% | 1% | 126 / 164 | 8.2 | 17 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.0% | -33.1% | 2025-04-11 | 0.98 | 335 | 47% | +13.2% | -1.4% | 11% | 1% | 126 / 164 | 8.2 | 17 |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -34.7% | 2025-04-11 | 1.02 | 317 | 50% | +13.1% | -0.2% | 10% | 1% | 124 / 161 | 7.7 | 17 |
| G10.Q50 | month-end | Caution/Exit | drift | storm | +29.0% | -34.3% | 2026-11-20 | 1.12 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -33.6% | 2026-11-20 | 1.12 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G10.Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -33.9% | 2025-05-07 | 1.09 | 394 | 48% | +16.4% | -0.5% | 13% | 1% | 123 / 180 | 10.6 | 17 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.1% | -31.0% | 2026-11-20 | 1.07 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.9% | -34.4% | 2019-10-23 | 0.94 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -31.0% | 2026-11-20 | 1.02 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G10.Q50 | month-end | Caution/Exit | monthly EW | none | +26.3% | -53.5% | 2008-09-29 | 0.97 | 381 | 48% | +18.7% | -0.7% | 15% | 2% | 151 / 198 | 11.3 | 17 |
| G20.Q33 | daily | Caution/Exit | drift | storm | +23.7% | -37.8% | 2026-11-20 | 1.06 | 955 | 37% | +7.5% | -2.8% | 7% | 0% | 60 / 99 | 13.9 | 22 |
| G20.Q33 | daily | Caution/Exit | monthly EW | storm | +22.9% | -37.3% | 2026-11-23 | 1.05 | 955 | 37% | +7.5% | -2.8% | 7% | 0% | 60 / 99 | 13.9 | 22 |
| G20.Q33 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -32.9% | 2025-04-08 | 1.02 | 868 | 38% | +7.8% | -2.6% | 7% | 0% | 69 / 104 | 13.5 | 22 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.5% | -34.9% | 2012-11-15 | 1.05 | 560 | 42% | +12.5% | -3.2% | 11% | 0% | 99 / 148 | 12.3 | 22 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.5% | -34.1% | 2012-11-15 | 1.03 | 560 | 42% | +12.5% | -3.2% | 11% | 0% | 99 / 148 | 12.3 | 22 |
| G20.Q33 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -33.0% | 2025-04-04 | 1.03 | 508 | 41% | +10.5% | -3.4% | 9% | 0% | 100 / 145 | 11.1 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | drift | storm | +22.6% | -33.3% | 2025-04-08 | 1.01 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +21.5% | -31.2% | 2025-04-04 | 0.99 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -33.6% | 2025-04-04 | 1.00 | 441 | 43% | +11.9% | -2.9% | 10% | 0% | 119 / 166 | 11.1 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +18.3% | -28.5% | 2018-12-24 | 0.95 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +14.8% | -30.1% | 2019-03-07 | 0.83 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +18.1% | -30.8% | 2009-07-08 | 0.90 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.2% | -43.6% | 2009-07-08 | 0.87 | 467 | 44% | +14.0% | -3.0% | 11% | 1% | 124 / 177 | 12.3 | 22 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.5% | -36.6% | 2026-11-20 | 1.01 | 413 | 46% | +13.5% | -2.1% | 11% | 0% | 130 / 175 | 10.7 | 22 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.2% | -33.9% | 2026-11-20 | 1.02 | 413 | 46% | +13.5% | -2.1% | 11% | 0% | 130 / 175 | 10.7 | 22 |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -34.8% | 2026-12-22 | 0.99 | 399 | 46% | +12.7% | -1.7% | 11% | 0% | 119 / 167 | 10.1 | 22 |
| G20.Q33 | month-end | Caution/Exit | drift | storm | +24.1% | -34.2% | 2026-11-20 | 1.07 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm | +23.4% | -32.3% | 2026-11-20 | 1.08 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20.Q33 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -29.7% | 2025-04-04 | 1.07 | 512 | 47% | +15.1% | -0.9% | 12% | 1% | 123 / 185 | 14.1 | 22 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.9% | -29.6% | 2026-11-20 | 1.03 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.2% | -29.0% | 2019-02-21 | 0.89 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | trend half | +19.6% | -29.6% | 2026-11-20 | 0.96 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20.Q33 | month-end | Caution/Exit | monthly EW | none | +22.1% | -48.3% | 2008-10-27 | 0.91 | 501 | 48% | +17.1% | -1.2% | 14% | 2% | 151 / 204 | 15.2 | 22 |
| G20+Q50 | daily | Caution/Exit | drift | storm | +22.8% | -38.8% | 2026-11-20 | 1.06 | 1562 | 37% | +6.9% | -2.6% | 7% | 0% | 56 / 98 | 22.6 | 38 |
| G20+Q50 | daily | Caution/Exit | monthly EW | storm | +22.2% | -37.4% | 2026-11-20 | 1.06 | 1562 | 37% | +6.9% | -2.6% | 7% | 0% | 56 / 98 | 22.6 | 38 |
| G20+Q50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -33.0% | 2025-04-08 | 1.06 | 1415 | 39% | +7.4% | -2.2% | 7% | 0% | 68 / 105 | 21.9 | 38 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.6% | -33.7% | 2026-11-20 | 1.12 | 939 | 43% | +12.0% | -2.7% | 10% | 1% | 99 / 148 | 20.5 | 38 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.6% | -31.0% | 2026-11-20 | 1.12 | 939 | 43% | +12.0% | -2.7% | 10% | 1% | 99 / 148 | 20.5 | 38 |
| G20+Q50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -30.6% | 2025-04-04 | 1.09 | 858 | 43% | +10.6% | -2.8% | 9% | 0% | 102 / 147 | 18.8 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.6% | -31.9% | 2025-04-08 | 1.07 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.7% | -30.1% | 2025-04-08 | 1.07 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.0% | -30.5% | 2025-04-04 | 1.03 | 740 | 46% | +11.8% | -2.1% | 10% | 0% | 122 / 168 | 18.4 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.0% | -28.1% | 2018-12-24 | 1.06 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.0% | -30.5% | 2019-03-07 | 0.96 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.3% | -29.8% | 2018-12-24 | 1.01 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.8% | -42.6% | 2009-07-08 | 0.94 | 774 | 46% | +14.2% | -2.1% | 11% | 2% | 126 / 177 | 20.2 | 38 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -35.3% | 2026-11-20 | 1.06 | 694 | 46% | +12.8% | -2.3% | 11% | 0% | 128 / 172 | 17.5 | 38 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.1% | -32.1% | 2026-11-20 | 1.07 | 694 | 46% | +12.8% | -2.3% | 11% | 0% | 128 / 172 | 17.5 | 38 |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -30.6% | 2026-11-20 | 1.07 | 655 | 47% | +12.5% | -1.1% | 11% | 0% | 125 / 168 | 16.2 | 38 |
| G20+Q50 | month-end | Caution/Exit | drift | storm | +25.2% | -31.8% | 2026-11-20 | 1.13 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm | +24.5% | -29.0% | 2026-11-20 | 1.14 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| G20+Q50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -27.5% | 2025-04-04 | 1.15 | 802 | 50% | +16.0% | +0.1% | 13% | 1% | 149 / 190 | 22.5 | 38 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.1% | -26.3% | 2026-11-20 | 1.10 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.4% | -28.2% | 2019-02-21 | 0.97 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | trend half | +21.3% | -27.9% | 2022-06-13 | 1.05 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| G20+Q50 | month-end | Caution/Exit | monthly EW | none | +24.3% | -44.3% | 2008-10-27 | 0.98 | 784 | 50% | +18.0% | +0.0% | 14% | 2% | 153 / 207 | 24.0 | 38 |
| Q30.G33 | daily | Caution/Exit | drift | storm | +22.9% | -40.3% | 2026-11-20 | 1.08 | 1365 | 38% | +7.1% | -2.4% | 6% | 0% | 59 / 102 | 20.4 | 33 |
| Q30.G33 | daily | Caution/Exit | monthly EW | storm | +22.2% | -38.8% | 2026-11-20 | 1.08 | 1365 | 38% | +7.1% | -2.4% | 6% | 0% | 59 / 102 | 20.4 | 33 |
| Q30.G33 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -30.2% | 2026-11-20 | 1.05 | 1243 | 40% | +7.4% | -2.1% | 7% | 0% | 71 / 108 | 19.9 | 33 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -35.3% | 2026-11-20 | 1.13 | 812 | 43% | +11.5% | -2.3% | 9% | 0% | 104 / 150 | 18.0 | 33 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.5% | -32.1% | 2026-11-20 | 1.13 | 812 | 43% | +11.5% | -2.3% | 9% | 0% | 104 / 150 | 18.0 | 33 |
| Q30.G33 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.1% | -28.1% | 2025-04-04 | 1.06 | 742 | 42% | +9.4% | -2.7% | 8% | 0% | 104 / 147 | 16.3 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.4% | -32.7% | 2026-11-20 | 1.12 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.2% | -28.5% | 2026-11-20 | 1.12 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -29.4% | 2025-04-04 | 1.05 | 643 | 45% | +11.2% | -2.0% | 9% | 0% | 123 / 170 | 16.1 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.9% | -25.7% | 2018-12-24 | 1.07 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +16.3% | -27.9% | 2019-03-07 | 0.94 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.7% | -26.8% | 2018-12-24 | 1.01 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.5% | -43.4% | 2009-07-08 | 0.96 | 676 | 47% | +13.8% | -1.7% | 11% | 1% | 126 / 181 | 18.0 | 33 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.7% | -33.1% | 2026-11-20 | 1.09 | 586 | 48% | +13.4% | -1.0% | 10% | 0% | 134 / 180 | 15.5 | 33 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.1% | -29.2% | 2026-11-20 | 1.11 | 586 | 48% | +13.4% | -1.0% | 10% | 0% | 134 / 180 | 15.5 | 33 |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -28.2% | 2025-04-04 | 1.10 | 565 | 48% | +12.4% | -0.6% | 10% | 0% | 130 / 173 | 14.5 | 33 |
| Q30.G33 | month-end | Caution/Exit | drift | storm | +25.4% | -31.2% | 2026-11-20 | 1.16 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -29.2% | 2026-11-20 | 1.16 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| Q30.G33 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -28.3% | 2025-04-04 | 1.15 | 695 | 51% | +16.6% | +0.7% | 13% | 1% | 153 / 202 | 20.8 | 33 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.0% | -26.7% | 2026-11-20 | 1.12 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.3% | -28.1% | 2019-03-07 | 0.98 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -26.7% | 2026-11-20 | 1.06 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| Q30.G33 | month-end | Caution/Exit | monthly EW | none | +23.8% | -44.8% | 2008-10-27 | 1.00 | 672 | 51% | +19.1% | +0.7% | 15% | 2% | 153 / 220 | 22.0 | 33 |
| G20 | daily | Caution/Exit | drift | storm | +22.5% | -36.6% | 2026-11-20 | 1.08 | 2422 | 36% | +7.1% | -2.8% | 7% | 0% | 52 / 97 | 34.2 | 65 |
| G20 | daily | Caution/Exit | monthly EW | storm | +21.6% | -34.9% | 2026-11-20 | 1.07 | 2422 | 36% | +7.1% | -2.8% | 7% | 0% | 52 / 97 | 34.2 | 65 |
| G20 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -31.2% | 2025-04-08 | 1.06 | 2157 | 38% | +7.5% | -2.4% | 7% | 0% | 65 / 104 | 32.9 | 65 |
| G20 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.8% | -32.5% | 2026-11-20 | 1.08 | 1480 | 42% | +11.4% | -2.9% | 10% | 1% | 99 / 146 | 31.7 | 65 |
| G20 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +21.7% | -30.0% | 2025-04-08 | 1.08 | 1480 | 42% | +11.4% | -2.9% | 10% | 1% | 99 / 146 | 31.7 | 65 |
| G20 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -28.9% | 2025-04-04 | 1.05 | 1353 | 42% | +10.1% | -3.1% | 9% | 0% | 100 / 145 | 28.8 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.0% | -31.2% | 2025-04-08 | 1.08 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.0% | -29.4% | 2025-04-08 | 1.08 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.4% | -28.7% | 2025-04-08 | 1.03 | 1151 | 45% | +11.9% | -2.1% | 10% | 1% | 121 / 167 | 28.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.5% | -26.0% | 2023-04-26 | 1.07 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +16.7% | -27.5% | 2019-02-13 | 0.97 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +18.6% | -39.0% | 2009-07-10 | 0.97 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +19.9% | -60.5% | 2009-07-08 | 0.87 | 1199 | 46% | +14.3% | -2.0% | 11% | 2% | 126 / 177 | 31.2 | 65 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.3% | -34.1% | 2026-11-20 | 1.06 | 1071 | 45% | +13.2% | -2.3% | 11% | 1% | 126 / 169 | 26.4 | 65 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.3% | -29.9% | 2026-11-20 | 1.07 | 1071 | 45% | +13.2% | -2.3% | 11% | 1% | 126 / 169 | 26.4 | 65 |
| G20 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -28.2% | 2025-04-04 | 1.05 | 1003 | 47% | +12.7% | -1.7% | 11% | 1% | 125 / 166 | 24.5 | 65 |
| G20 | month-end | Caution/Exit | drift | storm | +23.1% | -31.3% | 2026-11-20 | 1.07 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20 | month-end | Caution/Exit | monthly EW | storm | +22.2% | -28.1% | 2026-11-20 | 1.08 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -27.5% | 2025-04-08 | 1.09 | 1204 | 48% | +14.9% | -0.6% | 12% | 1% | 123 / 186 | 32.6 | 65 |
| G20 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.5% | -25.8% | 2026-11-20 | 1.06 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.6% | -27.0% | 2019-02-13 | 0.95 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20 | month-end | Caution/Exit | monthly EW | trend half | +18.7% | -32.2% | 2009-07-08 | 0.96 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20 | month-end | Caution/Exit | monthly EW | none | +20.1% | -56.1% | 2008-12-29 | 0.86 | 1181 | 49% | +16.9% | -0.7% | 13% | 2% | 151 / 201 | 34.6 | 65 |
| G20.Q50.G50 | daily | Caution/Exit | drift | storm | +28.4% | -42.4% | 2026-11-20 | 1.13 | 770 | 36% | +7.3% | -3.0% | 7% | 0% | 53 / 95 | 10.8 | 17 |
| G20.Q50.G50 | daily | Caution/Exit | monthly EW | storm | +27.3% | -41.2% | 2026-11-20 | 1.12 | 770 | 36% | +7.3% | -3.0% | 7% | 0% | 53 / 95 | 10.8 | 17 |
| G20.Q50.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -43.1% | 2025-05-06 | 1.06 | 685 | 37% | +7.6% | -2.6% | 7% | 0% | 66 / 102 | 10.3 | 17 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.0% | -35.0% | 2026-11-20 | 1.20 | 441 | 43% | +13.1% | -2.3% | 12% | 0% | 98 / 145 | 9.5 | 17 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -31.8% | 2026-11-20 | 1.20 | 441 | 43% | +13.1% | -2.3% | 12% | 0% | 98 / 145 | 9.5 | 17 |
| G20.Q50.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -35.8% | 2025-04-11 | 1.11 | 395 | 41% | +10.6% | -3.1% | 10% | 0% | 98 / 141 | 8.5 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -35.6% | 2026-11-20 | 1.12 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -33.5% | 2026-11-20 | 1.12 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -33.2% | 2026-11-20 | 1.05 | 344 | 44% | +11.9% | -2.8% | 11% | 1% | 116 / 163 | 8.4 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -30.4% | 2026-11-20 | 1.08 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -33.9% | 2019-10-08 | 0.96 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.6% | -30.8% | 2009-07-08 | 1.03 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.4% | -48.0% | 2009-07-08 | 0.98 | 364 | 48% | +15.5% | -0.9% | 13% | 2% | 126 / 178 | 9.6 | 17 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -35.1% | 2026-12-21 | 1.01 | 349 | 47% | +11.8% | -1.7% | 11% | 1% | 124 / 162 | 8.4 | 17 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.7% | -32.1% | 2026-11-20 | 1.01 | 349 | 47% | +11.8% | -1.7% | 11% | 1% | 124 / 162 | 8.4 | 17 |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -33.5% | 2025-04-11 | 1.04 | 331 | 48% | +11.8% | -0.5% | 10% | 1% | 120 / 158 | 7.9 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | drift | storm | +30.3% | -33.6% | 2026-11-20 | 1.17 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm | +29.6% | -33.2% | 2026-11-20 | 1.17 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -33.9% | 2025-05-07 | 1.13 | 400 | 48% | +16.1% | -0.7% | 13% | 1% | 122 / 178 | 10.7 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.5% | -30.2% | 2026-11-05 | 1.12 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.2% | -33.1% | 2019-10-23 | 0.99 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | trend half | +25.3% | -30.2% | 2026-11-05 | 1.08 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G20.Q50.G50 | month-end | Caution/Exit | monthly EW | none | +28.4% | -47.2% | 2008-09-29 | 1.04 | 382 | 49% | +18.8% | -0.4% | 15% | 2% | 151 / 199 | 11.4 | 17 |
| G25.Q50.G50 | daily | Caution/Exit | drift | storm | +25.1% | -46.2% | 2026-11-23 | 1.06 | 948 | 35% | +7.0% | -3.1% | 7% | 0% | 52 / 94 | 13.1 | 21 |
| G25.Q50.G50 | daily | Caution/Exit | monthly EW | storm | +24.1% | -45.3% | 2026-11-23 | 1.05 | 948 | 35% | +7.0% | -3.1% | 7% | 0% | 52 / 94 | 13.1 | 21 |
| G25.Q50.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -37.7% | 2025-05-06 | 1.02 | 840 | 37% | +7.4% | -2.8% | 7% | 0% | 66 / 101 | 12.6 | 21 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.9% | -41.6% | 2026-11-20 | 1.16 | 544 | 42% | +13.4% | -2.9% | 12% | 0% | 98 / 146 | 11.8 | 21 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -39.0% | 2026-11-20 | 1.16 | 544 | 42% | +13.4% | -2.9% | 12% | 0% | 98 / 146 | 11.8 | 21 |
| G25.Q50.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -44.1% | 2025-06-10 | 1.05 | 487 | 42% | +11.1% | -3.5% | 10% | 0% | 99 / 144 | 10.6 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -39.2% | 2026-11-20 | 1.10 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -37.1% | 2026-11-20 | 1.10 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -34.7% | 2025-04-08 | 1.02 | 426 | 44% | +12.5% | -2.9% | 11% | 1% | 112 / 164 | 10.4 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.8% | -34.2% | 2026-11-20 | 1.05 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.9% | -35.0% | 2019-10-08 | 0.93 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -34.2% | 2026-11-20 | 1.00 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.6% | -41.9% | 2008-10-09 | 0.96 | 448 | 47% | +15.5% | -2.3% | 13% | 2% | 123 / 177 | 11.7 | 21 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -36.4% | 2026-11-23 | 1.00 | 415 | 45% | +13.1% | -2.2% | 11% | 0% | 118 / 166 | 10.3 | 21 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -33.9% | 2026-11-23 | 1.01 | 415 | 45% | +13.1% | -2.2% | 11% | 0% | 118 / 166 | 10.3 | 21 |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.4% | 2025-04-11 | 1.02 | 393 | 47% | +12.6% | -1.3% | 10% | 1% | 118 / 162 | 9.6 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | drift | storm | +27.1% | -35.7% | 2026-11-20 | 1.10 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -35.0% | 2026-11-20 | 1.11 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -34.0% | 2025-04-08 | 1.09 | 483 | 47% | +15.3% | -0.7% | 12% | 2% | 122 / 179 | 12.8 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.8% | -32.5% | 2026-11-20 | 1.06 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.7% | -32.4% | 2026-11-05 | 0.92 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | trend half | +22.7% | -32.5% | 2026-11-20 | 1.01 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G25.Q50.G50 | month-end | Caution/Exit | monthly EW | none | +25.9% | -52.9% | 2008-10-27 | 0.96 | 463 | 48% | +17.7% | -0.7% | 14% | 3% | 149 / 199 | 13.7 | 21 |
| G20.Q50.B50 | daily | Caution/Exit | drift | storm | +27.3% | -41.5% | 2026-11-20 | 1.10 | 769 | 35% | +7.7% | -3.0% | 7% | 0% | 53 / 95 | 10.7 | 17 |
| G20.Q50.B50 | daily | Caution/Exit | monthly EW | storm | +25.9% | -40.3% | 2026-11-20 | 1.09 | 769 | 35% | +7.7% | -3.0% | 7% | 0% | 53 / 95 | 10.7 | 17 |
| G20.Q50.B50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -37.5% | 2026-12-31 | 1.06 | 681 | 37% | +8.1% | -2.8% | 7% | 0% | 66 / 102 | 10.3 | 17 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.5% | -33.8% | 2026-11-20 | 1.20 | 448 | 42% | +13.8% | -2.9% | 12% | 0% | 98 / 144 | 9.6 | 17 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.6% | -31.0% | 2025-04-21 | 1.18 | 448 | 42% | +13.8% | -2.9% | 12% | 0% | 98 / 144 | 9.6 | 17 |
| G20.Q50.B50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -33.3% | 2025-04-21 | 1.12 | 405 | 40% | +10.9% | -3.7% | 10% | 0% | 98 / 139 | 8.5 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.5% | -35.1% | 2026-11-20 | 1.13 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -32.7% | 2026-11-20 | 1.10 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -33.0% | 2025-04-04 | 1.06 | 345 | 42% | +12.7% | -3.0% | 12% | 1% | 111 / 162 | 8.4 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -31.0% | 2026-11-05 | 1.04 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -37.9% | 2019-10-22 | 0.91 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.7% | -33.1% | 2009-07-08 | 0.98 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.1% | -50.2% | 2009-07-08 | 0.95 | 366 | 46% | +16.3% | -2.8% | 14% | 2% | 121 / 176 | 9.6 | 17 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.1% | -33.1% | 2026-12-21 | 1.07 | 345 | 46% | +13.0% | -2.1% | 12% | 0% | 124 / 168 | 8.6 | 17 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -31.8% | 2018-12-24 | 1.06 | 345 | 46% | +13.0% | -2.1% | 12% | 0% | 124 / 168 | 8.6 | 17 |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -32.3% | 2025-04-21 | 1.12 | 328 | 48% | +12.9% | -1.4% | 11% | 1% | 119 / 163 | 8.2 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | drift | storm | +28.2% | -35.2% | 2026-11-20 | 1.13 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -34.3% | 2026-11-20 | 1.13 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -32.4% | 2016-02-09 | 1.07 | 395 | 49% | +16.3% | -0.5% | 13% | 2% | 122 / 183 | 10.8 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -31.4% | 2026-11-05 | 1.09 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -34.3% | 2020-05-28 | 0.96 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | trend half | +23.2% | -31.4% | 2026-11-05 | 1.04 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G20.Q50.B50 | month-end | Caution/Exit | monthly EW | none | +26.1% | -46.1% | 2009-07-08 | 1.00 | 385 | 49% | +18.7% | -0.5% | 15% | 2% | 151 / 200 | 11.6 | 17 |
| G10.Q75 | daily | Caution/Exit | drift | storm | +25.0% | -43.4% | 2026-11-23 | 1.05 | 1048 | 36% | +7.6% | -2.8% | 7% | 0% | 51 / 96 | 14.7 | 25 |
| G10.Q75 | daily | Caution/Exit | monthly EW | storm | +24.4% | -42.1% | 2026-11-23 | 1.05 | 1048 | 36% | +7.6% | -2.8% | 7% | 0% | 51 / 96 | 14.7 | 25 |
| G10.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -38.1% | 2025-04-10 | 1.05 | 928 | 37% | +8.1% | -2.5% | 8% | 0% | 66 / 103 | 14.1 | 25 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.8% | -36.7% | 2025-04-21 | 1.14 | 614 | 44% | +14.1% | -2.3% | 12% | 1% | 100 / 148 | 13.4 | 25 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -35.6% | 2025-04-21 | 1.14 | 614 | 44% | +14.1% | -2.3% | 12% | 1% | 100 / 148 | 13.4 | 25 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -39.4% | 2025-04-21 | 1.10 | 554 | 44% | +12.8% | -2.7% | 12% | 0% | 101 / 148 | 12.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -31.7% | 2025-04-08 | 1.14 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -30.9% | 2025-04-07 | 1.14 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -33.6% | 2025-04-08 | 1.10 | 469 | 48% | +15.0% | -1.0% | 13% | 0% | 123 / 171 | 11.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.0% | -28.7% | 2025-04-07 | 1.11 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -32.8% | 2019-10-02 | 1.00 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.5% | -28.9% | 2025-04-07 | 1.05 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.1% | -45.3% | 2009-07-07 | 0.99 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.3% | -29.7% | 2011-10-03 | 0.99 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.0% | -29.0% | 2011-10-03 | 1.06 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.2% | -29.7% | 2011-10-03 | 0.96 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.9% | -29.0% | 2012-11-15 | 1.05 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.3% | -31.3% | 2023-02-21 | 1.26 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.2% | -30.9% | 2025-04-07 | 1.19 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.8% | -30.9% | 2025-04-07 | 1.17 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.4% | -31.5% | 2020-04-03 | 1.12 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.4% | -31.6% | 2020-04-03 | 1.14 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.0% | -38.7% | 2020-04-03 | 1.18 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.4% | -31.6% | 2020-04-03 | 1.16 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.9% | -38.8% | 2020-04-03 | 1.19 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.7% | -39.7% | 2020-04-03 | 1.18 | 562 | 48% | +17.0% | -1.0% | 14% | 2% | 121 / 171 | 13.9 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.8% | -30.9% | 2025-04-07 | 1.15 | 573 | 49% | +16.6% | -0.4% | 13% | 2% | 105 / 162 | 13.6 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.5% | -34.6% | 2020-04-03 | 1.19 | 573 | 49% | +16.6% | -0.4% | 13% | 2% | 105 / 162 | 13.6 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.1% | -34.7% | 2020-04-03 | 1.19 | 573 | 49% | +16.6% | -0.4% | 13% | 2% | 105 / 162 | 13.6 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.2% | -35.6% | 2020-04-03 | 1.20 | 573 | 49% | +16.6% | -0.4% | 13% | 2% | 105 / 162 | 13.6 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.0% | -30.9% | 2025-04-07 | 1.16 | 512 | 47% | +17.4% | -1.4% | 13% | 2% | 130 / 182 | 13.5 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.2% | -30.9% | 2025-04-07 | 1.26 | 512 | 47% | +17.4% | -1.4% | 13% | 2% | 130 / 182 | 13.5 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.6% | -30.9% | 2025-04-07 | 1.25 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.0% | -31.3% | 2023-02-21 | 1.16 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +34.5% | -32.2% | 2023-10-26 | 1.20 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.0% | -31.3% | 2023-02-21 | 1.11 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +30.2% | -31.3% | 2023-02-21 | 1.12 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.4% | -31.3% | 2023-02-21 | 1.17 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.3% | -31.0% | 2023-10-26 | 1.18 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.7% | -31.0% | 2023-10-26 | 1.28 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.3% | -32.2% | 2023-10-26 | 1.31 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +32.3% | -30.9% | 2025-04-07 | 1.23 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.9% | -31.0% | 2023-10-26 | 1.24 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.2% | -31.0% | 2023-10-26 | 1.28 | 497 | 48% | +17.5% | -0.8% | 14% | 2% | 129 / 181 | 13.3 | 25 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -35.6% | 2026-11-23 | 1.01 | 490 | 46% | +13.5% | -1.6% | 11% | 1% | 118 / 165 | 11.9 | 25 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.0% | -34.1% | 2025-04-11 | 1.01 | 490 | 46% | +13.5% | -1.6% | 11% | 1% | 118 / 165 | 11.9 | 25 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -35.4% | 2025-04-11 | 1.03 | 461 | 49% | +13.5% | -0.2% | 11% | 1% | 118 / 163 | 11.2 | 25 |
| G10.Q75 | month-end | Caution/Exit | drift | storm | +27.9% | -33.4% | 2026-11-20 | 1.12 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -32.0% | 2026-11-20 | 1.12 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -33.1% | 2025-04-08 | 1.11 | 536 | 49% | +16.7% | -0.4% | 13% | 1% | 123 / 182 | 14.5 | 25 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -29.4% | 2026-11-20 | 1.08 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -34.4% | 2019-10-02 | 0.97 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -31.6% | 2008-10-27 | 1.02 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | none | +25.5% | -54.8% | 2008-10-27 | 0.96 | 526 | 49% | +18.9% | -0.4% | 13% | 2% | 152 / 197 | 15.4 | 25 |
| G10.Q67 | daily | Caution/Exit | drift | storm | +25.6% | -43.3% | 2026-11-23 | 1.07 | 947 | 36% | +7.7% | -2.8% | 7% | 0% | 52 / 97 | 13.4 | 23 |
| G10.Q67 | daily | Caution/Exit | monthly EW | storm | +24.9% | -41.7% | 2026-11-23 | 1.06 | 947 | 36% | +7.7% | -2.8% | 7% | 0% | 52 / 97 | 13.4 | 23 |
| G10.Q67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -37.8% | 2025-04-10 | 1.05 | 839 | 38% | +8.2% | -2.5% | 8% | 0% | 66 / 104 | 12.9 | 23 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -36.7% | 2025-04-21 | 1.15 | 562 | 45% | +14.3% | -2.2% | 12% | 1% | 100 / 150 | 12.5 | 23 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -35.7% | 2025-04-21 | 1.15 | 562 | 45% | +14.3% | -2.2% | 12% | 1% | 100 / 150 | 12.5 | 23 |
| G10.Q67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -39.8% | 2025-04-21 | 1.16 | 505 | 46% | +13.2% | -2.2% | 12% | 0% | 102 / 150 | 11.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -33.7% | 2026-11-20 | 1.14 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -31.8% | 2026-11-20 | 1.13 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -34.2% | 2025-04-08 | 1.11 | 429 | 49% | +15.3% | -0.6% | 13% | 1% | 126 / 174 | 11.2 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -29.3% | 2026-11-20 | 1.09 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.6% | -31.7% | 2019-10-08 | 0.97 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.4% | -29.3% | 2026-11-20 | 1.04 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.6% | -45.3% | 2009-07-07 | 1.00 | 455 | 49% | +17.6% | -0.4% | 14% | 2% | 131 / 184 | 12.4 | 23 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.7% | -35.0% | 2025-04-11 | 1.00 | 435 | 47% | +13.4% | -0.9% | 11% | 1% | 125 / 165 | 10.7 | 23 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.1% | -33.9% | 2025-04-11 | 1.01 | 435 | 47% | +13.4% | -0.9% | 11% | 1% | 125 / 165 | 10.7 | 23 |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -35.5% | 2025-04-11 | 1.05 | 406 | 50% | +13.8% | +0.1% | 11% | 1% | 124 / 166 | 10.1 | 23 |
| G10.Q67 | month-end | Caution/Exit | drift | storm | +27.9% | -34.0% | 2026-11-20 | 1.12 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -32.9% | 2026-11-20 | 1.11 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G10.Q67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.0% | 2025-05-07 | 1.10 | 487 | 48% | +16.3% | -0.5% | 13% | 2% | 123 / 182 | 13.2 | 23 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.2% | -30.3% | 2026-11-20 | 1.07 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.1% | -33.6% | 2019-10-02 | 0.94 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -30.3% | 2026-11-20 | 1.01 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G10.Q67 | month-end | Caution/Exit | monthly EW | none | +25.7% | -52.0% | 2008-10-28 | 0.97 | 473 | 48% | +18.4% | -0.6% | 14% | 3% | 151 / 199 | 14.0 | 23 |
| G15.Q75 | daily | Caution/Exit | drift | storm | +24.3% | -39.5% | 2026-11-20 | 1.09 | 1484 | 36% | +7.5% | -2.8% | 7% | 0% | 55 / 97 | 21.2 | 37 |
| G15.Q75 | daily | Caution/Exit | monthly EW | storm | +23.6% | -38.5% | 2026-11-20 | 1.09 | 1484 | 36% | +7.5% | -2.8% | 7% | 0% | 55 / 97 | 21.2 | 37 |
| G15.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -32.9% | 2025-04-08 | 1.07 | 1324 | 37% | +8.1% | -2.5% | 7% | 0% | 68 / 105 | 20.4 | 37 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.0% | -33.9% | 2026-11-20 | 1.12 | 900 | 42% | +12.9% | -3.1% | 11% | 1% | 99 / 148 | 19.6 | 37 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -31.6% | 2026-11-20 | 1.12 | 900 | 42% | +12.9% | -3.1% | 11% | 1% | 99 / 148 | 19.6 | 37 |
| G15.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -31.4% | 2025-04-04 | 1.08 | 820 | 42% | +11.0% | -3.5% | 10% | 0% | 100 / 146 | 17.8 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.6% | -32.3% | 2025-04-04 | 1.13 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.5% | -30.1% | 2025-04-04 | 1.13 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -30.6% | 2025-04-04 | 1.10 | 694 | 46% | +13.4% | -2.3% | 11% | 1% | 119 / 169 | 17.3 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -27.4% | 2025-04-04 | 1.11 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -35.8% | 2019-10-02 | 1.00 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.1% | -30.5% | 2022-06-13 | 1.05 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -48.1% | 2009-07-08 | 0.98 | 724 | 46% | +16.4% | -2.2% | 12% | 2% | 124 / 179 | 19.1 | 37 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -36.9% | 2026-11-20 | 1.06 | 678 | 45% | +13.6% | -2.3% | 11% | 1% | 122 / 169 | 16.9 | 37 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.1% | -33.8% | 2026-11-20 | 1.07 | 678 | 45% | +13.6% | -2.3% | 11% | 1% | 122 / 169 | 16.9 | 37 |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -31.6% | 2026-11-23 | 1.08 | 639 | 47% | +13.3% | -1.5% | 12% | 1% | 119 / 167 | 15.8 | 37 |
| G15.Q75 | month-end | Caution/Exit | drift | storm | +25.4% | -32.7% | 2026-11-20 | 1.10 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -30.4% | 2026-11-20 | 1.09 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.9% | 2025-04-04 | 1.10 | 749 | 48% | +16.6% | -0.6% | 13% | 1% | 123 / 188 | 20.7 | 37 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.3% | -27.8% | 2026-11-20 | 1.07 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.0% | -28.4% | 2019-10-02 | 0.96 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | trend half | +20.9% | -30.2% | 2022-09-26 | 1.00 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q75 | month-end | Caution/Exit | monthly EW | none | +23.2% | -51.6% | 2008-10-27 | 0.94 | 736 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 202 | 21.9 | 37 |
| G15.Q67 | daily | Caution/Exit | drift | storm | +24.1% | -41.1% | 2026-11-20 | 1.07 | 1347 | 35% | +7.4% | -2.9% | 7% | 0% | 54 / 98 | 19.3 | 33 |
| G15.Q67 | daily | Caution/Exit | monthly EW | storm | +23.2% | -40.2% | 2026-11-20 | 1.06 | 1347 | 35% | +7.4% | -2.9% | 7% | 0% | 54 / 98 | 19.3 | 33 |
| G15.Q67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -33.0% | 2025-04-08 | 1.07 | 1203 | 37% | +8.0% | -2.6% | 7% | 0% | 67 / 105 | 18.6 | 33 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.9% | -34.5% | 2026-11-20 | 1.12 | 814 | 43% | +12.7% | -2.9% | 11% | 1% | 99 / 148 | 17.8 | 33 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.6% | -32.5% | 2026-11-20 | 1.11 | 814 | 43% | +12.7% | -2.9% | 11% | 1% | 99 / 148 | 17.8 | 33 |
| G15.Q67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -31.3% | 2025-04-04 | 1.09 | 734 | 43% | +11.2% | -2.9% | 10% | 0% | 102 / 148 | 16.2 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.2% | -31.3% | 2025-04-04 | 1.11 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.9% | -29.3% | 2025-04-04 | 1.11 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -30.6% | 2025-04-04 | 1.08 | 627 | 46% | +13.4% | -2.2% | 11% | 0% | 122 / 171 | 15.8 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.8% | -27.3% | 2018-12-24 | 1.08 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.4% | -35.3% | 2019-10-02 | 0.97 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.6% | -29.9% | 2022-06-13 | 1.02 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -47.7% | 2009-07-08 | 0.95 | 662 | 46% | +15.7% | -2.3% | 12% | 2% | 124 / 179 | 17.5 | 33 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.4% | -36.2% | 2026-11-20 | 1.05 | 611 | 46% | +13.5% | -1.7% | 11% | 1% | 125 / 171 | 15.4 | 33 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.6% | -33.4% | 2026-11-20 | 1.05 | 611 | 46% | +13.5% | -1.7% | 11% | 1% | 125 / 171 | 15.4 | 33 |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -30.5% | 2025-04-04 | 1.09 | 571 | 48% | +13.7% | -0.9% | 11% | 1% | 121 / 170 | 14.4 | 33 |
| G15.Q67 | month-end | Caution/Exit | drift | storm | +26.4% | -32.5% | 2026-11-20 | 1.13 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm | +25.4% | -30.5% | 2026-11-20 | 1.13 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G15.Q67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.8% | 2025-04-04 | 1.14 | 679 | 49% | +16.9% | -0.3% | 13% | 1% | 123 / 189 | 18.9 | 33 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.0% | -28.0% | 2026-11-20 | 1.09 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.3% | -27.6% | 2019-02-13 | 0.97 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | trend half | +21.5% | -28.7% | 2022-06-13 | 1.02 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G15.Q67 | month-end | Caution/Exit | monthly EW | none | +24.0% | -50.6% | 2008-10-27 | 0.96 | 666 | 49% | +18.6% | -0.4% | 14% | 2% | 151 / 204 | 20.0 | 33 |
| G20.Q75.G50 | daily | Caution/Exit | drift | storm | +26.3% | -43.9% | 2026-11-23 | 1.10 | 1048 | 37% | +8.0% | -2.7% | 8% | 0% | 54 / 97 | 15.0 | 26 |
| G20.Q75.G50 | daily | Caution/Exit | monthly EW | storm | +25.7% | -43.1% | 2026-11-23 | 1.10 | 1048 | 37% | +8.0% | -2.7% | 8% | 0% | 54 / 97 | 15.0 | 26 |
| G20.Q75.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -37.9% | 2025-04-10 | 1.09 | 931 | 38% | +8.6% | -2.3% | 8% | 0% | 69 / 105 | 14.4 | 26 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.4% | -35.3% | 2025-04-21 | 1.13 | 620 | 43% | +13.2% | -2.3% | 12% | 1% | 99 / 146 | 13.4 | 26 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -34.4% | 2025-04-21 | 1.14 | 620 | 43% | +13.2% | -2.3% | 12% | 1% | 99 / 146 | 13.4 | 26 |
| G20.Q75.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -38.2% | 2025-04-21 | 1.13 | 558 | 44% | +12.1% | -2.5% | 11% | 0% | 100 / 146 | 12.2 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.8% | -31.7% | 2025-04-08 | 1.13 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -30.2% | 2025-04-07 | 1.14 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -32.6% | 2025-04-08 | 1.12 | 475 | 47% | +14.5% | -1.7% | 12% | 0% | 123 / 168 | 11.9 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -27.6% | 2025-04-07 | 1.10 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.8% | 2019-10-02 | 0.98 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -28.3% | 2022-06-13 | 1.04 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.9% | -45.3% | 2009-07-07 | 0.99 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.0% | -29.8% | 2011-10-03 | 0.98 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.6% | -29.6% | 2011-10-03 | 1.05 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.9% | -29.8% | 2011-10-03 | 0.96 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.4% | -31.9% | 2012-11-15 | 1.04 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.1% | -31.5% | 2023-05-02 | 1.26 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.0% | -30.2% | 2025-04-07 | 1.19 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.5% | -30.2% | 2025-04-07 | 1.17 | 503 | 48% | +16.7% | -1.2% | 13% | 2% | 128 / 179 | 13.3 | 26 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -34.8% | 2025-04-11 | 1.05 | 493 | 46% | +14.2% | -1.5% | 11% | 1% | 120 / 165 | 12.0 | 26 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -33.2% | 2025-04-11 | 1.06 | 493 | 46% | +14.2% | -1.5% | 11% | 1% | 120 / 165 | 12.0 | 26 |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -34.5% | 2025-04-11 | 1.10 | 465 | 49% | +14.2% | -0.2% | 11% | 1% | 119 / 163 | 11.3 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | drift | storm | +27.7% | -33.8% | 2026-11-20 | 1.12 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -32.8% | 2026-11-20 | 1.12 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -33.0% | 2025-04-08 | 1.14 | 528 | 49% | +17.8% | -0.4% | 13% | 1% | 123 / 186 | 14.6 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -30.2% | 2026-11-20 | 1.08 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.1% | -33.7% | 2019-10-02 | 0.95 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -31.6% | 2008-10-27 | 1.02 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G20.Q75.G50 | month-end | Caution/Exit | monthly EW | none | +25.3% | -54.8% | 2008-10-27 | 0.96 | 520 | 49% | +19.8% | -0.3% | 14% | 2% | 152 / 202 | 15.5 | 26 |
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.6% | -42.8% | 2026-11-23 | 1.11 | 1054 | 36% | +8.0% | -2.8% | 8% | 0% | 53 / 97 | 15.0 | 26 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +25.9% | -41.8% | 2026-11-23 | 1.10 | 1054 | 36% | +8.0% | -2.8% | 8% | 0% | 53 / 97 | 15.0 | 26 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -38.1% | 2025-04-10 | 1.10 | 935 | 38% | +8.6% | -2.4% | 8% | 0% | 69 / 105 | 14.4 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.0% | -36.1% | 2025-04-21 | 1.15 | 619 | 44% | +13.8% | -2.3% | 12% | 1% | 99 / 148 | 13.5 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -35.1% | 2025-04-21 | 1.15 | 619 | 44% | +13.8% | -2.3% | 12% | 1% | 99 / 148 | 13.5 | 26 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -39.3% | 2025-04-21 | 1.13 | 557 | 44% | +12.6% | -2.4% | 12% | 0% | 101 / 147 | 12.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -32.6% | 2025-04-08 | 1.16 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -31.1% | 2025-04-07 | 1.17 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -33.5% | 2025-04-08 | 1.13 | 468 | 49% | +15.3% | -0.6% | 13% | 0% | 126 / 172 | 12.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -28.8% | 2025-04-07 | 1.13 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.6% | -32.8% | 2019-10-02 | 1.02 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -29.0% | 2025-04-07 | 1.08 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.5% | -40.1% | 2009-07-07 | 1.03 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.6% | -29.8% | 2011-10-03 | 1.00 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.4% | -29.6% | 2011-10-03 | 1.08 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.7% | -29.8% | 2011-10-03 | 0.98 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.6% | -28.7% | 2012-11-15 | 1.09 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.3% | -31.1% | 2025-04-07 | 1.28 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.8% | -31.1% | 2025-04-07 | 1.22 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.4% | -31.1% | 2025-04-07 | 1.20 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.8% | -31.1% | 2025-04-07 | 1.14 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.9% | -31.1% | 2025-04-07 | 1.17 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.3% | -32.1% | 2020-04-03 | 1.19 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.0% | -31.2% | 2025-04-21 | 1.19 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.3% | -32.6% | 2025-04-21 | 1.21 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.9% | -33.1% | 2020-04-03 | 1.20 | 554 | 49% | +17.3% | -0.4% | 14% | 2% | 126 / 175 | 14.0 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.3% | -31.1% | 2025-04-07 | 1.17 | 565 | 50% | +16.9% | +0.1% | 13% | 2% | 112 / 165 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.7% | -31.8% | 2025-04-21 | 1.21 | 565 | 50% | +16.9% | +0.1% | 13% | 2% | 112 / 165 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.4% | -32.6% | 2025-04-21 | 1.22 | 565 | 50% | +16.9% | +0.1% | 13% | 2% | 112 / 165 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.3% | -32.8% | 2025-04-21 | 1.22 | 565 | 50% | +16.9% | +0.1% | 13% | 2% | 112 / 165 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.8% | -31.1% | 2025-04-07 | 1.19 | 510 | 48% | +17.9% | -0.9% | 14% | 2% | 132 / 184 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.3% | -31.1% | 2025-04-07 | 1.29 | 510 | 48% | +17.9% | -0.9% | 14% | 2% | 132 / 184 | 13.6 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.3% | -31.1% | 2025-04-07 | 1.27 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.7% | -31.1% | 2025-04-07 | 1.18 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +35.5% | -31.7% | 2023-10-26 | 1.23 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.6% | -31.1% | 2025-04-07 | 1.14 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +31.0% | -31.1% | 2025-04-07 | 1.15 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.4% | -31.1% | 2025-04-07 | 1.19 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +32.1% | -31.1% | 2025-04-07 | 1.20 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.6% | -31.1% | 2025-04-07 | 1.30 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +41.5% | -31.7% | 2023-10-26 | 1.34 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.1% | -31.1% | 2025-04-07 | 1.25 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.8% | -31.1% | 2025-04-07 | 1.26 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.4% | -31.1% | 2025-04-07 | 1.31 | 494 | 49% | +18.0% | -0.3% | 14% | 2% | 132 / 183 | 13.3 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.9% | -35.5% | 2026-11-23 | 1.05 | 491 | 47% | +14.3% | -1.0% | 11% | 1% | 124 / 166 | 12.1 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -34.1% | 2025-04-11 | 1.06 | 491 | 47% | +14.3% | -1.0% | 11% | 1% | 124 / 166 | 12.1 | 26 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -35.4% | 2025-04-11 | 1.10 | 462 | 49% | +14.4% | -0.2% | 12% | 1% | 120 / 165 | 11.4 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -33.1% | 2025-04-08 | 1.14 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -31.3% | 2025-04-07 | 1.13 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -33.0% | 2025-04-08 | 1.14 | 534 | 49% | +17.6% | -0.4% | 13% | 1% | 124 / 186 | 14.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.6% | -28.5% | 2026-11-20 | 1.10 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -35.0% | 2019-10-02 | 0.98 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -29.4% | 2008-10-27 | 1.04 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.2% | -51.9% | 2008-10-27 | 0.99 | 526 | 49% | +19.6% | -0.4% | 14% | 2% | 152 / 201 | 15.7 | 26 |
| G15.Q75.G50 | daily | Caution/Exit | drift | storm | +27.1% | -48.1% | 2026-11-20 | 1.08 | 856 | 36% | +8.1% | -2.8% | 8% | 0% | 54 / 96 | 12.0 | 19 |
| G15.Q75.G50 | daily | Caution/Exit | monthly EW | storm | +26.1% | -47.2% | 2026-11-20 | 1.06 | 856 | 36% | +8.1% | -2.8% | 8% | 0% | 54 / 96 | 12.0 | 19 |
| G15.Q75.G50 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -44.3% | 2026-11-20 | 1.07 | 752 | 38% | +8.9% | -2.4% | 8% | 0% | 70 / 103 | 11.4 | 19 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -37.8% | 2025-04-21 | 1.11 | 496 | 43% | +13.5% | -2.5% | 12% | 1% | 97 / 142 | 10.4 | 19 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -36.5% | 2025-04-21 | 1.10 | 496 | 43% | +13.5% | -2.5% | 12% | 1% | 97 / 142 | 10.4 | 19 |
| G15.Q75.G50 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -39.3% | 2025-04-21 | 1.06 | 439 | 42% | +11.9% | -2.9% | 12% | 0% | 97 / 141 | 9.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.9% | -37.0% | 2026-11-20 | 1.09 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -35.0% | 2026-11-20 | 1.09 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -37.0% | 2026-03-30 | 1.00 | 372 | 45% | +14.1% | -2.7% | 13% | 1% | 119 / 163 | 9.0 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -32.0% | 2026-11-20 | 1.05 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -33.5% | 2019-10-08 | 0.95 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.3% | -32.0% | 2026-11-20 | 1.00 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.0% | -47.8% | 2009-07-08 | 0.96 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.0% | -32.3% | 2026-03-30 | 0.93 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.6% | -34.7% | 2026-03-30 | 1.00 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.9% | -32.3% | 2026-03-30 | 0.91 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.8% | -30.7% | 2026-11-02 | 1.00 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.1% | -35.0% | 2026-11-20 | 1.20 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.9% | -35.0% | 2026-11-20 | 1.14 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.3% | -35.0% | 2026-11-20 | 1.11 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.1% | -35.0% | 2026-11-20 | 1.07 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.2% | -35.0% | 2026-11-20 | 1.09 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.5% | -35.0% | 2026-11-20 | 1.13 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.3% | -35.0% | 2026-11-20 | 1.11 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.5% | -35.0% | 2026-11-20 | 1.14 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.2% | -35.0% | 2026-11-20 | 1.14 | 448 | 46% | +15.8% | -2.0% | 14% | 2% | 112 / 164 | 10.7 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.5% | -35.0% | 2026-11-20 | 1.09 | 456 | 46% | +15.9% | -1.8% | 13% | 2% | 100 / 158 | 10.5 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.9% | -35.0% | 2026-11-20 | 1.14 | 456 | 46% | +15.9% | -1.8% | 13% | 2% | 100 / 158 | 10.5 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.5% | -35.0% | 2026-11-20 | 1.15 | 456 | 46% | +15.9% | -1.8% | 13% | 2% | 100 / 158 | 10.5 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.6% | -35.0% | 2026-11-20 | 1.15 | 456 | 46% | +15.9% | -1.8% | 13% | 2% | 100 / 158 | 10.5 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.2% | -35.0% | 2026-11-20 | 1.12 | 415 | 46% | +17.5% | -2.3% | 14% | 2% | 128 / 177 | 10.6 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.8% | -35.0% | 2026-11-20 | 1.23 | 415 | 46% | +17.5% | -2.3% | 14% | 2% | 128 / 177 | 10.6 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.5% | -35.0% | 2026-11-20 | 1.19 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.5% | -35.0% | 2026-11-20 | 1.10 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +34.0% | -35.0% | 2026-11-20 | 1.14 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.2% | -35.0% | 2026-11-20 | 1.04 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.6% | -35.0% | 2026-11-20 | 1.06 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.1% | -35.0% | 2026-11-20 | 1.11 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.9% | -35.0% | 2026-11-20 | 1.12 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.5% | -35.0% | 2026-11-20 | 1.22 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.2% | -35.0% | 2026-11-20 | 1.26 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.9% | -35.0% | 2026-11-20 | 1.17 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.6% | -35.0% | 2026-11-20 | 1.18 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.2% | -35.0% | 2026-11-20 | 1.23 | 403 | 46% | +16.9% | -2.2% | 14% | 2% | 126 / 174 | 10.3 | 19 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.1% | -37.7% | 2026-12-21 | 0.98 | 403 | 47% | +14.2% | -1.0% | 12% | 1% | 118 / 163 | 9.7 | 19 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -35.3% | 2026-11-20 | 0.98 | 403 | 47% | +14.2% | -1.0% | 12% | 1% | 118 / 163 | 9.7 | 19 |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.0% | 2025-04-11 | 1.02 | 374 | 50% | +14.6% | -0.0% | 12% | 1% | 120 / 162 | 9.1 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | drift | storm | +28.3% | -35.5% | 2026-11-20 | 1.10 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm | +27.3% | -34.4% | 2026-11-20 | 1.09 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -33.5% | 2025-04-08 | 1.11 | 430 | 47% | +17.3% | -0.9% | 13% | 1% | 123 / 177 | 11.4 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.0% | -31.4% | 2026-11-20 | 1.06 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -31.8% | 2019-03-04 | 0.95 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -35.6% | 2009-07-08 | 0.98 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| G15.Q75.G50 | month-end | Caution/Exit | monthly EW | none | +24.6% | -54.8% | 2008-10-27 | 0.91 | 423 | 48% | +19.1% | -1.1% | 14% | 2% | 151 / 194 | 12.2 | 19 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -7.8% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -10.5% | -4.4% | -4.4% | +0.1% | -10.5% | +0.1% | -8.6% | -4.4% | -4.4% | +0.1% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +39.7% | +42.9% | +34.5% | +35.3% | +36.7% | +32.3% | +35.0% | +40.1% | +58.0% | +27.8% | +31.4% | +30.4% | +23.8% | +45.4% | +53.3% | +48.6% | +48.6% | +51.7% | +35.7% | +36.9% | +50.7% | +51.1% | +43.3% | +23.5% |
| 2010 | +57.1% | +52.7% | +56.7% | +59.2% | +55.5% | +55.4% | +49.4% | +60.0% | +64.2% | +63.8% | +45.4% | +50.2% | +45.7% | +58.2% | +65.9% | +54.7% | +49.3% | +56.9% | +47.0% | +50.9% | +51.1% | +54.3% | +47.5% | +12.8% |
| 2011 | +7.4% | +3.5% | +7.9% | +7.3% | +4.9% | +8.0% | +5.0% | +12.1% | +10.2% | -5.6% | +4.5% | +8.7% | +0.5% | +9.3% | +11.0% | +6.2% | +9.4% | +12.2% | +8.0% | +8.4% | +8.4% | +8.8% | +3.1% | -0.0% |
| 2012 | +2.1% | +11.3% | +2.7% | +4.7% | +3.5% | +2.3% | +8.5% | +1.5% | -3.7% | +3.1% | +4.9% | +4.6% | +9.0% | +1.6% | +2.5% | +3.9% | +7.4% | +2.4% | +9.8% | +5.8% | +4.6% | +6.0% | +0.7% | +13.4% |
| 2013 | +57.1% | +57.3% | +62.4% | +60.0% | +55.7% | +58.3% | +54.6% | +53.4% | +52.5% | +62.5% | +55.2% | +61.7% | +50.0% | +60.4% | +57.3% | +55.2% | +56.3% | +58.4% | +52.0% | +51.9% | +55.8% | +55.7% | +56.5% | +29.6% |
| 2014 | +21.5% | +18.2% | +17.7% | +19.7% | +16.1% | +24.0% | +25.8% | +23.5% | +26.7% | +24.3% | +23.9% | +20.8% | +19.7% | +24.4% | +23.5% | +28.6% | +18.5% | +21.1% | +19.5% | +21.8% | +19.1% | +18.0% | +25.0% | +11.4% |
| 2015 | +6.5% | +16.2% | +5.3% | +9.7% | +10.5% | +11.5% | +8.6% | +5.0% | +12.5% | +10.6% | +7.7% | +9.8% | +13.2% | +13.0% | +4.4% | +6.9% | +17.6% | +12.3% | +13.7% | +9.7% | +16.7% | +16.2% | +16.6% | -0.7% |
| 2016 | +15.9% | +10.7% | +1.6% | +5.5% | +6.5% | +2.7% | +3.6% | +8.3% | +6.2% | +4.9% | +4.1% | +9.7% | +3.6% | +9.6% | +7.3% | +10.1% | +6.1% | +7.2% | +9.3% | +7.8% | +11.1% | +12.2% | +8.6% | +9.5% |
| 2017 | +54.1% | +61.8% | +60.9% | +65.5% | +63.7% | +64.5% | +57.6% | +52.4% | +60.4% | +58.8% | +57.8% | +52.1% | +55.6% | +56.1% | +55.6% | +61.6% | +65.2% | +65.2% | +57.2% | +57.5% | +67.2% | +65.0% | +76.1% | +19.4% |
| 2018 | +4.3% | +21.9% | +13.9% | +9.9% | +17.3% | +10.0% | +3.4% | +7.7% | +13.5% | -4.7% | +4.7% | -0.2% | +8.3% | +14.3% | +8.6% | +9.7% | +18.0% | +18.9% | +9.3% | +9.8% | +19.2% | +21.2% | +23.9% | -6.2% |
| 2019 | +40.4% | +56.9% | +39.4% | +28.9% | +46.0% | +31.1% | +40.2% | +30.5% | +31.1% | +39.6% | +41.7% | +42.6% | +38.0% | +38.2% | +34.3% | +37.3% | +35.3% | +36.0% | +27.9% | +28.7% | +44.4% | +44.4% | +49.5% | +28.9% |
| 2020 | +37.8% | +91.9% | +72.8% | +72.2% | +85.7% | +67.4% | +56.4% | +68.3% | +65.5% | +34.6% | +56.2% | +32.7% | +62.4% | +73.0% | +69.1% | +67.0% | +90.8% | +81.1% | +84.9% | +71.5% | +80.5% | +93.0% | +111.3% | +16.3% |
| 2021 | +38.1% | +27.9% | +36.1% | +35.8% | +37.1% | +35.4% | +40.3% | +41.3% | +30.9% | +39.2% | +34.9% | +39.0% | +25.7% | +33.2% | +35.5% | +42.9% | +32.8% | +31.4% | +35.2% | +35.8% | +27.0% | +26.4% | +25.7% | +26.9% |
| 2022 | -14.4% | -16.1% | -15.2% | -15.3% | -15.6% | -15.3% | -14.0% | -14.3% | -15.0% | -13.7% | -14.1% | -13.6% | -14.8% | -13.7% | -13.3% | -13.2% | -15.4% | -15.4% | -15.2% | -14.7% | -15.2% | -15.4% | -15.8% | -19.4% |
| 2023 | +32.4% | +38.2% | +37.5% | +34.8% | +37.1% | +34.3% | +35.0% | +38.4% | +46.7% | +23.2% | +32.4% | +37.1% | +31.7% | +44.7% | +45.0% | +46.5% | +40.7% | +39.4% | +32.7% | +30.0% | +37.5% | +41.7% | +47.1% | +24.2% |
| 2024 | +50.2% | +49.5% | +56.2% | +45.4% | +58.5% | +47.3% | +49.2% | +56.1% | +35.4% | +58.8% | +48.5% | +47.4% | +54.4% | +30.7% | +49.8% | +65.6% | +38.9% | +37.6% | +56.8% | +50.5% | +44.8% | +41.2% | +35.8% | +23.3% |
| 2025 | +17.6% | +21.3% | +10.1% | +15.4% | +17.1% | +5.6% | +16.2% | +12.8% | +27.9% | +9.6% | +18.7% | +23.2% | +15.2% | +37.0% | +22.5% | +15.6% | +28.1% | +29.4% | +19.0% | +24.7% | +27.5% | +25.0% | +11.5% | +16.4% |
| 2026 | +15.5% | +34.2% | +13.2% | +9.6% | +13.4% | +20.2% | +17.2% | +21.0% | +23.6% | +15.3% | +21.3% | +17.6% | +21.3% | +29.7% | +18.0% | +22.3% | +21.6% | +20.9% | +26.4% | +28.5% | +13.0% | +17.9% | +11.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -6.2% | -6.3% | -6.0% | -5.8% | -6.1% | -6.1% | -6.5% | -6.0% | -6.0% | -7.0% | -6.5% | -5.0% | -5.3% | -6.0% | -6.0% | -5.8% | -5.8% | -5.0% | -5.4% | -4.7% | -5.8% | -5.8% | -5.8% | -38.5% |
| 2009 | +37.0% | +33.2% | +34.2% | +33.4% | +36.3% | +40.8% | +51.8% | +57.2% | +58.4% | +51.9% | +50.0% | +44.4% | +29.1% | +61.2% | +60.5% | +63.6% | +47.9% | +55.6% | +35.8% | +51.9% | +39.6% | +39.6% | +25.2% | +23.5% |
| 2010 | +48.7% | +50.2% | +50.6% | +54.9% | +54.8% | +51.6% | +51.0% | +57.5% | +69.8% | +57.7% | +48.1% | +52.8% | +41.2% | +60.8% | +57.2% | +65.3% | +49.1% | +56.3% | +45.5% | +50.3% | +49.9% | +52.1% | +48.3% | +12.8% |
| 2011 | +9.3% | +0.2% | +14.2% | +12.0% | +8.6% | +12.2% | +5.6% | +13.9% | +15.0% | +2.2% | +6.5% | +8.5% | -1.5% | +18.0% | +15.9% | +11.2% | +11.5% | +8.9% | +7.4% | +8.0% | +15.4% | +15.7% | +11.0% | -0.0% |
| 2012 | +10.9% | +14.7% | +9.0% | +10.6% | +6.5% | +7.2% | +14.3% | +5.4% | -0.8% | +10.7% | +16.1% | +13.5% | +15.1% | +3.0% | +8.7% | +8.9% | +12.6% | +4.3% | +13.7% | +7.2% | +11.6% | +12.6% | +4.5% | +13.4% |
| 2013 | +50.0% | +65.1% | +55.4% | +55.3% | +55.9% | +53.6% | +48.6% | +51.4% | +52.6% | +54.5% | +47.7% | +55.8% | +51.5% | +53.4% | +51.3% | +53.6% | +54.1% | +54.2% | +50.8% | +50.3% | +53.8% | +56.0% | +53.1% | +29.6% |
| 2014 | +24.3% | +22.6% | +21.9% | +25.8% | +21.0% | +25.1% | +26.1% | +25.1% | +22.2% | +26.2% | +25.4% | +25.9% | +21.9% | +25.5% | +23.1% | +28.1% | +21.3% | +22.4% | +23.5% | +23.7% | +22.7% | +22.7% | +19.3% | +11.4% |
| 2015 | +5.1% | +11.7% | +9.3% | +6.6% | +9.3% | +7.8% | +8.0% | +7.6% | +8.1% | +2.8% | +7.2% | +8.3% | +9.3% | +8.2% | +6.5% | +2.2% | +14.1% | +11.7% | +10.9% | +8.4% | +13.3% | +13.8% | +15.7% | -0.7% |
| 2016 | +6.5% | +2.4% | +6.6% | +0.1% | +3.4% | +3.9% | -0.7% | -8.6% | +1.8% | +8.7% | +3.6% | +9.1% | +1.6% | +2.4% | -3.3% | +3.5% | +4.6% | +1.7% | -4.3% | -2.3% | +6.3% | +6.1% | +2.9% | +9.5% |
| 2017 | +49.1% | +56.4% | +57.3% | +61.8% | +57.3% | +58.9% | +53.2% | +51.7% | +58.9% | +53.0% | +51.8% | +49.6% | +52.0% | +58.0% | +56.8% | +55.9% | +57.2% | +57.1% | +55.1% | +55.4% | +58.8% | +56.3% | +68.0% | +19.4% |
| 2018 | +5.5% | +19.1% | +13.9% | +10.9% | +17.2% | +8.8% | +11.0% | +17.7% | +22.0% | +5.7% | +11.4% | +2.0% | +8.0% | +19.0% | +14.3% | +15.6% | +17.6% | +19.3% | +16.5% | +14.1% | +18.0% | +18.8% | +24.4% | -6.2% |
| 2019 | +40.5% | +49.2% | +42.6% | +41.0% | +41.2% | +39.1% | +40.9% | +34.9% | +41.5% | +41.5% | +42.7% | +43.5% | +42.5% | +44.8% | +42.1% | +39.3% | +37.1% | +38.8% | +37.4% | +36.4% | +47.5% | +41.9% | +56.6% | +28.9% |
| 2020 | +42.5% | +83.9% | +72.9% | +64.3% | +73.9% | +68.7% | +59.1% | +73.4% | +75.3% | +46.1% | +59.7% | +39.3% | +57.9% | +78.8% | +75.5% | +68.8% | +87.8% | +78.4% | +71.8% | +74.9% | +80.3% | +83.4% | +88.4% | +16.3% |
| 2021 | +32.9% | +26.8% | +32.1% | +27.1% | +30.4% | +28.3% | +30.5% | +35.1% | +24.5% | +31.8% | +27.1% | +34.7% | +26.6% | +27.4% | +25.3% | +28.8% | +26.4% | +23.6% | +31.2% | +28.7% | +23.6% | +24.6% | +29.4% | +26.9% |
| 2022 | -14.0% | -16.0% | -15.9% | -16.3% | -16.0% | -15.5% | -13.8% | -14.4% | -14.0% | -14.1% | -14.4% | -14.4% | -15.0% | -13.1% | -14.7% | -13.8% | -16.0% | -15.5% | -15.6% | -15.0% | -14.5% | -15.3% | -16.4% | -19.4% |
| 2023 | +34.4% | +52.9% | +38.6% | +39.6% | +40.3% | +35.2% | +36.7% | +41.0% | +53.3% | +23.0% | +32.5% | +33.5% | +30.7% | +57.9% | +55.0% | +46.8% | +47.7% | +48.6% | +31.9% | +37.4% | +46.4% | +46.3% | +57.1% | +24.2% |
| 2024 | +41.5% | +48.8% | +55.3% | +55.3% | +61.5% | +46.9% | +42.0% | +44.3% | +35.5% | +49.4% | +48.5% | +46.2% | +55.5% | +37.2% | +33.1% | +47.3% | +37.0% | +33.4% | +57.2% | +49.5% | +55.1% | +52.1% | +52.7% | +23.3% |
| 2025 | +21.8% | +19.8% | +13.8% | +15.7% | +13.5% | +13.4% | +23.5% | +16.5% | +31.9% | +19.7% | +17.2% | +25.4% | +15.4% | +33.3% | +15.7% | +22.8% | +25.8% | +32.5% | +14.4% | +19.5% | +23.2% | +23.9% | +19.6% | +16.4% |
| 2026 | +21.6% | +29.1% | +14.8% | +14.4% | +24.0% | +25.2% | +28.2% | +29.4% | +29.5% | +18.8% | +25.3% | +23.4% | +21.6% | +39.5% | +36.2% | +21.3% | +24.1% | +30.3% | +24.9% | +30.4% | +6.1% | +14.6% | +15.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | G20.Q50 | G15.Q50 | G10.Q50 | G20.Q33 | G20+Q50 | Q30.G33 | G20 | G20.Q50.G50 | G25.Q50.G50 | G20.Q50.B50 | G10.Q75 | G10.Q67 | G15.Q75 | G15.Q67 | G20.Q75.G50 | G15.Q75.G67 | G15.Q75.G50 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -7.8% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -10.5% | -4.4% | -4.4% | +0.1% | -10.5% | +0.1% | -8.6% | -4.4% | -4.4% | +0.1% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +39.1% | +42.3% | +34.3% | +34.9% | +36.4% | +32.3% | +34.4% | +39.3% | +56.7% | +27.4% | +31.0% | +30.3% | +23.9% | +44.5% | +51.9% | +47.8% | +47.9% | +50.6% | +35.2% | +36.3% | +49.7% | +50.1% | +42.7% | +23.5% |
| 2010 | +57.9% | +53.2% | +57.7% | +60.0% | +56.3% | +56.3% | +51.5% | +60.4% | +63.6% | +64.3% | +46.9% | +52.0% | +47.5% | +57.7% | +65.4% | +54.0% | +49.4% | +56.8% | +48.2% | +51.9% | +51.3% | +54.3% | +47.4% | +12.8% |
| 2011 | +8.2% | +3.7% | +8.3% | +8.0% | +4.5% | +8.9% | +6.3% | +14.0% | +10.9% | -5.4% | +5.2% | +9.5% | +0.9% | +10.7% | +13.0% | +7.0% | +10.5% | +13.3% | +9.2% | +9.0% | +9.5% | +10.1% | +4.0% | -0.0% |
| 2012 | +1.5% | +11.2% | +1.5% | +3.4% | +2.2% | +1.5% | +7.4% | +0.5% | -3.6% | +2.8% | +3.7% | +3.8% | +8.3% | +1.6% | +2.3% | +3.3% | +7.5% | +2.4% | +9.1% | +4.7% | +4.7% | +5.9% | +0.8% | +13.4% |
| 2013 | +57.3% | +57.0% | +62.7% | +60.2% | +56.0% | +58.8% | +55.6% | +54.7% | +53.4% | +63.9% | +56.1% | +62.7% | +50.3% | +61.8% | +58.7% | +56.1% | +56.5% | +59.0% | +52.6% | +52.8% | +56.2% | +56.0% | +57.0% | +29.6% |
| 2014 | +25.8% | +25.3% | +22.4% | +23.3% | +22.1% | +28.8% | +30.5% | +28.8% | +37.0% | +30.1% | +28.4% | +26.7% | +22.5% | +32.8% | +29.7% | +37.6% | +26.9% | +29.4% | +23.7% | +26.1% | +27.3% | +26.2% | +34.5% | +11.4% |
| 2015 | +5.8% | +15.1% | +4.8% | +8.9% | +9.9% | +10.9% | +8.2% | +4.8% | +11.6% | +10.4% | +7.2% | +9.1% | +12.7% | +12.4% | +4.2% | +6.5% | +16.5% | +11.3% | +13.5% | +9.2% | +15.6% | +15.1% | +16.2% | -0.7% |
| 2016 | +14.9% | +10.0% | +1.1% | +5.3% | +6.0% | +2.2% | +3.8% | +7.9% | +5.3% | +4.8% | +4.2% | +9.2% | +3.2% | +9.6% | +6.9% | +9.4% | +5.7% | +6.9% | +8.4% | +7.5% | +10.5% | +11.6% | +8.0% | +9.5% |
| 2017 | +55.3% | +64.2% | +62.4% | +66.4% | +65.9% | +66.0% | +59.3% | +55.3% | +62.8% | +62.5% | +59.6% | +53.8% | +57.0% | +58.6% | +58.3% | +64.2% | +66.8% | +66.8% | +59.8% | +59.9% | +69.1% | +67.1% | +76.6% | +19.4% |
| 2018 | +2.6% | +23.4% | +13.4% | +9.1% | +16.8% | +9.3% | +2.0% | +6.8% | +13.2% | -7.1% | +3.6% | -2.8% | +8.5% | +13.5% | +7.4% | +9.8% | +18.1% | +19.1% | +9.1% | +9.6% | +19.2% | +21.1% | +24.1% | -6.2% |
| 2019 | +41.5% | +56.3% | +39.4% | +28.6% | +44.9% | +30.7% | +40.7% | +29.6% | +30.7% | +38.8% | +42.0% | +42.6% | +39.4% | +37.0% | +33.0% | +36.0% | +34.5% | +34.8% | +26.8% | +27.5% | +43.0% | +43.0% | +47.9% | +28.9% |
| 2020 | +42.4% | +100.0% | +79.4% | +78.5% | +95.0% | +73.8% | +58.5% | +74.0% | +72.2% | +40.8% | +59.2% | +37.5% | +67.1% | +79.1% | +75.8% | +74.1% | +97.9% | +87.1% | +92.1% | +77.3% | +86.2% | +100.6% | +119.7% | +16.3% |
| 2021 | +38.2% | +31.0% | +37.6% | +36.9% | +38.6% | +36.3% | +40.1% | +42.0% | +35.1% | +41.1% | +35.1% | +39.1% | +25.7% | +36.7% | +38.3% | +47.4% | +35.5% | +35.1% | +36.3% | +36.8% | +30.7% | +30.0% | +28.4% | +26.9% |
| 2022 | -14.7% | -16.6% | -15.6% | -15.8% | -16.1% | -15.8% | -14.3% | -14.7% | -15.3% | -14.0% | -14.4% | -14.0% | -15.2% | -13.9% | -13.6% | -13.4% | -15.8% | -15.8% | -15.5% | -15.0% | -15.5% | -15.8% | -16.2% | -19.4% |
| 2023 | +31.8% | +38.9% | +36.7% | +34.0% | +36.4% | +33.6% | +34.7% | +37.5% | +47.2% | +21.8% | +31.6% | +35.7% | +31.9% | +45.2% | +44.9% | +47.1% | +40.4% | +39.4% | +31.3% | +29.1% | +36.9% | +41.2% | +46.8% | +24.2% |
| 2024 | +59.5% | +48.3% | +61.2% | +50.3% | +63.6% | +52.4% | +54.5% | +62.6% | +36.3% | +66.1% | +53.0% | +52.3% | +57.9% | +29.6% | +54.7% | +77.1% | +39.2% | +38.1% | +60.7% | +55.1% | +44.0% | +40.5% | +36.6% | +23.3% |
| 2025 | +18.5% | +22.0% | +11.3% | +17.2% | +18.0% | +7.5% | +17.9% | +15.6% | +30.2% | +12.7% | +21.0% | +27.2% | +16.0% | +37.2% | +25.3% | +18.4% | +29.4% | +30.4% | +21.6% | +28.4% | +25.6% | +23.3% | +10.0% | +16.4% |
| 2026 | +16.1% | +29.5% | +16.0% | +11.9% | +14.4% | +24.5% | +16.9% | +22.1% | +27.2% | +17.6% | +26.7% | +24.1% | +27.4% | +31.7% | +16.2% | +27.2% | +23.5% | +23.6% | +33.0% | +36.7% | +13.7% | +19.1% | +14.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | drift | storm | +26.4% | +56.3% | +54.0% | +26.5% | +80.7% |  | +48.8% |
| 20/15/15/10/15/10 | daily | monthly EW | storm | +26.7% | +56.5% | +52.7% | +27.5% | +78.1% |  | +48.3% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | storm | +27.6% | +54.6% | +62.9% | +30.6% | +66.0% |  | +48.3% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | storm | +27.7% | +54.2% | +58.7% | +31.0% | +63.7% |  | +47.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | storm | +30.8% | +50.9% | +65.7% | +32.4% | +63.0% |  | +48.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm | +31.2% | +49.5% | +60.6% | +33.0% | +61.1% |  | +47.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.4% | +32.3% | +47.0% | +29.3% | +44.9% |  | +36.6% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.5% | +16.6% | +34.1% | +25.7% | +29.9% |  | +26.8% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | trend half | +30.3% | +36.2% | +57.5% | +34.2% | +48.4% |  | +41.3% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | none | +31.8% | +58.2% | +83.3% | +44.8% | +68.4% |  | +57.3% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +32.1% | +23.7% | +34.3% | +31.6% | +36.5% |  | +31.6% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +34.1% | +29.2% | +45.7% | +35.4% | +34.7% |  | +35.8% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +35.4% | +23.7% | +29.5% | +32.5% | +36.5% |  | +31.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +31.2% | +32.3% | +46.3% | +33.0% | +39.7% |  | +36.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +68.6% | +78.6% | +95.1% | +40.0% | +97.2% |  | +75.9% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +58.5% | +69.0% | +81.9% | +31.4% | +71.3% |  | +62.4% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +50.5% | +67.7% | +71.9% | +33.1% | +63.8% |  | +57.4% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.2% | +45.3% | +59.9% | +31.5% | +87.6% |  | +50.9% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.2% | +45.9% | +54.9% | +32.3% | +86.6% |  | +50.0% |
| 20/15/15/10/15/10 | month-end | drift | storm | +27.9% | +48.8% | +69.4% | +34.1% | +79.4% |  | +51.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm | +28.1% | +47.8% | +67.5% | +35.0% | +76.2% |  | +50.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend half | +26.5% | +30.4% | +51.6% | +30.6% | +57.5% |  | +39.3% |
| 20/15/15/10/15/10 | month-end | monthly EW | storm + trend out | +25.0% | +14.7% | +36.9% | +26.3% | +40.2% |  | +28.6% |
| 20/15/15/10/15/10 | month-end | monthly EW | trend half | +30.2% | +33.3% | +62.0% | +38.0% | +62.2% |  | +45.1% |
| 20/15/15/10/15/10 | month-end | monthly EW | none | +35.4% | +54.3% | +90.2% | +46.7% | +86.1% |  | +62.5% |
| 50/50/0/0/0/0 | daily | drift | storm | +22.0% | +62.9% | +111.9% | +40.6% | +75.0% |  | +62.5% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +21.7% | +64.5% | +110.5% | +40.6% | +73.3% |  | +62.1% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +26.8% | +66.1% | +126.1% | +42.2% | +63.7% |  | +65.0% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +26.6% | +67.3% | +120.5% | +40.5% | +62.0% |  | +63.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +31.5% | +68.8% | +129.0% | +40.4% | +66.6% |  | +67.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +31.8% | +69.2% | +123.0% | +39.7% | +65.2% |  | +65.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.1% | +48.7% | +96.0% | +33.4% | +50.4% |  | +51.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.3% | +30.1% | +71.6% | +27.2% | +35.8% |  | +38.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +30.0% | +53.3% | +108.1% | +31.6% | +55.0% |  | +55.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +32.4% | +79.4% | +150.5% | +47.8% | +75.0% |  | +77.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +30.1% | +35.7% | +74.4% | +33.2% | +37.7% |  | +42.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.0% | +43.7% | +93.2% | +41.3% | +34.0% |  | +49.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +33.4% | +35.7% | +67.4% | +30.1% | +37.7% |  | +40.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +31.8% | +39.8% | +90.0% | +29.1% | +24.5% |  | +43.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +69.9% | +113.1% | +194.3% | +37.6% | +113.3% |  | +105.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +61.0% | +77.9% | +139.7% | +32.9% | +78.0% |  | +77.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +56.2% | +79.4% | +130.5% | +36.8% | +65.6% |  | +73.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +31.8% | +61.5% | +104.4% | +39.7% | +57.9% |  | +59.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +31.8% | +67.7% | +118.5% | +39.7% | +61.6% |  | +63.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +31.8% | +83.6% | +144.0% | +39.7% | +93.0% |  | +78.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +31.8% | +74.3% | +133.2% | +39.7% | +65.2% |  | +68.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +31.8% | +90.7% | +159.4% | +39.7% | +96.9% |  | +83.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +31.8% | +93.9% | +145.8% | +39.7% | +99.9% |  | +82.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +31.8% | +95.2% | +119.1% | +39.7% | +55.7% |  | +68.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +31.8% | +124.3% | +146.4% | +39.7% | +81.1% |  | +84.6% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.8% | +136.1% | +157.1% | +39.7% | +80.0% |  | +88.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +31.8% | +135.1% | +148.5% | +39.7% | +88.2% |  | +88.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +44.3% | +69.2% | +123.0% | +48.6% | +65.2% |  | +70.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +44.3% | +113.1% | +194.3% | +48.6% | +113.3% |  | +102.7% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +31.8% | +113.1% | +194.3% | +39.7% | +113.3% |  | +98.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +69.9% | +69.2% | +123.0% | +37.6% | +65.2% |  | +73.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +69.9% | +69.2% | +123.0% | +82.5% | +65.2% |  | +82.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.5% | +69.2% | +123.0% | +35.5% | +65.2% |  | +63.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +69.9% | +69.2% | +123.0% | +37.6% | +65.2% |  | +73.0% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +69.9% | +69.2% | +123.0% | +78.3% | +65.2% |  | +81.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +68.3% | +69.2% | +123.0% | +45.4% | +65.2% |  | +74.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +68.3% | +113.1% | +194.3% | +45.4% | +113.3% |  | +106.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +68.3% | +113.1% | +194.3% | +92.8% | +113.3% |  | +116.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +23.3% | +113.1% | +194.3% | +39.9% | +113.3% |  | +96.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +68.3% | +113.1% | +194.3% | +45.4% | +113.3% |  | +106.9% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +68.3% | +113.1% | +194.3% | +88.3% | +113.3% |  | +115.5% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.7% | +64.7% | +124.8% | +36.1% | +42.7% |  | +59.0% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.0% | +64.8% | +122.4% | +35.6% | +40.2% |  | +57.8% |
| 50/50/0/0/0/0 | month-end | drift | storm | +24.3% | +59.6% | +123.0% | +53.4% | +68.2% |  | +65.7% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +23.9% | +60.1% | +115.9% | +54.5% | +65.5% |  | +64.0% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +22.7% | +39.9% | +90.1% | +47.1% | +48.9% |  | +49.7% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +21.5% | +21.7% | +66.7% | +39.9% | +33.0% |  | +36.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +26.3% | +43.7% | +102.4% | +51.8% | +53.7% |  | +55.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +30.9% | +68.6% | +143.6% | +64.1% | +76.0% |  | +76.6% |
| 30/30/25/5/5/0 | daily | drift | storm | +24.4% | +49.6% | +93.5% | +34.8% | +65.7% |  | +53.6% |
| 30/30/25/5/5/0 | daily | monthly EW | storm | +24.6% | +51.3% | +89.6% | +36.5% | +63.6% |  | +53.1% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | drift | storm | +25.0% | +47.3% | +104.4% | +38.8% | +56.0% |  | +54.3% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | monthly EW | storm | +24.9% | +48.1% | +96.4% | +39.2% | +51.3% |  | +52.0% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | drift | storm | +25.7% | +50.2% | +107.6% | +37.7% | +47.3% |  | +53.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm | +25.7% | +50.1% | +100.7% | +38.5% | +41.9% |  | +51.4% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.4% | +32.4% | +77.3% | +33.6% | +27.1% |  | +39.0% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.2% | +16.3% | +56.0% | +28.8% | +13.0% |  | +27.4% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | trend half | +25.3% | +36.4% | +88.4% | +37.1% | +30.6% |  | +43.5% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | none | +26.2% | +58.8% | +125.8% | +51.7% | +49.4% |  | +62.4% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.1% | +43.9% | +94.2% | +34.9% | +77.0% |  | +55.8% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.1% | +45.0% | +90.0% | +35.8% | +72.6% |  | +54.5% |
| 30/30/25/5/5/0 | month-end | drift | storm | +24.9% | +51.7% | +105.1% | +38.1% | +59.6% |  | +55.9% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm | +24.7% | +51.9% | +100.7% | +39.4% | +56.4% |  | +54.6% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm + trend half | +23.4% | +32.8% | +76.9% | +34.6% | +37.2% |  | +41.0% |
| 30/30/25/5/5/0 | month-end | monthly EW | storm + trend out | +22.2% | +15.6% | +55.4% | +30.0% | +19.6% |  | +28.5% |
| 30/30/25/5/5/0 | month-end | monthly EW | trend half | +22.6% | +36.1% | +88.7% | +43.6% | +41.6% |  | +46.5% |
| 30/30/25/5/5/0 | month-end | monthly EW | none | +22.7% | +59.2% | +127.3% | +54.0% | +66.1% |  | +65.9% |
| 30/30/20/10/10/0 | daily | drift | storm | +24.5% | +48.1% | +94.3% | +33.0% | +82.7% |  | +56.5% |
| 30/30/20/10/10/0 | daily | monthly EW | storm | +24.8% | +49.8% | +90.9% | +33.9% | +81.8% |  | +56.2% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | drift | storm | +25.8% | +40.0% | +107.4% | +37.0% | +66.5% |  | +55.3% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | monthly EW | storm | +25.9% | +40.5% | +99.8% | +37.4% | +63.4% |  | +53.4% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | drift | storm | +26.3% | +38.1% | +104.9% | +34.8% | +58.2% |  | +52.5% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm | +26.5% | +38.3% | +98.1% | +35.6% | +55.2% |  | +50.7% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.2% | +23.1% | +75.7% | +32.1% | +38.8% |  | +39.0% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.9% | +9.1% | +55.3% | +28.6% | +23.3% |  | +28.1% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | trend half | +26.1% | +26.6% | +87.7% | +38.8% | +42.5% |  | +44.3% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | none | +27.0% | +46.1% | +124.9% | +53.7% | +63.1% |  | +63.0% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.0% | +39.5% | +96.7% | +34.2% | +89.3% |  | +57.9% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.0% | +40.5% | +92.7% | +34.8% | +88.3% |  | +57.3% |
| 30/30/20/10/10/0 | month-end | drift | storm | +24.4% | +50.1% | +98.6% | +38.9% | +66.6% |  | +55.7% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm | +24.2% | +50.0% | +94.0% | +40.3% | +64.5% |  | +54.6% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm + trend half | +23.0% | +31.8% | +73.3% | +36.0% | +44.5% |  | +41.7% |
| 30/30/20/10/10/0 | month-end | monthly EW | storm + trend out | +21.7% | +15.3% | +54.3% | +31.7% | +26.1% |  | +29.8% |
| 30/30/20/10/10/0 | month-end | monthly EW | trend half | +22.1% | +35.0% | +84.9% | +47.1% | +49.0% |  | +47.6% |
| 30/30/20/10/10/0 | month-end | monthly EW | none | +22.2% | +57.1% | +120.1% | +57.7% | +74.4% |  | +66.3% |
| 35/35/25/2.5/2.5/0 | daily | drift | storm | +23.8% | +53.4% | +102.7% | +36.5% | +74.4% |  | +58.2% |
| 35/35/25/2.5/2.5/0 | daily | monthly EW | storm | +23.8% | +55.7% | +99.3% | +38.3% | +73.0% |  | +58.0% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | drift | storm | +26.9% | +54.0% | +120.4% | +37.8% | +58.3% |  | +59.5% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | monthly EW | storm | +26.8% | +56.0% | +112.0% | +38.1% | +54.4% |  | +57.5% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | drift | storm | +27.2% | +56.9% | +121.4% | +37.4% | +55.2% |  | +59.6% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm | +27.3% | +58.0% | +113.8% | +38.2% | +51.5% |  | +57.8% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.0% | +38.8% | +87.7% | +33.2% | +36.1% |  | +44.4% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.8% | +21.5% | +64.0% | +28.3% | +21.3% |  | +32.0% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | trend half | +26.9% | +43.4% | +99.5% | +36.6% | +40.0% |  | +49.3% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | none | +27.8% | +68.0% | +140.6% | +51.4% | +60.0% |  | +69.6% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.0% | +52.6% | +107.8% | +31.3% | +82.0% |  | +60.1% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.5% | +54.1% | +103.6% | +32.2% | +78.2% |  | +58.9% |
| 35/35/25/2.5/2.5/0 | month-end | drift | storm | +26.7% | +50.2% | +112.6% | +39.6% | +62.1% |  | +58.2% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm | +26.6% | +50.8% | +105.9% | +41.2% | +58.7% |  | +56.6% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm + trend half | +25.4% | +31.9% | +82.0% | +35.8% | +39.2% |  | +42.9% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | storm + trend out | +24.2% | +14.9% | +60.2% | +30.5% | +21.3% |  | +30.2% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | trend half | +29.1% | +35.2% | +94.3% | +44.9% | +43.7% |  | +49.4% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | none | +33.8% | +58.1% | +133.7% | +56.2% | +68.6% |  | +70.1% |
| 22/35/24/6/7/6 | daily | drift | storm | +23.4% | +50.9% | +89.3% | +30.5% | +80.0% |  | +54.8% |
| 22/35/24/6/7/6 | daily | monthly EW | storm | +23.7% | +52.3% | +85.9% | +31.9% | +77.5% |  | +54.3% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | drift | storm | +24.1% | +43.7% | +99.1% | +33.3% | +57.4% |  | +51.5% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | monthly EW | storm | +24.0% | +44.1% | +91.5% | +33.7% | +53.0% |  | +49.2% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | drift | storm | +24.1% | +40.1% | +98.0% | +34.4% | +48.7% |  | +49.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm | +24.0% | +40.5% | +91.3% | +35.1% | +43.8% |  | +46.9% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.7% | +23.3% | +69.8% | +30.6% | +28.8% |  | +35.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.5% | +7.9% | +50.1% | +26.2% | +14.6% |  | +24.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | trend half | +23.6% | +27.4% | +81.3% | +35.7% | +32.2% |  | +40.0% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | none | +24.5% | +49.5% | +117.2% | +51.9% | +51.1% |  | +58.9% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.7% | +34.4% | +95.1% | +28.9% | +86.3% |  | +55.5% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.7% | +35.9% | +90.5% | +29.7% | +82.4% |  | +54.3% |
| 22/35/24/6/7/6 | month-end | drift | storm | +31.2% | +47.9% | +99.5% | +35.2% | +72.0% |  | +57.2% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm | +31.0% | +47.4% | +94.9% | +35.9% | +68.0% |  | +55.4% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm + trend half | +29.2% | +28.8% | +72.9% | +31.6% | +47.2% |  | +42.0% |
| 22/35/24/6/7/6 | month-end | monthly EW | storm + trend out | +27.5% | +12.2% | +52.9% | +27.4% | +28.0% |  | +29.6% |
| 22/35/24/6/7/6 | month-end | monthly EW | trend half | +33.6% | +32.0% | +83.4% | +41.1% | +51.9% |  | +48.4% |
| 22/35/24/6/7/6 | month-end | monthly EW | none | +38.8% | +54.4% | +118.3% | +50.4% | +78.5% |  | +68.1% |
| G20.Q50 | daily | drift | storm | +24.9% | +54.9% | +67.8% | +31.5% | +83.3% |  | +52.5% |
| G20.Q50 | daily | monthly EW | storm | +25.2% | +54.9% | +66.1% | +32.5% | +79.8% |  | +51.7% |
| G20.Q50 | daily, 3-day confirmation | drift | storm | +24.2% | +50.8% | +83.0% | +36.8% | +70.6% |  | +53.1% |
| G20.Q50 | daily, 3-day confirmation | monthly EW | storm | +24.7% | +50.3% | +80.6% | +36.6% | +68.4% |  | +52.1% |
| G20.Q50 | daily, 5-day confirmation | drift | storm | +25.8% | +50.1% | +80.3% | +35.4% | +60.7% |  | +50.5% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm | +26.3% | +49.4% | +79.5% | +35.8% | +57.4% |  | +49.7% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.3% | +30.7% | +60.0% | +32.0% | +41.5% |  | +37.9% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.4% | +14.0% | +42.1% | +28.2% | +26.6% |  | +27.0% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | trend half | +26.2% | +34.2% | +69.7% | +38.1% | +45.2% |  | +42.7% |
| G20.Q50 | daily, 5-day confirmation | monthly EW | none | +26.8% | +57.1% | +100.9% | +53.3% | +65.2% |  | +60.7% |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.0% | +31.6% | +75.1% | +27.4% | +102.4% |  | +53.3% |
| G20.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.2% | +32.2% | +70.7% | +27.7% | +100.6% |  | +52.3% |
| G20.Q50 | month-end | drift | storm | +41.2% | +49.6% | +86.3% | +36.6% | +76.9% |  | +58.1% |
| G20.Q50 | month-end | monthly EW | storm | +41.6% | +48.8% | +84.5% | +37.5% | +73.3% |  | +57.1% |
| G20.Q50 | month-end | monthly EW | storm + trend half | +38.7% | +30.4% | +62.2% | +33.3% | +53.9% |  | +43.7% |
| G20.Q50 | month-end | monthly EW | storm + trend out | +35.8% | +14.0% | +42.1% | +29.1% | +35.8% |  | +31.4% |
| G20.Q50 | month-end | monthly EW | trend half | +43.4% | +33.3% | +72.2% | +44.8% | +59.0% |  | +50.5% |
| G20.Q50 | month-end | monthly EW | none | +50.1% | +55.2% | +107.0% | +55.3% | +84.4% |  | +70.4% |
| G15.Q50 | daily | drift | storm | +26.9% | +45.4% | +93.4% | +36.1% | +73.2% |  | +55.0% |
| G15.Q50 | daily | monthly EW | storm | +27.1% | +46.1% | +89.4% | +38.1% | +68.8% |  | +53.9% |
| G15.Q50 | daily, 3-day confirmation | drift | storm | +26.8% | +43.5% | +105.8% | +40.0% | +62.2% |  | +55.7% |
| G15.Q50 | daily, 3-day confirmation | monthly EW | storm | +27.3% | +44.2% | +99.8% | +40.3% | +57.2% |  | +53.7% |
| G15.Q50 | daily, 5-day confirmation | drift | storm | +29.4% | +38.5% | +98.3% | +38.4% | +41.3% |  | +49.2% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm | +29.9% | +39.4% | +93.0% | +39.3% | +35.0% |  | +47.3% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.9% | +20.7% | +68.9% | +35.5% | +22.4% |  | +35.3% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.9% | +4.2% | +47.2% | +31.6% | +10.3% |  | +24.2% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | trend half | +29.9% | +24.6% | +81.4% | +42.0% | +25.9% |  | +40.7% |
| G15.Q50 | daily, 5-day confirmation | monthly EW | none | +30.5% | +48.0% | +121.4% | +56.9% | +42.4% |  | +59.8% |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.3% | +28.2% | +89.2% | +33.3% | +77.8% |  | +52.1% |
| G15.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.3% | +29.6% | +84.0% | +33.8% | +74.3% |  | +50.8% |
| G15.Q50 | month-end | drift | storm | +46.0% | +42.6% | +112.5% | +40.0% | +54.3% |  | +59.1% |
| G15.Q50 | month-end | monthly EW | storm | +46.3% | +43.0% | +106.7% | +41.8% | +51.4% |  | +57.9% |
| G15.Q50 | month-end | monthly EW | storm + trend half | +42.6% | +25.6% | +78.6% | +37.5% | +36.2% |  | +44.1% |
| G15.Q50 | month-end | monthly EW | storm + trend out | +39.0% | +10.0% | +53.6% | +33.3% | +21.7% |  | +31.5% |
| G15.Q50 | month-end | monthly EW | trend half | +47.5% | +28.5% | +88.5% | +48.1% | +40.2% |  | +50.6% |
| G15.Q50 | month-end | monthly EW | none | +55.1% | +49.5% | +129.2% | +58.9% | +60.1% |  | +70.6% |
| G10.Q50 | daily | drift | storm | +37.9% | +62.0% | +92.8% | +42.6% | +90.6% |  | +65.2% |
| G10.Q50 | daily | monthly EW | storm | +38.4% | +62.7% | +86.7% | +43.7% | +84.2% |  | +63.2% |
| G10.Q50 | daily, 3-day confirmation | drift | storm | +41.5% | +45.2% | +97.8% | +50.2% | +72.1% |  | +61.3% |
| G10.Q50 | daily, 3-day confirmation | monthly EW | storm | +42.4% | +45.3% | +91.4% | +48.8% | +64.8% |  | +58.5% |
| G10.Q50 | daily, 5-day confirmation | drift | storm | +43.1% | +40.7% | +92.3% | +48.2% | +65.6% |  | +58.0% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm | +44.0% | +41.2% | +86.5% | +47.7% | +56.1% |  | +55.1% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.4% | +22.2% | +67.7% | +42.0% | +38.7% |  | +42.2% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +36.8% | +5.4% | +50.1% | +36.4% | +22.6% |  | +30.3% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | trend half | +41.4% | +26.4% | +84.0% | +41.4% | +43.1% |  | +47.3% |
| G10.Q50 | daily, 5-day confirmation | monthly EW | none | +44.6% | +50.6% | +123.6% | +60.8% | +65.6% |  | +69.0% |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.1% | +38.9% | +111.3% | +34.4% | +63.3% |  | +56.6% |
| G10.Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.7% | +40.7% | +105.9% | +34.1% | +58.9% |  | +55.0% |
| G10.Q50 | month-end | drift | storm | +45.8% | +50.1% | +111.2% | +54.4% | +80.0% |  | +68.3% |
| G10.Q50 | month-end | monthly EW | storm | +46.1% | +51.5% | +102.2% | +54.2% | +75.2% |  | +65.8% |
| G10.Q50 | month-end | monthly EW | storm + trend half | +42.8% | +31.0% | +74.9% | +48.3% | +56.1% |  | +50.6% |
| G10.Q50 | month-end | monthly EW | storm + trend out | +39.6% | +12.8% | +50.7% | +42.4% | +37.9% |  | +36.7% |
| G10.Q50 | month-end | monthly EW | trend half | +45.7% | +34.6% | +84.4% | +56.2% | +61.1% |  | +56.4% |
| G10.Q50 | month-end | monthly EW | none | +52.0% | +59.7% | +123.7% | +68.7% | +86.3% |  | +78.1% |
| G20.Q33 | daily | drift | storm | +27.1% | +49.5% | +68.3% | +22.6% | +85.5% |  | +50.6% |
| G20.Q33 | daily | monthly EW | storm | +27.4% | +50.6% | +65.0% | +23.0% | +83.2% |  | +49.8% |
| G20.Q33 | daily, 3-day confirmation | drift | storm | +25.9% | +53.1% | +70.1% | +25.4% | +66.0% |  | +48.1% |
| G20.Q33 | daily, 3-day confirmation | monthly EW | storm | +26.2% | +54.5% | +65.9% | +26.2% | +63.5% |  | +47.2% |
| G20.Q33 | daily, 5-day confirmation | drift | storm | +18.9% | +48.0% | +65.1% | +22.3% | +50.7% |  | +41.0% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm | +19.1% | +48.9% | +57.3% | +23.6% | +45.7% |  | +38.9% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm + trend half | +17.7% | +29.8% | +41.2% | +19.8% | +28.9% |  | +27.5% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.2% | +12.8% | +26.0% | +16.0% | +13.5% |  | +16.9% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | trend half | +17.7% | +33.8% | +51.3% | +20.8% | +32.4% |  | +31.2% |
| G20.Q33 | daily, 5-day confirmation | monthly EW | none | +19.1% | +57.8% | +79.7% | +37.4% | +53.4% |  | +49.5% |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.0% | +38.5% | +74.8% | +15.6% | +98.0% |  | +51.2% |
| G20.Q33 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.2% | +39.6% | +68.2% | +16.4% | +96.9% |  | +50.1% |
| G20.Q33 | month-end | drift | storm | +40.5% | +48.7% | +69.2% | +22.1% | +73.4% |  | +50.8% |
| G20.Q33 | month-end | monthly EW | storm | +40.9% | +48.8% | +65.1% | +23.5% | +71.0% |  | +49.9% |
| G20.Q33 | month-end | monthly EW | storm + trend half | +38.7% | +30.6% | +47.4% | +20.3% | +50.2% |  | +37.4% |
| G20.Q33 | month-end | monthly EW | storm + trend out | +36.6% | +14.2% | +31.1% | +17.0% | +31.3% |  | +26.0% |
| G20.Q33 | month-end | monthly EW | trend half | +38.7% | +33.6% | +56.3% | +30.4% | +54.2% |  | +42.7% |
| G20.Q33 | month-end | monthly EW | none | +40.9% | +55.6% | +84.9% | +40.2% | +79.8% |  | +60.3% |
| G20+Q50 | daily | drift | storm | +22.1% | +57.5% | +68.1% | +31.2% | +80.2% |  | +51.8% |
| G20+Q50 | daily | monthly EW | storm | +22.4% | +57.6% | +66.6% | +32.4% | +76.5% |  | +51.1% |
| G20+Q50 | daily, 3-day confirmation | drift | storm | +23.2% | +50.7% | +83.1% | +33.9% | +75.9% |  | +53.3% |
| G20+Q50 | daily, 3-day confirmation | monthly EW | storm | +23.5% | +50.2% | +79.9% | +34.2% | +71.9% |  | +52.0% |
| G20+Q50 | daily, 5-day confirmation | drift | storm | +24.1% | +51.5% | +80.0% | +32.4% | +65.3% |  | +50.7% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm | +24.3% | +51.0% | +78.0% | +33.2% | +60.5% |  | +49.4% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.4% | +32.1% | +62.7% | +29.6% | +44.0% |  | +38.4% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.4% | +15.3% | +48.1% | +26.0% | +28.6% |  | +28.1% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | trend half | +24.3% | +35.6% | +75.2% | +36.5% | +48.1% |  | +44.0% |
| G20+Q50 | daily, 5-day confirmation | monthly EW | none | +24.9% | +58.8% | +105.5% | +50.8% | +69.2% |  | +61.8% |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +28.5% | +35.0% | +73.4% | +25.2% | +99.6% |  | +52.3% |
| G20+Q50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.6% | +35.8% | +69.2% | +25.8% | +97.2% |  | +51.3% |
| G20+Q50 | month-end | drift | storm | +40.3% | +51.5% | +86.2% | +32.3% | +70.5% |  | +56.2% |
| G20+Q50 | month-end | monthly EW | storm | +40.7% | +50.8% | +84.1% | +33.3% | +64.8% |  | +54.7% |
| G20+Q50 | month-end | monthly EW | storm + trend half | +37.8% | +32.1% | +64.1% | +29.4% | +45.4% |  | +41.8% |
| G20+Q50 | month-end | monthly EW | storm + trend out | +34.9% | +15.4% | +45.8% | +25.5% | +27.6% |  | +29.9% |
| G20+Q50 | month-end | monthly EW | trend half | +42.5% | +35.1% | +74.0% | +40.9% | +50.3% |  | +48.6% |
| G20+Q50 | month-end | monthly EW | none | +49.1% | +57.3% | +106.1% | +51.0% | +75.5% |  | +67.8% |
| Q30.G33 | daily | drift | storm | +27.5% | +55.4% | +61.5% | +32.5% | +79.6% |  | +51.3% |
| Q30.G33 | daily | monthly EW | storm | +27.8% | +56.0% | +59.2% | +33.6% | +76.1% |  | +50.5% |
| Q30.G33 | daily, 3-day confirmation | drift | storm | +25.9% | +56.7% | +61.8% | +28.9% | +79.8% |  | +50.6% |
| Q30.G33 | daily, 3-day confirmation | monthly EW | storm | +26.2% | +57.2% | +58.1% | +30.4% | +75.9% |  | +49.6% |
| Q30.G33 | daily, 5-day confirmation | drift | storm | +22.5% | +51.4% | +59.0% | +36.4% | +67.6% |  | +47.4% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm | +22.5% | +51.5% | +53.7% | +37.8% | +61.4% |  | +45.4% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.8% | +33.2% | +38.4% | +33.2% | +46.1% |  | +34.6% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +16.8% | +24.1% | +28.7% | +31.7% |  | +24.5% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | trend half | +22.7% | +37.2% | +47.8% | +40.1% | +50.0% |  | +39.6% |
| Q30.G33 | daily, 5-day confirmation | monthly EW | none | +23.0% | +60.2% | +74.6% | +55.6% | +69.8% |  | +56.7% |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.4% | +44.5% | +66.6% | +32.9% | +105.3% |  | +55.7% |
| Q30.G33 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.5% | +44.8% | +65.3% | +33.9% | +102.2% |  | +55.1% |
| Q30.G33 | month-end | drift | storm | +35.0% | +50.7% | +63.8% | +33.4% | +76.1% |  | +51.8% |
| Q30.G33 | month-end | monthly EW | storm | +35.1% | +50.5% | +63.4% | +34.1% | +70.3% |  | +50.7% |
| Q30.G33 | month-end | monthly EW | storm + trend half | +32.8% | +32.5% | +46.8% | +30.2% | +51.2% |  | +38.7% |
| Q30.G33 | month-end | monthly EW | storm + trend out | +30.6% | +16.3% | +31.4% | +26.3% | +33.5% |  | +27.6% |
| Q30.G33 | month-end | monthly EW | trend half | +34.1% | +35.5% | +58.3% | +42.3% | +56.4% |  | +45.3% |
| Q30.G33 | month-end | monthly EW | none | +37.7% | +57.2% | +88.9% | +53.9% | +81.8% |  | +63.9% |
| G20 | daily | drift | storm | +14.5% | +56.0% | +83.2% | +33.3% | +75.9% |  | +52.6% |
| G20 | daily | monthly EW | storm | +14.3% | +55.8% | +82.6% | +31.0% | +73.4% |  | +51.4% |
| G20 | daily, 3-day confirmation | drift | storm | +16.2% | +48.6% | +90.1% | +33.3% | +72.7% |  | +52.2% |
| G20 | daily, 3-day confirmation | monthly EW | storm | +16.0% | +47.4% | +86.7% | +31.2% | +69.8% |  | +50.2% |
| G20 | daily, 5-day confirmation | drift | storm | +16.8% | +48.6% | +94.4% | +33.2% | +64.6% |  | +51.5% |
| G20 | daily, 5-day confirmation | monthly EW | storm | +16.6% | +46.7% | +91.1% | +32.9% | +60.9% |  | +49.6% |
| G20 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.4% | +31.6% | +72.3% | +28.6% | +45.4% |  | +38.7% |
| G20 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.3% | +17.7% | +54.8% | +24.4% | +30.7% |  | +28.4% |
| G20 | daily, 5-day confirmation | monthly EW | trend half | +3.4% | +34.7% | +83.1% | +32.1% | +49.2% |  | +40.5% |
| G20 | daily, 5-day confirmation | monthly EW | none | -8.4% | +53.4% | +115.0% | +42.1% | +68.9% |  | +54.2% |
| G20 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.0% | +50.7% | +91.7% | +28.6% | +82.3% |  | +54.5% |
| G20 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.5% | +49.0% | +89.0% | +27.3% | +79.8% |  | +52.7% |
| G20 | month-end | drift | storm | +21.1% | +51.3% | +93.8% | +32.7% | +64.5% |  | +52.7% |
| G20 | month-end | monthly EW | storm | +21.0% | +50.1% | +90.9% | +31.7% | +59.9% |  | +50.7% |
| G20 | month-end | monthly EW | storm + trend half | +20.0% | +33.7% | +71.5% | +27.0% | +42.5% |  | +38.9% |
| G20 | month-end | monthly EW | storm + trend out | +19.0% | +18.7% | +53.6% | +22.4% | +26.2% |  | +28.0% |
| G20 | month-end | monthly EW | trend half | +11.2% | +36.3% | +84.2% | +34.5% | +47.0% |  | +42.6% |
| G20 | month-end | monthly EW | none | +1.5% | +55.8% | +119.1% | +43.2% | +69.7% |  | +57.9% |
| G20.Q50.G50 | daily | drift | storm | +37.6% | +64.0% | +94.2% | +40.6% | +112.4% |  | +69.8% |
| G20.Q50.G50 | daily | monthly EW | storm | +38.1% | +64.6% | +88.4% | +41.5% | +107.7% |  | +68.1% |
| G20.Q50.G50 | daily, 3-day confirmation | drift | storm | +34.1% | +53.4% | +100.9% | +47.7% | +111.5% |  | +69.5% |
| G20.Q50.G50 | daily, 3-day confirmation | monthly EW | storm | +34.6% | +54.3% | +94.3% | +46.5% | +107.0% |  | +67.3% |
| G20.Q50.G50 | daily, 5-day confirmation | drift | storm | +32.9% | +46.6% | +96.6% | +46.3% | +90.5% |  | +62.6% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm | +33.3% | +47.9% | +90.7% | +45.9% | +84.5% |  | +60.5% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.7% | +27.3% | +67.0% | +40.3% | +64.4% |  | +45.9% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.1% | +9.1% | +45.5% | +34.7% | +45.4% |  | +32.6% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | trend half | +31.6% | +31.3% | +77.9% | +39.7% | +69.6% |  | +50.0% |
| G20.Q50.G50 | daily, 5-day confirmation | monthly EW | none | +33.9% | +57.1% | +115.7% | +58.8% | +95.7% |  | +72.2% |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.5% | +36.5% | +105.6% | +37.0% | +83.6% |  | +59.6% |
| G20.Q50.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.9% | +38.1% | +100.4% | +36.8% | +79.8% |  | +58.2% |
| G20.Q50.G50 | month-end | drift | storm | +49.3% | +54.1% | +107.4% | +59.2% | +95.7% |  | +73.2% |
| G20.Q50.G50 | month-end | monthly EW | storm | +49.7% | +55.0% | +100.1% | +59.2% | +92.2% |  | +71.3% |
| G20.Q50.G50 | month-end | monthly EW | storm + trend half | +46.8% | +33.7% | +71.6% | +52.4% | +71.7% |  | +55.3% |
| G20.Q50.G50 | month-end | monthly EW | storm + trend out | +44.0% | +14.9% | +46.5% | +45.7% | +52.2% |  | +40.7% |
| G20.Q50.G50 | month-end | monthly EW | trend half | +46.8% | +37.7% | +80.7% | +60.5% | +77.3% |  | +60.6% |
| G20.Q50.G50 | month-end | monthly EW | none | +49.7% | +63.9% | +121.0% | +74.1% | +104.4% |  | +82.6% |
| G25.Q50.G50 | daily | drift | storm | +36.9% | +52.3% | +87.1% | +41.2% | +78.5% |  | +59.2% |
| G25.Q50.G50 | daily | monthly EW | storm | +37.6% | +52.9% | +81.2% | +43.4% | +75.3% |  | +58.1% |
| G25.Q50.G50 | daily, 3-day confirmation | drift | storm | +37.3% | +49.5% | +98.2% | +48.3% | +79.5% |  | +62.6% |
| G25.Q50.G50 | daily, 3-day confirmation | monthly EW | storm | +38.0% | +50.4% | +91.1% | +47.6% | +76.3% |  | +60.7% |
| G25.Q50.G50 | daily, 5-day confirmation | drift | storm | +41.0% | +42.4% | +94.2% | +46.0% | +66.1% |  | +58.0% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm | +42.0% | +43.8% | +87.4% | +46.1% | +59.9% |  | +55.8% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +39.0% | +23.8% | +64.0% | +40.4% | +43.9% |  | +42.2% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +36.1% | +6.2% | +42.9% | +34.8% | +28.5% |  | +29.7% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | trend half | +40.0% | +27.7% | +75.2% | +41.6% | +48.4% |  | +46.6% |
| G25.Q50.G50 | daily, 5-day confirmation | monthly EW | none | +42.6% | +52.7% | +112.8% | +59.3% | +69.6% |  | +67.4% |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.8% | +33.2% | +99.6% | +37.1% | +66.9% |  | +54.9% |
| G25.Q50.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.5% | +34.5% | +94.8% | +37.6% | +63.9% |  | +53.9% |
| G25.Q50.G50 | month-end | drift | storm | +48.3% | +50.7% | +104.9% | +53.8% | +68.6% |  | +65.3% |
| G25.Q50.G50 | month-end | monthly EW | storm | +48.8% | +51.7% | +98.2% | +56.0% | +64.7% |  | +63.9% |
| G25.Q50.G50 | month-end | monthly EW | storm + trend half | +45.0% | +30.9% | +69.9% | +48.9% | +48.2% |  | +48.6% |
| G25.Q50.G50 | month-end | monthly EW | storm + trend out | +41.3% | +12.5% | +45.0% | +41.9% | +32.4% |  | +34.6% |
| G25.Q50.G50 | month-end | monthly EW | trend half | +47.9% | +34.6% | +79.0% | +57.4% | +53.0% |  | +54.4% |
| G25.Q50.G50 | month-end | monthly EW | none | +54.8% | +60.2% | +119.0% | +71.3% | +75.2% |  | +76.1% |
| G20.Q50.B50 | daily | drift | storm | +37.0% | +60.6% | +92.6% | +34.0% | +75.4% |  | +59.9% |
| G20.Q50.B50 | daily | monthly EW | storm | +37.3% | +61.5% | +86.7% | +36.1% | +68.6% |  | +58.0% |
| G20.Q50.B50 | daily, 3-day confirmation | drift | storm | +38.4% | +64.2% | +102.6% | +48.2% | +63.3% |  | +63.4% |
| G20.Q50.B50 | daily, 3-day confirmation | monthly EW | storm | +38.9% | +65.2% | +96.4% | +46.8% | +54.9% |  | +60.5% |
| G20.Q50.B50 | daily, 5-day confirmation | drift | storm | +35.9% | +46.5% | +94.6% | +48.2% | +48.5% |  | +54.7% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm | +36.3% | +47.8% | +87.9% | +47.6% | +37.9% |  | +51.5% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.7% | +26.6% | +67.2% | +41.4% | +22.8% |  | +38.1% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | storm + trend out | +29.1% | +8.0% | +48.0% | +35.2% | +8.7% |  | +25.8% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | trend half | +33.7% | +30.9% | +82.8% | +40.8% | +26.3% |  | +42.9% |
| G20.Q50.B50 | daily, 5-day confirmation | monthly EW | none | +36.9% | +57.7% | +123.5% | +62.2% | +45.5% |  | +65.2% |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.4% | +54.2% | +92.1% | +36.1% | +87.8% |  | +61.1% |
| G20.Q50.B50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.8% | +55.7% | +85.3% | +36.0% | +80.9% |  | +58.7% |
| G20.Q50.B50 | month-end | drift | storm | +51.6% | +48.5% | +101.8% | +47.1% | +65.0% |  | +62.8% |
| G20.Q50.B50 | month-end | monthly EW | storm | +51.9% | +48.9% | +94.2% | +48.0% | +61.8% |  | +61.0% |
| G20.Q50.B50 | month-end | monthly EW | storm + trend half | +49.8% | +28.1% | +68.8% | +43.3% | +43.1% |  | +46.6% |
| G20.Q50.B50 | month-end | monthly EW | storm + trend out | +47.8% | +9.8% | +46.0% | +38.7% | +25.9% |  | +33.6% |
| G20.Q50.B50 | month-end | monthly EW | trend half | +49.8% | +31.8% | +78.5% | +51.1% | +47.3% |  | +51.7% |
| G20.Q50.B50 | month-end | monthly EW | none | +51.9% | +57.2% | +116.2% | +60.8% | +70.8% |  | +71.4% |
| G10.Q75 | daily | drift | storm | +36.3% | +41.1% | +116.5% | +41.8% | +72.1% |  | +61.5% |
| G10.Q75 | daily | monthly EW | storm | +37.0% | +42.8% | +113.2% | +43.5% | +68.3% |  | +60.9% |
| G10.Q75 | daily, 3-day confirmation | drift | storm | +34.0% | +42.7% | +128.4% | +46.8% | +63.1% |  | +63.0% |
| G10.Q75 | daily, 3-day confirmation | monthly EW | storm | +34.3% | +43.8% | +121.0% | +46.4% | +57.6% |  | +60.6% |
| G10.Q75 | daily, 5-day confirmation | drift | storm | +36.6% | +44.9% | +130.3% | +41.5% | +66.3% |  | +63.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm | +37.0% | +45.8% | +123.1% | +41.9% | +61.4% |  | +61.9% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.2% | +29.3% | +96.1% | +37.4% | +43.6% |  | +48.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +31.3% | +14.2% | +71.6% | +32.9% | +26.8% |  | +35.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | trend half | +35.1% | +33.1% | +108.9% | +35.5% | +48.2% |  | +52.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | none | +37.6% | +54.0% | +152.3% | +50.1% | +71.5% |  | +73.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +36.3% | +18.6% | +75.2% | +33.6% | +33.4% |  | +39.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +39.4% | +25.7% | +94.8% | +41.5% | +29.7% |  | +46.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +39.7% | +18.6% | +66.8% | +30.5% | +33.4% |  | +37.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +37.0% | +20.1% | +89.3% | +33.2% | +20.2% |  | +40.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +83.1% | +77.9% | +195.0% | +51.8% | +114.6% |  | +104.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +71.8% | +54.7% | +143.1% | +33.6% | +78.2% |  | +76.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +65.6% | +56.4% | +132.7% | +38.5% | +62.1% |  | +71.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +37.0% | +39.7% | +107.0% | +41.9% | +57.5% |  | +56.6% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +37.0% | +42.3% | +126.1% | +41.9% | +63.6% |  | +62.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +37.0% | +51.9% | +151.3% | +41.9% | +101.8% |  | +76.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +37.0% | +45.1% | +146.5% | +41.9% | +69.7% |  | +68.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +37.0% | +54.8% | +173.0% | +41.9% | +108.9% |  | +83.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +37.0% | +55.6% | +155.2% | +41.9% | +113.3% |  | +80.6% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +37.0% | +63.4% | +125.6% | +41.9% | +52.2% |  | +64.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +37.0% | +87.0% | +149.3% | +41.9% | +78.9% |  | +78.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +37.0% | +90.7% | +166.3% | +41.9% | +78.7% |  | +83.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +37.0% | +90.8% | +153.3% | +41.9% | +89.7% |  | +82.5% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +51.9% | +45.8% | +123.1% | +48.7% | +61.4% |  | +66.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +51.9% | +77.9% | +195.0% | +48.7% | +114.6% |  | +97.6% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +37.0% | +77.9% | +195.0% | +41.9% | +114.6% |  | +93.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +83.1% | +45.8% | +123.1% | +51.8% | +61.4% |  | +73.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +83.1% | +45.8% | +123.1% | +90.6% | +61.4% |  | +80.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +29.9% | +45.8% | +123.1% | +41.3% | +61.4% |  | +60.3% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +83.1% | +45.8% | +123.1% | +51.8% | +61.4% |  | +73.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +83.1% | +45.8% | +123.1% | +86.8% | +61.4% |  | +80.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +81.4% | +45.8% | +123.1% | +61.1% | +61.4% |  | +74.6% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +81.4% | +77.9% | +195.0% | +61.1% | +114.6% |  | +106.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +81.4% | +77.9% | +195.0% | +102.3% | +114.6% |  | +114.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +28.7% | +77.9% | +195.0% | +46.1% | +114.6% |  | +92.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +81.4% | +77.9% | +195.0% | +61.1% | +114.6% |  | +106.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +81.4% | +77.9% | +195.0% | +98.3% | +114.6% |  | +113.4% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.4% | +40.3% | +124.7% | +37.3% | +55.0% |  | +58.5% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.8% | +41.4% | +120.3% | +37.5% | +50.3% |  | +57.1% |
| G10.Q75 | month-end | drift | storm | +37.2% | +46.3% | +129.3% | +47.5% | +74.0% |  | +66.8% |
| G10.Q75 | month-end | monthly EW | storm | +37.3% | +46.8% | +120.5% | +48.7% | +70.1% |  | +64.7% |
| G10.Q75 | month-end | monthly EW | storm + trend half | +34.7% | +29.2% | +91.9% | +42.9% | +49.2% |  | +49.6% |
| G10.Q75 | month-end | monthly EW | storm + trend out | +32.0% | +13.3% | +66.4% | +37.2% | +29.7% |  | +35.7% |
| G10.Q75 | month-end | monthly EW | trend half | +38.6% | +32.5% | +104.7% | +48.5% | +54.6% |  | +55.8% |
| G10.Q75 | month-end | monthly EW | none | +45.2% | +54.2% | +149.6% | +59.8% | +82.0% |  | +78.1% |
| G10.Q67 | daily | drift | storm | +33.9% | +51.8% | +110.1% | +41.8% | +87.9% |  | +65.1% |
| G10.Q67 | daily | monthly EW | storm | +34.3% | +53.4% | +104.9% | +43.4% | +83.5% |  | +63.9% |
| G10.Q67 | daily, 3-day confirmation | drift | storm | +35.7% | +44.9% | +115.9% | +45.1% | +72.3% |  | +62.8% |
| G10.Q67 | daily, 3-day confirmation | monthly EW | storm | +36.2% | +45.6% | +109.1% | +44.7% | +67.5% |  | +60.6% |
| G10.Q67 | daily, 5-day confirmation | drift | storm | +38.7% | +44.9% | +116.7% | +40.5% | +70.8% |  | +62.3% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm | +39.3% | +46.1% | +110.2% | +40.5% | +66.1% |  | +60.4% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.4% | +28.3% | +83.5% | +35.3% | +47.9% |  | +46.3% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | storm + trend out | +33.5% | +12.2% | +59.5% | +30.1% | +30.7% |  | +33.2% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | trend half | +37.3% | +32.4% | +95.5% | +33.5% | +52.5% |  | +50.3% |
| G10.Q67 | daily, 5-day confirmation | monthly EW | none | +39.9% | +55.1% | +137.7% | +48.7% | +76.2% |  | +71.5% |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.4% | +36.6% | +112.7% | +35.2% | +70.9% |  | +58.8% |
| G10.Q67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.9% | +37.5% | +108.6% | +35.5% | +66.8% |  | +57.5% |
| G10.Q67 | month-end | drift | storm | +44.5% | +48.6% | +113.9% | +48.8% | +85.1% |  | +68.2% |
| G10.Q67 | month-end | monthly EW | storm | +44.4% | +48.2% | +105.9% | +49.7% | +80.9% |  | +65.8% |
| G10.Q67 | month-end | monthly EW | storm + trend half | +40.7% | +28.4% | +78.7% | +44.0% | +58.5% |  | +50.1% |
| G10.Q67 | month-end | monthly EW | storm + trend out | +37.1% | +10.7% | +54.5% | +38.4% | +37.8% |  | +35.7% |
| G10.Q67 | month-end | monthly EW | trend half | +43.6% | +32.0% | +88.9% | +49.7% | +63.9% |  | +55.6% |
| G10.Q67 | month-end | monthly EW | none | +50.2% | +56.3% | +129.0% | +60.8% | +92.9% |  | +77.8% |
| G15.Q75 | daily | drift | storm | +25.1% | +48.0% | +104.7% | +33.5% | +66.4% |  | +55.5% |
| G15.Q75 | daily | monthly EW | storm | +25.5% | +49.1% | +102.3% | +34.3% | +63.1% |  | +54.9% |
| G15.Q75 | daily, 3-day confirmation | drift | storm | +24.6% | +38.9% | +121.3% | +35.2% | +69.2% |  | +57.8% |
| G15.Q75 | daily, 3-day confirmation | monthly EW | storm | +25.0% | +39.9% | +114.0% | +35.2% | +64.0% |  | +55.6% |
| G15.Q75 | daily, 5-day confirmation | drift | storm | +26.4% | +36.5% | +123.1% | +32.2% | +63.0% |  | +56.2% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm | +26.5% | +37.7% | +115.9% | +33.6% | +56.2% |  | +54.0% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.6% | +21.6% | +88.5% | +30.8% | +40.8% |  | +41.5% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.6% | +6.9% | +64.0% | +28.0% | +25.9% |  | +29.9% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | trend half | +26.5% | +25.4% | +100.4% | +36.8% | +45.0% |  | +46.8% |
| G15.Q75 | daily, 5-day confirmation | monthly EW | none | +27.1% | +46.2% | +142.9% | +47.0% | +65.3% |  | +65.7% |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.0% | +39.1% | +108.9% | +31.9% | +82.7% |  | +58.5% |
| G15.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.3% | +39.8% | +105.2% | +32.7% | +77.8% |  | +57.1% |
| G15.Q75 | month-end | drift | storm | +27.0% | +45.4% | +115.8% | +32.2% | +60.1% |  | +56.1% |
| G15.Q75 | month-end | monthly EW | storm | +27.1% | +46.1% | +110.1% | +32.7% | +52.6% |  | +53.7% |
| G15.Q75 | month-end | monthly EW | storm + trend half | +26.1% | +28.4% | +83.3% | +28.4% | +35.8% |  | +40.4% |
| G15.Q75 | month-end | monthly EW | storm + trend out | +25.0% | +12.5% | +59.2% | +24.1% | +19.9% |  | +28.2% |
| G15.Q75 | month-end | monthly EW | trend half | +28.9% | +31.3% | +95.2% | +36.4% | +40.2% |  | +46.4% |
| G15.Q75 | month-end | monthly EW | none | +32.3% | +52.4% | +137.2% | +46.0% | +62.2% |  | +66.0% |
| G15.Q67 | daily | drift | storm | +23.8% | +47.4% | +98.0% | +32.7% | +78.8% |  | +56.1% |
| G15.Q67 | daily | monthly EW | storm | +24.1% | +48.5% | +94.2% | +34.4% | +72.7% |  | +54.8% |
| G15.Q67 | daily, 3-day confirmation | drift | storm | +24.7% | +38.6% | +106.0% | +34.1% | +74.8% |  | +55.7% |
| G15.Q67 | daily, 3-day confirmation | monthly EW | storm | +25.0% | +39.5% | +99.6% | +34.6% | +68.2% |  | +53.4% |
| G15.Q67 | daily, 5-day confirmation | drift | storm | +27.3% | +37.2% | +106.5% | +30.0% | +65.6% |  | +53.3% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm | +27.5% | +38.4% | +100.6% | +30.9% | +57.9% |  | +51.0% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.6% | +22.2% | +75.8% | +27.5% | +44.1% |  | +39.2% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.6% | +7.5% | +53.4% | +24.1% | +30.6% |  | +28.2% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | trend half | +27.5% | +26.1% | +87.7% | +33.1% | +48.4% |  | +44.6% |
| G15.Q67 | daily, 5-day confirmation | monthly EW | none | +28.1% | +47.0% | +127.8% | +45.5% | +67.0% |  | +63.1% |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.0% | +37.9% | +95.1% | +30.6% | +88.8% |  | +56.5% |
| G15.Q67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.0% | +38.4% | +91.6% | +31.6% | +82.2% |  | +54.8% |
| G15.Q67 | month-end | drift | storm | +41.8% | +44.3% | +111.0% | +36.6% | +68.3% |  | +60.4% |
| G15.Q67 | month-end | monthly EW | storm | +42.2% | +44.5% | +106.1% | +38.3% | +60.5% |  | +58.3% |
| G15.Q67 | month-end | monthly EW | storm + trend half | +39.3% | +27.1% | +78.6% | +33.7% | +42.6% |  | +44.3% |
| G15.Q67 | month-end | monthly EW | storm + trend out | +36.4% | +11.4% | +54.2% | +29.2% | +26.0% |  | +31.4% |
| G15.Q67 | month-end | monthly EW | trend half | +44.9% | +30.0% | +89.1% | +42.1% | +47.3% |  | +50.7% |
| G15.Q67 | month-end | monthly EW | none | +53.1% | +50.8% | +129.9% | +52.2% | +70.6% |  | +71.3% |
| G20.Q75.G50 | daily | drift | storm | +32.0% | +56.0% | +111.8% | +38.6% | +71.5% |  | +62.0% |
| G20.Q75.G50 | daily | monthly EW | storm | +32.8% | +58.4% | +108.3% | +40.5% | +67.9% |  | +61.6% |
| G20.Q75.G50 | daily, 3-day confirmation | drift | storm | +36.0% | +52.5% | +110.4% | +40.0% | +66.1% |  | +61.0% |
| G20.Q75.G50 | daily, 3-day confirmation | monthly EW | storm | +36.6% | +53.9% | +104.4% | +39.6% | +61.6% |  | +59.2% |
| G20.Q75.G50 | daily, 5-day confirmation | drift | storm | +38.1% | +54.5% | +114.5% | +38.0% | +70.6% |  | +63.1% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm | +38.7% | +55.9% | +108.1% | +38.7% | +66.3% |  | +61.5% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.8% | +37.0% | +81.7% | +33.5% | +47.6% |  | +47.1% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +32.9% | +19.8% | +57.9% | +28.3% | +30.1% |  | +33.8% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | trend half | +36.7% | +41.3% | +92.9% | +31.7% | +52.4% |  | +51.0% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | none | +39.3% | +65.6% | +133.8% | +46.7% | +76.7% |  | +72.4% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +37.9% | +25.5% | +62.6% | +32.5% | +37.7% |  | +39.2% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +41.1% | +33.0% | +80.4% | +39.1% | +34.1% |  | +45.5% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +41.4% | +25.5% | +56.0% | +29.4% | +37.7% |  | +38.0% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +38.7% | +28.9% | +78.5% | +29.9% | +22.4% |  | +39.7% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +87.6% | +93.0% | +177.1% | +44.4% | +121.1% |  | +104.6% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +74.7% | +66.5% | +125.3% | +31.3% | +83.6% |  | +76.3% |
| G20.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.3% | +68.4% | +115.9% | +34.7% | +66.9% |  | +70.8% |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.4% | +45.0% | +124.4% | +34.1% | +52.1% |  | +58.6% |
| G20.Q75.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.0% | +46.3% | +119.9% | +34.6% | +47.4% |  | +57.2% |
| G20.Q75.G50 | month-end | drift | storm | +29.7% | +57.1% | +120.1% | +45.7% | +71.2% |  | +64.7% |
| G20.Q75.G50 | month-end | monthly EW | storm | +29.6% | +58.3% | +110.9% | +47.5% | +67.1% |  | +62.7% |
| G20.Q75.G50 | month-end | monthly EW | storm + trend half | +28.4% | +37.0% | +83.5% | +41.3% | +47.0% |  | +47.5% |
| G20.Q75.G50 | month-end | monthly EW | storm + trend out | +27.2% | +18.1% | +59.0% | +35.2% | +28.3% |  | +33.5% |
| G20.Q75.G50 | month-end | monthly EW | trend half | +32.2% | +40.9% | +95.1% | +46.8% | +52.3% |  | +53.5% |
| G20.Q75.G50 | month-end | monthly EW | none | +37.0% | +66.9% | +137.5% | +58.5% | +78.8% |  | +75.7% |
| G15.Q75.G67 | daily | drift | storm | +32.1% | +51.7% | +115.5% | +43.8% | +72.0% |  | +63.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +32.9% | +53.5% | +112.3% | +44.7% | +68.2% |  | +62.3% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +36.1% | +52.6% | +127.2% | +46.0% | +63.1% |  | +65.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +36.6% | +53.9% | +120.0% | +45.4% | +57.6% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +38.1% | +54.5% | +129.8% | +42.4% | +66.4% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +38.7% | +55.9% | +122.0% | +42.9% | +61.4% |  | +64.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.8% | +37.0% | +94.3% | +38.3% | +43.6% |  | +49.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +32.9% | +19.8% | +69.3% | +33.7% | +26.8% |  | +36.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.7% | +41.3% | +106.3% | +36.4% | +48.2% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +39.3% | +65.6% | +149.4% | +51.2% | +71.5% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +37.9% | +25.5% | +73.0% | +34.3% | +33.4% |  | +40.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +41.1% | +33.0% | +92.4% | +42.5% | +29.7% |  | +47.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +41.4% | +25.5% | +66.1% | +31.2% | +33.4% |  | +39.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +38.7% | +28.9% | +89.4% | +33.8% | +20.2% |  | +42.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +87.6% | +93.0% | +195.2% | +52.8% | +114.6% |  | +108.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +74.5% | +66.5% | +139.7% | +35.0% | +78.2% |  | +78.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +68.2% | +68.4% | +130.1% | +39.0% | +62.1% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +38.7% | +47.5% | +105.4% | +42.9% | +53.6% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +38.7% | +50.4% | +127.9% | +42.9% | +59.7% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +38.7% | +62.5% | +148.2% | +42.9% | +90.9% |  | +76.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +38.7% | +53.6% | +152.1% | +42.9% | +65.7% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +38.7% | +65.8% | +174.0% | +42.9% | +97.7% |  | +83.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +38.7% | +66.5% | +151.5% | +42.9% | +101.8% |  | +80.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +38.7% | +74.5% | +126.7% | +42.9% | +48.0% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +38.7% | +101.7% | +146.5% | +42.9% | +67.8% |  | +79.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +38.7% | +106.0% | +167.1% | +42.9% | +67.8% |  | +84.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +38.7% | +105.9% | +149.9% | +42.9% | +78.2% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +60.3% | +55.9% | +122.0% | +48.2% | +61.4% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +60.3% | +93.0% | +195.2% | +48.2% | +114.6% |  | +102.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +38.7% | +93.0% | +195.2% | +42.9% | +114.6% |  | +96.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +87.6% | +55.9% | +122.0% | +52.8% | +61.4% |  | +76.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +87.6% | +55.9% | +122.0% | +92.8% | +61.4% |  | +84.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +31.4% | +55.9% | +122.0% | +42.3% | +61.4% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +87.6% | +55.9% | +122.0% | +52.8% | +61.4% |  | +76.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +87.6% | +55.9% | +122.0% | +89.3% | +61.4% |  | +83.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +85.9% | +55.9% | +122.0% | +62.2% | +61.4% |  | +77.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +85.9% | +93.0% | +195.2% | +62.2% | +114.6% |  | +110.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +85.9% | +93.0% | +195.2% | +104.6% | +114.6% |  | +118.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.2% | +93.0% | +195.2% | +47.1% | +114.6% |  | +96.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +85.9% | +93.0% | +195.2% | +62.2% | +114.6% |  | +110.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +85.9% | +93.0% | +195.2% | +100.8% | +114.6% |  | +117.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.4% | +47.4% | +124.7% | +38.5% | +55.1% |  | +60.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.0% | +48.5% | +120.3% | +38.3% | +50.5% |  | +59.1% |
| G15.Q75.G67 | month-end | drift | storm | +29.7% | +51.6% | +121.7% | +46.1% | +73.5% |  | +64.5% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.6% | +52.1% | +112.7% | +47.4% | +69.7% |  | +62.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.4% | +31.6% | +85.7% | +41.2% | +48.9% |  | +47.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +27.2% | +13.4% | +61.5% | +35.2% | +29.4% |  | +33.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +32.2% | +35.3% | +97.7% | +46.8% | +54.3% |  | +53.2% |
| G15.Q75.G67 | month-end | monthly EW | none | +37.0% | +60.4% | +140.0% | +58.4% | +81.6% |  | +75.5% |
| G15.Q75.G50 | daily | drift | storm | +27.7% | +56.2% | +129.2% | +45.2% | +74.6% |  | +66.6% |
| G15.Q75.G50 | daily | monthly EW | storm | +28.2% | +57.7% | +127.7% | +45.8% | +69.2% |  | +65.7% |
| G15.Q75.G50 | daily, 3-day confirmation | drift | storm | +33.7% | +54.7% | +149.5% | +49.1% | +39.4% |  | +65.3% |
| G15.Q75.G50 | daily, 3-day confirmation | monthly EW | storm | +33.9% | +56.1% | +142.4% | +48.0% | +35.3% |  | +63.2% |
| G15.Q75.G50 | daily, 5-day confirmation | drift | storm | +31.8% | +60.1% | +150.0% | +48.2% | +41.0% |  | +66.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm | +31.9% | +61.7% | +142.5% | +48.5% | +35.3% |  | +64.0% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.4% | +41.7% | +111.6% | +43.6% | +20.8% |  | +49.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.8% | +23.6% | +83.8% | +38.8% | +6.9% |  | +36.0% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | trend half | +30.3% | +46.5% | +124.7% | +38.1% | +24.6% |  | +52.9% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | none | +32.5% | +72.4% | +172.5% | +52.8% | +43.5% |  | +74.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +32.1% | +29.5% | +86.5% | +39.7% | +11.4% |  | +39.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +34.9% | +37.3% | +108.7% | +49.1% | +7.4% |  | +47.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +35.4% | +29.5% | +79.0% | +35.0% | +11.4% |  | +38.1% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +31.9% | +27.1% | +105.9% | +42.1% | +6.1% |  | +42.6% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +69.5% | +100.1% | +226.9% | +62.0% | +80.1% |  | +107.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +62.3% | +72.7% | +164.1% | +41.0% | +49.5% |  | +77.9% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +55.9% | +74.5% | +152.1% | +45.9% | +35.8% |  | +72.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +31.9% | +59.5% | +122.6% | +48.5% | +31.2% |  | +58.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +31.9% | +63.2% | +146.8% | +48.5% | +36.1% |  | +65.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +31.9% | +84.3% | +167.5% | +48.5% | +53.6% |  | +77.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +31.9% | +67.3% | +172.9% | +48.5% | +40.5% |  | +72.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +31.9% | +88.7% | +195.2% | +48.5% | +58.4% |  | +84.6% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +31.9% | +87.1% | +174.2% | +48.5% | +63.6% |  | +81.1% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +31.9% | +85.3% | +146.4% | +48.5% | +25.1% |  | +67.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +31.9% | +114.5% | +167.7% | +48.5% | +40.9% |  | +80.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.9% | +119.9% | +189.5% | +48.5% | +39.4% |  | +85.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +31.9% | +118.1% | +174.2% | +48.5% | +51.0% |  | +84.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +55.1% | +61.7% | +142.5% | +55.2% | +35.3% |  | +70.0% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +55.1% | +100.1% | +226.9% | +55.2% | +80.1% |  | +103.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +31.9% | +100.1% | +226.9% | +48.5% | +80.1% |  | +97.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +69.5% | +61.7% | +142.5% | +62.0% | +35.3% |  | +74.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +69.5% | +61.7% | +142.5% | +107.5% | +35.3% |  | +83.3% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +18.2% | +61.7% | +142.5% | +46.0% | +35.3% |  | +60.7% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +69.5% | +61.7% | +142.5% | +62.0% | +35.3% |  | +74.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +69.5% | +61.7% | +142.5% | +102.8% | +35.3% |  | +82.4% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +67.6% | +61.7% | +142.5% | +74.2% | +35.3% |  | +76.2% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +67.6% | +100.1% | +226.9% | +74.2% | +80.1% |  | +109.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +67.6% | +100.1% | +226.9% | +123.1% | +80.1% |  | +119.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +16.9% | +100.1% | +226.9% | +53.7% | +80.1% |  | +95.5% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +67.6% | +100.1% | +226.9% | +74.2% | +80.1% |  | +109.8% |
| G15.Q75.G50 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +67.6% | +100.1% | +226.9% | +118.1% | +80.1% |  | +118.6% |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.2% | +45.6% | +134.6% | +43.0% | +54.4% |  | +62.4% |
| G15.Q75.G50 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +34.0% | +48.3% | +130.0% | +42.8% | +49.4% |  | +60.9% |
| G15.Q75.G50 | month-end | drift | storm | +17.5% | +65.6% | +129.4% | +56.8% | +67.1% |  | +67.3% |
| G15.Q75.G50 | month-end | monthly EW | storm | +16.8% | +67.5% | +118.9% | +58.4% | +61.9% |  | +64.7% |
| G15.Q75.G50 | month-end | monthly EW | storm + trend half | +16.6% | +44.3% | +90.5% | +52.6% | +43.5% |  | +49.5% |
| G15.Q75.G50 | month-end | monthly EW | storm + trend out | +16.3% | +23.9% | +65.1% | +46.9% | +26.0% |  | +35.6% |
| G15.Q75.G50 | month-end | monthly EW | trend half | +18.3% | +48.4% | +102.6% | +59.6% | +48.6% |  | +55.5% |
| G15.Q75.G50 | month-end | monthly EW | none | +20.1% | +76.6% | +146.5% | +68.0% | +73.2% |  | +76.9% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | storm | -7.8% | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm + trend half | -3.9% | -27.0% | -19.7% | -15.1% | -23.8% | -19.5% |
| 20/15/15/10/15/10 | storm + trend out | 0.0% | -28.2% | -17.3% | -15.1% | -19.3% | -18.3% |
| 20/15/15/10/15/10 | trend half | -26.4% | -28.1% | -24.5% | -24.9% | -24.0% | -19.5% |
| 20/15/15/10/15/10 | none | -47.3% | -28.4% | -31.9% | -33.3% | -28.7% | -22.3% |
| 20/15/15/10/15/10 | storm + NDX ladder -10/-15 | -7.8% | -19.9% | -15.6% | -14.2% | -20.1% | -15.2% |
| 20/15/15/10/15/10 | storm + NDX ladder -12/-20 | -7.8% | -22.6% | -17.7% | -15.1% | -23.1% | -20.3% |
| 20/15/15/10/15/10 | NDX ladder -10/-15 alone | -17.6% | -19.9% | -15.6% | -19.9% | -20.1% | -15.2% |
| 20/15/15/10/15/10 | storm + book ladder -15/-20 | -7.8% | -24.4% | -20.3% | -15.1% | -22.8% | -15.2% |
| 20/15/15/10/15/10 | storm, V-shape 2x all | -7.8% | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm, V-shape 2x quality top quintile | -7.8% | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 20/15/15/10/15/10 | storm, V-shape 2x quality top decile | -7.8% | -26.3% | -22.2% | -15.1% | -28.4% | -22.3% |
| 50/50/0/0/0/0 | storm | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + trend half | -2.2% | -26.8% | -20.9% | -24.2% | -26.4% | -25.4% |
| 50/50/0/0/0/0 | storm + trend out | 0.0% | -30.3% | -17.0% | -24.2% | -24.1% | -24.1% |
| 50/50/0/0/0/0 | trend half | -23.6% | -28.6% | -25.9% | -29.4% | -26.6% | -25.4% |
| 50/50/0/0/0/0 | none | -42.3% | -27.7% | -34.8% | -34.4% | -29.2% | -27.9% |
| 50/50/0/0/0/0 | storm + NDX ladder -10/-15 | -4.4% | -19.7% | -16.4% | -23.0% | -22.5% | -20.3% |
| 50/50/0/0/0/0 | storm + NDX ladder -12/-20 | -4.4% | -20.2% | -18.5% | -24.2% | -25.3% | -25.9% |
| 50/50/0/0/0/0 | NDX ladder -10/-15 alone | -13.5% | -19.7% | -16.4% | -28.7% | -22.5% | -20.3% |
| 50/50/0/0/0/0 | storm + book ladder -15/-20 | -4.4% | -22.6% | -20.9% | -18.8% | -18.3% | -20.3% |
| 50/50/0/0/0/0 | storm, V-shape 2x all | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, V-shape 2x quality top quintile | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, V-shape 2x quality top decile | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 1x all | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x top-quartile | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x all | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V stop-sized all | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x top-quartile, index exit | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 2x all, index exit | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + V stop-sized all, index exit | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + stock V 2x in bear recoveries | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in V windows | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 50/50/0/0/0/0 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.0% | -24.9% | -24.2% | -28.8% | -27.9% |
| 30/30/25/5/5/0 | storm | -4.4% | -27.4% | -25.2% | -21.4% | -30.8% | -26.8% |
| 30/30/25/5/5/0 | storm + trend half | -2.2% | -28.6% | -21.7% | -21.4% | -27.2% | -24.2% |
| 30/30/25/5/5/0 | storm + trend out | 0.0% | -30.5% | -18.3% | -21.4% | -23.6% | -23.3% |
| 30/30/25/5/5/0 | trend half | -23.7% | -29.8% | -25.6% | -31.2% | -27.3% | -24.2% |
| 30/30/25/5/5/0 | none | -43.2% | -29.9% | -33.0% | -38.9% | -31.2% | -26.8% |
| 30/30/20/10/10/0 | storm | -4.4% | -29.7% | -24.9% | -19.7% | -30.6% | -23.4% |
| 30/30/20/10/10/0 | storm + trend half | -2.2% | -29.9% | -21.4% | -19.7% | -26.6% | -20.4% |
| 30/30/20/10/10/0 | storm + trend out | 0.0% | -30.7% | -18.1% | -19.7% | -22.7% | -19.2% |
| 30/30/20/10/10/0 | trend half | -29.2% | -31.0% | -26.1% | -28.0% | -26.9% | -20.4% |
| 30/30/20/10/10/0 | none | -51.5% | -31.9% | -34.2% | -34.1% | -31.0% | -23.4% |
| 35/35/25/2.5/2.5/0 | storm | -4.4% | -26.4% | -24.3% | -23.4% | -29.9% | -28.1% |
| 35/35/25/2.5/2.5/0 | storm + trend half | -2.2% | -28.7% | -20.5% | -23.4% | -26.7% | -25.4% |
| 35/35/25/2.5/2.5/0 | storm + trend out | 0.0% | -31.9% | -16.8% | -23.4% | -23.6% | -24.5% |
| 35/35/25/2.5/2.5/0 | trend half | -23.1% | -30.0% | -24.7% | -32.9% | -26.7% | -25.4% |
| 35/35/25/2.5/2.5/0 | none | -42.4% | -28.9% | -32.5% | -40.4% | -30.0% | -28.1% |
| 22/35/24/6/7/6 | storm | -4.4% | -28.5% | -23.7% | -20.0% | -30.1% | -24.4% |
| 22/35/24/6/7/6 | storm + trend half | -2.2% | -29.1% | -20.4% | -20.0% | -26.1% | -21.9% |
| 22/35/24/6/7/6 | storm + trend out | 0.0% | -30.4% | -17.3% | -20.0% | -22.1% | -21.1% |
| 22/35/24/6/7/6 | trend half | -22.8% | -30.2% | -25.2% | -29.0% | -26.3% | -21.9% |
| 22/35/24/6/7/6 | none | -41.9% | -30.6% | -33.1% | -35.6% | -30.5% | -24.4% |
| G20.Q50 | storm | -10.5% | -27.8% | -21.8% | -17.7% | -28.7% | -23.3% |
| G20.Q50 | storm + trend half | -5.3% | -28.2% | -18.9% | -17.7% | -24.9% | -20.3% |
| G20.Q50 | storm + trend out | 0.0% | -29.3% | -16.1% | -17.7% | -21.1% | -18.7% |
| G20.Q50 | trend half | -21.5% | -30.0% | -23.9% | -26.7% | -25.0% | -20.3% |
| G20.Q50 | none | -40.5% | -31.4% | -31.9% | -32.8% | -29.0% | -23.3% |
| G15.Q50 | storm | -4.4% | -28.6% | -22.9% | -19.4% | -27.2% | -22.8% |
| G15.Q50 | storm + trend half | -2.2% | -29.0% | -19.7% | -19.4% | -24.5% | -19.6% |
| G15.Q50 | storm + trend out | 0.0% | -30.0% | -16.7% | -19.4% | -22.0% | -18.3% |
| G15.Q50 | trend half | -22.8% | -30.9% | -25.9% | -30.1% | -24.6% | -19.6% |
| G15.Q50 | none | -42.4% | -32.5% | -34.8% | -38.1% | -27.3% | -22.8% |
| G10.Q50 | storm | -4.4% | -27.2% | -22.7% | -22.7% | -27.7% | -25.2% |
| G10.Q50 | storm + trend half | -2.2% | -28.8% | -19.7% | -22.7% | -25.8% | -21.7% |
| G10.Q50 | storm + trend out | 0.0% | -31.1% | -17.0% | -22.7% | -24.2% | -20.2% |
| G10.Q50 | trend half | -24.9% | -29.9% | -26.3% | -27.6% | -26.0% | -21.7% |
| G10.Q50 | none | -44.3% | -29.4% | -35.3% | -35.0% | -28.1% | -25.2% |
| G20.Q33 | storm | 0.0% | -29.0% | -24.9% | -16.3% | -29.9% | -21.2% |
| G20.Q33 | storm + trend half | 0.0% | -28.5% | -22.4% | -16.3% | -25.8% | -18.0% |
| G20.Q33 | storm + trend out | 0.0% | -28.8% | -20.2% | -16.3% | -21.8% | -14.8% |
| G20.Q33 | trend half | -19.4% | -29.7% | -24.8% | -24.0% | -25.8% | -18.0% |
| G20.Q33 | none | -36.3% | -31.3% | -29.8% | -30.0% | -29.9% | -21.2% |
| G20+Q50 | storm | -10.5% | -27.4% | -21.6% | -18.4% | -29.0% | -26.3% |
| G20+Q50 | storm + trend half | -5.3% | -28.1% | -18.9% | -18.4% | -25.6% | -23.9% |
| G20+Q50 | storm + trend out | 0.0% | -29.3% | -16.3% | -18.4% | -22.3% | -22.6% |
| G20+Q50 | trend half | -21.5% | -29.8% | -23.2% | -27.3% | -25.7% | -23.9% |
| G20+Q50 | none | -40.6% | -31.0% | -30.5% | -33.4% | -29.1% | -26.3% |
| Q30.G33 | storm | 0.0% | -25.4% | -24.1% | -15.0% | -26.3% | -26.1% |
| Q30.G33 | storm + trend half | 0.0% | -25.7% | -20.9% | -15.0% | -22.8% | -23.1% |
| Q30.G33 | storm + trend out | 0.0% | -26.5% | -18.0% | -15.0% | -19.4% | -21.6% |
| Q30.G33 | trend half | -23.3% | -26.8% | -23.7% | -22.6% | -22.9% | -23.1% |
| Q30.G33 | none | -42.1% | -27.5% | -29.8% | -28.3% | -26.6% | -26.1% |
| G20 | storm | -8.6% | -23.6% | -22.9% | -20.3% | -28.4% | -25.8% |
| G20 | storm + trend half | -4.4% | -24.9% | -19.4% | -20.3% | -24.6% | -23.7% |
| G20 | storm + trend out | 0.0% | -26.7% | -16.0% | -20.3% | -20.8% | -22.0% |
| G20 | trend half | -24.9% | -26.4% | -25.0% | -29.3% | -24.7% | -23.7% |
| G20 | none | -44.9% | -26.7% | -33.9% | -34.5% | -28.6% | -25.8% |
| G20.Q50.G50 | storm | -4.4% | -27.0% | -21.6% | -20.6% | -25.3% | -26.1% |
| G20.Q50.G50 | storm + trend half | -2.2% | -28.0% | -18.4% | -20.6% | -23.2% | -22.7% |
| G20.Q50.G50 | storm + trend out | 0.0% | -29.6% | -15.4% | -20.6% | -21.3% | -21.2% |
| G20.Q50.G50 | trend half | -24.0% | -29.9% | -24.6% | -26.9% | -23.4% | -22.7% |
| G20.Q50.G50 | none | -42.7% | -31.0% | -33.7% | -35.3% | -25.7% | -26.1% |
| G25.Q50.G50 | storm | -4.4% | -29.1% | -22.5% | -18.5% | -29.5% | -27.7% |
| G25.Q50.G50 | storm + trend half | -2.2% | -29.4% | -19.5% | -18.5% | -27.6% | -24.4% |
| G25.Q50.G50 | storm + trend out | 0.0% | -30.4% | -16.5% | -18.5% | -25.9% | -22.9% |
| G25.Q50.G50 | trend half | -23.0% | -31.4% | -24.5% | -27.9% | -27.8% | -24.4% |
| G25.Q50.G50 | none | -41.9% | -33.0% | -32.5% | -36.3% | -29.8% | -27.7% |
| G20.Q50.B50 | storm | 0.0% | -29.3% | -23.6% | -18.5% | -28.8% | -26.0% |
| G20.Q50.B50 | storm + trend half | 0.0% | -30.7% | -20.7% | -18.5% | -25.9% | -24.1% |
| G20.Q50.B50 | storm + trend out | 0.0% | -33.0% | -18.0% | -18.5% | -23.2% | -24.1% |
| G20.Q50.B50 | trend half | -24.9% | -31.8% | -26.3% | -27.2% | -25.9% | -24.1% |
| G20.Q50.B50 | none | -44.3% | -31.5% | -34.6% | -34.4% | -28.9% | -26.0% |
| G10.Q75 | storm | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + trend half | -2.2% | -26.5% | -21.4% | -23.2% | -26.7% | -25.4% |
| G10.Q75 | storm + trend out | 0.0% | -28.4% | -17.4% | -23.2% | -24.6% | -24.5% |
| G10.Q75 | trend half | -23.8% | -28.4% | -27.4% | -28.6% | -26.8% | -25.4% |
| G10.Q75 | none | -42.5% | -29.1% | -37.0% | -33.6% | -29.2% | -28.1% |
| G10.Q75 | storm + NDX ladder -10/-15 | -4.4% | -19.3% | -16.9% | -22.0% | -23.5% | -20.6% |
| G10.Q75 | storm + NDX ladder -12/-20 | -4.4% | -20.4% | -18.9% | -23.2% | -25.9% | -26.2% |
| G10.Q75 | NDX ladder -10/-15 alone | -13.6% | -19.3% | -16.9% | -27.8% | -23.5% | -20.6% |
| G10.Q75 | storm + book ladder -15/-20 | -4.4% | -22.9% | -21.5% | -18.2% | -17.5% | -20.6% |
| G10.Q75 | storm, V-shape 2x all | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, V-shape 2x quality top quintile | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, V-shape 2x quality top decile | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 1x all | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x top-quartile | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x all | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V stop-sized all | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x top-quartile, index exit | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 2x all, index exit | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + V stop-sized all, index exit | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + stock V 2x in bear recoveries | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in V windows | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q75 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.3% | -25.5% | -23.2% | -28.9% | -28.1% |
| G10.Q67 | storm | -4.4% | -24.8% | -24.3% | -21.6% | -28.6% | -28.1% |
| G10.Q67 | storm + trend half | -2.2% | -26.3% | -20.6% | -21.6% | -26.8% | -25.4% |
| G10.Q67 | storm + trend out | 0.0% | -28.4% | -17.1% | -21.6% | -25.2% | -24.5% |
| G10.Q67 | trend half | -23.8% | -28.2% | -26.7% | -27.0% | -27.0% | -25.4% |
| G10.Q67 | none | -42.5% | -28.8% | -36.0% | -32.2% | -29.0% | -28.1% |
| G15.Q75 | storm | -4.4% | -26.9% | -24.3% | -20.3% | -28.6% | -26.8% |
| G15.Q75 | storm + trend half | -2.2% | -27.0% | -20.3% | -20.3% | -25.9% | -24.2% |
| G15.Q75 | storm + trend out | 0.0% | -27.8% | -16.4% | -20.3% | -23.3% | -23.6% |
| G15.Q75 | trend half | -25.1% | -28.9% | -24.9% | -30.5% | -25.9% | -24.2% |
| G15.Q75 | none | -45.2% | -30.7% | -33.4% | -37.7% | -28.6% | -26.8% |
| G15.Q67 | storm | -4.4% | -26.2% | -24.8% | -19.6% | -27.8% | -26.0% |
| G15.Q67 | storm + trend half | -2.2% | -27.3% | -21.0% | -19.6% | -25.3% | -23.4% |
| G15.Q67 | storm + trend out | 0.0% | -29.1% | -17.3% | -19.6% | -23.0% | -22.5% |
| G15.Q67 | trend half | -25.2% | -29.2% | -26.4% | -29.9% | -25.3% | -23.4% |
| G15.Q67 | none | -45.8% | -30.1% | -35.3% | -37.2% | -27.8% | -26.0% |
| G20.Q75.G50 | storm | -4.4% | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm + trend half | -2.2% | -26.3% | -20.6% | -21.4% | -26.0% | -25.4% |
| G20.Q75.G50 | storm + trend out | 0.0% | -28.4% | -16.6% | -21.4% | -23.5% | -24.5% |
| G20.Q75.G50 | trend half | -23.8% | -28.2% | -25.5% | -27.9% | -26.2% | -25.4% |
| G20.Q75.G50 | none | -42.5% | -28.8% | -34.2% | -33.7% | -29.0% | -28.1% |
| G20.Q75.G50 | storm + NDX ladder -10/-15 | -4.4% | -19.3% | -16.1% | -20.3% | -22.3% | -20.6% |
| G20.Q75.G50 | storm + NDX ladder -12/-20 | -4.4% | -20.1% | -18.3% | -21.4% | -25.2% | -26.2% |
| G20.Q75.G50 | NDX ladder -10/-15 alone | -13.6% | -19.3% | -16.1% | -27.1% | -22.3% | -20.6% |
| G20.Q75.G50 | storm + book ladder -15/-20 | -4.4% | -22.5% | -20.6% | -18.0% | -17.9% | -19.0% |
| G20.Q75.G50 | storm, V-shape 2x all | -4.4% | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm, V-shape 2x quality top quintile | -4.4% | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G20.Q75.G50 | storm, V-shape 2x quality top decile | -4.4% | -24.8% | -24.7% | -21.4% | -28.6% | -28.1% |
| G15.Q75.G67 | storm | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.3% | -20.6% | -22.0% | -26.9% | -25.4% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.4% | -16.6% | -22.0% | -24.8% | -24.5% |
| G15.Q75.G67 | trend half | -22.2% | -28.2% | -25.5% | -27.4% | -27.1% | -25.4% |
| G15.Q75.G67 | none | -40.1% | -28.8% | -34.2% | -32.5% | -29.6% | -28.1% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.3% | -16.1% | -20.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.1% | -18.3% | -22.0% | -26.2% | -26.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.6% | -19.3% | -16.1% | -26.7% | -23.6% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.5% | -20.6% | -18.7% | -16.7% | -19.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.8% | -24.7% | -22.0% | -29.3% | -28.1% |
| G15.Q75.G50 | storm | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + trend half | -2.2% | -27.6% | -20.9% | -22.7% | -27.0% | -27.1% |
| G15.Q75.G50 | storm + trend out | 0.0% | -30.3% | -16.8% | -22.7% | -25.1% | -25.3% |
| G15.Q75.G50 | trend half | -23.8% | -28.8% | -26.5% | -26.9% | -27.1% | -27.1% |
| G15.Q75.G50 | none | -42.5% | -28.1% | -35.8% | -29.9% | -29.5% | -30.3% |
| G15.Q75.G50 | storm + NDX ladder -10/-15 | -4.4% | -20.9% | -16.4% | -21.7% | -23.5% | -21.5% |
| G15.Q75.G50 | storm + NDX ladder -12/-20 | -4.4% | -21.5% | -18.6% | -22.7% | -26.0% | -27.8% |
| G15.Q75.G50 | NDX ladder -10/-15 alone | -13.6% | -20.9% | -16.4% | -26.9% | -23.5% | -21.5% |
| G15.Q75.G50 | storm + book ladder -15/-20 | -4.4% | -23.6% | -20.9% | -21.2% | -18.5% | -14.7% |
| G15.Q75.G50 | storm, V-shape 2x all | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, V-shape 2x quality top quintile | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, V-shape 2x quality top decile | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 1x all | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x top-quartile | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x all | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V stop-sized all | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x top-quartile, index exit | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 2x all, index exit | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + V stop-sized all, index exit | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + stock V 2x in bear recoveries | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in V windows | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| G15.Q75.G50 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -25.1% | -22.7% | -29.1% | -30.3% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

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
| NVDA | 2016 | 2007-12-31 | 2014-12-31 | +49745% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-05-31 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-03-31 | 2014-03-31 | +3425% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-08-31 | 2008-08-31 | +2407% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | 2010-03-31 | 2010-12-31 | +5577% |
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
| ORLY | 2015 | 2009-07-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 538; with income statements: 531; with ≥ 40 quarters (10y): 471; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 531; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
