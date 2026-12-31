# Backtest — Compounder Score v2.3.0 + state machine

_Run 2026-12-31 22:58 UTC · 228 month-ends 2007-12-31 → 2026-11-30 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7200 | +0.8% | +2.6% | +5.7% | +11.8% | 56% | +23.8% | +2.8% |
| 2 | 7406 | +0.5% | +1.5% | +3.0% | +6.3% | 56% | +18.1% | -2.7% |
| 3 | 7497 | +0.5% | +1.3% | +2.7% | +5.7% | 55% | +17.5% | -3.3% |
| 4 | 7470 | +0.5% | +1.7% | +3.4% | +7.3% | 57% | +19.2% | -1.7% |
| 5 | 7494 | +0.7% | +1.8% | +3.4% | +6.9% | 57% | +18.7% | -2.1% |
| 6 | 7386 | +0.7% | +2.2% | +4.3% | +8.7% | 59% | +20.5% | -0.3% |
| 7 | 7403 | +0.7% | +2.0% | +4.2% | +8.9% | 58% | +20.8% | -0.1% |
| 8 | 7393 | +0.8% | +2.7% | +5.2% | +9.6% | 56% | +21.5% | +0.6% |
| 9 | 7299 | +0.8% | +2.0% | +4.9% | +10.0% | 59% | +21.8% | +1.0% |
| 10 | 7066 | +1.1% | +3.5% | +7.2% | +15.3% | 60% | +27.0% | +6.3% |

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
| Exit | 123194 | +0.6% / +0.1% | 50% | +1.8% / +0.4% | 51% | +8.3% / +1.1% | 51% | +0.0% | -0.2% |
| Caution | 58451 | +0.3% / +0.0% | 50% | +1.0% / +0.0% | 50% | +4.8% / +0.0% | 50% | -0.1% | -1.4% |
| Ignition | 67 | +2.0% / +0.6% | 57% | +6.1% / +1.4% | 54% | +18.5% / +2.1% | 53% | +1.2% | +11.5% |
| Pullback-buy | 949 | +0.5% / -0.9% | 45% | +2.6% / -0.1% | 50% | +11.9% / +1.8% | 53% | +0.1% | +5.7% |
| Breakout | 12245 | +0.6% / -0.0% | 50% | +1.8% / +0.2% | 50% | +8.4% / +1.8% | 53% | +0.0% | +2.6% |
| Confirmed trend | 79980 | +0.6% / +0.1% | 51% | +1.9% / +0.4% | 51% | +8.3% / +2.2% | 53% | +0.2% | +2.6% |
| Base | 83955 | +0.3% / -0.0% | 50% | +0.8% / -0.0% | 50% | +4.2% / +0.5% | 51% | -0.2% | -1.6% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3841 | +1.3% | +3.8% | +15.2% | 61% |
| Caution | 2192 | +0.5% | +2.3% | +11.6% | 58% |
| Pullback-buy | 36 | +3.5% | +4.3% | +9.3% | 71% |
| Breakout | 699 | +0.5% | +0.6% | +9.8% | 55% |
| Confirmed trend | 4932 | +0.9% | +2.7% | +12.7% | 58% |
| Base | 2699 | +0.8% | +2.2% | +10.1% | 59% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-10-30 (227 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.4% | +25.7% | 0.64 | -24.4% | 41% | 2 |
| Financials lane: top quintile ∩ Buy state | +12.6% | +21.0% | 0.67 | -37.1% | 51% | 3 |
| Score top decile | +22.3% | +21.5% | 1.05 | -48.6% | 65% | 31 |
| Score top quintile ∩ Buy state | +18.9% | +20.5% | 0.95 | -42.5% | 62% | 25 |
| Score top decile ∩ Buy state | +21.1% | +22.1% | 0.98 | -50.0% | 63% | 13 |
| Score top decile ∩ Confirmed trend | +23.2% | +23.0% | 1.03 | -49.9% | 63% | 12 |
| Buy state only (all tickers) | +16.1% | +14.1% | 1.14 | -38.6% | 72% | 409 |
| Inflection (buy state + accelerating growth) | +17.7% | +18.7% | 0.97 | -43.1% | 63% | 44 |
| Score top quintile ∩ Buy state OR Inflection | +17.3% | +18.3% | 0.97 | -44.0% | 61% | 55 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.2% | +23.0% | 0.99 | -58.0% | 64% | 41 |
| 12-1 momentum top decile (all) | +24.2% | +19.6% | 1.21 | -44.7% | 70% | 157 |
| Scored universe (equal weight) | +18.1% | +17.8% | 1.03 | -43.8% | 66% | 323 |
| All tickers (equal weight) | +15.3% | +15.1% | 1.03 | -42.4% | 70% | 1573 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +19.8% | 1.19 | -24.8% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.1% | +20.8% | 1.22 | -27.7% | 59% | 12 |
| Score top decile + NDX storm-warning regime | +23.7% | +18.4% | 1.26 | -19.8% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.5% | +16.8% | 1.15 | -21.3% | 58% | 44 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.6% | +14.5% | 1.26 | -18.5% | 59% | 323 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.4% | +19.8% | 1.21 | -23.3% | 59% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.5% | +20.8% | 1.24 | -24.3% | 59% | 12 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.2% | +18.4% | 1.28 | -19.4% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.5% | +16.9% | 1.15 | -21.6% | 58% | 44 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.7% | +14.7% | 1.25 | -23.0% | 59% | 323 |
| S&P 500 | +8.9% | +15.6% | 0.63 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.1% | +12.8% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.2% | +16.5% | 0.56 | -51.7% | 62% |  |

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

**Exit after the peak** (all episodes with a later Caution/Exit, n=3297): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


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

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return; no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Weights (level/durability/profit/ROIC/EQ/balance) | Cadence | Exit | Weights held | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | drift | +22.0% | -36.1% | 2026-11-20 | 1.06 | 1385 | 37% | +6.9% | -2.5% | 6% | 0% | 62 / 102 | 20.8 |
| 20/15/15/10/15/10 | daily | Caution/Exit | monthly EW | +21.6% | -35.0% | 2026-11-20 | 1.06 | 1385 | 37% | +6.9% | -2.5% | 6% | 0% | 62 / 102 | 20.8 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | monthly EW | +20.9% | -35.5% | 2025-04-08 | 1.04 | 1265 | 39% | +7.2% | -2.3% | 6% | 0% | 71 / 108 | 20.2 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | drift | +24.3% | -32.7% | 2025-04-21 | 1.16 | 821 | 45% | +11.6% | -2.2% | 9% | 0% | 104 / 153 | 18.5 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | monthly EW | +23.7% | -30.8% | 2025-04-21 | 1.17 | 821 | 45% | +11.6% | -2.2% | 9% | 0% | 104 / 153 | 18.5 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.6% | -33.4% | 2025-04-21 | 1.13 | 756 | 44% | +10.7% | -2.5% | 9% | 0% | 104 / 152 | 17.2 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | drift | +23.9% | -31.5% | 2025-04-08 | 1.14 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | monthly EW | +23.1% | -28.9% | 2025-04-08 | 1.14 | 683 | 48% | +14.6% | -1.3% | 12% | 1% | 130 / 184 | 18.5 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.1% | -31.0% | 2025-04-04 | 1.12 | 651 | 47% | +12.6% | -1.7% | 11% | 0% | 126 / 176 | 17.0 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +22.0% | -34.7% | 2026-11-20 | 1.02 | 605 | 47% | +12.2% | -1.5% | 10% | 0% | 127 / 174 | 15.5 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +21.7% | -31.6% | 2026-11-20 | 1.03 | 605 | 47% | +12.2% | -1.5% | 10% | 0% | 127 / 174 | 15.5 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +21.5% | -32.2% | 2025-04-21 | 1.03 | 581 | 48% | +12.1% | -1.3% | 10% | 1% | 121 / 170 | 14.7 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | drift | +23.3% | -33.4% | 2026-11-20 | 1.10 | 690 | 50% | +17.9% | +0.0% | 14% | 2% | 153 / 214 | 21.9 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | monthly EW | +22.7% | -30.5% | 2026-11-20 | 1.11 | 690 | 50% | +17.9% | +0.0% | 14% | 2% | 153 / 214 | 21.9 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | monthly EW | +23.3% | -30.3% | 2025-04-08 | 1.13 | 706 | 50% | +16.2% | +0.1% | 13% | 1% | 151 / 198 | 20.7 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | +26.2% | -41.7% | 2026-11-25 | 1.10 | 1303 | 35% | +7.9% | -3.0% | 7% | 0% | 49 / 94 | 17.9 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | +25.5% | -40.7% | 2026-11-25 | 1.09 | 1303 | 35% | +7.9% | -3.0% | 7% | 0% | 49 / 94 | 17.9 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | +25.5% | -34.8% | 2025-04-08 | 1.10 | 1141 | 37% | +8.5% | -2.7% | 8% | 0% | 64 / 102 | 17.2 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | +28.3% | -36.1% | 2025-04-21 | 1.16 | 768 | 43% | +13.2% | -2.6% | 11% | 1% | 100 / 145 | 16.4 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +27.6% | -35.0% | 2025-04-21 | 1.17 | 768 | 43% | +13.2% | -2.6% | 11% | 1% | 100 / 145 | 16.4 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +26.5% | -36.9% | 2025-04-21 | 1.14 | 696 | 43% | +12.0% | -2.8% | 11% | 0% | 100 / 143 | 14.9 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | +29.5% | -31.5% | 2025-04-08 | 1.19 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +28.8% | -30.5% | 2025-04-08 | 1.20 | 617 | 48% | +16.9% | -0.8% | 13% | 2% | 129 / 178 | 16.2 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +27.3% | -31.9% | 2025-04-08 | 1.16 | 588 | 47% | +14.1% | -1.4% | 12% | 1% | 122 / 166 | 14.5 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +26.0% | -34.8% | 2025-04-11 | 1.06 | 607 | 46% | +13.8% | -1.6% | 12% | 1% | 118 / 162 | 14.5 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +25.3% | -33.5% | 2025-04-11 | 1.06 | 607 | 46% | +13.8% | -1.6% | 12% | 1% | 118 / 162 | 14.5 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +25.4% | -34.8% | 2025-04-11 | 1.07 | 566 | 49% | +13.9% | -0.2% | 12% | 1% | 120 / 161 | 13.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | +27.9% | -31.9% | 2026-11-20 | 1.13 | 633 | 50% | +19.4% | -0.3% | 14% | 2% | 151 / 197 | 18.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | +27.1% | -30.0% | 2025-04-08 | 1.13 | 633 | 50% | +19.4% | -0.3% | 14% | 2% | 151 / 197 | 18.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +28.2% | -30.6% | 2025-04-08 | 1.16 | 642 | 50% | +17.5% | -0.4% | 13% | 1% | 123 / 182 | 17.3 |
| 30/30/25/5/5/0 | daily | Caution/Exit | drift | +24.0% | -44.5% | 2026-12-14 | 1.05 | 1337 | 35% | +7.4% | -3.1% | 7% | 0% | 53 / 97 | 18.9 |
| 30/30/25/5/5/0 | daily | Caution/Exit | monthly EW | +23.4% | -43.5% | 2026-12-14 | 1.05 | 1337 | 35% | +7.4% | -3.1% | 7% | 0% | 53 / 97 | 18.9 |
| 30/30/25/5/5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +23.2% | -36.9% | 2025-04-08 | 1.04 | 1191 | 36% | +7.9% | -2.8% | 8% | 0% | 67 / 104 | 18.2 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | drift | +25.3% | -35.7% | 2026-11-20 | 1.09 | 796 | 42% | +12.4% | -2.9% | 11% | 1% | 99 / 145 | 17.0 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +24.5% | -33.4% | 2025-04-21 | 1.09 | 796 | 42% | +12.4% | -2.9% | 11% | 1% | 99 / 145 | 17.0 |
| 30/30/25/5/5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.7% | -34.8% | 2025-04-21 | 1.07 | 716 | 42% | +11.2% | -3.4% | 11% | 0% | 99 / 145 | 15.5 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | drift | +25.2% | -34.5% | 2025-04-08 | 1.08 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +24.3% | -32.5% | 2025-04-08 | 1.08 | 656 | 45% | +15.1% | -2.6% | 12% | 2% | 121 / 174 | 16.9 |
| 30/30/25/5/5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.2% | -33.6% | 2025-04-04 | 1.04 | 619 | 45% | +13.2% | -2.5% | 11% | 0% | 118 / 165 | 15.1 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +24.5% | -35.0% | 2026-11-20 | 1.03 | 606 | 45% | +12.9% | -1.9% | 11% | 1% | 124 / 167 | 14.9 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +24.2% | -33.0% | 2025-04-21 | 1.05 | 606 | 45% | +12.9% | -1.9% | 11% | 1% | 124 / 167 | 14.9 |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +25.2% | -34.0% | 2025-04-21 | 1.07 | 574 | 47% | +12.7% | -1.0% | 11% | 1% | 119 / 164 | 13.9 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | drift | +25.8% | -35.5% | 2026-11-20 | 1.10 | 660 | 49% | +18.4% | -0.5% | 15% | 2% | 151 / 203 | 19.8 |
| 30/30/25/5/5/0 | month-end | Caution/Exit | monthly EW | +25.2% | -34.6% | 2026-11-20 | 1.11 | 660 | 49% | +18.4% | -0.5% | 15% | 2% | 151 / 203 | 19.8 |
| 30/30/25/5/5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +25.2% | -31.5% | 2025-04-08 | 1.10 | 675 | 49% | +16.7% | -0.5% | 14% | 2% | 123 / 186 | 18.6 |
| 30/30/20/10/10/0 | daily | Caution/Exit | drift | +24.2% | -42.2% | 2026-11-20 | 1.07 | 1364 | 37% | +7.7% | -2.8% | 7% | 0% | 56 / 98 | 19.6 |
| 30/30/20/10/10/0 | daily | Caution/Exit | monthly EW | +23.7% | -41.6% | 2026-11-20 | 1.07 | 1364 | 37% | +7.7% | -2.8% | 7% | 0% | 56 / 98 | 19.6 |
| 30/30/20/10/10/0 | daily | Caution/Exit or TCB L3 | monthly EW | +23.1% | -37.0% | 2025-04-08 | 1.05 | 1219 | 38% | +8.2% | -2.5% | 7% | 0% | 69 / 105 | 18.8 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | drift | +25.8% | -34.9% | 2025-04-21 | 1.12 | 798 | 44% | +13.1% | -2.4% | 11% | 0% | 99 / 149 | 17.5 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +24.9% | -32.8% | 2025-04-21 | 1.12 | 798 | 44% | +13.1% | -2.4% | 11% | 0% | 99 / 149 | 17.5 |
| 30/30/20/10/10/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.1% | -35.5% | 2018-12-24 | 1.06 | 720 | 43% | +11.6% | -2.9% | 11% | 0% | 100 / 147 | 15.9 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | drift | +24.7% | -34.1% | 2025-04-08 | 1.08 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +23.9% | -32.2% | 2025-04-08 | 1.08 | 671 | 47% | +15.6% | -1.9% | 12% | 1% | 123 / 177 | 17.5 |
| 30/30/20/10/10/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +21.9% | -36.2% | 2018-12-24 | 1.01 | 632 | 46% | +13.5% | -2.1% | 11% | 0% | 119 / 169 | 15.8 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +23.9% | -35.1% | 2026-11-20 | 1.03 | 619 | 46% | +12.9% | -1.7% | 11% | 1% | 128 / 170 | 15.4 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +23.6% | -33.4% | 2025-04-21 | 1.04 | 619 | 46% | +12.9% | -1.7% | 11% | 1% | 128 / 170 | 15.4 |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +24.2% | -35.2% | 2019-01-14 | 1.04 | 588 | 48% | +13.0% | -0.9% | 11% | 1% | 124 / 166 | 14.5 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | drift | +24.9% | -36.9% | 2026-11-20 | 1.08 | 670 | 50% | +18.4% | +0.1% | 14% | 2% | 153 / 204 | 20.3 |
| 30/30/20/10/10/0 | month-end | Caution/Exit | monthly EW | +24.4% | -35.3% | 2026-11-20 | 1.09 | 670 | 50% | +18.4% | +0.1% | 14% | 2% | 153 / 204 | 20.3 |
| 30/30/20/10/10/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +24.5% | -32.9% | 2026-11-20 | 1.09 | 686 | 51% | +17.1% | +0.5% | 13% | 1% | 151 / 188 | 19.1 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | drift | +25.6% | -45.1% | 2026-11-23 | 1.09 | 1327 | 36% | +7.6% | -3.0% | 7% | 0% | 53 / 96 | 18.7 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | monthly EW | +25.2% | -43.9% | 2026-11-23 | 1.09 | 1327 | 36% | +7.6% | -3.0% | 7% | 0% | 53 / 96 | 18.7 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | monthly EW | +24.6% | -36.6% | 2026-11-23 | 1.08 | 1174 | 37% | +8.1% | -2.7% | 7% | 0% | 67 / 103 | 17.9 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | drift | +26.3% | -37.4% | 2026-11-20 | 1.11 | 790 | 43% | +13.0% | -2.7% | 11% | 1% | 99 / 146 | 17.0 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | +25.3% | -35.0% | 2026-11-20 | 1.10 | 790 | 43% | +13.0% | -2.7% | 11% | 1% | 99 / 146 | 17.0 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +24.3% | -34.8% | 2025-04-21 | 1.07 | 712 | 42% | +11.3% | -3.2% | 11% | 0% | 99 / 144 | 15.3 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | drift | +26.9% | -33.6% | 2025-04-08 | 1.11 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | +26.1% | -31.6% | 2025-04-07 | 1.12 | 645 | 47% | +16.3% | -1.9% | 13% | 2% | 126 / 178 | 16.9 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +24.5% | -32.6% | 2025-04-04 | 1.07 | 612 | 46% | +13.6% | -2.6% | 11% | 0% | 118 / 166 | 15.0 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +25.5% | -38.0% | 2026-11-23 | 1.05 | 606 | 46% | +13.5% | -1.5% | 11% | 1% | 124 / 168 | 14.9 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +25.1% | -35.0% | 2026-11-23 | 1.06 | 606 | 46% | +13.5% | -1.5% | 11% | 1% | 124 / 168 | 14.9 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +25.4% | -34.0% | 2026-12-21 | 1.06 | 570 | 49% | +13.0% | -0.4% | 11% | 1% | 119 / 164 | 13.8 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | drift | +26.3% | -34.7% | 2026-11-20 | 1.10 | 647 | 50% | +19.2% | -0.2% | 15% | 2% | 152 / 205 | 19.6 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | monthly EW | +25.7% | -32.9% | 2026-11-20 | 1.11 | 647 | 50% | +19.2% | -0.2% | 15% | 2% | 152 / 205 | 19.6 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | monthly EW | +26.2% | -32.2% | 2025-04-08 | 1.12 | 659 | 50% | +17.8% | -0.4% | 14% | 2% | 124 / 187 | 18.3 |
| 22/35/24/6/7/6 | daily | Caution/Exit | drift | +23.9% | -40.9% | 2026-11-20 | 1.06 | 1353 | 35% | +7.2% | -2.9% | 7% | 0% | 55 / 98 | 19.4 |
| 22/35/24/6/7/6 | daily | Caution/Exit | monthly EW | +23.2% | -40.1% | 2026-11-20 | 1.05 | 1353 | 35% | +7.2% | -2.9% | 7% | 0% | 55 / 98 | 19.4 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | monthly EW | +22.9% | -36.3% | 2025-04-08 | 1.04 | 1208 | 37% | +7.8% | -2.6% | 7% | 0% | 68 / 105 | 18.7 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | drift | +25.2% | -35.2% | 2025-04-21 | 1.11 | 803 | 43% | +11.9% | -2.9% | 11% | 0% | 96 / 145 | 17.2 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | monthly EW | +24.1% | -33.0% | 2025-04-21 | 1.10 | 803 | 43% | +11.9% | -2.9% | 11% | 0% | 96 / 145 | 17.2 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | +23.7% | -34.1% | 2025-04-21 | 1.09 | 720 | 42% | +10.8% | -3.5% | 10% | 0% | 98 / 146 | 15.7 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | drift | +24.6% | -33.8% | 2025-04-08 | 1.09 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | monthly EW | +23.6% | -31.7% | 2025-04-08 | 1.08 | 663 | 46% | +14.3% | -2.5% | 12% | 2% | 121 / 175 | 17.1 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | +22.7% | -33.5% | 2025-04-04 | 1.05 | 623 | 45% | +12.7% | -2.5% | 11% | 0% | 118 / 167 | 15.4 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | +23.5% | -34.1% | 2025-04-21 | 1.01 | 615 | 45% | +12.4% | -1.8% | 10% | 1% | 124 / 170 | 15.3 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | +23.1% | -32.7% | 2025-04-21 | 1.02 | 615 | 45% | +12.4% | -1.8% | 10% | 1% | 124 / 170 | 15.3 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | +23.0% | -35.1% | 2019-01-14 | 1.01 | 590 | 47% | +12.0% | -1.4% | 11% | 1% | 119 / 165 | 14.5 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | drift | +25.3% | -35.0% | 2026-11-20 | 1.09 | 670 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | monthly EW | +24.5% | -33.5% | 2026-11-20 | 1.09 | 670 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 202 | 20.0 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | monthly EW | +24.1% | -30.8% | 2025-04-08 | 1.07 | 683 | 49% | +16.3% | -0.5% | 13% | 1% | 123 / 187 | 18.8 |
| S&P 500 | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 30/30/25/5/5/0 | 30/30/20/10/10/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -7.8% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +39.7% | +42.9% | +34.5% | +35.3% | +36.7% | +32.3% | +23.5% |
| 2010 | +57.1% | +52.7% | +56.7% | +59.2% | +55.5% | +55.4% | +12.8% |
| 2011 | +7.4% | +3.5% | +7.9% | +7.3% | +4.9% | +8.0% | -0.0% |
| 2012 | +2.1% | +11.3% | +2.7% | +4.7% | +3.5% | +2.3% | +13.4% |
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
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -6.2% | -6.3% | -6.0% | -5.8% | -6.1% | -6.1% | -38.5% |
| 2009 | +37.0% | +33.2% | +34.2% | +33.4% | +36.3% | +40.8% | +23.5% |
| 2010 | +48.7% | +50.2% | +50.6% | +54.9% | +54.8% | +51.6% | +12.8% |
| 2011 | +9.3% | +0.2% | +14.2% | +12.0% | +8.6% | +12.2% | -0.0% |
| 2012 | +10.9% | +14.7% | +9.0% | +10.6% | +6.5% | +7.2% | +13.4% |
| 2013 | +50.0% | +65.1% | +55.4% | +55.3% | +55.9% | +53.6% | +29.6% |
| 2014 | +24.3% | +22.6% | +21.9% | +25.8% | +21.0% | +25.1% | +11.4% |
| 2015 | +5.1% | +11.7% | +9.3% | +6.6% | +9.3% | +7.8% | -0.7% |
| 2016 | +6.5% | +2.4% | +6.6% | +0.1% | +3.4% | +3.9% | +9.5% |
| 2017 | +49.1% | +56.4% | +57.3% | +61.8% | +57.3% | +58.9% | +19.4% |
| 2018 | +5.5% | +19.1% | +13.9% | +10.9% | +17.2% | +8.8% | -6.2% |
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
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -7.8% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +39.1% | +42.3% | +34.3% | +34.9% | +36.4% | +32.3% | +23.5% |
| 2010 | +57.9% | +53.2% | +57.7% | +60.0% | +56.3% | +56.3% | +12.8% |
| 2011 | +8.2% | +3.7% | +8.3% | +8.0% | +4.5% | +8.9% | -0.0% |
| 2012 | +1.5% | +11.2% | +1.5% | +3.4% | +2.2% | +1.5% | +13.4% |
| 2013 | +57.3% | +57.0% | +62.7% | +60.2% | +56.0% | +58.8% | +29.6% |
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

| Weights | Cadence | Weights held | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | drift | +26.4% | +56.3% | +54.0% | +26.5% | +80.7% |  | +48.8% |
| 20/15/15/10/15/10 | daily | monthly EW | +26.7% | +56.5% | +52.7% | +27.5% | +78.1% |  | +48.3% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | drift | +27.6% | +54.6% | +62.9% | +30.6% | +66.0% |  | +48.3% |
| 20/15/15/10/15/10 | daily, 3-day confirmation | monthly EW | +27.7% | +54.2% | +58.7% | +31.0% | +63.7% |  | +47.1% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | drift | +30.8% | +50.9% | +65.7% | +32.4% | +63.0% |  | +48.5% |
| 20/15/15/10/15/10 | daily, 5-day confirmation | monthly EW | +31.2% | +49.5% | +60.6% | +33.0% | +61.1% |  | +47.1% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | drift | +30.2% | +45.3% | +59.9% | +31.5% | +87.6% |  | +50.9% |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | monthly EW | +30.2% | +45.9% | +54.9% | +32.3% | +86.6% |  | +50.0% |
| 20/15/15/10/15/10 | month-end | drift | +27.9% | +48.8% | +69.4% | +34.1% | +79.4% |  | +51.9% |
| 20/15/15/10/15/10 | month-end | monthly EW | +28.1% | +47.8% | +67.5% | +35.0% | +76.2% |  | +50.9% |
| 50/50/0/0/0/0 | daily | drift | +22.0% | +62.9% | +111.9% | +40.6% | +75.0% |  | +62.5% |
| 50/50/0/0/0/0 | daily | monthly EW | +21.7% | +64.5% | +110.5% | +40.6% | +73.3% |  | +62.1% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | +26.8% | +66.1% | +126.1% | +42.2% | +63.7% |  | +65.0% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | +26.6% | +67.3% | +120.5% | +40.5% | +62.0% |  | +63.4% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | +31.5% | +68.8% | +129.0% | +40.4% | +66.6% |  | +67.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | +31.8% | +69.2% | +123.0% | +39.7% | +65.2% |  | +65.8% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | +26.7% | +64.7% | +124.8% | +36.1% | +42.7% |  | +59.0% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +26.0% | +64.8% | +122.4% | +35.6% | +40.2% |  | +57.8% |
| 50/50/0/0/0/0 | month-end | drift | +24.3% | +59.6% | +123.0% | +53.4% | +68.2% |  | +65.7% |
| 50/50/0/0/0/0 | month-end | monthly EW | +23.9% | +60.1% | +115.9% | +54.5% | +65.5% |  | +64.0% |
| 30/30/25/5/5/0 | daily | drift | +24.4% | +49.6% | +93.5% | +34.8% | +65.7% |  | +53.6% |
| 30/30/25/5/5/0 | daily | monthly EW | +24.6% | +51.3% | +89.6% | +36.5% | +63.6% |  | +53.1% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | drift | +25.0% | +47.3% | +104.4% | +38.8% | +56.0% |  | +54.3% |
| 30/30/25/5/5/0 | daily, 3-day confirmation | monthly EW | +24.9% | +48.1% | +96.4% | +39.2% | +51.3% |  | +52.0% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | drift | +25.7% | +50.2% | +107.6% | +37.7% | +47.3% |  | +53.7% |
| 30/30/25/5/5/0 | daily, 5-day confirmation | monthly EW | +25.7% | +50.1% | +100.7% | +38.5% | +41.9% |  | +51.4% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | drift | +29.1% | +43.9% | +94.2% | +34.9% | +77.0% |  | +55.8% |
| 30/30/25/5/5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +29.1% | +45.0% | +90.0% | +35.8% | +72.6% |  | +54.5% |
| 30/30/25/5/5/0 | month-end | drift | +24.9% | +51.7% | +105.1% | +38.1% | +59.6% |  | +55.9% |
| 30/30/25/5/5/0 | month-end | monthly EW | +24.7% | +51.9% | +100.7% | +39.4% | +56.4% |  | +54.6% |
| 30/30/20/10/10/0 | daily | drift | +24.5% | +48.1% | +94.3% | +33.0% | +82.7% |  | +56.5% |
| 30/30/20/10/10/0 | daily | monthly EW | +24.8% | +49.8% | +90.9% | +33.9% | +81.8% |  | +56.2% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | drift | +25.8% | +40.0% | +107.4% | +37.0% | +66.5% |  | +55.3% |
| 30/30/20/10/10/0 | daily, 3-day confirmation | monthly EW | +25.9% | +40.5% | +99.8% | +37.4% | +63.4% |  | +53.4% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | drift | +26.3% | +38.1% | +104.9% | +34.8% | +58.2% |  | +52.5% |
| 30/30/20/10/10/0 | daily, 5-day confirmation | monthly EW | +26.5% | +38.3% | +98.1% | +35.6% | +55.2% |  | +50.7% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | drift | +30.0% | +39.5% | +96.7% | +34.2% | +89.3% |  | +57.9% |
| 30/30/20/10/10/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +30.0% | +40.5% | +92.7% | +34.8% | +88.3% |  | +57.3% |
| 30/30/20/10/10/0 | month-end | drift | +24.4% | +50.1% | +98.6% | +38.9% | +66.6% |  | +55.7% |
| 30/30/20/10/10/0 | month-end | monthly EW | +24.2% | +50.0% | +94.0% | +40.3% | +64.5% |  | +54.6% |
| 35/35/25/2.5/2.5/0 | daily | drift | +23.8% | +53.4% | +102.7% | +36.5% | +74.4% |  | +58.2% |
| 35/35/25/2.5/2.5/0 | daily | monthly EW | +23.8% | +55.7% | +99.3% | +38.3% | +73.0% |  | +58.0% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | drift | +26.9% | +54.0% | +120.4% | +37.8% | +58.3% |  | +59.5% |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | monthly EW | +26.8% | +56.0% | +112.0% | +38.1% | +54.4% |  | +57.5% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | drift | +27.2% | +56.9% | +121.4% | +37.4% | +55.2% |  | +59.6% |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | monthly EW | +27.3% | +58.0% | +113.8% | +38.2% | +51.5% |  | +57.8% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | drift | +27.0% | +52.6% | +107.8% | +31.3% | +82.0% |  | +60.1% |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | +26.5% | +54.1% | +103.6% | +32.2% | +78.2% |  | +58.9% |
| 35/35/25/2.5/2.5/0 | month-end | drift | +26.7% | +50.2% | +112.6% | +39.6% | +62.1% |  | +58.2% |
| 35/35/25/2.5/2.5/0 | month-end | monthly EW | +26.6% | +50.8% | +105.9% | +41.2% | +58.7% |  | +56.6% |
| 22/35/24/6/7/6 | daily | drift | +23.4% | +50.9% | +89.3% | +30.5% | +80.0% |  | +54.8% |
| 22/35/24/6/7/6 | daily | monthly EW | +23.7% | +52.3% | +85.9% | +31.9% | +77.5% |  | +54.3% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | drift | +24.1% | +43.7% | +99.1% | +33.3% | +57.4% |  | +51.5% |
| 22/35/24/6/7/6 | daily, 3-day confirmation | monthly EW | +24.0% | +44.1% | +91.5% | +33.7% | +53.0% |  | +49.2% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | drift | +24.1% | +40.1% | +98.0% | +34.4% | +48.7% |  | +49.1% |
| 22/35/24/6/7/6 | daily, 5-day confirmation | monthly EW | +24.0% | +40.5% | +91.3% | +35.1% | +43.8% |  | +46.9% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | drift | +32.7% | +34.4% | +95.1% | +28.9% | +86.3% |  | +55.5% |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | monthly EW | +32.7% | +35.9% | +90.5% | +29.7% | +82.4% |  | +54.3% |
| 22/35/24/6/7/6 | month-end | drift | +31.2% | +47.9% | +99.5% | +35.2% | +72.0% |  | +57.2% |
| 22/35/24/6/7/6 | month-end | monthly EW | +31.0% | +47.4% | +94.9% | +35.9% | +68.0% |  | +55.4% |
| S&P 500 | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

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
