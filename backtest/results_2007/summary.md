# Backtest — Compounder Score v2.3.0 + state machine

_Run 2026-12-31 22:34 UTC · 228 month-ends 2007-12-31 → 2026-11-30 · 1796 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book and then drifts (buy and hold, no rebalancing); the NDX storm-warning exposure known at the previous close scales each day's return; no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Weights (level/durability/profit/ROIC/EQ/balance) | Cadence | Exit | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Avg days held | Avg positions |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | daily | Caution/Exit | +17.4% | -38.3% | 2026-11-20 | 0.95 | 1393 | 37% | +7.0% | -2.6% | 6% | 0% | 88 | 21.0 |
| 20/15/15/10/15/10 | daily | Caution/Exit or TCB L3 | +16.7% | -37.4% | 2025-04-08 | 0.92 | 1275 | 39% | +7.2% | -2.3% | 6% | 0% | 93 | 20.4 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit | +18.9% | -33.9% | 2026-11-20 | 1.02 | 877 | 44% | +11.1% | -2.4% | 9% | 0% | 122 | 18.4 |
| 20/15/15/10/15/10 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +17.7% | -35.0% | 2025-04-08 | 0.99 | 799 | 43% | +10.2% | -2.6% | 8% | 0% | 123 | 17.3 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit | +18.2% | -32.8% | 2026-12-15 | 0.99 | 742 | 46% | +12.7% | -1.8% | 11% | 1% | 145 | 18.5 |
| 20/15/15/10/15/10 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +17.2% | -32.9% | 2025-04-04 | 0.97 | 696 | 45% | +11.5% | -1.9% | 10% | 0% | 141 | 17.2 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +17.4% | -36.1% | 2026-12-31 | 0.91 | 620 | 47% | +11.8% | -2.0% | 10% | 1% | 142 | 15.1 |
| 20/15/15/10/15/10 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +17.1% | -34.9% | 2025-04-21 | 0.91 | 594 | 47% | +11.6% | -1.6% | 10% | 1% | 140 | 14.4 |
| 20/15/15/10/15/10 | month-end | Caution/Exit | +18.2% | -33.1% | 2026-11-20 | 0.98 | 700 | 50% | +17.9% | +0.2% | 14% | 2% | 184 | 22.2 |
| 20/15/15/10/15/10 | month-end | Caution/Exit or TCB L3 | +18.6% | -33.4% | 2025-04-08 | 1.01 | 715 | 51% | +16.3% | +0.4% | 13% | 1% | 170 | 21.1 |
| 50/50/0/0/0/0 | daily | Caution/Exit | +21.0% | -41.2% | 2026-11-25 | 1.00 | 1305 | 36% | +8.1% | -3.0% | 7% | 0% | 81 | 18.1 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | +21.0% | -35.9% | 2025-04-08 | 1.01 | 1143 | 38% | +8.8% | -2.6% | 8% | 0% | 88 | 17.3 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | +22.1% | -36.3% | 2025-04-21 | 1.05 | 837 | 42% | +12.1% | -2.8% | 10% | 0% | 114 | 16.3 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +21.2% | -38.6% | 2025-04-21 | 1.02 | 746 | 43% | +11.2% | -2.7% | 10% | 0% | 115 | 15.0 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | +22.1% | -31.4% | 2026-11-25 | 1.04 | 684 | 45% | +14.3% | -2.3% | 13% | 1% | 137 | 16.1 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +20.7% | -32.9% | 2025-04-08 | 1.00 | 636 | 45% | +12.5% | -2.9% | 12% | 1% | 131 | 14.6 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +20.9% | -35.3% | 2025-04-11 | 0.97 | 626 | 46% | +13.3% | -2.0% | 11% | 1% | 131 | 14.1 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +20.8% | -36.6% | 2025-04-11 | 0.97 | 581 | 49% | +13.2% | -0.6% | 11% | 1% | 131 | 13.2 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | +21.8% | -31.9% | 2025-04-08 | 1.01 | 637 | 49% | +19.3% | -0.4% | 15% | 2% | 168 | 18.5 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | +22.7% | -32.9% | 2025-04-08 | 1.04 | 646 | 50% | +17.5% | -0.4% | 14% | 1% | 155 | 17.4 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit | +19.7% | -46.0% | 2026-11-23 | 0.96 | 1345 | 36% | +7.4% | -3.0% | 7% | 0% | 82 | 18.8 |
| 35/35/25/2.5/2.5/0 | daily | Caution/Exit or TCB L3 | +19.5% | -39.3% | 2026-11-23 | 0.95 | 1188 | 37% | +8.0% | -2.6% | 7% | 0% | 88 | 18.0 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit | +20.4% | -39.7% | 2026-11-20 | 0.98 | 854 | 42% | +11.8% | -3.0% | 10% | 0% | 113 | 16.6 |
| 35/35/25/2.5/2.5/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +19.7% | -36.6% | 2025-04-21 | 0.97 | 759 | 42% | +10.5% | -3.0% | 10% | 0% | 114 | 15.1 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit | +20.5% | -33.9% | 2026-11-25 | 0.98 | 703 | 45% | +14.3% | -2.6% | 13% | 1% | 139 | 16.8 |
| 35/35/25/2.5/2.5/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +19.2% | -35.1% | 2025-04-08 | 0.94 | 654 | 44% | +12.3% | -3.5% | 11% | 0% | 132 | 15.1 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +20.8% | -39.2% | 2026-11-23 | 0.97 | 624 | 45% | +12.7% | -2.0% | 11% | 1% | 135 | 14.4 |
| 35/35/25/2.5/2.5/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +20.7% | -37.9% | 2026-12-21 | 0.96 | 585 | 48% | +12.3% | -1.2% | 11% | 1% | 133 | 13.5 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit | +20.1% | -35.2% | 2026-11-20 | 0.96 | 655 | 50% | +18.9% | -0.2% | 14% | 2% | 174 | 19.7 |
| 35/35/25/2.5/2.5/0 | month-end | Caution/Exit or TCB L3 | +20.5% | -35.1% | 2025-04-08 | 0.98 | 668 | 50% | +17.4% | +0.1% | 13% | 1% | 159 | 18.5 |
| 22/35/24/6/7/6 | daily | Caution/Exit | +18.8% | -42.7% | 2026-11-20 | 0.95 | 1370 | 36% | +7.3% | -2.9% | 7% | 0% | 83 | 19.6 |
| 22/35/24/6/7/6 | daily | Caution/Exit or TCB L3 | +18.6% | -38.0% | 2025-04-08 | 0.94 | 1221 | 38% | +7.8% | -2.6% | 7% | 0% | 90 | 18.9 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit | +19.8% | -38.0% | 2026-11-20 | 0.98 | 864 | 42% | +11.1% | -3.3% | 9% | 0% | 114 | 17.0 |
| 22/35/24/6/7/6 | daily, 3-day confirmation | Caution/Exit or TCB L3 | +19.0% | -35.9% | 2025-04-21 | 0.96 | 766 | 42% | +10.1% | -3.5% | 9% | 0% | 116 | 15.5 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit | +19.1% | -34.9% | 2026-11-20 | 0.96 | 719 | 44% | +12.9% | -3.2% | 11% | 1% | 138 | 17.0 |
| 22/35/24/6/7/6 | daily, 5-day confirmation | Caution/Exit or TCB L3 | +18.2% | -35.5% | 2025-04-08 | 0.93 | 660 | 44% | +11.7% | -3.5% | 10% | 1% | 134 | 15.4 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | +19.1% | -36.6% | 2018-12-24 | 0.93 | 629 | 45% | +12.1% | -2.3% | 10% | 1% | 138 | 14.9 |
| 22/35/24/6/7/6 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | +18.9% | -39.4% | 2019-01-14 | 0.91 | 600 | 46% | +11.9% | -1.8% | 10% | 1% | 136 | 14.1 |
| 22/35/24/6/7/6 | month-end | Caution/Exit | +20.0% | -33.4% | 2026-11-20 | 0.98 | 675 | 48% | +18.0% | -0.7% | 14% | 2% | 174 | 20.2 |
| 22/35/24/6/7/6 | month-end | Caution/Exit or TCB L3 | +19.5% | -33.6% | 2025-04-08 | 0.96 | 687 | 49% | +16.5% | -0.5% | 13% | 1% | 161 | 19.0 |
| S&P 500 | | | +7.0% | -53.9% | 2009-03-09 | 0.47 | | | | | | | | |

**Calendar years (daily cadence, exit on Caution/Exit):**

| Year | 20/15/15/10/15/10 | 50/50/0/0/0/0 | 35/35/25/2.5/2.5/0 | 22/35/24/6/7/6 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -6.2% | -6.3% | -6.1% | -6.1% | -38.5% |
| 2009 | +34.3% | +31.2% | +32.9% | +31.5% | +23.5% |
| 2010 | +54.2% | +52.1% | +55.2% | +47.0% | +12.8% |
| 2011 | +5.6% | -3.5% | +4.7% | +9.1% | -0.0% |
| 2012 | +4.3% | +14.9% | +7.3% | +1.8% | +13.4% |
| 2013 | +53.6% | +73.2% | +57.2% | +56.1% | +29.6% |
| 2014 | +22.1% | +22.4% | +20.9% | +26.1% | +11.4% |
| 2015 | +11.7% | +13.7% | +11.4% | +14.5% | -0.7% |
| 2016 | +7.6% | +1.2% | +3.3% | +4.9% | +9.5% |
| 2017 | +51.7% | +60.0% | +60.4% | +62.6% | +19.4% |
| 2018 | +0.5% | +29.1% | +20.1% | +14.0% | -6.2% |
| 2019 | +43.3% | +50.9% | +39.1% | +37.6% | +28.9% |
| 2020 | +44.0% | +101.8% | +93.8% | +82.3% | +16.3% |
| 2021 | +32.6% | +31.8% | +33.7% | +32.6% | +26.9% |
| 2022 | -13.7% | -16.7% | -15.8% | -15.5% | -19.4% |
| 2023 | +25.7% | +36.2% | +33.3% | +27.5% | +24.2% |
| 2024 | +48.1% | +45.4% | +62.2% | +43.5% | +23.3% |
| 2025 | +19.1% | +19.9% | +21.3% | +23.7% | +16.4% |
| 2026 | +13.3% | +8.2% | -4.0% | +4.2% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 252 trading days, daily cadence, exit on Caution/Exit, breaker on):

| Weights | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-21 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20/15/15/10/15/10 | +13.4% | +35.7% | +63.1% | +9.2% | +74.1% |  | +39.1% |
| 50/50/0/0/0/0 | +11.6% | +37.5% | +132.0% | +10.9% | +76.4% |  | +53.7% |
| 35/35/25/2.5/2.5/0 | +11.0% | +27.4% | +124.8% | +12.7% | +78.8% |  | +51.0% |
| 22/35/24/6/7/6 | +11.3% | +31.2% | +105.4% | +8.6% | +79.6% |  | +47.2% |
| S&P 500 | +38.8% | +26.2% | +65.0% | +13.1% | +40.0% |  | +36.6% |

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
