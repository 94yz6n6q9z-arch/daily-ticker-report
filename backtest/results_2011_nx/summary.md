# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 05:44 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1830 tickers with prices · 531 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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


**Universe: no sector/industry exclusions** — every name with fundamentals, one pool, the same rules.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +25.0% | -44.4% | 2026-11-23 | 1.08 | 1188 | 37% | +7.6% | -2.8% | 7% | 0% | 57 / 97 | 21.1 | 36 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.4% | -42.7% | 2026-11-23 | 1.09 | 1188 | 37% | +7.6% | -2.8% | 7% | 0% | 57 / 97 | 21.1 | 36 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -38.1% | 2026-12-16 | 1.09 | 1058 | 39% | +8.3% | -2.4% | 8% | 0% | 68 / 105 | 20.3 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -38.8% | 2026-11-20 | 1.12 | 705 | 43% | +12.2% | -2.6% | 11% | 1% | 100 / 146 | 18.8 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -36.1% | 2026-11-20 | 1.13 | 705 | 43% | +12.2% | -2.6% | 11% | 1% | 100 / 146 | 18.8 | 36 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -36.6% | 2025-04-21 | 1.13 | 643 | 44% | +10.9% | -2.7% | 11% | 0% | 103 / 146 | 17.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.9% | -33.5% | 2026-11-20 | 1.11 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -31.5% | 2025-04-07 | 1.12 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -33.6% | 2025-04-08 | 1.12 | 561 | 47% | +12.8% | -1.9% | 12% | 1% | 119 / 165 | 16.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.0% | -30.4% | 2025-04-07 | 1.15 | 711 | 47% | +14.1% | -1.4% | 12% | 2% | 127 / 176 | 22.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.1% | -30.3% | 2025-04-07 | 1.16 | 725 | 48% | +14.1% | -1.2% | 12% | 2% | 129 / 177 | 23.4 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.6% | -29.6% | 2025-04-04 | 1.11 | 559 | 49% | +24.3% | -0.3% | 15% | 4% | 167 / 287 | 29.4 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.0% | -31.8% | 2023-05-02 | 1.13 | 541 | 48% | +21.8% | -0.8% | 16% | 3% | 151 / 253 | 25.0 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.5% | -32.8% | 2026-11-20 | 1.12 | 574 | 47% | +17.4% | -1.4% | 14% | 2% | 133 / 203 | 21.3 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.3% | -31.5% | 2026-11-20 | 1.12 | 580 | 47% | +17.0% | -1.6% | 14% | 3% | 132 / 197 | 20.9 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.8% | -32.1% | 2026-11-20 | 1.11 | 608 | 47% | +15.9% | -2.1% | 13% | 3% | 133 / 193 | 21.5 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.2% | -29.0% | 2025-04-07 | 1.09 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -35.6% | 2019-10-02 | 0.99 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.3% | -34.0% | 2023-02-21 | 1.06 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.3% | -39.5% | 2022-09-26 | 1.04 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.4% | -28.8% | 2026-11-05 | 1.00 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.5% | -29.5% | 2026-11-20 | 1.06 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.3% | -28.8% | 2026-11-05 | 0.99 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.4% | -28.0% | 2019-01-16 | 1.05 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +32.7% | -36.1% | 2023-05-02 | 1.20 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.5% | -31.5% | 2025-04-07 | 1.15 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +27.4% | -31.5% | 2025-04-07 | 1.13 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.1% | -31.5% | 2025-04-07 | 1.10 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.1% | -31.5% | 2025-04-07 | 1.12 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.7% | -31.9% | 2025-04-21 | 1.19 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.1% | -31.5% | 2025-04-07 | 1.14 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.7% | -32.6% | 2025-04-21 | 1.20 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.9% | -32.7% | 2025-04-21 | 1.20 | 675 | 46% | +14.2% | -1.8% | 12% | 2% | 113 / 162 | 19.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.4% | -31.5% | 2025-04-07 | 1.12 | 689 | 47% | +14.0% | -1.3% | 12% | 2% | 102 / 153 | 19.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.6% | -33.5% | 2020-04-03 | 1.18 | 689 | 47% | +14.0% | -1.3% | 12% | 2% | 102 / 153 | 19.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.3% | -34.6% | 2020-04-03 | 1.19 | 689 | 47% | +14.0% | -1.3% | 12% | 2% | 102 / 153 | 19.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.5% | -34.6% | 2020-04-03 | 1.19 | 689 | 47% | +14.0% | -1.3% | 12% | 2% | 102 / 153 | 19.1 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +27.0% | -31.5% | 2025-04-07 | 1.13 | 596 | 46% | +14.8% | -1.8% | 13% | 2% | 126 / 174 | 18.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +33.5% | -31.5% | 2025-04-07 | 1.26 | 596 | 46% | +14.8% | -1.8% | 13% | 2% | 126 / 174 | 18.8 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.7% | -31.5% | 2025-04-07 | 1.25 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +26.3% | -36.1% | 2023-05-02 | 1.07 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +28.1% | -36.1% | 2023-05-02 | 1.12 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.7% | -34.4% | 2023-02-21 | 1.09 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +26.3% | -36.1% | 2023-05-02 | 1.07 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +27.9% | -36.1% | 2023-05-02 | 1.11 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +27.1% | -31.5% | 2025-04-07 | 1.11 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +33.6% | -31.5% | 2025-04-07 | 1.23 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +35.6% | -31.5% | 2025-04-07 | 1.28 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +32.7% | -31.5% | 2025-04-07 | 1.25 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +33.6% | -31.5% | 2025-04-07 | 1.23 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.4% | -31.5% | 2025-04-07 | 1.28 | 586 | 46% | +14.9% | -1.8% | 13% | 2% | 125 / 173 | 18.6 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -38.0% | 2026-11-23 | 1.04 | 548 | 46% | +13.1% | -1.9% | 11% | 1% | 126 / 165 | 16.6 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -34.9% | 2026-11-20 | 1.06 | 548 | 46% | +13.1% | -1.9% | 11% | 1% | 126 / 165 | 16.6 | 36 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -34.4% | 2026-12-21 | 1.09 | 520 | 49% | +13.1% | -0.4% | 12% | 1% | 124 / 162 | 15.4 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.4% | -33.5% | 2026-11-20 | 1.07 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.6% | -31.9% | 2026-11-20 | 1.07 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.3% | 2025-04-08 | 1.10 | 602 | 49% | +16.5% | -0.5% | 13% | 1% | 123 / 184 | 20.2 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.6% | -29.3% | 2026-11-20 | 1.03 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.2% | -34.3% | 2019-10-02 | 0.92 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.1% | -29.5% | 2018-12-24 | 1.02 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.7% | -34.9% | 2020-03-18 | 1.03 | 596 | 49% | +17.8% | -0.3% | 14% | 2% | 152 / 199 | 21.6 | 36 |
| 50/50/0/0/0/0 | daily | Caution/Exit | drift | storm | +25.7% | -41.9% | 2026-11-23 | 1.11 | 1448 | 37% | +7.8% | -2.9% | 7% | 0% | 56 / 97 | 25.5 | 47 |
| 50/50/0/0/0/0 | daily | Caution/Exit | monthly EW | storm | +25.0% | -40.1% | 2026-11-23 | 1.12 | 1448 | 37% | +7.8% | -2.9% | 7% | 0% | 56 / 97 | 25.5 | 47 |
| 50/50/0/0/0/0 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -33.2% | 2026-11-23 | 1.13 | 1273 | 39% | +8.4% | -2.5% | 8% | 0% | 66 / 105 | 24.4 | 47 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.0% | -37.0% | 2026-11-20 | 1.15 | 871 | 44% | +12.2% | -2.3% | 11% | 1% | 103 / 147 | 23.4 | 47 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -33.3% | 2026-11-20 | 1.16 | 871 | 44% | +12.2% | -2.3% | 11% | 1% | 103 / 147 | 23.4 | 47 |
| 50/50/0/0/0/0 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -33.8% | 2025-04-21 | 1.16 | 788 | 45% | +11.1% | -2.2% | 11% | 0% | 105 / 148 | 21.3 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -31.3% | 2025-04-08 | 1.15 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -30.4% | 2025-04-08 | 1.18 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.2% | 2025-04-08 | 1.17 | 686 | 47% | +12.9% | -1.5% | 12% | 1% | 121 / 168 | 21.1 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.0% | -27.2% | 2018-12-24 | 1.15 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -33.5% | 2019-10-02 | 1.05 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.1% | -32.1% | 2023-05-02 | 1.12 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.9% | -39.7% | 2022-09-26 | 1.08 | 718 | 48% | +14.9% | -1.2% | 13% | 2% | 126 / 177 | 23.2 | 47 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -33.7% | 2025-04-21 | 1.12 | 661 | 47% | +13.5% | -1.5% | 12% | 1% | 124 / 165 | 20.0 | 47 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -32.2% | 2025-04-21 | 1.13 | 661 | 47% | +13.5% | -1.5% | 12% | 1% | 124 / 165 | 20.0 | 47 |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -32.9% | 2025-04-21 | 1.15 | 620 | 50% | +13.4% | -0.2% | 13% | 0% | 125 / 164 | 18.6 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | drift | storm | +26.1% | -31.1% | 2026-11-20 | 1.11 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm | +25.4% | -28.2% | 2025-04-08 | 1.13 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -28.2% | 2025-04-08 | 1.16 | 720 | 51% | +17.4% | +0.8% | 14% | 1% | 148 / 188 | 24.7 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.4% | -28.3% | 2018-12-24 | 1.09 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.2% | -33.6% | 2019-10-02 | 0.99 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | trend half | +23.2% | -29.5% | 2018-12-24 | 1.09 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| 50/50/0/0/0/0 | month-end | Caution/Exit | monthly EW | none | +26.9% | -35.0% | 2020-03-18 | 1.09 | 709 | 52% | +18.8% | +0.9% | 15% | 2% | 153 / 204 | 26.4 | 47 |
| G10.Q75 | daily | Caution/Exit | drift | storm | +25.1% | -46.1% | 2026-11-23 | 1.08 | 1172 | 37% | +7.6% | -2.7% | 7% | 0% | 58 / 98 | 20.9 | 36 |
| G10.Q75 | daily | Caution/Exit | monthly EW | storm | +24.5% | -44.5% | 2026-11-23 | 1.08 | 1172 | 37% | +7.6% | -2.7% | 7% | 0% | 58 / 98 | 20.9 | 36 |
| G10.Q75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -37.7% | 2026-12-16 | 1.10 | 1041 | 39% | +8.4% | -2.4% | 8% | 0% | 69 / 105 | 20.0 | 36 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.3% | -40.5% | 2026-11-20 | 1.13 | 700 | 44% | +12.3% | -2.2% | 11% | 1% | 101 / 146 | 18.7 | 36 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -38.0% | 2026-11-20 | 1.15 | 700 | 44% | +12.3% | -2.2% | 11% | 1% | 101 / 146 | 18.7 | 36 |
| G10.Q75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.1% | 2025-04-21 | 1.14 | 631 | 45% | +11.2% | -2.2% | 11% | 0% | 104 / 147 | 17.0 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -32.4% | 2025-04-07 | 1.15 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -31.2% | 2025-04-07 | 1.17 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -33.0% | 2025-04-08 | 1.14 | 543 | 48% | +13.4% | -1.2% | 13% | 1% | 121 / 167 | 16.6 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -28.5% | 2025-04-07 | 1.13 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -36.4% | 2019-10-02 | 1.02 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -30.2% | 2023-02-21 | 1.10 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.6% | -38.5% | 2022-09-26 | 1.09 | 569 | 48% | +15.3% | -1.2% | 14% | 2% | 127 / 176 | 18.3 | 36 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.9% | -39.3% | 2026-11-23 | 1.07 | 547 | 46% | +13.1% | -1.9% | 12% | 1% | 126 / 166 | 16.6 | 36 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -36.2% | 2026-11-20 | 1.09 | 547 | 46% | +13.1% | -1.9% | 12% | 1% | 126 / 166 | 16.6 | 36 |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -34.4% | 2026-12-21 | 1.13 | 516 | 49% | +13.5% | -0.2% | 12% | 1% | 125 / 165 | 15.5 | 36 |
| G10.Q75 | month-end | Caution/Exit | drift | storm | +25.8% | -34.3% | 2026-11-20 | 1.08 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm | +25.0% | -32.9% | 2026-11-20 | 1.08 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G10.Q75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -29.0% | 2025-04-08 | 1.11 | 597 | 49% | +16.6% | -0.3% | 14% | 2% | 123 / 184 | 20.0 | 36 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -30.3% | 2026-11-20 | 1.04 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.4% | -34.6% | 2019-10-02 | 0.93 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -30.3% | 2026-11-20 | 1.04 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G10.Q75 | month-end | Caution/Exit | monthly EW | none | +26.4% | -35.2% | 2020-03-18 | 1.05 | 592 | 49% | +17.6% | -0.2% | 14% | 2% | 152 / 197 | 21.3 | 36 |
| G15.Q75.G67.V75 | daily | Caution/Exit | drift | storm | +23.9% | -39.7% | 2026-11-20 | 1.07 | 928 | 37% | +8.0% | -2.7% | 7% | 0% | 58 / 101 | 17.1 | 28 |
| G15.Q75.G67.V75 | daily | Caution/Exit | monthly EW | storm | +23.1% | -37.9% | 2026-11-20 | 1.08 | 928 | 37% | +8.0% | -2.7% | 7% | 0% | 58 / 101 | 17.1 | 28 |
| G15.Q75.G67.V75 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -43.2% | 2019-10-02 | 1.05 | 828 | 39% | +8.7% | -2.5% | 8% | 0% | 70 / 108 | 16.5 | 28 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.0% | -48.2% | 2019-09-27 | 1.05 | 550 | 42% | +12.9% | -3.0% | 11% | 0% | 102 / 149 | 15.0 | 28 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.3% | -46.6% | 2019-09-27 | 1.06 | 550 | 42% | +12.9% | -3.0% | 11% | 0% | 102 / 149 | 15.0 | 28 |
| G15.Q75.G67.V75 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -45.9% | 2019-09-27 | 1.04 | 498 | 43% | +11.4% | -3.0% | 11% | 0% | 104 / 150 | 13.8 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.3% | -45.8% | 2019-10-02 | 1.04 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.6% | -44.4% | 2019-10-02 | 1.05 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -40.5% | 2019-10-02 | 1.05 | 428 | 46% | +13.8% | -2.2% | 12% | 1% | 121 / 171 | 13.5 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -44.0% | 2019-10-02 | 1.08 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.9% | -44.3% | 2019-10-02 | 1.05 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.0% | -46.1% | 2019-10-02 | 1.03 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.8% | -55.3% | 2020-03-20 | 0.94 | 449 | 44% | +15.7% | -2.8% | 13% | 2% | 124 / 178 | 14.6 | 28 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.8% | -54.2% | 2019-10-02 | 1.00 | 418 | 45% | +14.4% | -2.4% | 12% | 0% | 126 / 171 | 13.2 | 28 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.5% | -52.4% | 2019-10-02 | 1.02 | 418 | 45% | +14.4% | -2.4% | 12% | 0% | 126 / 171 | 13.2 | 28 |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -46.8% | 2019-10-02 | 1.06 | 394 | 47% | +14.1% | -1.7% | 13% | 1% | 120 / 167 | 12.2 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | drift | storm | +23.2% | -46.4% | 2020-03-12 | 1.03 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm | +22.1% | -45.3% | 2020-03-12 | 1.02 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -44.8% | 2020-04-09 | 1.07 | 456 | 48% | +17.5% | -0.6% | 14% | 1% | 123 / 189 | 15.9 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.6% | -44.9% | 2019-10-02 | 1.03 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.9% | -45.6% | 2019-10-02 | 0.99 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -45.6% | 2020-03-18 | 1.02 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| G15.Q75.G67.V75 | month-end | Caution/Exit | monthly EW | none | +22.9% | -52.1% | 2020-03-18 | 0.97 | 460 | 48% | +18.4% | -0.7% | 15% | 1% | 151 / 201 | 17.0 | 28 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +14.9% | +17.4% | +18.5% | +14.9% | +13.4% |
| 2013 | +50.5% | +49.6% | +50.7% | +53.7% | +29.6% |
| 2014 | +16.2% | +16.4% | +16.3% | +15.6% | +11.4% |
| 2015 | +10.8% | +12.5% | +14.1% | +13.4% | -0.7% |
| 2016 | +6.1% | +5.4% | +2.8% | +9.6% | +9.5% |
| 2017 | +59.4% | +56.1% | +61.8% | +58.2% | +19.4% |
| 2018 | +13.3% | +15.7% | +10.9% | -3.1% | -6.2% |
| 2019 | +36.5% | +41.0% | +34.6% | +4.6% | +28.9% |
| 2020 | +77.9% | +76.8% | +82.9% | +57.7% | +16.3% |
| 2021 | +38.7% | +29.5% | +37.0% | +39.2% | +26.9% |
| 2022 | -13.7% | -14.2% | -13.8% | -12.0% | -19.4% |
| 2023 | +30.1% | +40.4% | +41.3% | +32.9% | +24.2% |
| 2024 | +44.6% | +43.9% | +46.9% | +47.5% | +23.3% |
| 2025 | +39.2% | +26.7% | +37.4% | +38.1% | +16.4% |
| 2026 | +1.5% | +15.3% | +5.1% | +12.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +8.4% | +11.1% | +8.8% | +9.9% | +13.4% |
| 2013 | +48.6% | +54.8% | +48.3% | +50.8% | +29.6% |
| 2014 | +23.0% | +22.3% | +24.3% | +22.8% | +11.4% |
| 2015 | +8.2% | +10.1% | +7.8% | +7.0% | -0.7% |
| 2016 | -4.6% | -4.0% | -2.9% | -2.1% | +9.5% |
| 2017 | +55.8% | +53.7% | +56.0% | +55.6% | +19.4% |
| 2018 | +9.2% | +10.1% | +10.1% | -3.7% | -6.2% |
| 2019 | +41.9% | +45.6% | +42.5% | -0.1% | +28.9% |
| 2020 | +73.4% | +74.8% | +76.9% | +57.1% | +16.3% |
| 2021 | +33.5% | +27.3% | +32.3% | +36.0% | +26.9% |
| 2022 | -12.5% | -13.8% | -13.8% | -11.1% | -19.4% |
| 2023 | +30.3% | +34.5% | +31.6% | +38.5% | +24.2% |
| 2024 | +49.4% | +46.5% | +47.2% | +48.8% | +23.3% |
| 2025 | +35.1% | +27.0% | +32.4% | +37.4% | +16.4% |
| 2026 | +3.2% | +14.0% | +6.3% | +16.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | 50/50/0/0/0/0 | G10.Q75 | G15.Q75.G67.V75 | S&P 500 |
|---|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +14.8% | +17.8% | +18.4% | +14.9% | +13.4% |
| 2013 | +50.9% | +49.6% | +50.8% | +54.6% | +29.6% |
| 2014 | +21.2% | +20.6% | +21.5% | +21.8% | +11.4% |
| 2015 | +10.1% | +11.7% | +13.4% | +12.2% | -0.7% |
| 2016 | +5.9% | +5.0% | +2.4% | +9.2% | +9.5% |
| 2017 | +61.8% | +58.4% | +63.6% | +61.2% | +19.4% |
| 2018 | +12.8% | +16.3% | +10.8% | -3.9% | -6.2% |
| 2019 | +35.1% | +41.1% | +33.4% | +4.4% | +28.9% |
| 2020 | +84.4% | +83.7% | +89.4% | +65.2% | +16.3% |
| 2021 | +38.5% | +30.0% | +37.0% | +39.1% | +26.9% |
| 2022 | -14.2% | -14.9% | -14.3% | -12.4% | -19.4% |
| 2023 | +29.6% | +39.7% | +40.5% | +33.5% | +24.2% |
| 2024 | +46.8% | +44.1% | +48.8% | +46.4% | +23.3% |
| 2025 | +38.7% | +26.5% | +36.7% | +35.5% | +16.4% |
| 2026 | +1.9% | +12.6% | +6.4% | +14.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +48.5% | +120.2% | +34.5% | +82.5% |  | +71.4% |
| G15.Q75.G67 | daily | monthly EW | storm | +50.2% | +117.2% | +36.1% | +80.9% |  | +71.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +48.5% | +126.1% | +37.8% | +74.9% |  | +71.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +49.8% | +119.3% | +37.9% | +72.8% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +45.9% | +129.9% | +30.6% | +78.6% |  | +71.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +47.2% | +123.6% | +31.1% | +75.8% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +55.0% | +119.0% | +28.6% | +67.5% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +56.7% | +115.1% | +28.6% | +67.2% |  | +66.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +54.0% | +119.9% | +34.2% | +56.1% |  | +66.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +47.2% | +130.1% | +34.2% | +64.1% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +44.8% | +132.6% | +34.2% | +71.1% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +45.7% | +123.6% | +34.2% | +70.4% |  | +68.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +44.3% | +120.3% | +30.9% | +75.7% |  | +67.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.2% | +98.3% | +28.7% | +54.9% |  | +52.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.0% | +75.3% | +26.2% | +35.7% |  | +37.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +33.3% | +110.8% | +26.9% | +59.5% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +56.4% | +151.6% | +36.0% | +85.8% |  | +82.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +19.0% | +77.3% | +26.2% | +46.3% |  | +42.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +25.6% | +95.9% | +32.9% | +43.9% |  | +49.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +19.0% | +70.7% | +23.4% | +46.3% |  | +39.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +20.1% | +91.0% | +21.8% | +36.7% |  | +42.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +84.3% | +188.6% | +31.9% | +129.6% |  | +108.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +58.5% | +138.7% | +27.3% | +105.1% |  | +82.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +59.8% | +130.8% | +30.5% | +80.9% |  | +75.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +42.4% | +110.3% | +31.1% | +66.2% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +42.2% | +120.1% | +31.1% | +79.6% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +59.0% | +161.1% | +31.1% | +105.5% |  | +89.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +41.9% | +130.1% | +31.1% | +94.3% |  | +74.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +58.7% | +172.3% | +31.1% | +121.8% |  | +96.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +63.8% | +170.9% | +31.1% | +119.3% |  | +96.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +53.4% | +122.5% | +31.1% | +73.5% |  | +70.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +78.5% | +151.8% | +31.1% | +90.5% |  | +88.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +78.2% | +161.3% | +31.1% | +99.8% |  | +92.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +83.2% | +158.7% | +31.1% | +101.4% |  | +93.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +47.2% | +123.6% | +43.3% | +75.8% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +84.3% | +188.6% | +43.3% | +129.6% |  | +111.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +84.3% | +188.6% | +31.1% | +129.6% |  | +108.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +47.2% | +123.6% | +31.9% | +75.8% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +47.2% | +123.6% | +63.8% | +75.8% |  | +77.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +47.2% | +123.6% | +22.2% | +75.8% |  | +67.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +47.2% | +123.6% | +31.9% | +75.8% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +47.2% | +123.6% | +60.1% | +75.8% |  | +76.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +47.2% | +123.6% | +45.9% | +75.8% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +84.3% | +188.6% | +45.9% | +129.6% |  | +112.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +84.3% | +188.6% | +81.3% | +129.6% |  | +120.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +84.3% | +188.6% | +32.0% | +129.6% |  | +108.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +84.3% | +188.6% | +45.9% | +129.6% |  | +112.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +84.3% | +188.6% | +77.1% | +129.6% |  | +119.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +42.4% | +131.8% | +30.4% | +63.1% |  | +66.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +43.0% | +128.8% | +31.0% | +60.5% |  | +65.8% |
| G15.Q75.G67 | month-end | drift | storm | +50.8% | +130.9% | +29.9% | +85.0% |  | +74.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +51.5% | +122.4% | +31.2% | +75.6% |  | +70.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +30.9% | +96.0% | +27.3% | +55.9% |  | +52.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +12.7% | +72.2% | +23.4% | +37.7% |  | +36.5% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +34.5% | +109.0% | +30.8% | +60.3% |  | +58.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +59.4% | +151.6% | +39.2% | +85.1% |  | +83.8% |
| 50/50/0/0/0/0 | daily | drift | storm | +55.3% | +112.2% | +34.2% | +73.5% |  | +68.8% |
| 50/50/0/0/0/0 | daily | monthly EW | storm | +56.1% | +109.6% | +34.6% | +74.8% |  | +68.8% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | drift | storm | +53.2% | +118.0% | +42.7% | +67.9% |  | +70.4% |
| 50/50/0/0/0/0 | daily, 3-day confirmation | monthly EW | storm | +53.6% | +111.6% | +42.3% | +67.8% |  | +68.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | drift | storm | +52.2% | +122.5% | +41.3% | +68.9% |  | +71.2% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm | +51.8% | +116.8% | +41.9% | +68.7% |  | +69.8% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.3% | +93.1% | +36.7% | +53.2% |  | +54.1% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.5% | +71.4% | +31.6% | +38.5% |  | +39.5% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | trend half | +37.4% | +105.3% | +33.3% | +57.1% |  | +58.3% |
| 50/50/0/0/0/0 | daily, 5-day confirmation | monthly EW | none | +60.9% | +144.0% | +45.5% | +76.9% |  | +81.8% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.5% | +127.2% | +31.2% | +64.1% |  | +69.5% |
| 50/50/0/0/0/0 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +54.5% | +125.4% | +31.5% | +65.4% |  | +69.2% |
| 50/50/0/0/0/0 | month-end | drift | storm | +55.4% | +127.5% | +34.9% | +74.5% |  | +73.1% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm | +55.9% | +119.5% | +35.7% | +69.9% |  | +70.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend half | +35.8% | +94.9% | +30.8% | +52.8% |  | +53.6% |
| 50/50/0/0/0/0 | month-end | monthly EW | storm + trend out | +17.9% | +72.3% | +26.0% | +36.8% |  | +38.3% |
| 50/50/0/0/0/0 | month-end | monthly EW | trend half | +39.6% | +108.1% | +33.2% | +56.8% |  | +59.4% |
| 50/50/0/0/0/0 | month-end | monthly EW | none | +64.2% | +149.1% | +42.1% | +78.7% |  | +83.5% |
| G10.Q75 | daily | drift | storm | +47.3% | +122.7% | +35.2% | +77.1% |  | +70.6% |
| G10.Q75 | daily | monthly EW | storm | +48.9% | +119.4% | +36.6% | +76.3% |  | +70.3% |
| G10.Q75 | daily, 3-day confirmation | drift | storm | +45.2% | +134.4% | +45.0% | +70.2% |  | +73.7% |
| G10.Q75 | daily, 3-day confirmation | monthly EW | storm | +46.4% | +126.8% | +45.1% | +67.8% |  | +71.5% |
| G10.Q75 | daily, 5-day confirmation | drift | storm | +43.8% | +137.1% | +41.6% | +73.5% |  | +74.0% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm | +45.0% | +130.5% | +42.5% | +70.5% |  | +72.1% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.3% | +101.5% | +38.8% | +50.0% |  | +54.4% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.3% | +75.3% | +35.1% | +31.2% |  | +38.2% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | trend half | +31.3% | +114.1% | +35.3% | +54.4% |  | +58.8% |
| G10.Q75 | daily, 5-day confirmation | monthly EW | none | +54.0% | +159.4% | +46.1% | +80.2% |  | +84.9% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | drift | storm | +39.8% | +129.3% | +31.5% | +75.2% |  | +69.0% |
| G10.Q75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +40.5% | +126.4% | +32.0% | +74.7% |  | +68.4% |
| G10.Q75 | month-end | drift | storm | +51.8% | +136.0% | +31.3% | +82.2% |  | +75.3% |
| G10.Q75 | month-end | monthly EW | storm | +52.5% | +127.6% | +32.4% | +73.1% |  | +71.4% |
| G10.Q75 | month-end | monthly EW | storm + trend half | +31.6% | +98.7% | +28.4% | +53.2% |  | +53.0% |
| G10.Q75 | month-end | monthly EW | storm + trend out | +13.2% | +72.6% | +24.5% | +34.7% |  | +36.2% |
| G10.Q75 | month-end | monthly EW | trend half | +35.3% | +111.4% | +31.3% | +57.4% |  | +58.9% |
| G10.Q75 | month-end | monthly EW | none | +60.7% | +156.5% | +39.8% | +82.5% |  | +84.9% |
| G15.Q75.G67.V75 | daily | drift | storm | +20.7% | +110.3% | +40.7% | +88.3% |  | +65.0% |
| G15.Q75.G67.V75 | daily | monthly EW | storm | +21.6% | +104.7% | +42.9% | +86.7% |  | +64.0% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | drift | storm | +4.0% | +114.1% | +42.2% | +86.4% |  | +61.7% |
| G15.Q75.G67.V75 | daily, 3-day confirmation | monthly EW | storm | +4.5% | +106.3% | +42.0% | +85.2% |  | +59.5% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | drift | storm | +10.3% | +119.7% | +34.2% | +90.3% |  | +63.6% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm | +10.6% | +111.7% | +33.7% | +87.2% |  | +60.8% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend half | +4.8% | +94.4% | +31.9% | +64.9% |  | +49.0% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | storm + trend out | -0.9% | +77.8% | +29.9% | +44.4% |  | +37.8% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | trend half | +7.2% | +110.9% | +29.6% | +69.3% |  | +54.3% |
| G15.Q75.G67.V75 | daily, 5-day confirmation | monthly EW | none | +15.7% | +148.0% | +39.9% | +97.0% |  | +75.2% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | drift | storm | -8.0% | +142.2% | +37.5% | +69.0% |  | +60.2% |
| G15.Q75.G67.V75 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | -7.2% | +135.3% | +38.9% | +67.8% |  | +58.7% |
| G15.Q75.G67.V75 | month-end | drift | storm | +4.6% | +121.7% | +39.0% | +100.1% |  | +66.3% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm | +4.9% | +111.0% | +39.1% | +89.4% |  | +61.1% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend half | -0.5% | +91.5% | +34.9% | +68.6% |  | +48.6% |
| G15.Q75.G67.V75 | month-end | monthly EW | storm + trend out | -5.7% | +73.1% | +30.7% | +49.3% |  | +36.8% |
| G15.Q75.G67.V75 | month-end | monthly EW | trend half | +1.4% | +108.0% | +36.8% | +72.9% |  | +54.7% |
| G15.Q75.G67.V75 | month-end | monthly EW | none | +8.9% | +147.2% | +45.3% | +98.9% |  | +75.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.2% | -24.9% | -18.0% | -28.4% | -25.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -26.3% | -24.9% | -17.6% | -28.5% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.9% | -24.2% | -24.4% | -28.4% | -29.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.8% | -24.2% | -24.9% | -28.0% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.4% | -24.2% | -22.8% | -28.8% | -30.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -28.3% | -24.2% | -22.0% | -28.1% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -28.4% | -24.8% | -21.9% | -29.5% | -28.3% |
| G15.Q75.G67 | storm + trend half | -27.2% | -20.6% | -20.3% | -26.9% | -24.8% |
| G15.Q75.G67 | storm + trend out | -28.3% | -16.8% | -20.3% | -24.5% | -23.9% |
| G15.Q75.G67 | trend half | -29.1% | -25.4% | -29.6% | -27.1% | -24.8% |
| G15.Q75.G67 | none | -30.6% | -33.9% | -39.2% | -29.9% | -27.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.6% | -16.3% | -19.2% | -23.3% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.9% | -18.4% | -20.3% | -26.2% | -25.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.6% | -16.3% | -22.6% | -23.3% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -27.2% | -20.5% | -17.9% | -19.9% | -14.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 1x all | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x all | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | -26.8% | -24.3% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V stop-sized all | -26.8% | -25.0% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in V windows | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -26.8% | -24.5% | -20.3% | -29.6% | -27.6% |
| 50/50/0/0/0/0 | storm | -26.0% | -24.0% | -21.6% | -29.0% | -25.6% |
| 50/50/0/0/0/0 | storm + trend half | -27.2% | -20.3% | -21.6% | -25.6% | -23.2% |
| 50/50/0/0/0/0 | storm + trend out | -29.0% | -16.7% | -21.6% | -22.2% | -21.8% |
| 50/50/0/0/0/0 | trend half | -28.8% | -25.6% | -29.5% | -25.8% | -23.2% |
| 50/50/0/0/0/0 | none | -29.4% | -34.3% | -39.3% | -29.4% | -25.6% |
| G10.Q75 | storm | -27.4% | -24.3% | -21.1% | -29.3% | -27.6% |
| G10.Q75 | storm + trend half | -27.6% | -20.5% | -21.1% | -26.6% | -24.8% |
| G10.Q75 | storm + trend out | -28.4% | -16.8% | -21.1% | -24.1% | -23.9% |
| G10.Q75 | trend half | -29.5% | -25.3% | -28.6% | -26.8% | -24.8% |
| G10.Q75 | none | -31.3% | -33.7% | -38.2% | -29.7% | -27.6% |
| G15.Q75.G67.V75 | storm | -35.4% | -25.7% | -17.2% | -28.7% | -26.1% |
| G15.Q75.G67.V75 | storm + trend half | -31.3% | -21.6% | -17.2% | -25.7% | -22.7% |
| G15.Q75.G67.V75 | storm + trend out | -27.8% | -17.6% | -17.2% | -22.8% | -21.3% |
| G15.Q75.G67.V75 | trend half | -35.4% | -27.2% | -25.3% | -25.9% | -22.7% |
| G15.Q75.G67.V75 | none | -43.6% | -36.5% | -34.2% | -29.2% | -26.1% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 29%, median share of time held 37%, median round trips 5, median re-buy price vs the previous exit +29.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 39% | +6859% | +289% | 32% | -66% | -15% | +120% | +53% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 11 | 34% | +2860% | -7% | -2% | -59% | -27% | +45% | +23% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 10% | +1779% | +0% | 0% | -58% | -13% | +23% | +83% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 51% | +1578% | +223% | 42% | -51% | -14% | +104% | +19% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 7 | 39% | +892% | +77% | 25% | -44% | -19% | +132% | +28% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 5 | 23% | +891% | -54% | -33% | -62% | -41% | +58% | +50% |
| 8035.T | 2014-09-23 → 2022-04-13 | 7.6 | 3 | 3% | +864% | -25% | -13% | -47% | -14% | -3% | +512% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 35%, median share of time held 44%, median round trips 6, median re-buy price vs the previous exit +24.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 42% | +6859% | +255% | 30% | -66% | -15% | +120% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 37% | +3999% | +10% | 3% | -59% | -27% | +45% | +17% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 7 | 51% | +2997% | +238% | 35% | -63% | -13% | +215% | +30% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 4 | 31% | +2089% | +195% | 35% | -44% | -0% | +89% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 51% | +1578% | +223% | 42% | -51% | -14% | +104% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 4 | 48% | +1481% | +248% | 45% | -54% | -14% | +93% | +34% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +330% | 57% | -47% | -10% | +79% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 8 | 51% | +1184% | +149% | 36% | -34% | -13% | +97% | +16% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 4 | 9% | +916% | -40% | -22% | -67% | -25% | +0% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 40%, median share of time held 51%, median round trips 3, median re-buy price vs the previous exit +67.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 66% | +6859% | +276% | 31% | -66% | -23% | +277% | +249% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 48% | +3031% | +216% | 33% | -63% | -9% | +217% | +136% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +57% | 13% | -60% | -44% | +167% | +38% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 22% | +2385% | -53% | -23% | -65% | -32% | +5% | +447% |
| PWR | 2012-12-13 → 2026-12-31 | 14.0 | 3 | 15% | +2377% | +47% | 12% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 3 | 19% | +2038% | +75% | 18% | -44% | -5% | +85% | +322% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 30% | +1779% | +71% | 18% | -58% | -13% | +71% | +90% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 5 | 38% | +1622% | +80% | 21% | -64% | -10% | +64% | +67% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +816% | 80% | -51% | -14% | +609% | +16% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| APO | 2013-06-21 → 2025-07-31 | 12.1 | 5 | 39% | +1212% | +141% | 34% | -57% | -11% | +105% | +50% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 5 | 76% | +1196% | +469% | 68% | -47% | +1% | +122% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 71% | +986% | +408% | 68% | -51% | -14% | +243% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 72% | +931% | +259% | 55% | -68% | -20% | +68% | +38% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 37%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +36.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 62% | +6859% | +185% | 25% | -66% | -41% | +277% | +299% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 30% | +3376% | +714% | 59% | -72% | +22% | +159% | +131% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-09-30 | 13.7 | 4 | 37% | +3031% | +172% | 29% | -63% | -12% | +217% | +28% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 9 | 53% | +3002% | -20% | -6% | -60% | -44% | +167% | +55% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 22% | +2385% | -53% | -23% | -65% | -32% | +5% | +447% |
| PWR | 2012-12-13 → 2026-12-31 | 14.0 | 3 | 15% | +2377% | +47% | 12% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| 2330.TW | 2015-01-22 → 2026-12-31 | 11.9 | 2 | 15% | +2038% | +84% | 20% | -44% | -0% | +85% | +1061% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 10% | +1779% | +0% | 0% | -58% | -13% | +23% | +83% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 28% | +1625% | +122% | 28% | -64% | -10% | +64% | +17% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 48% | +1610% | +338% | 52% | -61% | -5% | +322% | +102% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 5 | 65% | +1497% | +722% | 76% | -51% | -14% | +609% | +15% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 52% | +1443% | +177% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 7 | 70% | +1196% | +272% | 51% | -47% | -7% | +56% | +23% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 55% | +1163% | +183% | 41% | -34% | -14% | +158% | +26% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 5 | 37% | +1112% | +123% | 32% | -57% | -11% | +90% | +50% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 8 | 67% | +986% | +277% | 56% | -51% | -14% | +196% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 34%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +35.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 47% | +6859% | +147% | 21% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 40% | +3999% | +2% | 1% | -59% | -27% | +101% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 19% | +2385% | -32% | -12% | -65% | -21% | +5% | +341% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 3 | 53% | +1997% | +413% | 54% | -53% | -9% | +145% | +125% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 10% | +1779% | +0% | 0% | -58% | -13% | +23% | +83% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 57% | +1578% | +462% | 61% | -51% | -14% | +243% | +12% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 27% | +1555% | +113% | 27% | -64% | -10% | +57% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 62% | +1303% | +591% | 73% | -58% | -16% | +140% | +17% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 47% | +1184% | +118% | 31% | -34% | -13% | +115% | +29% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| PWR | 2012-12-13 → 2025-02-19 | 12.2 | 2 | 12% | +1000% | +46% | 16% | -54% | +1% | +45% | +652% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 59% | +986% | +169% | 41% | -51% | -14% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 35%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +35.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 46% | +6859% | +161% | 23% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 40% | +3999% | +2% | 1% | -59% | -27% | +101% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 3 | 34% | +2677% | +206% | 34% | -63% | -6% | +215% | +326% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 19% | +2385% | -32% | -12% | -65% | -21% | +5% | +341% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 44% | +2351% | +238% | 38% | -69% | -23% | +131% | +12% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 10% | +1779% | +0% | 0% | -58% | -13% | +23% | +83% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 57% | +1578% | +462% | 61% | -51% | -14% | +243% | +12% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 27% | +1555% | +113% | 27% | -64% | -10% | +57% | +17% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 47% | +1184% | +118% | 31% | -34% | -13% | +115% | +29% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| PWR | 2012-12-13 → 2025-02-19 | 12.2 | 2 | 12% | +1000% | +46% | 16% | -54% | +1% | +45% | +652% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 59% | +986% | +169% | 41% | -51% | -14% | +104% | +12% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 47; median capture 27%, median share of time held 39%, median round trips 5, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 50% | +6859% | +244% | 29% | -66% | -15% | +148% | +36% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 38% | +3999% | -26% | -8% | -59% | -27% | +45% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| TDG | 2012-01-12 → 2024-11-27 | 12.9 | 4 | 36% | +2677% | +93% | 20% | -63% | -37% | +215% | +161% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +74% | +13% |
| 2330.TW | 2015-01-22 → 2026-11-09 | 11.8 | 2 | 14% | +2089% | +89% | 21% | -44% | -0% | +89% | +1061% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 6 | 23% | +1779% | +73% | 19% | -58% | -13% | +41% | +51% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 52% | +1578% | +260% | 45% | -51% | -14% | +104% | +19% |
| TPL | 2012-04-09 → 2019-07-17 | 7.3 | 3 | 27% | +1481% | +81% | 22% | -54% | -14% | +93% | +303% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +121% | 29% | -38% | -6% | +136% | +613% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 58% | +1456% | +88% | 23% | -48% | -23% | +54% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 24% | +1303% | +91% | 25% | -64% | -10% | +61% | +42% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |
| 0700.HK | 2012-08-23 → 2021-04-26 | 8.7 | 8 | 58% | +1196% | +340% | 58% | -47% | -10% | +83% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| PWR | 2012-12-13 → 2025-02-19 | 12.2 | 2 | 12% | +1000% | +46% | 16% | -54% | +1% | +45% | +652% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 54% | +986% | +28% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +267% | 56% | -68% | -10% | +68% | +31% |
| LITE | 2020-03-30 → 2026-10-22 | 6.6 | 2 | 3% | +916% | -19% | -9% | -67% | -19% | +0% | +1149% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 25, 2014: 30, 2015: 40, 2016: 31, 2017: 29, 2018: 30, 2019: 34, 2020: 32, 2021: 43, 2022: 40, 2023: 25, 2024: 40, 2025: 48, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NVDA | 2017-04-30 | 2026-04-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 63 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2017-01-31 | 2024-08-30 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| VEEV | 2017-03-31 | 2021-10-31 | 56 | 2017, 2018, 2019, 2020, 2021 |
| TDG | 2012-11-30 | 2025-08-31 | 56 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| PANW | 2015-05-31 | 2025-05-30 | 53 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2016-12-30 | 2021-08-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2023-10-31 | 46 | 2012, 2013, 2014, 2015, 2016, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-01-31 | 2018-11-30 | 36 | 2014, 2015, 2017, 2018 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| ODFL | 2012-11-30 | 2023-12-31 | 34 | 2012, 2013, 2014, 2015, 2022, 2023 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| ISRG | 2012-11-30 | 2025-07-31 | 34 | 2012, 2013, 2018, 2019, 2024, 2025 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-04-30 | 32 | 2012, 2013, 2016, 2017, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ILMN | 2014-02-28 | 2019-09-30 | 31 | 2014, 2015, 2019 |
| CRWD | 2021-09-30 | 2026-12-31 | 31 | 2021, 2022, 2024, 2025, 2026 |
| MDB | 2020-01-31 | 2022-07-31 | 31 | 2020, 2021, 2022 |
| MA | 2012-11-30 | 2020-11-30 | 31 | 2012, 2013, 2019, 2020 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 15, 2014: 22, 2015: 31, 2016: 23, 2017: 18, 2018: 25, 2019: 25, 2020: 20, 2021: 30, 2022: 26, 2023: 11, 2024: 25, 2025: 36, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-03-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-08-31 | 2026-04-30 | 55 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-10-31 | 54 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 44 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 44 | 2016, 2017, 2018, 2019, 2021 |
| CPRT | 2017-05-31 | 2020-10-30 | 42 | 2017, 2018, 2019, 2020 |
| FTAI | 2018-02-28 | 2026-12-31 | 42 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| MPWR | 2016-06-30 | 2022-10-31 | 35 | 2016, 2017, 2021, 2022 |
| TDG | 2012-11-30 | 2025-08-31 | 34 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NFLX | 2016-01-31 | 2019-10-31 | 33 | 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 31 | 2018, 2019, 2020, 2021 |
| ODFL | 2012-11-30 | 2023-05-31 | 30 | 2012, 2013, 2014, 2015, 2022, 2023 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ILMN | 2014-02-28 | 2019-09-30 | 28 | 2014, 2015, 2019 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2025-03-31 | 24 | 2015, 2024, 2025 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| PYPL | 2018-10-31 | 2021-12-31 | 23 | 2018, 2019, 2021 |
| 0700.HK | 2015-02-27 | 2018-11-30 | 23 | 2015, 2017, 2018 |
| ISRG | 2012-11-30 | 2025-07-31 | 23 | 2012, 2013, 2018, 2019, 2024, 2025 |
| VRTX | 2018-07-31 | 2024-02-29 | 22 | 2018, 2019, 2023, 2024 |
| KKR | 2021-06-30 | 2025-01-31 | 22 | 2021, 2022, 2024, 2025 |
| ZS | 2020-11-30 | 2022-07-31 | 21 | 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-04-30 | 13 | 2023, 2024, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 13 | 2013, 2014, 2024 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 13, 2014: 18, 2015: 19, 2016: 17, 2017: 17, 2018: 21, 2019: 15, 2020: 16, 2021: 15, 2022: 15, 2023: 11, 2024: 19, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 53 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-08-31 | 2025-07-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-06-30 | 2025-11-30 | 31 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| FTNT | 2015-08-31 | 2023-03-31 | 29 | 2015, 2019, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-01-31 | 29 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2015-02-27 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2021-04-30 | 27 | 2017, 2018, 2020, 2021 |
| NFLX | 2016-01-31 | 2019-04-30 | 26 | 2016, 2017, 2018, 2019 |
| NOW | 2018-08-31 | 2020-11-30 | 26 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2016-06-30 | 2022-10-31 | 25 | 2016, 2017, 2021, 2022 |
| CPRT | 2017-05-31 | 2020-10-30 | 24 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 22 | 2012, 2013, 2014, 2022, 2023 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2017-06-30 | 21 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-11-30 | 20 | 2016, 2017, 2018 |
| CNC | 2012-11-30 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-11-30 | 2017-04-30 | 18 | 2015, 2016, 2017 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| ZS | 2020-11-30 | 2022-04-29 | 16 | 2020, 2021, 2022 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2020 |
| VRTX | 2018-07-31 | 2024-02-29 | 15 | 2018, 2023, 2024 |
| SWKS | 2015-01-30 | 2016-03-31 | 14 | 2015, 2016 |
| SMCI | 2015-01-30 | 2024-11-29 | 14 | 2015, 2024 |
| PWR | 2023-04-30 | 2026-04-30 | 13 | 2023, 2024, 2026 |
| APO | 2013-11-29 | 2024-10-31 | 13 | 2013, 2014, 2024 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 20, 2014: 17, 2015: 18, 2016: 20, 2017: 17, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 24, 2023: 21, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 48 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| PANW | 2015-05-31 | 2024-01-31 | 30 | 2015, 2016, 2022, 2023, 2024 |
| AVGO | 2015-02-27 | 2025-11-30 | 30 | 2015, 2016, 2017, 2024, 2025 |
| TEAM | 2018-06-29 | 2020-06-30 | 25 | 2018, 2019, 2020 |
| MELI | 2017-07-31 | 2021-01-31 | 25 | 2017, 2018, 2019, 2020, 2021 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-04-30 | 23 | 2012, 2016, 2017, 2022, 2023 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| REGN | 2012-11-30 | 2023-10-31 | 21 | 2012, 2013, 2014, 2015, 2023 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NFLX | 2016-05-31 | 2019-02-28 | 19 | 2016, 2018, 2019 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| TDG | 2012-11-30 | 2024-02-29 | 18 | 2012, 2013, 2019, 2020, 2024 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2022-10-31 | 17 | 2015, 2019, 2022 |
| BX | 2013-12-31 | 2022-10-31 | 17 | 2013, 2014, 2022 |
| META | 2014-09-30 | 2024-10-31 | 17 | 2014, 2015, 2016, 2017, 2024 |
| VRT | 2024-04-30 | 2026-10-30 | 17 | 2024, 2025, 2026 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| AMZN | 2016-05-31 | 2018-09-30 | 16 | 2016, 2017, 2018 |
| HEI | 2017-08-31 | 2023-09-29 | 16 | 2017, 2018, 2019, 2023 |
| ZS | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| URI | 2013-07-31 | 2024-04-30 | 15 | 2013, 2014, 2023, 2024 |
| CVNA | 2020-08-31 | 2021-11-30 | 14 | 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| NET | 2021-12-31 | 2026-12-31 | 13 | 2021, 2022, 2025, 2026 |
| V | 2012-11-30 | 2013-11-29 | 13 | 2012, 2013 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 21 | 15 / 6 | 38% | 4.1% | 48% | +10.0% | -1.0% | 11 | 8 | 4 | 2 | 52 |
| 2020-02-19 | 32 | 25 / 7 | 41% | 7.3% | 59% | +19.3% | +23.4% | 13 | 18 | 11 | 9 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.6% | +20.6% | 13 | 14 | 10 | 9 | 42 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | TRGP | 42.64 (2018-08-27) | 26.51 (2018-12-24) | 38% | db | 2019-01-04, 30.62 | 11.1% | 2019-08-27, 26.97 | stop | -11.9% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | TPL | 84.77 (2018-08-27) | 42.75 (2018-12-21) | 50% | third | 2019-01-07, 61.34 | 7.5% | 2019-04-10, 88.42 | peak | +44.1% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | FANG | 103.40 (2018-05-21) | 64.91 (2018-12-24) | 37% | third | 2019-01-08, 79.52 | 2.2% | 2019-01-22, 76.87 | stop | -3.3% |  | 1x |
| 2018-08-29 | OKE | 42.19 (2018-07-13) | 30.78 (2018-12-24) | 27% | third | 2019-01-08, 35.68 | 3.1% | 2019-03-20, 42.28 | peak | +18.5% |  | 1x |
| 2018-08-29 | EOG | 94.68 (2018-07-30) | 60.50 (2018-12-24) | 36% | third | 2019-01-10, 72.37 | 0.7% | 2019-01-11, 70.73 | stop | -2.3% | yes | 2x |
| 2018-08-29 | 0700.HK | 415.27 (2018-01-23) | 221.18 (2018-10-30) | 47% | third | 2019-01-10, 288.54 | 0.9% | 2019-01-14, 282.23 | stop | -2.2% |  | 1x |
| 2018-08-29 | NUE | 58.62 (2018-01-11) | 42.56 (2018-12-24) | 27% | third | 2019-01-10, 48.43 | 1.1% | 2019-01-15, 47.91 | stop | -1.1% |  | 1x |
| 2018-08-29 | OXY | 70.67 (2018-06-11) | 47.87 (2018-12-24) | 32% | third | 2019-01-11, 55.51 | 0.1% | 2019-01-14, 54.97 | stop | -1.0% | yes | 2x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | STLD | 43.37 (2018-05-17) | 24.72 (2018-12-24) | 43% | third | 2019-01-31, 31.34 | 1.3% | 2019-02-07, 30.83 | stop | -1.6% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2018-08-29 | 7974.T | 3909.83 (2018-01-23) | 2241.51 (2019-01-04) | 43% | db | 2019-04-05, 2710.01 | 13.7% | 2020-04-06, 3598.83 | time | +32.8% |  | 1x |
| 2020-02-19 | LITE | 92.85 (2020-02-12) | 62.14 (2020-03-20) | 33% | third | 2020-03-25, 75.05 | 3.6% | 2020-03-26, 71.30 | stop | -5.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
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
| 2020-02-19 | ISRG | 205.00 (2020-01-23) | 122.58 (2020-03-23) | 40% | third | 2020-03-26, 167.16 | 10.2% | 2020-07-17, 216.91 | peak | +29.8% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | MKL | 1336.68 (2020-02-19) | 742.21 (2020-03-23) | 44% | third | 2020-04-08, 980.38 | 4.1% | 2020-04-15, 938.50 | stop | -4.3% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | TPL | 89.91 (2019-04-12) | 31.54 (2020-03-23) | 65% | third | 2020-04-13, 52.68 | 3.2% | 2020-04-21, 47.37 | stop | -10.1% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% | yes | 2x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | NU | 15.89 (2024-11-11) | 9.60 (2025-04-04) | 40% | third | 2025-04-25, 12.01 | 2.6% | 2025-09-15, 15.91 | peak | +32.5% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | IBKR | 58.29 (2025-02-18) | 35.75 (2025-04-07) | 39% | third | 2025-05-05, 44.49 | 2.7% | 2025-07-10, 58.49 | peak | +31.5% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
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
