# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:27 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1713 tickers with prices · 1289 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15564 | +0.2% | +1.0% | +2.6% | +6.1% | 49% | +18.2% | +0.7% |
| 2 | 15723 | +0.1% | +0.7% | +1.6% | +3.4% | 49% | +15.4% | -2.0% |
| 3 | 15958 | +0.2% | +0.7% | +1.3% | +3.0% | 49% | +15.1% | -2.3% |
| 4 | 16053 | +0.3% | +1.0% | +1.7% | +3.4% | 50% | +15.6% | -2.0% |
| 5 | 15973 | +0.3% | +0.8% | +1.7% | +3.5% | 51% | +15.6% | -1.9% |
| 6 | 15783 | +0.5% | +1.3% | +2.8% | +5.7% | 53% | +17.9% | +0.3% |
| 7 | 15766 | +0.5% | +1.4% | +2.8% | +5.9% | 53% | +18.0% | +0.5% |
| 8 | 15800 | +0.5% | +1.5% | +3.1% | +5.9% | 53% | +18.0% | +0.5% |
| 9 | 15639 | +0.7% | +1.9% | +4.0% | +8.1% | 55% | +20.3% | +2.7% |
| 10 | 15543 | +0.8% | +2.4% | +4.6% | +9.2% | 54% | +21.3% | +3.9% |

Top decile minus bottom decile, 12M excess return: **+3.2 pp**; rank correlation of decile vs 12M excess: **0.64**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 147958 | 13.3% | 3.1% | 5.9% |
| Score decile 10 | 14549 | 19.0% | 5.0% | 8.3% |
| Score decile 1 | 14632 | 14.8% | 4.3% | 6.6% |
| Score top quintile ∩ buy state | 10251 | 18.4% | 4.9% | 7.3% |
| Score top decile ∩ buy state | 5378 | 19.4% | 5.4% | 8.2% |
| Financials lane top decile ∩ buy state | 936 | 17.3% | 1.7% | 6.2% |
| Current gates proxy | 12607 | 17.2% | 4.7% | 9.5% |
| Inflection (buy state + accelerating growth) | 17185 | 16.0% | 4.1% | 6.3% |
| Score top quintile ∩ buy state OR Inflection | 22164 | 16.1% | 3.9% | 6.0% |
| Buy state, any score (all tickers) | 81080 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.3% / 58% (n=8823)
- 2020–22: +3.8% / 48% (n=2748)
- 2023–26: +8.3% / 49% (n=2978)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 123773 | +0.6% / +0.1% | 51% | +2.0% / +0.5% | 51% | +8.2% / +0.9% | 51% | +0.1% | +0.1% |
| Caution | 55340 | +0.2% / -0.1% | 50% | +0.6% / -0.3% | 49% | +2.7% / -1.5% | 48% | -0.1% | -1.7% |
| Ignition | 47 | +1.4% / +0.3% | 53% | +3.0% / -2.8% | 49% | +13.3% / -1.0% | 48% | +0.9% | +8.9% |
| Pullback-buy | 817 | +0.3% / -0.8% | 46% | +2.5% / +0.0% | 50% | +9.8% / -0.4% | 50% | +0.2% | +5.5% |
| Breakout | 11059 | +0.3% / -0.2% | 49% | +1.0% / -0.5% | 48% | +5.7% / -0.4% | 49% | -0.0% | +2.1% |
| Confirmed trend | 74637 | +0.4% / -0.0% | 50% | +1.2% / -0.1% | 50% | +5.7% / +0.0% | 50% | +0.2% | +2.0% |
| Base | 76857 | +0.1% / -0.1% | 49% | +0.4% / -0.4% | 49% | +2.4% / -1.0% | 48% | -0.2% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 9070 | +1.0% | +3.0% | +10.2% | 57% |
| Caution | 4998 | +0.4% | +1.7% | +7.4% | 53% |
| Pullback-buy | 92 | +0.7% | +3.4% | +13.3% | 61% |
| Breakout | 1337 | +0.5% | +1.3% | +8.7% | 53% |
| Confirmed trend | 9361 | +0.8% | +2.1% | +9.3% | 54% |
| Base | 6365 | +0.7% | +1.4% | +6.5% | 54% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +17.2% | +26.9% | 0.72 | -35.3% | 50% | 5 |
| Financials lane: top quintile ∩ Buy state | +11.4% | +19.6% | 0.65 | -41.3% | 55% | 9 |
| Score top decile | +19.3% | +19.4% | 1.01 | -48.4% | 67% | 68 |
| Score top quintile ∩ Buy state | +18.2% | +19.0% | 0.98 | -42.6% | 64% | 48 |
| Score top decile ∩ Buy state | +21.2% | +20.1% | 1.07 | -35.0% | 62% | 25 |
| Score top decile ∩ Confirmed trend | +20.2% | +19.4% | 1.05 | -40.4% | 63% | 22 |
| Buy state only (all tickers) | +13.2% | +16.0% | 0.86 | -47.1% | 65% | 378 |
| Inflection (buy state + accelerating growth) | +15.8% | +17.3% | 0.94 | -44.1% | 64% | 81 |
| Score top quintile ∩ Buy state OR Inflection | +16.3% | +17.1% | 0.97 | -44.9% | 64% | 104 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.8% | +21.0% | 1.01 | -56.3% | 62% | 61 |
| 12-1 momentum top decile (all) | +19.9% | +21.0% | 0.97 | -53.8% | 68% | 149 |
| Scored universe (equal weight) | +14.6% | +16.9% | 0.89 | -45.5% | 66% | 689 |
| All tickers (equal weight) | +13.5% | +18.0% | 0.80 | -49.1% | 63% | 1495 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +21.5% | +17.0% | 1.24 | -19.4% | 58% | 25 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +21.8% | +17.4% | 1.23 | -19.2% | 60% | 22 |
| Score top decile + NDX storm-warning regime | +20.7% | +15.5% | 1.30 | -19.1% | 61% | 68 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +17.9% | +15.0% | 1.18 | -21.7% | 58% | 81 |
| Scored universe (equal weight) + NDX storm-warning regime | +15.6% | +13.3% | 1.16 | -18.3% | 60% | 689 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +21.8% | +17.2% | 1.24 | -18.1% | 58% | 25 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +22.0% | +17.6% | 1.23 | -18.1% | 60% | 22 |
| Score top decile + NDX storm-warning, all-or-nothing | +21.0% | +15.6% | 1.31 | -19.1% | 61% | 68 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +17.8% | +15.1% | 1.17 | -21.7% | 59% | 81 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +15.6% | +13.5% | 1.15 | -22.7% | 60% | 689 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3432** across 1348 tickers (1649 episodes in names with fundamentals). Median gain 182%, median length 505 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3432 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 1649 | 91% | **70%** | 37% | 41% |
| Score top quintile | with fundamentals | 1649 | 49% | **39%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1649 | 41% | **28%** | 14% | 33% |
| Current gates proxy | with fundamentals | 1649 | 28% | **19%** | 13% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1649 | 69% | **46%** | 22% | 32% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1649 | 75% | **51%** | 25% | 34% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3382): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 264 | 21% | 28% | 35% | 56% |
| 2009 | 129 | 14% | 32% | 36% | 53% |
| 2010 | 28 | 36% | 46% | 50% | 64% |
| 2011 | 39 | 38% | 46% | 62% | 72% |
| 2012 | 88 | 27% | 50% | 57% | 84% |
| 2013 | 28 | 36% | 46% | 54% | 86% |
| 2014 | 23 | 43% | 43% | 52% | 78% |
| 2015 | 23 | 52% | 65% | 78% | 91% |
| 2016 | 63 | 38% | 63% | 68% | 83% |
| 2017 | 39 | 54% | 69% | 77% | 90% |
| 2018 | 26 | 50% | 73% | 73% | 85% |
| 2019 | 53 | 55% | 74% | 85% | 89% |
| 2020 | 365 | 16% | 41% | 44% | 67% |
| 2021 | 14 | 36% | 29% | 43% | 43% |
| 2022 | 142 | 37% | 49% | 53% | 63% |
| 2023 | 78 | 40% | 69% | 73% | 83% |
| 2024 | 93 | 42% | 52% | 63% | 84% |
| 2025 | 136 | 21% | 53% | 59% | 82% |
| 2026 | 18 | 6% | 0% | 6% | 6% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-05-24 | 2011-04-04 | +10170% | – |  | – |  | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2019-12-31 | 4% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| 0027.HK | 2008-10-09 | 2014-01-17 | +6894% | 2013-12-31 | 0% | 2013-12-31 | 0% | no | -27% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2024-12-31 | 56% | yes | -66% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| GMAB.CO | 2011-11-02 | 2017-09-08 | +3991% | 2014-02-28 | 11% | 2012-07-31 | 55% | yes | -14% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-06-30 | 29% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| NEM.DE | 2012-08-24 | 2020-09-02 | +3049% | 2013-12-31 | 47% | – |  | yes | -10% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| SRT3.DE | 2014-10-10 | 2021-08-24 | +2575% | 2015-12-31 | 37% | 2015-03-31 | 80% | yes | -21% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| DIM.PA | 2014-10-13 | 2021-09-10 | +2421% | 2015-02-27 | 71% | 2015-09-30 | 51% | yes | -16% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | – |  | 2023-01-31 | 51% | yes | -37% |
| 5801.T | 2024-01-21 | 2026-05-26 | +2356% | – |  | 2024-04-30 | 72% | yes | -48% |
| REGN | 2010-06-28 | 2015-08-05 | +2341% | 2012-10-31 | 14% | 2011-02-28 | 66% | yes | -21% |
| 1548.HK | 2015-12-30 | 2018-01-29 | +2338% | 2016-10-31 | 39% | 2016-10-31 | 39% | yes | -33% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| 6920.T | 2018-10-24 | 2021-12-28 | +2240% | 2019-07-31 | 53% | 2019-07-31 | 53% | yes | -29% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +20.3% | -39.5% | 2026-11-20 | 1.12 | 2136 | 36% | +6.3% | -2.8% | 6% | 0% | 50 / 92 | 28.9 | 53 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +19.5% | -37.6% | 2026-11-20 | 1.11 | 2136 | 36% | +6.3% | -2.8% | 6% | 0% | 50 / 92 | 28.9 | 53 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +19.9% | -31.6% | 2026-11-20 | 1.13 | 1910 | 37% | +6.8% | -2.6% | 6% | 0% | 62 / 98 | 27.7 | 53 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.8% | -35.7% | 2026-11-20 | 1.24 | 1294 | 41% | +10.8% | -3.0% | 10% | 0% | 98 / 139 | 26.6 | 53 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +21.7% | -33.5% | 2026-11-20 | 1.23 | 1294 | 41% | +10.8% | -3.0% | 10% | 0% | 98 / 139 | 26.6 | 53 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -28.6% | 2023-10-26 | 1.21 | 1179 | 41% | +9.7% | -3.3% | 9% | 0% | 99 / 139 | 24.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.0% | -31.2% | 2026-11-20 | 1.23 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.1% | -28.9% | 2026-11-20 | 1.23 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -26.0% | 2023-03-13 | 1.21 | 1008 | 44% | +11.7% | -2.7% | 11% | 0% | 118 / 163 | 24.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +21.8% | -27.9% | 2018-12-24 | 1.28 | 1302 | 45% | +13.0% | -2.1% | 11% | 1% | 126 / 174 | 33.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +21.5% | -27.7% | 2018-12-24 | 1.27 | 1339 | 46% | +13.1% | -2.0% | 11% | 1% | 126 / 174 | 34.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.6% | -24.4% | 2026-11-20 | 1.28 | 1052 | 48% | +24.7% | -1.0% | 15% | 3% | 177 / 307 | 47.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.4% | -25.3% | 2023-02-24 | 1.28 | 1003 | 47% | +20.3% | -1.7% | 13% | 2% | 153 / 263 | 39.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +22.2% | -30.3% | 2026-11-20 | 1.21 | 1070 | 45% | +14.9% | -2.4% | 12% | 1% | 132 / 188 | 29.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.4% | -29.6% | 2026-11-20 | 1.24 | 1074 | 45% | +15.0% | -2.4% | 12% | 2% | 129 / 185 | 29.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.0% | -31.0% | 2026-11-20 | 1.27 | 1080 | 45% | +15.3% | -2.5% | 11% | 2% | 129 / 183 | 29.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.6% | -28.1% | 2018-12-24 | 1.22 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.0% | -31.6% | 2019-03-06 | 1.12 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +18.7% | -29.2% | 2018-12-24 | 1.11 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +19.6% | -46.5% | 2009-03-20 | 0.98 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +18.6% | -33.7% | 2026-11-20 | 1.14 | 1100 | 46% | +9.0% | -2.0% | 9% | 1% | 99 / 145 | 23.6 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +20.7% | -28.1% | 2026-11-20 | 1.20 | 1077 | 45% | +11.4% | -2.6% | 11% | 1% | 116 / 164 | 26.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +23.4% | -27.8% | 2023-02-24 | 1.29 | 904 | 43% | +13.0% | -2.8% | 11% | 1% | 112 / 162 | 21.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +21.6% | -27.4% | 2018-12-24 | 1.23 | 1037 | 45% | +13.0% | -2.6% | 11% | 1% | 123 / 170 | 26.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +21.8% | -27.8% | 2026-11-20 | 1.26 | 969 | 44% | +13.3% | -2.8% | 11% | 1% | 121 / 170 | 24.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +20.8% | -29.3% | 2018-12-24 | 1.22 | 887 | 43% | +12.5% | -3.0% | 11% | 1% | 121 / 169 | 22.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +23.1% | -27.7% | 2026-11-20 | 1.31 | 744 | 47% | +14.0% | -1.7% | 11% | 1% | 126 / 172 | 18.9 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +20.5% | -30.1% | 2026-11-20 | 1.19 | 1001 | 45% | +13.3% | -2.5% | 11% | 1% | 126 / 171 | 25.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +23.2% | -33.2% | 2026-11-20 | 1.26 | 1146 | 46% | +13.5% | -2.3% | 11% | 1% | 123 / 171 | 28.9 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +24.1% | -34.2% | 2026-11-20 | 1.28 | 1292 | 46% | +14.4% | -2.2% | 12% | 1% | 124 / 170 | 32.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +23.7% | -33.1% | 2026-11-20 | 1.27 | 1267 | 46% | +14.3% | -2.3% | 12% | 1% | 125 / 170 | 31.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +21.5% | -29.4% | 2026-11-20 | 1.22 | 1052 | 45% | +13.3% | -2.1% | 11% | 1% | 121 / 168 | 26.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +21.8% | -28.7% | 2026-11-20 | 1.23 | 1066 | 45% | +13.3% | -2.5% | 11% | 1% | 122 / 169 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +22.1% | -27.8% | 2026-11-20 | 1.24 | 1066 | 45% | +13.4% | -2.5% | 11% | 1% | 122 / 170 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +21.9% | -27.4% | 2018-12-24 | 1.24 | 1068 | 45% | +13.3% | -2.4% | 11% | 1% | 121 / 168 | 26.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +22.1% | -27.8% | 2026-11-20 | 1.24 | 1066 | 45% | +13.5% | -2.5% | 11% | 1% | 122 / 170 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +22.1% | -28.7% | 2026-11-20 | 1.24 | 1066 | 45% | +13.4% | -2.5% | 11% | 1% | 122 / 170 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +22.1% | -28.7% | 2026-11-20 | 1.24 | 1066 | 45% | +13.4% | -2.6% | 11% | 1% | 123 / 170 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +22.0% | -27.8% | 2026-11-20 | 1.24 | 1066 | 45% | +13.4% | -2.5% | 11% | 1% | 122 / 169 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +21.7% | -27.4% | 2018-12-24 | 1.23 | 1068 | 45% | +13.2% | -2.4% | 11% | 1% | 121 / 168 | 26.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +21.1% | -27.8% | 2026-11-20 | 1.21 | 1074 | 45% | +11.7% | -2.5% | 11% | 1% | 118 / 165 | 26.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +21.0% | -27.4% | 2018-12-24 | 1.21 | 1074 | 45% | +11.6% | -2.5% | 11% | 1% | 118 / 165 | 26.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +24.2% | -31.9% | 2026-11-20 | 1.30 | 1297 | 46% | +14.4% | -2.2% | 12% | 1% | 122 / 168 | 32.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +24.2% | -31.4% | 2026-11-20 | 1.30 | 1297 | 46% | +14.3% | -2.2% | 12% | 1% | 122 / 168 | 32.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +24.1% | -33.3% | 2026-11-20 | 1.29 | 1297 | 46% | +14.2% | -2.3% | 12% | 1% | 122 / 169 | 32.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +23.8% | -30.7% | 2026-11-20 | 1.29 | 1271 | 46% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 31.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +23.9% | -30.2% | 2026-11-20 | 1.30 | 1271 | 46% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 31.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +23.3% | -30.2% | 2026-11-20 | 1.27 | 1148 | 46% | +13.7% | -2.2% | 11% | 1% | 123 / 170 | 28.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +23.8% | -29.5% | 2026-11-20 | 1.30 | 1291 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 162 | 30.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +23.3% | -31.0% | 2026-11-20 | 1.28 | 1305 | 45% | +12.9% | -2.3% | 12% | 1% | 119 / 164 | 31.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +23.4% | -31.8% | 2026-11-20 | 1.27 | 1305 | 46% | +12.9% | -2.3% | 12% | 1% | 119 / 165 | 31.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +23.8% | -29.2% | 2026-11-20 | 1.30 | 1291 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 162 | 30.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +22.8% | -28.5% | 2026-11-20 | 1.27 | 1299 | 46% | +12.1% | -1.9% | 11% | 1% | 112 / 158 | 30.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +23.9% | -29.1% | 2026-11-20 | 1.31 | 1155 | 45% | +14.3% | -2.5% | 12% | 1% | 120 / 167 | 28.6 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +22.6% | -29.1% | 2026-11-20 | 1.28 | 1083 | 45% | +13.8% | -2.8% | 11% | 1% | 119 / 167 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +23.4% | -28.3% | 2026-11-20 | 1.31 | 1173 | 46% | +13.5% | -2.3% | 11% | 1% | 114 / 161 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +24.1% | -33.7% | 2026-11-20 | 1.29 | 1296 | 46% | +14.3% | -2.2% | 12% | 1% | 123 / 169 | 32.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +23.5% | -29.8% | 2026-11-20 | 1.29 | 1313 | 46% | +13.2% | -2.0% | 12% | 1% | 116 / 162 | 31.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +23.3% | -29.3% | 2026-11-20 | 1.28 | 1148 | 46% | +13.6% | -2.2% | 11% | 1% | 123 / 169 | 28.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +22.8% | -28.6% | 2026-11-20 | 1.28 | 1168 | 45% | +12.7% | -2.5% | 12% | 1% | 116 / 164 | 28.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +23.7% | -29.4% | 2026-11-20 | 1.30 | 1205 | 45% | +14.2% | -2.5% | 12% | 1% | 120 / 168 | 29.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +23.8% | -30.4% | 2026-11-20 | 1.29 | 1237 | 45% | +14.2% | -2.4% | 12% | 1% | 121 / 168 | 30.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +24.1% | -30.0% | 2026-11-20 | 1.30 | 1258 | 46% | +14.3% | -2.3% | 12% | 1% | 121 / 168 | 31.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +24.2% | -30.4% | 2026-11-20 | 1.30 | 1276 | 46% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 31.9 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +24.3% | -31.1% | 2026-11-20 | 1.31 | 1288 | 46% | +14.4% | -2.3% | 12% | 1% | 122 / 169 | 32.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +24.3% | -32.4% | 2026-11-20 | 1.30 | 1294 | 46% | +14.3% | -2.2% | 12% | 1% | 122 / 168 | 32.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +22.4% | -27.9% | 2026-11-20 | 1.27 | 1012 | 45% | +13.6% | -2.6% | 11% | 1% | 123 / 170 | 25.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +22.3% | -28.9% | 2026-11-20 | 1.24 | 1060 | 45% | +13.4% | -2.5% | 11% | 1% | 124 / 170 | 26.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.4% | 2026-11-20 | 1.30 | 1282 | 45% | +14.3% | -2.3% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +24.0% | -31.9% | 2026-11-20 | 1.29 | 1281 | 46% | +14.2% | -2.3% | 12% | 1% | 123 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +24.0% | -31.9% | 2026-11-20 | 1.29 | 1281 | 46% | +14.2% | -2.3% | 12% | 1% | 123 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +24.2% | -32.5% | 2026-11-20 | 1.29 | 1274 | 46% | +14.7% | -2.3% | 12% | 1% | 126 / 171 | 32.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +24.1% | -31.4% | 2026-11-20 | 1.30 | 1280 | 46% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1282 | 45% | +14.3% | -2.3% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.4% | 2026-11-20 | 1.30 | 1282 | 45% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1285 | 45% | +14.2% | -2.4% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +23.4% | -30.0% | 2026-11-20 | 1.29 | 1303 | 46% | +13.2% | -2.1% | 12% | 1% | 117 / 163 | 31.3 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.3% | -28.4% | 2026-11-20 | 1.28 | 1315 | 46% | +13.2% | -2.3% | 12% | 1% | 117 / 162 | 31.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.9% | -30.2% | 2026-11-20 | 1.30 | 1292 | 46% | +14.0% | -2.1% | 12% | 1% | 121 / 167 | 31.9 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -31.5% | 2026-11-20 | 1.30 | 1285 | 46% | +14.3% | -2.3% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -32.9% | 2026-11-20 | 1.29 | 1279 | 46% | +14.4% | -2.3% | 12% | 1% | 123 / 170 | 32.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.2% | -30.0% | 2026-11-20 | 1.27 | 1314 | 45% | +13.2% | -2.4% | 11% | 1% | 118 / 163 | 31.6 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.6% | -28.6% | 2026-11-20 | 1.29 | 1307 | 46% | +12.9% | -1.9% | 11% | 1% | 114 / 161 | 31.1 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1285 | 45% | +14.2% | -2.4% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -31.2% | 2026-11-20 | 1.30 | 1286 | 45% | +14.2% | -2.4% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1321 | 46% | +14.4% | -2.4% | 12% | 1% | 122 / 169 | 33.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.7% | 2026-11-20 | 1.29 | 1333 | 45% | +14.2% | -2.4% | 12% | 1% | 122 / 168 | 33.2 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -30.7% | 2026-11-20 | 1.30 | 1350 | 45% | +14.3% | -2.5% | 12% | 1% | 121 / 167 | 33.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -31.2% | 2026-11-20 | 1.29 | 1322 | 46% | +14.4% | -2.4% | 12% | 1% | 122 / 169 | 33.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -32.3% | 2026-11-20 | 1.29 | 1319 | 46% | +14.3% | -2.3% | 12% | 1% | 123 / 169 | 33.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1285 | 45% | +14.2% | -2.4% | 12% | 1% | 122 / 169 | 32.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.7% | 2026-11-20 | 1.30 | 1321 | 46% | +14.4% | -2.4% | 12% | 1% | 122 / 169 | 33.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.3% | -31.3% | 2026-11-20 | 1.30 | 1376 | 45% | +14.2% | -2.5% | 12% | 1% | 120 / 167 | 33.9 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -31.3% | 2026-11-20 | 1.30 | 1348 | 46% | +14.3% | -2.4% | 12% | 1% | 121 / 168 | 33.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +24.3% | -31.7% | 2026-11-20 | 1.30 | 1348 | 46% | +14.3% | -2.4% | 12% | 1% | 122 / 168 | 33.5 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -31.5% | 2026-11-20 | 1.30 | 1322 | 46% | +14.4% | -2.4% | 12% | 1% | 122 / 169 | 33.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +16.5% | -26.0% | 2026-11-19 | 1.07 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +18.6% | -26.4% | 2026-11-20 | 1.15 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +16.2% | -26.8% | 2022-08-26 | 1.03 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +18.8% | -28.6% | 2019-01-16 | 1.18 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +28.5% | -32.2% | 2023-10-26 | 1.32 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +24.2% | -30.8% | 2023-10-26 | 1.26 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +23.8% | -28.9% | 2026-11-20 | 1.26 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +21.3% | -28.9% | 2026-11-20 | 1.22 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +22.0% | -28.9% | 2026-11-20 | 1.24 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +24.5% | -29.3% | 2026-11-20 | 1.30 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +22.7% | -28.9% | 2026-11-20 | 1.25 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +25.2% | -29.3% | 2026-11-20 | 1.31 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +25.5% | -29.3% | 2026-11-20 | 1.32 | 1214 | 44% | +13.0% | -2.4% | 11% | 1% | 113 / 159 | 28.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +22.2% | -28.9% | 2026-11-20 | 1.24 | 1232 | 45% | +12.8% | -2.0% | 10% | 1% | 105 / 152 | 27.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +24.6% | -28.9% | 2026-11-20 | 1.31 | 1232 | 45% | +12.8% | -2.0% | 10% | 1% | 105 / 152 | 27.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.1% | -28.9% | 2026-11-20 | 1.31 | 1232 | 45% | +12.8% | -2.0% | 10% | 1% | 105 / 152 | 27.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +25.5% | -28.9% | 2026-11-20 | 1.33 | 1232 | 45% | +12.8% | -2.0% | 10% | 1% | 105 / 152 | 27.4 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.4% | -28.9% | 2026-11-20 | 1.24 | 1111 | 45% | +13.5% | -2.5% | 11% | 1% | 127 / 173 | 27.6 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +28.1% | -28.9% | 2026-11-20 | 1.36 | 1111 | 45% | +13.5% | -2.5% | 11% | 1% | 127 / 173 | 27.6 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +26.8% | -28.9% | 2026-11-20 | 1.35 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +23.7% | -32.2% | 2023-10-26 | 1.20 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +26.7% | -33.4% | 2023-10-26 | 1.26 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +21.6% | -30.4% | 2023-02-24 | 1.20 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +22.9% | -32.2% | 2023-10-26 | 1.15 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +25.4% | -32.2% | 2023-10-26 | 1.23 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +23.8% | -31.9% | 2023-10-26 | 1.22 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +28.6% | -31.9% | 2023-10-26 | 1.34 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +31.8% | -33.1% | 2023-10-26 | 1.40 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +26.8% | -28.9% | 2026-11-20 | 1.35 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +27.8% | -31.9% | 2023-10-26 | 1.30 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.4% | -31.9% | 2023-10-26 | 1.37 | 1065 | 45% | +13.4% | -2.5% | 11% | 1% | 123 / 170 | 26.8 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.5% | -35.4% | 2026-11-20 | 1.21 | 1222 | 45% | +12.6% | -2.5% | 11% | 2% | 123 / 170 | 30.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +21.8% | -32.9% | 2026-11-20 | 1.22 | 1222 | 45% | +12.6% | -2.5% | 11% | 2% | 123 / 170 | 30.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -30.9% | 2026-11-20 | 1.21 | 1234 | 44% | +11.3% | -2.9% | 10% | 1% | 115 / 159 | 29.0 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +18.9% | -46.0% | 2009-03-20 | 0.96 | 1222 | 45% | +12.6% | -2.5% | 11% | 2% | 123 / 170 | 30.7 | 53 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.7% | -32.9% | 2026-11-20 | 1.36 | 1222 | 45% | +12.6% | -2.5% | 11% | 2% | 123 / 170 | 30.7 | 53 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.9% | -31.6% | 2026-11-20 | 1.15 | 967 | 44% | +12.3% | -2.4% | 10% | 1% | 117 / 160 | 22.7 | 53 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.2% | -30.3% | 2023-03-13 | 1.15 | 967 | 44% | +12.3% | -2.4% | 10% | 1% | 117 / 160 | 22.7 | 53 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -29.1% | 2023-03-13 | 1.14 | 901 | 46% | +11.8% | -2.3% | 10% | 1% | 117 / 159 | 21.2 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +23.6% | -31.9% | 2026-11-20 | 1.23 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.6% | -29.5% | 2026-11-20 | 1.23 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -28.4% | 2023-03-13 | 1.25 | 1104 | 47% | +13.9% | -1.2% | 12% | 1% | 123 / 176 | 28.8 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.0% | -27.2% | 2026-11-20 | 1.21 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.1% | -29.5% | 2019-02-21 | 1.10 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.4% | -31.4% | 2008-10-27 | 1.11 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +20.9% | -54.1% | 2008-10-27 | 0.98 | 1086 | 47% | +15.1% | -1.4% | 12% | 2% | 151 / 190 | 30.5 | 53 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +27.2% | +23.5% |
| 2010 | +37.3% | +12.8% |
| 2011 | +3.6% | -0.0% |
| 2012 | +28.3% | +13.4% |
| 2013 | +42.8% | +29.6% |
| 2014 | +15.7% | +11.4% |
| 2015 | +16.5% | -0.7% |
| 2016 | +7.3% | +9.5% |
| 2017 | +68.4% | +19.4% |
| 2018 | +2.1% | -6.2% |
| 2019 | +45.0% | +28.9% |
| 2020 | +88.6% | +16.3% |
| 2021 | +34.0% | +26.9% |
| 2022 | -15.8% | -19.4% |
| 2023 | +21.4% | +24.2% |
| 2024 | +38.9% | +23.3% |
| 2025 | +19.6% | +16.4% |
| 2026 | -9.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.7% | -38.5% |
| 2009 | +26.3% | +23.5% |
| 2010 | +38.2% | +12.8% |
| 2011 | +2.3% | -0.0% |
| 2012 | +30.6% | +13.4% |
| 2013 | +49.5% | +29.6% |
| 2014 | +15.7% | +11.4% |
| 2015 | +19.2% | -0.7% |
| 2016 | +7.0% | +9.5% |
| 2017 | +58.6% | +19.4% |
| 2018 | +3.7% | -6.2% |
| 2019 | +48.6% | +28.9% |
| 2020 | +78.6% | +16.3% |
| 2021 | +31.5% | +26.9% |
| 2022 | -16.0% | -19.4% |
| 2023 | +20.2% | +24.2% |
| 2024 | +43.2% | +23.3% |
| 2025 | +23.8% | +16.4% |
| 2026 | -4.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +26.9% | +23.5% |
| 2010 | +37.0% | +12.8% |
| 2011 | +5.7% | -0.0% |
| 2012 | +26.2% | +13.4% |
| 2013 | +44.0% | +29.6% |
| 2014 | +21.3% | +11.4% |
| 2015 | +17.2% | -0.7% |
| 2016 | +5.6% | +9.5% |
| 2017 | +71.5% | +19.4% |
| 2018 | +1.8% | -6.2% |
| 2019 | +44.6% | +28.9% |
| 2020 | +93.6% | +16.3% |
| 2021 | +34.6% | +26.9% |
| 2022 | -16.3% | -19.4% |
| 2023 | +20.4% | +24.2% |
| 2024 | +41.4% | +23.3% |
| 2025 | +23.3% | +16.4% |
| 2026 | -8.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +9.2% | +54.0% | +104.8% | +15.5% | +52.6% |  | +47.2% |
| G15.Q75.G67 | daily | monthly EW | storm | +9.4% | +53.7% | +103.8% | +16.4% | +48.6% |  | +46.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +18.1% | +53.4% | +119.1% | +20.9% | +51.4% |  | +52.6% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +18.4% | +53.0% | +115.3% | +21.2% | +45.3% |  | +50.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +21.7% | +54.2% | +121.1% | +21.4% | +44.9% |  | +52.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +22.0% | +54.2% | +116.2% | +22.4% | +39.9% |  | +50.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +20.7% | +60.9% | +113.2% | +21.3% | +40.4% |  | +51.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +21.0% | +58.8% | +110.2% | +21.6% | +40.5% |  | +50.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.9% | +60.9% | +100.0% | +23.4% | +42.8% |  | +50.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.0% | +57.4% | +110.8% | +22.6% | +43.6% |  | +51.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.1% | +58.5% | +116.9% | +20.0% | +44.4% |  | +52.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +21.1% | +54.5% | +116.9% | +19.6% | +42.4% |  | +50.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +21.1% | +57.5% | +116.4% | +22.2% | +43.0% |  | +52.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.2% | +36.9% | +88.4% | +18.9% | +27.8% |  | +38.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.4% | +21.1% | +63.7% | +15.4% | +16.3% |  | +27.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +24.7% | +40.6% | +95.7% | +22.2% | +31.5% |  | +42.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +28.6% | +62.4% | +133.0% | +31.2% | +48.0% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +18.8% | +27.4% | +70.8% | +16.4% | +22.6% |  | +31.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +19.5% | +33.0% | +88.1% | +25.1% | +21.2% |  | +37.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +23.3% | +27.4% | +66.9% | +17.3% | +22.6% |  | +31.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +22.0% | +32.2% | +89.6% | +17.7% | +19.1% |  | +36.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +47.0% | +93.0% | +190.1% | +16.3% | +71.9% |  | +83.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +38.0% | +69.1% | +122.2% | +13.2% | +53.8% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +32.6% | +70.0% | +121.9% | +18.5% | +47.1% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +22.0% | +52.5% | +88.0% | +22.4% | +41.7% |  | +45.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +22.0% | +54.2% | +99.5% | +22.4% | +46.3% |  | +48.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +22.0% | +75.0% | +119.3% | +22.4% | +67.5% |  | +61.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +22.0% | +55.8% | +110.8% | +22.4% | +51.5% |  | +52.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +22.0% | +76.7% | +131.3% | +22.4% | +73.1% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +22.0% | +85.2% | +128.6% | +22.4% | +73.6% |  | +66.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +22.0% | +60.4% | +110.0% | +22.4% | +41.2% |  | +51.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +22.0% | +89.2% | +127.2% | +22.4% | +59.8% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +22.0% | +90.0% | +140.9% | +22.4% | +62.1% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +22.0% | +100.6% | +136.8% | +22.4% | +66.0% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +34.2% | +54.2% | +116.2% | +23.1% | +39.9% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.2% | +93.0% | +190.1% | +23.1% | +71.9% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +22.0% | +93.0% | +190.1% | +22.4% | +71.9% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +47.0% | +54.2% | +116.2% | +16.3% | +39.9% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +47.0% | +54.2% | +116.2% | +44.6% | +39.9% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +19.8% | +54.2% | +116.2% | +15.8% | +39.9% |  | +49.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +47.0% | +54.2% | +116.2% | +16.3% | +39.9% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +47.0% | +54.2% | +116.2% | +41.5% | +39.9% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +45.0% | +54.2% | +116.2% | +20.6% | +39.9% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +45.0% | +93.0% | +190.1% | +20.6% | +71.9% |  | +84.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +45.0% | +93.0% | +190.1% | +50.0% | +71.9% |  | +90.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +22.0% | +93.0% | +190.1% | +21.9% | +71.9% |  | +79.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +45.0% | +93.0% | +190.1% | +20.6% | +71.9% |  | +84.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.0% | +93.0% | +190.1% | +46.8% | +71.9% |  | +89.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +21.6% | +53.4% | +118.6% | +20.0% | +49.7% |  | +52.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +22.0% | +53.1% | +115.5% | +21.3% | +44.9% |  | +51.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +28.5% | +61.2% | +132.4% | +29.2% | +53.6% |  | +61.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.1% | +89.2% | +187.9% | +38.2% | +79.7% |  | +88.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +16.7% | +41.4% | +99.1% | +19.8% | +63.1% |  | +48.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +16.9% | +40.8% | +98.6% | +20.7% | +55.1% |  | +46.4% |
| G15.Q75.G67 | month-end | drift | storm | +21.4% | +58.0% | +112.4% | +20.6% | +47.9% |  | +52.1% |
| G15.Q75.G67 | month-end | monthly EW | storm | +21.2% | +57.4% | +108.1% | +21.1% | +43.3% |  | +50.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +19.7% | +37.1% | +83.7% | +17.7% | +30.7% |  | +37.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +18.0% | +19.0% | +61.8% | +14.2% | +18.9% |  | +26.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +38.0% | +40.6% | +95.2% | +23.2% | +34.6% |  | +46.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +59.0% | +65.2% | +134.3% | +30.1% | +51.8% |  | +68.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -27.9% | -20.7% | -21.4% | -19.6% | -19.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -27.7% | -20.8% | -21.7% | -19.6% | -19.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -22.4% | -21.6% | -21.6% | -21.2% | -23.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -23.7% | -21.6% | -22.4% | -21.5% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -30.0% | -20.9% | -22.1% | -21.2% | -26.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.6% | -20.9% | -21.6% | -20.6% | -24.7% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.2% | -20.3% | -21.6% | -21.2% | -25.0% |
| G15.Q75.G67 | storm + trend half | -2.2% | -28.1% | -16.0% | -21.8% | -18.5% | -20.6% |
| G15.Q75.G67 | storm + trend out | 0.0% | -29.4% | -11.2% | -21.8% | -16.3% | -18.1% |
| G15.Q75.G67 | trend half | -25.2% | -29.2% | -21.1% | -29.0% | -19.9% | -20.6% |
| G15.Q75.G67 | none | -45.0% | -29.6% | -30.4% | -37.6% | -23.5% | -23.2% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -21.8% | -12.6% | -20.9% | -15.5% | -16.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -23.2% | -15.0% | -21.8% | -16.6% | -20.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.1% | -21.8% | -12.6% | -26.8% | -15.5% | -16.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -27.9% | -18.4% | -17.6% | -18.0% | -11.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -27.4% | -20.6% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.4% | -20.7% | -21.8% | -20.7% | -23.2% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 30%, median share of time held 37%, median round trips 6, median re-buy price vs the previous exit +25.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-07-23 | 16.0 | 8 | 41% | +13230% | +664% | 42% | -30% | -6% | +199% | +20% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 40% | +7747% | +53% | 10% | -69% | -28% | +75% | +26% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 28% | +6968% | +146% | 21% | -63% | -10% | +215% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 40% | +5612% | +632% | 49% | -82% | -21% | +231% | +47% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 22% | +5064% | +68% | 13% | -38% | -11% | +38% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | +178% | 28% | -66% | -15% | +120% | +87% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +63% | 14% | -64% | -17% | +97% | +37% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 31% | +2740% | -33% | -12% | -54% | -18% | +42% | +21% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 2 | 4% | +2259% | -1% | -0% | -61% | -12% | +12% | +2275% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 42% | +1834% | +155% | 32% | -46% | -13% | +43% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 8 | 41% | +1771% | +319% | 49% | -44% | -18% | +58% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +189% | 38% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 7 | 48% | +1576% | +133% | 30% | -41% | -14% | +57% | +21% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 10 | 23% | +1563% | +153% | 33% | -76% | -13% | +78% | +20% |
| DIM.PA | 2015-03-31 → 2021-11-17 | 6.6 | 4 | 32% | +1479% | +87% | 23% | -33% | -7% | +73% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 39% | +1471% | +419% | 60% | -61% | +43% | +149% | +112% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 17% | +1465% | +25% | 8% | -57% | -31% | +102% | +111% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 33%, median share of time held 41%, median round trips 8, median re-buy price vs the previous exit +19.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-07-23 | 16.0 | 13 | 65% | +13230% | +1295% | 54% | -30% | -19% | +227% | +15% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 10 | 43% | +7782% | +206% | 26% | -63% | -13% | +255% | +28% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 40% | +6313% | +551% | 45% | -82% | -21% | +231% | +37% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 28% | +5064% | +73% | 14% | -38% | -11% | +38% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 37% | +3634% | +153% | 26% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +63% | 14% | -64% | -17% | +97% | +37% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 37% | +2783% | +79% | 17% | -59% | -18% | +45% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| 6146.T | 2010-04-26 → 2026-07-22 | 16.2 | 3 | 4% | +2294% | -20% | -7% | -61% | -19% | +12% | +1151% |
| ASM.AS | 2011-04-27 → 2024-08-08 | 13.3 | 7 | 27% | +2287% | +80% | 18% | -57% | -31% | +102% | +17% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 17 | 49% | +1834% | +168% | 33% | -46% | -13% | +53% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-09-28 | 12.9 | 10 | 41% | +1708% | +272% | 45% | -44% | -18% | +58% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +189% | 38% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 30% | +1577% | +60% | 17% | -56% | -13% | +81% | +35% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 9 | 54% | +1576% | +125% | 29% | -41% | -14% | +75% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 81; median capture 37%, median share of time held 46%, median round trips 4, median re-buy price vs the previous exit +49.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-09-30 | 16.1 | 4 | 51% | +10066% | +880% | 49% | -30% | -8% | +478% | +26% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 59% | +7941% | +859% | 52% | -63% | -10% | +251% | +26% |
| MELI | 2009-07-24 → 2025-09-30 | 16.2 | 10 | 69% | +7805% | +1505% | 64% | -69% | -13% | +489% | +12% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 4 | 78% | +5612% | +1063% | 61% | -82% | -10% | +466% | +31% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 40% | +5064% | +157% | 24% | -38% | -18% | +41% | +87% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 62% | +4069% | +1309% | 71% | -52% | -27% | +574% | +81% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 4 | 46% | +3946% | +974% | 64% | -66% | -22% | +887% | +22% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 68% | +3634% | +228% | 33% | -66% | -15% | +319% | +238% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 5 | 64% | +3404% | +720% | 59% | -64% | -17% | +169% | +24% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 3 | 60% | +3341% | +3242% | 99% | -76% | +57% | +780% | +2% |
| BEAN.SW | 2009-06-10 → 2026-09-16 | 17.3 | 3 | 24% | +3144% | +141% | 25% | -48% | -9% | +112% | +278% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +45% | 11% | -60% | -44% | +167% | +49% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 4 | 16% | +2816% | +1% | 0% | -48% | -9% | +7% | +197% |
| NVMI.TA | 2011-07-13 → 2026-12-31 | 15.5 | 4 | 37% | +2785% | +61% | 14% | -54% | -17% | +116% | +218% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 51% | +2740% | +245% | 37% | -54% | -18% | +559% | +29% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 32% | +2380% | +276% | 41% | -44% | -5% | +292% | +178% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 3 | 8% | +2259% | -29% | -11% | -61% | -29% | +12% | +506% |
| KLAC | 2012-08-30 → 2024-09-18 | 12.1 | 2 | 34% | +2231% | +197% | 35% | -40% | -10% | +230% | +684% |
| AOT.BK | 2010-02-12 → 2020-01-24 | 9.9 | 3 | 58% | +2193% | +226% | 38% | -38% | -5% | +105% | +215% |
| CDNS | 2012-08-21 → 2024-10-31 | 12.2 | 2 | 14% | +2050% | -6% | -2% | -32% | -12% | +7% | +2184% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 2 | 38% | +1885% | +152% | 31% | -38% | +23% | +106% | +688% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 14 | 56% | +1834% | +225% | 40% | -46% | -13% | +57% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 57% | +1819% | +251% | 43% | -77% | -15% | +134% | +19% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 4 | 59% | +1771% | +738% | 73% | -44% | +7% | +145% | +21% |
| ULTA | 2010-08-20 → 2023-05-31 | 12.8 | 6 | 58% | +1674% | +408% | 57% | -65% | -9% | +295% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 63% | +1668% | +301% | 48% | -70% | -9% | +141% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 32%, median share of time held 48%, median round trips 4, median re-buy price vs the previous exit +31.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-09-30 | 16.1 | 4 | 51% | +10066% | +880% | 49% | -30% | -8% | +478% | +26% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 34% | +7941% | +136% | 20% | -63% | -11% | +251% | +28% |
| MELI | 2009-07-24 → 2025-09-30 | 16.2 | 11 | 67% | +7805% | +1248% | 60% | -69% | -13% | +196% | +15% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 4 | 78% | +5612% | +1063% | 61% | -82% | -10% | +466% | +31% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 38% | +5064% | +109% | 19% | -38% | -18% | +41% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 61% | +4069% | +1105% | 67% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 64% | +3634% | +199% | 30% | -66% | -14% | +277% | +254% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 5 | 64% | +3404% | +720% | 59% | -64% | -17% | +169% | +24% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 4 | 44% | +3256% | +791% | 62% | -66% | -22% | +887% | +22% |
| BEAN.SW | 2009-06-10 → 2026-09-16 | 17.3 | 3 | 19% | +3144% | +166% | 28% | -48% | -9% | +134% | +256% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| RHM.DE | 2010-12-23 → 2026-03-31 | 15.3 | 2 | 7% | +2805% | -34% | -12% | -65% | -29% | -8% | +4320% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 43% | +2740% | +28% | 7% | -54% | -18% | +137% | +35% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 2 | 4% | +2259% | -1% | -0% | -61% | -12% | +12% | +2275% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 56% | +2082% | +2% | 1% | -60% | -44% | +167% | +49% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 14 | 56% | +1834% | +225% | 40% | -46% | -13% | +57% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 9 | 67% | +1826% | +499% | 60% | -51% | -14% | +243% | +10% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 49% | +1819% | +129% | 28% | -77% | -20% | +134% | +19% |
| AOT.BK | 2010-02-12 → 2018-06-19 | 8.3 | 3 | 35% | +1787% | +147% | 31% | -38% | -5% | +77% | +246% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 4 | 24% | +1779% | +39% | 11% | -58% | +2% | +23% | +96% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 6 | 56% | +1771% | +560% | 64% | -44% | +7% | +66% | +14% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 63% | +1668% | +301% | 48% | -70% | -9% | +141% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 8 | 34% | +1563% | +132% | 30% | -76% | -13% | +156% | +20% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 76% | +1497% | +560% | 68% | -51% | -25% | +574% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 57% | +1471% | +329% | 53% | -61% | +0% | +149% | +36% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 20% | +1465% | +53% | 15% | -57% | -31% | +146% | +73% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 30%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +26.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-07-23 | 16.0 | 8 | 43% | +13230% | +734% | 43% | -30% | -6% | +227% | +16% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 43% | +7747% | +46% | 9% | -69% | -28% | +74% | +23% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 28% | +6968% | +146% | 21% | -63% | -10% | +215% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 61% | +5612% | +245% | 31% | -82% | -10% | +155% | +33% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 29% | +5064% | +159% | 24% | -38% | -11% | +60% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +132% | 23% | -66% | -17% | +148% | +98% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 34% | +3268% | +87% | 18% | -64% | -17% | +142% | +41% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| RHM.DE | 2010-12-23 → 2025-12-31 | 15.0 | 2 | 6% | +3125% | -27% | -9% | -65% | -21% | -8% | +4320% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +52% | 12% | -59% | -22% | +45% | +16% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 36% | +2740% | +9% | 2% | -54% | -18% | +87% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 2 | 4% | +2259% | -1% | -0% | -61% | -12% | +12% | +2275% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -35% | -14% | -73% | -34% | +34% | +1099% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 3 | 53% | +1997% | +413% | 54% | -53% | -9% | +145% | +125% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 4 | 18% | +1848% | +64% | 17% | -58% | +2% | +24% | +71% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 48% | +1834% | +181% | 35% | -46% | -13% | +45% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 53% | +1826% | +49% | 13% | -51% | -24% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 56% | +1668% | +195% | 38% | -70% | -18% | +124% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| TSLA | 2014-02-13 → 2022-06-30 | 8.4 | 3 | 37% | +1587% | +301% | 49% | -61% | -5% | +316% | +108% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +191% | 38% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 6 | 50% | +1576% | +163% | 34% | -41% | -14% | +157% | +26% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 10 | 23% | +1563% | +153% | 33% | -76% | -13% | +78% | +20% |
| DIM.PA | 2015-03-31 → 2021-11-17 | 6.6 | 4 | 32% | +1479% | +87% | 23% | -33% | -7% | +73% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 48% | +1471% | +229% | 43% | -61% | -38% | +149% | +62% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 20% | +1465% | +53% | 15% | -57% | -31% | +146% | +73% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 30%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-07-23 | 16.0 | 8 | 43% | +13230% | +734% | 43% | -30% | -6% | +227% | +16% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 43% | +7747% | +46% | 9% | -69% | -28% | +74% | +23% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 28% | +6968% | +146% | 21% | -63% | -10% | +215% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 54% | +5612% | +452% | 42% | -82% | -10% | +173% | +69% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 29% | +5064% | +159% | 24% | -38% | -11% | +60% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 46% | +3634% | +146% | 25% | -66% | -16% | +148% | +92% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 34% | +3268% | +87% | 18% | -64% | -17% | +142% | +41% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| RHM.DE | 2010-12-23 → 2025-12-31 | 15.0 | 2 | 6% | +3125% | -27% | -9% | -65% | -21% | -8% | +4320% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +52% | 12% | -59% | -22% | +45% | +16% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 36% | +2740% | +9% | 2% | -54% | -18% | +87% | +19% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 2 | 4% | +2259% | -1% | -0% | -61% | -12% | +12% | +2275% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 4 | 18% | +1848% | +64% | 17% | -58% | +2% | +24% | +71% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 48% | +1834% | +181% | 35% | -46% | -13% | +45% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 53% | +1826% | +49% | 13% | -51% | -24% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 56% | +1668% | +195% | 38% | -70% | -18% | +124% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +191% | 38% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 6 | 50% | +1576% | +163% | 34% | -41% | -14% | +157% | +26% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 10 | 23% | +1563% | +153% | 33% | -76% | -13% | +78% | +20% |
| DIM.PA | 2015-03-31 → 2021-11-17 | 6.6 | 4 | 32% | +1479% | +87% | 23% | -33% | -7% | +73% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 47% | +1471% | +335% | 53% | -61% | -18% | +149% | +39% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 32%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +26.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-08-10 → 2025-07-23 | 16.0 | 8 | 41% | +13230% | +664% | 42% | -30% | -6% | +199% | +20% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 43% | +7747% | +47% | 9% | -69% | -28% | +75% | +23% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 28% | +6968% | +146% | 21% | -63% | -10% | +215% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 52% | +5612% | +722% | 52% | -82% | -10% | +195% | +33% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 23% | +5064% | +58% | 12% | -38% | -11% | +38% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 36% | +3999% | +43% | 10% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +134% | 23% | -66% | -15% | +176% | +48% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 4 | 42% | +3341% | +1495% | 78% | -76% | -4% | +339% | +15% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 34% | +3268% | +85% | 17% | -64% | -17% | +139% | +41% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| RHM.DE | 2010-12-23 → 2025-12-31 | 15.0 | 2 | 6% | +3125% | -24% | -8% | -65% | -18% | -8% | +4156% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 43% | +2740% | +188% | 32% | -54% | -18% | +412% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| 6146.T | 2010-04-26 → 2026-05-22 | 16.1 | 2 | 4% | +2259% | -1% | -0% | -61% | -12% | +12% | +2275% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 42% | +1834% | +155% | 32% | -46% | -13% | +43% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 52% | +1826% | +38% | 11% | -51% | -24% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 50% | +1819% | +86% | 21% | -77% | -20% | +71% | +23% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 8 | 50% | +1772% | +358% | 52% | -65% | -23% | +238% | +26% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 54% | +1668% | +219% | 40% | -70% | -18% | +143% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +189% | 38% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 6 | 71% | +1577% | +269% | 46% | -62% | -45% | +317% | +27% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 7 | 48% | +1576% | +133% | 30% | -41% | -14% | +57% | +21% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 11 | 24% | +1563% | +124% | 29% | -76% | -13% | +78% | +23% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 25, 2009: 33, 2010: 38, 2011: 47, 2012: 54, 2013: 55, 2014: 58, 2015: 72, 2016: 67, 2017: 63, 2018: 77, 2019: 70, 2020: 62, 2021: 86, 2022: 81, 2023: 56, 2024: 73, 2025: 85, 2026: 75. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-10-31 | 101 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| TDG | 2008-11-30 | 2025-10-31 | 100 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| NFLX | 2009-10-30 | 2019-11-29 | 99 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| AXON | 2013-09-30 | 2026-05-31 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| MELI | 2010-08-31 | 2025-07-31 | 89 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| CSU.TO | 2010-02-28 | 2025-08-31 | 88 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| BKNG | 2008-11-30 | 2025-10-31 | 87 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2017, 2023, 2024, 2025 |
| LOTB.BR | 2008-11-30 | 2025-02-28 | 82 | 2008, 2009, 2010, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2008-11-30 | 2026-12-31 | 79 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 76 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| 2020.HK | 2010-08-31 | 2022-02-28 | 76 | 2010, 2011, 2014, 2015, 2016, 2018, 2019, 2020, 2021, 2022 |
| NOW | 2014-12-31 | 2025-07-31 | 72 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-05-31 | 71 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2008-12-31 | 2024-11-29 | 66 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 65 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| ULTA | 2010-05-31 | 2023-04-30 | 65 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| REGN | 2011-07-31 | 2023-10-31 | 65 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| NEM.DE | 2015-07-31 | 2020-12-31 | 65 | 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| AOT.BK | 2013-03-31 | 2019-04-30 | 61 | 2013, 2014, 2016, 2017, 2018, 2019 |
| BIMAS.IS | 2008-11-30 | 2025-05-30 | 59 | 2008, 2009, 2010, 2011, 2013, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 58 | 2014, 2015, 2016, 2017, 2018, 2021 |
| WTC.AX | 2018-07-31 | 2025-03-31 | 58 | 2018, 2019, 2020, 2022, 2023, 2024, 2025 |
| ADBE | 2016-12-30 | 2021-08-31 | 57 | 2016, 2017, 2018, 2019, 2020, 2021 |
| NVMI.TA | 2017-11-30 | 2026-12-31 | 56 | 2017, 2018, 2021, 2022, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| META | 2014-09-30 | 2025-11-30 | 54 | 2014, 2015, 2016, 2017, 2024, 2025 |
| 2331.HK | 2018-07-31 | 2022-12-30 | 54 | 2018, 2019, 2020, 2021, 2022 |
| URI | 2012-12-31 | 2025-05-30 | 53 | 2012, 2013, 2014, 2015, 2023, 2024, 2025 |
| COMI.CA | 2014-02-28 | 2026-12-31 | 53 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 6920.T | 2017-05-31 | 2022-11-30 | 52 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ODFL | 2012-01-31 | 2023-09-29 | 50 | 2012, 2013, 2014, 2015, 2022, 2023 |
| RMS.PA | 2008-11-30 | 2024-08-30 | 50 | 2008, 2009, 2012, 2013, 2022, 2023, 2024 |
| ISRG | 2008-11-30 | 2025-09-30 | 49 | 2008, 2009, 2010, 2012, 2013, 2018, 2019, 2024, 2025 |
| TEAM | 2018-06-29 | 2022-06-30 | 49 | 2018, 2019, 2020, 2021, 2022 |
| GILD | 2008-11-30 | 2016-01-31 | 49 | 2008, 2009, 2013, 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 18, 2009: 24, 2010: 23, 2011: 24, 2012: 27, 2013: 35, 2014: 33, 2015: 51, 2016: 48, 2017: 45, 2018: 51, 2019: 41, 2020: 45, 2021: 64, 2022: 57, 2023: 25, 2024: 43, 2025: 56, 2026: 58. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-10-31 | 101 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2009-10-30 | 2019-11-29 | 99 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| CSU.TO | 2010-02-28 | 2025-08-31 | 88 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| MELI | 2010-08-31 | 2025-07-31 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2015-01-30 | 2026-05-31 | 74 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-30 | 2024-12-31 | 71 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2017, 2024 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NOW | 2015-07-31 | 2025-07-31 | 65 | 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-10-31 | 62 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NVDA | 2017-07-31 | 2026-04-30 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| BIMAS.IS | 2008-11-30 | 2025-05-30 | 59 | 2008, 2009, 2010, 2011, 2013, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 59 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-05-31 | 58 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MPWR | 2015-06-30 | 2023-02-28 | 57 | 2015, 2016, 2017, 2018, 2021, 2022, 2023 |
| ULTA | 2010-05-31 | 2017-09-29 | 57 | 2010, 2011, 2012, 2013, 2016, 2017 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| LOTB.BR | 2016-08-31 | 2025-02-28 | 53 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AAPL | 2008-11-30 | 2016-02-29 | 48 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| 2020.HK | 2018-04-30 | 2022-02-28 | 47 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-10-31 | 46 | 2013, 2014, 2015, 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2025-06-30 | 45 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 45 | 2015, 2016, 2017, 2018, 2021 |
| NTRA | 2021-02-28 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| CCL-B.TO | 2014-08-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| WTC.AX | 2022-04-29 | 2025-03-31 | 36 | 2022, 2023, 2024, 2025 |
| CMG | 2010-09-30 | 2015-10-30 | 36 | 2010, 2011, 2012, 2014, 2015 |
| 6920.T | 2019-08-30 | 2022-07-31 | 36 | 2019, 2020, 2021, 2022 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| ILMN | 2008-11-30 | 2015-11-30 | 35 | 2008, 2009, 2014, 2015 |
| CRM | 2008-11-30 | 2019-12-31 | 35 | 2008, 2010, 2011, 2012, 2016, 2018, 2019 |
| SHP.JO | 2010-02-28 | 2012-12-31 | 35 | 2010, 2011, 2012 |
| PWR | 2024-03-31 | 2026-12-31 | 34 | 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 17, 2011: 16, 2012: 17, 2013: 26, 2014: 19, 2015: 22, 2016: 19, 2017: 25, 2018: 25, 2019: 16, 2020: 17, 2021: 18, 2022: 23, 2023: 21, 2024: 22, 2025: 19, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-03-31 | 57 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| BKNG | 2008-11-30 | 2012-07-31 | 45 | 2008, 2009, 2010, 2011, 2012 |
| ULTA | 2010-05-31 | 2017-02-28 | 44 | 2010, 2011, 2012, 2016, 2017 |
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| CSU.TO | 2010-02-28 | 2016-04-29 | 43 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| TSLA | 2013-11-29 | 2022-05-31 | 34 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 31 | 2023, 2024, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| 6920.T | 2019-10-31 | 2022-03-31 | 29 | 2019, 2020, 2021, 2022 |
| MELI | 2010-08-31 | 2021-01-31 | 28 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| AMZN | 2009-06-30 | 2018-10-31 | 27 | 2009, 2010, 2011, 2016, 2017, 2018 |
| PLTR | 2024-05-31 | 2026-05-31 | 25 | 2024, 2025, 2026 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| VEEV | 2017-05-31 | 2020-07-31 | 23 | 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| BIMAS.IS | 2008-12-31 | 2024-07-31 | 21 | 2008, 2009, 2010, 2013, 2024 |
| CMG | 2010-10-31 | 2012-06-29 | 21 | 2010, 2011, 2012 |
| TDG | 2012-01-31 | 2020-02-28 | 21 | 2012, 2013, 2020 |
| AAPL | 2008-11-30 | 2012-11-30 | 20 | 2008, 2010, 2011, 2012 |
| INCY | 2014-03-31 | 2015-12-31 | 19 | 2014, 2015 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 18 | 2008, 2009, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| 2018.HK | 2013-04-30 | 2017-12-31 | 17 | 2013, 2017 |
| XYZ | 2018-10-31 | 2021-10-31 | 17 | 2018, 2019, 2021 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-06-30 | 17 | 2015, 2016, 2017 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| WTC.AX | 2022-08-31 | 2024-01-31 | 16 | 2022, 2023, 2024 |
| XPO | 2011-06-30 | 2015-05-31 | 16 | 2011, 2012, 2014, 2015 |
| FTNT | 2015-08-31 | 2022-12-30 | 16 | 2015, 2019, 2022 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| NEM.DE | 2015-12-31 | 2017-04-30 | 15 | 2015, 2016, 2017 |
| ASURB.MX | 2012-12-31 | 2023-08-31 | 15 | 2012, 2013, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 17, 2011: 16, 2012: 17, 2013: 26, 2014: 19, 2015: 22, 2016: 19, 2017: 25, 2018: 25, 2019: 16, 2020: 17, 2021: 18, 2022: 23, 2023: 21, 2024: 22, 2025: 19, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-03-31 | 57 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| BKNG | 2008-11-30 | 2012-07-31 | 45 | 2008, 2009, 2010, 2011, 2012 |
| ULTA | 2010-05-31 | 2017-02-28 | 44 | 2010, 2011, 2012, 2016, 2017 |
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| CSU.TO | 2010-02-28 | 2016-04-29 | 43 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| TSLA | 2013-11-29 | 2022-05-31 | 34 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 31 | 2023, 2024, 2026 |
| NVDA | 2017-07-31 | 2025-07-31 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| 6920.T | 2019-10-31 | 2022-03-31 | 29 | 2019, 2020, 2021, 2022 |
| MELI | 2010-08-31 | 2021-01-31 | 28 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| AMZN | 2009-06-30 | 2018-10-31 | 27 | 2009, 2010, 2011, 2016, 2017, 2018 |
| PLTR | 2024-05-31 | 2026-05-31 | 25 | 2024, 2025, 2026 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| VEEV | 2017-05-31 | 2020-07-31 | 23 | 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| BIMAS.IS | 2008-12-31 | 2024-07-31 | 21 | 2008, 2009, 2010, 2013, 2024 |
| CMG | 2010-10-31 | 2012-06-29 | 21 | 2010, 2011, 2012 |
| TDG | 2012-01-31 | 2020-02-28 | 21 | 2012, 2013, 2020 |
| AAPL | 2008-11-30 | 2012-11-30 | 20 | 2008, 2010, 2011, 2012 |
| INCY | 2014-03-31 | 2015-12-31 | 19 | 2014, 2015 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 18 | 2008, 2009, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| 2018.HK | 2013-04-30 | 2017-12-31 | 17 | 2013, 2017 |
| XYZ | 2018-10-31 | 2021-10-31 | 17 | 2018, 2019, 2021 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-06-30 | 17 | 2015, 2016, 2017 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| WTC.AX | 2022-08-31 | 2024-01-31 | 16 | 2022, 2023, 2024 |
| XPO | 2011-06-30 | 2015-05-31 | 16 | 2011, 2012, 2014, 2015 |
| FTNT | 2015-08-31 | 2022-12-30 | 16 | 2015, 2019, 2022 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| NEM.DE | 2015-12-31 | 2017-04-30 | 15 | 2015, 2016, 2017 |
| ASURB.MX | 2012-12-31 | 2023-08-31 | 15 | 2012, 2013, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 11, 2009: 21, 2010: 20, 2011: 21, 2012: 23, 2013: 22, 2014: 20, 2015: 23, 2016: 21, 2017: 26, 2018: 21, 2019: 19, 2020: 18, 2021: 19, 2022: 26, 2023: 25, 2024: 23, 2025: 21, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-01-31 | 49 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| ULTA | 2010-05-31 | 2023-02-28 | 44 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| BKNG | 2008-11-30 | 2012-07-31 | 43 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-04-30 | 2025-07-31 | 42 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-08-31 | 2021-07-30 | 40 | 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-01-31 | 2020-10-30 | 36 | 2014, 2015, 2016, 2019, 2020 |
| 6920.T | 2017-05-31 | 2021-12-31 | 33 | 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-11-29 | 2022-05-31 | 33 | 2013, 2014, 2020, 2021, 2022 |
| GMAB.CO | 2013-11-29 | 2017-05-31 | 33 | 2013, 2014, 2015, 2016, 2017 |
| REGN | 2011-07-31 | 2013-10-31 | 28 | 2011, 2012, 2013 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2022, 2023, 2024, 2026 |
| ILMN | 2008-11-30 | 2015-06-30 | 24 | 2008, 2009, 2014, 2015 |
| GILD | 2008-11-30 | 2014-10-31 | 24 | 2008, 2009, 2013, 2014 |
| 2331.HK | 2019-06-30 | 2022-06-30 | 23 | 2019, 2020, 2021, 2022 |
| PLTR | 2024-06-30 | 2026-03-31 | 22 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-08-31 | 22 | 2016, 2017, 2018 |
| NEM.DE | 2015-09-30 | 2018-10-31 | 22 | 2015, 2016, 2017, 2018 |
| AXON | 2013-09-30 | 2025-04-30 | 21 | 2013, 2014, 2015, 2019, 2023, 2024, 2025 |
| WTC.AX | 2018-07-31 | 2023-03-31 | 20 | 2018, 2019, 2022, 2023 |
| PNDORA.CO | 2013-11-29 | 2016-05-31 | 20 | 2013, 2014, 2015, 2016 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| 1548.HK | 2018-04-30 | 2022-10-31 | 19 | 2018, 2019, 2022 |
| PANW | 2015-05-31 | 2023-06-30 | 19 | 2015, 2016, 2022, 2023 |
| MELI | 2010-08-31 | 2020-11-30 | 19 | 2010, 2011, 2017, 2019, 2020 |
| MNST | 2011-10-31 | 2016-02-29 | 19 | 2011, 2012, 2015, 2016 |
| TEAM | 2018-07-31 | 2020-02-28 | 19 | 2018, 2019, 2020 |
| FTAI | 2023-10-31 | 2025-04-30 | 19 | 2023, 2024, 2025 |
| LOTB.BR | 2008-12-31 | 2017-02-28 | 18 | 2008, 2009, 2016, 2017 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CMG | 2010-11-30 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| AMZN | 2009-09-30 | 2017-02-28 | 17 | 2009, 2010, 2011, 2016, 2017 |
| LPP.WA | 2012-12-31 | 2014-03-31 | 16 | 2012, 2013, 2014 |
| BIMAS.IS | 2008-12-31 | 2024-02-29 | 16 | 2008, 2009, 2010, 2024 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| FFIV | 2010-02-28 | 2011-05-31 | 16 | 2010, 2011 |
| INCY | 2014-04-30 | 2015-12-31 | 15 | 2014, 2015 |
| TDG | 2009-09-30 | 2012-12-31 | 15 | 2009, 2010, 2012 |
| 2018.HK | 2010-06-30 | 2017-11-30 | 15 | 2010, 2013, 2017 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 36 | 28 / 8 | 37% | 4.5% | 50% | +9.9% | +2.9% | 18 | 16 | 9 | 6 | 43 |
| 2020-02-19 | 47 | 37 / 10 | 39% | 6.2% | 53% | +15.6% | +18.9% | 22 | 23 | 12 | 13 | 21 |
| 2025-02-19 | 44 | 29 / 15 | 40% | 5.0% | 52% | +19.8% | +19.1% | 21 | 21 | 13 | 9 | 52 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | 2331.HK | 0.87 (2018-04-13) | 0.57 (2018-10-11) | 34% | third | 2019-01-04, 0.76 | 11.6% | 2019-01-29, 0.87 | peak | +14.7% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | COMI.CA | 32.52 (2018-04-27) | 23.77 (2018-12-06) | 27% | db | 2019-01-04, 26.12 | 4.8% | 2019-04-30, 33.12 | peak | +26.8% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | BIMAS.IS | 4.24 (2017-09-07) | 2.06 (2018-08-31) | 52% | third | 2019-01-07, 3.14 | 11.2% | 2019-03-25, 2.78 | stop | -11.4% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | DNP.WA | 3.10 (2018-05-17) | 2.06 (2018-11-07) | 34% | third | 2019-01-08, 2.70 | 10.9% | 2019-03-19, 3.18 | peak | +17.9% |  | 1x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% |  | 1x |
| 2018-08-29 | LOTB.BR | 2900.29 (2018-08-09) | 2168.65 (2018-12-18) | 25% | third | 2019-01-09, 2498.60 | 3.4% | 2019-01-14, 2403.35 | stop | -3.8% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% | yes | 2x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | CSU.TO | 810.06 (2018-07-19) | 579.41 (2019-01-03) | 28% | third | 2019-01-10, 659.77 | 0.5% | 2019-02-14, 817.34 | peak | +23.9% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | TCELL.IS | 3.01 (2018-01-23) | 1.07 (2018-09-05) | 65% | third | 2019-01-16, 1.83 | 6.1% | 2019-03-25, 1.67 | stop | -8.5% |  | 1x |
| 2018-08-29 | 2020.HK | 5.31 (2018-06-13) | 3.33 (2018-10-16) | 37% | third | 2019-01-18, 4.07 | 1.9% | 2019-03-04, 5.37 | peak | +32.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | 1099.HK | 4.08 (2018-04-05) | 2.87 (2019-01-03) | 30% | third | 2019-01-24, 3.31 | 1.2% | 2019-01-28, 3.27 | stop | -1.3% |  | 1x |
| 2018-08-29 | NVMI.TA | 3185.82 (2018-06-06) | 2131.70 (2018-12-24) | 33% | db | 2019-01-24, 2403.40 | 7.7% | 2019-09-26, 3210.01 | peak | +33.6% |  | 1x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | INF.L | 11.33 (2018-07-12) | 7.58 (2019-01-03) | 33% | third | 2019-01-25, 8.85 | 0.2% | 2019-02-07, 8.80 | stop | -0.5% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | 9697.T | 5.99 (2018-08-07) | 4.10 (2018-12-26) | 31% | third | 2019-01-30, 4.80 | 1.5% | 2019-02-07, 4.66 | stop | -2.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 1888.HK | 1.01 (2018-03-15) | 0.39 (2018-10-29) | 61% | third | 2019-02-13, 0.63 | 5.1% | 2019-02-15, 0.59 | stop | -6.4% |  | 1x |
| 2018-08-29 | MU | 61.04 (2018-05-29) | 28.29 (2018-12-24) | 54% | third | 2019-02-13, 40.63 | 3.5% | 2019-03-05, 38.98 | stop | -4.1% | yes | 2x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2018-08-29 | 1093.HK | 1.37 (2018-06-05) | 0.53 (2019-01-03) | 61% | third | 2019-04-09, 0.86 | 5.7% | 2019-04-18, 0.81 | stop | -6.0% |  | 1x |
| 2018-08-29 | 1548.HK | 4.14 (2018-01-29) | 1.21 (2018-12-27) | 71% | third | 2019-04-09, 2.45 | 10.7% | 2019-05-20, 2.15 | stop | -12.2% |  | 1x |
| 2018-08-29 | PAH3.DE | 66.42 (2018-01-16) | 40.16 (2019-01-03) | 40% | third | 2019-04-17, 50.58 | 3.3% | 2019-04-25, 48.82 | stop | -3.5% | yes | 2x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2331.HK | 2.50 (2020-01-17) | 1.48 (2020-03-18) | 41% | db | 2020-03-25, 1.80 | 15.0% | 2020-06-02, 2.54 | peak | +41.1% | yes | 2x |
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | ASM.AS | 129.32 (2020-01-24) | 61.52 (2020-03-18) | 52% | third | 2020-03-30, 91.75 | 8.3% | 2020-04-03, 83.82 | stop | -8.6% | yes | 2x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | COMI.CA | 37.48 (2020-02-07) | 24.65 (2020-03-18) | 34% | db | 2020-04-09, 28.99 | 14.7% | 2021-04-05, 24.14 | stop | -16.7% | yes | 2x |
| 2020-02-19 | 2020.HK | 8.74 (2020-01-16) | 5.13 (2020-03-19) | 41% | third | 2020-04-13, 6.63 | 4.4% | 2020-07-08, 8.84 | peak | +33.5% | yes | 2x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | 1530.HK | 1.84 (2019-04-09) | 0.79 (2020-03-23) | 57% | third | 2020-05-18, 1.15 | 0.5% | 2020-05-21, 1.12 | stop | -2.0% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TCELL.IS | 1.97 (2019-02-28) | 1.40 (2020-05-07) | 29% | third | 2020-05-26, 1.59 | 0.2% | 2020-05-27, 1.58 | stop | -1.0% |  | 1x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | 9995.HK | 4.18 (2024-05-16) | 2.01 (2025-02-24) | 52% | third | 2025-04-09, 3.31 | 17.3% | 2025-04-15, 4.31 | peak | +30.2% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | 2020.HK | 12.87 (2024-10-07) | 9.14 (2025-04-07) | 29% | third | 2025-04-16, 10.60 | 2.0% | 2025-10-30, 10.16 | stop | -4.1% | yes | 2x |
| 2025-02-19 | IFT.NZ | 7.56 (2024-10-29) | 5.01 (2025-04-07) | 34% | third | 2025-04-17, 6.10 | 3.9% | 2026-04-21, 7.18 | time | +17.7% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | NTRS | 108.56 (2025-02-18) | 81.19 (2025-04-08) | 25% | db | 2025-04-24, 88.83 | 6.1% | 2025-06-23, 116.97 | peak | +31.7% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | SNOW | 234.03 (2024-02-27) | 130.53 (2025-04-04) | 44% | db | 2025-04-24, 158.66 | 13.7% | 2025-08-28, 241.00 | peak | +51.9% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | RCL | 265.59 (2025-01-30) | 172.58 (2025-04-04) | 35% | third | 2025-04-25, 205.59 | 1.0% | 2025-06-06, 268.78 | peak | +30.7% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | 3998.HK | 0.56 (2024-10-23) | 0.42 (2025-04-07) | 26% | db | 2025-04-28, 0.47 | 6.6% | 2025-09-17, 0.56 | peak | +20.6% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | META | 731.91 (2025-02-14) | 481.96 (2025-04-21) | 34% | third | 2025-05-02, 593.69 | 4.8% | 2025-06-30, 734.54 | peak | +23.7% | yes | 2x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | BZ | 21.66 (2024-05-20) | 13.04 (2025-04-21) | 40% | third | 2025-05-13, 16.91 | 5.9% | 2025-08-21, 22.53 | peak | +33.2% | yes | 2x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% | yes | 2x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2014-11-30 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-05-31 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-09-30 | 2023-05-31 | +1347% |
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
| FIX | 2023 | 2008-07-31 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-08-31 | 2008-08-31 | +2407% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2019-12-31 | +354% |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-06-30 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2010-03-31 | 2010-03-31 | +4406% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2009-09-30 | 2010-05-31 | +3070% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 1298; with income statements: 1288; with ≥ 40 quarters (10y): 1117; median first quarter: 2002-12-30; median earnings rows: 74
- FMP errors (top): {'failed': 3}
- Tickers with usable quarters: 1289; median quarters per ticker: 73; earliest usable quarter overall: 1985-02-28

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
