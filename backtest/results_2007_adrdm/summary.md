# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:50 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1713 tickers with prices · 1065 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13889 | +0.2% | +1.0% | +2.5% | +5.7% | 49% | +17.8% | +0.1% |
| 2 | 14064 | +0.1% | +0.5% | +1.4% | +2.9% | 49% | +14.9% | -2.6% |
| 3 | 14191 | +0.3% | +0.8% | +1.4% | +3.0% | 50% | +15.1% | -2.5% |
| 4 | 14211 | +0.3% | +0.9% | +1.8% | +3.7% | 51% | +15.8% | -1.8% |
| 5 | 14133 | +0.3% | +0.8% | +1.6% | +3.7% | 52% | +15.8% | -1.8% |
| 6 | 14089 | +0.5% | +1.5% | +3.0% | +5.8% | 53% | +17.9% | +0.3% |
| 7 | 14040 | +0.5% | +1.5% | +3.1% | +6.2% | 55% | +18.3% | +0.7% |
| 8 | 14051 | +0.6% | +1.6% | +3.1% | +6.2% | 54% | +18.3% | +0.7% |
| 9 | 13942 | +0.7% | +1.9% | +4.1% | +8.3% | 56% | +20.3% | +2.7% |
| 10 | 13739 | +0.9% | +2.6% | +5.0% | +10.1% | 56% | +22.1% | +4.5% |

Top decile minus bottom decile, 12M excess return: **+4.4 pp**; rank correlation of decile vs 12M excess: **0.87**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 131763 | 13.0% | 2.8% | 5.3% |
| Score decile 10 | 12890 | 19.1% | 4.6% | 7.4% |
| Score decile 1 | 13055 | 14.2% | 3.8% | 6.0% |
| Score top quintile ∩ buy state | 9347 | 17.9% | 4.6% | 6.6% |
| Score top decile ∩ buy state | 4911 | 19.6% | 5.3% | 7.5% |
| Financials lane top decile ∩ buy state | 730 | 14.0% | 1.1% | 2.7% |
| Current gates proxy | 11800 | 16.8% | 4.5% | 9.2% |
| Inflection (buy state + accelerating growth) | 15262 | 15.7% | 3.9% | 5.7% |
| Score top quintile ∩ buy state OR Inflection | 19886 | 15.6% | 3.6% | 5.5% |
| Buy state, any score (all tickers) | 81080 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.9% / 61% (n=7949)
- 2020–22: +4.4% / 49% (n=2383)
- 2023–26: +9.9% / 50% (n=2558)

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
| Exit | 7653 | +1.0% | +3.2% | +11.4% | 59% |
| Caution | 4381 | +0.5% | +1.9% | +7.8% | 54% |
| Pullback-buy | 68 | +2.3% | +4.0% | +13.3% | 66% |
| Breakout | 1233 | +0.5% | +1.4% | +9.4% | 54% |
| Confirmed trend | 8518 | +0.7% | +2.2% | +9.7% | 55% |
| Base | 5872 | +0.7% | +1.5% | +6.4% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +12.3% | +19.1% | 0.70 | -30.2% | 49% | 4 |
| Financials lane: top quintile ∩ Buy state | +13.2% | +16.4% | 0.84 | -28.7% | 57% | 8 |
| Score top decile | +19.4% | +19.9% | 1.00 | -48.7% | 65% | 60 |
| Score top quintile ∩ Buy state | +17.9% | +18.6% | 0.98 | -42.8% | 62% | 44 |
| Score top decile ∩ Buy state | +17.7% | +20.4% | 0.91 | -56.2% | 58% | 23 |
| Score top decile ∩ Confirmed trend | +19.7% | +20.3% | 0.99 | -51.5% | 62% | 20 |
| Buy state only (all tickers) | +13.2% | +16.0% | 0.86 | -47.1% | 65% | 378 |
| Inflection (buy state + accelerating growth) | +15.7% | +17.3% | 0.93 | -43.6% | 62% | 72 |
| Score top quintile ∩ Buy state OR Inflection | +15.9% | +17.1% | 0.96 | -44.8% | 62% | 93 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.2% | +21.4% | 1.01 | -56.5% | 63% | 57 |
| 12-1 momentum top decile (all) | +19.9% | +21.0% | 0.97 | -53.8% | 68% | 149 |
| Scored universe (equal weight) | +14.7% | +16.9% | 0.90 | -45.2% | 66% | 612 |
| All tickers (equal weight) | +13.5% | +18.0% | 0.80 | -49.1% | 63% | 1495 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +21.2% | +17.5% | 1.19 | -20.5% | 54% | 23 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +22.7% | +17.4% | 1.27 | -20.3% | 58% | 20 |
| Score top decile + NDX storm-warning regime | +21.1% | +16.2% | 1.27 | -20.8% | 59% | 60 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.3% | +15.3% | 1.18 | -21.4% | 57% | 72 |
| Scored universe (equal weight) + NDX storm-warning regime | +15.7% | +13.4% | 1.16 | -18.4% | 60% | 612 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +21.5% | +17.7% | 1.19 | -19.3% | 54% | 23 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +22.9% | +17.6% | 1.27 | -19.2% | 58% | 20 |
| Score top decile + NDX storm-warning, all-or-nothing | +21.4% | +16.3% | 1.28 | -20.8% | 59% | 60 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.3% | +15.5% | 1.17 | -21.4% | 57% | 72 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +15.8% | +13.6% | 1.15 | -22.9% | 60% | 612 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3432** across 1348 tickers (1324 episodes in names with fundamentals). Median gain 182%, median length 505 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3432 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 1324 | 92% | **70%** | 36% | 40% |
| Score top quintile | with fundamentals | 1324 | 51% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1324 | 42% | **27%** | 15% | 31% |
| Current gates proxy | with fundamentals | 1324 | 32% | **21%** | 15% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1324 | 71% | **47%** | 22% | 32% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1324 | 77% | **52%** | 25% | 34% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3382): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 215 | 18% | 28% | 33% | 54% |
| 2009 | 114 | 15% | 32% | 36% | 52% |
| 2010 | 26 | 38% | 42% | 46% | 62% |
| 2011 | 29 | 31% | 48% | 55% | 66% |
| 2012 | 71 | 21% | 49% | 54% | 82% |
| 2013 | 23 | 43% | 52% | 57% | 87% |
| 2014 | 14 | 57% | 57% | 71% | 93% |
| 2015 | 14 | 64% | 71% | 86% | 86% |
| 2016 | 53 | 38% | 64% | 70% | 81% |
| 2017 | 28 | 57% | 71% | 82% | 93% |
| 2018 | 16 | 69% | 94% | 94% | 100% |
| 2019 | 43 | 53% | 77% | 86% | 91% |
| 2020 | 317 | 16% | 42% | 44% | 67% |
| 2021 | 10 | 30% | 10% | 30% | 30% |
| 2022 | 102 | 42% | 57% | 62% | 73% |
| 2023 | 62 | 42% | 69% | 74% | 84% |
| 2024 | 60 | 42% | 52% | 63% | 83% |
| 2025 | 110 | 25% | 57% | 63% | 85% |
| 2026 | 17 | 6% | 0% | 6% | 6% |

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
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| GMAB.CO | 2011-11-02 | 2017-09-08 | +3991% | 2013-09-30 | 12% | 2012-07-31 | 55% | yes | -14% |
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
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2023-10-31 | 38% | 2023-01-31 | 51% | yes | -37% |
| 5801.T | 2024-01-21 | 2026-05-26 | +2356% | – |  | 2024-04-30 | 72% | yes | -48% |
| REGN | 2010-06-28 | 2015-08-05 | +2341% | 2012-10-31 | 14% | 2011-02-28 | 66% | yes | -21% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| 6920.T | 2018-10-24 | 2021-12-28 | +2240% | 2019-07-31 | 53% | 2019-07-31 | 53% | yes | -29% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| RHM.DE | 2021-06-03 | 2025-09-24 | +2224% | 2024-12-31 | 12% | 2022-02-28 | 70% | yes | -16% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +20.6% | -36.0% | 2026-11-20 | 1.10 | 1901 | 37% | +6.6% | -2.6% | 6% | 0% | 57 / 97 | 27.2 | 47 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +20.0% | -34.0% | 2026-11-20 | 1.11 | 1901 | 37% | +6.6% | -2.6% | 6% | 0% | 57 / 97 | 27.2 | 47 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +19.9% | -29.3% | 2018-12-24 | 1.10 | 1712 | 38% | +7.0% | -2.3% | 7% | 0% | 70 / 104 | 26.2 | 47 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.9% | -34.6% | 2026-11-20 | 1.20 | 1142 | 43% | +10.6% | -2.5% | 10% | 0% | 103 / 145 | 24.5 | 47 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.3% | -32.4% | 2026-11-20 | 1.21 | 1142 | 43% | +10.6% | -2.5% | 10% | 0% | 103 / 145 | 24.5 | 47 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.1% | -26.2% | 2023-03-13 | 1.17 | 1047 | 43% | +9.7% | -2.8% | 9% | 0% | 104 / 145 | 22.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.0% | -31.1% | 2026-11-20 | 1.19 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.5% | -28.7% | 2026-11-20 | 1.21 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.8% | -26.5% | 2023-03-13 | 1.16 | 901 | 45% | +11.5% | -2.1% | 11% | 0% | 122 / 168 | 22.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +22.0% | -26.0% | 2018-12-24 | 1.25 | 1155 | 46% | +12.5% | -1.5% | 11% | 1% | 130 / 178 | 30.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +21.7% | -25.9% | 2018-12-24 | 1.24 | 1191 | 47% | +12.4% | -1.4% | 11% | 1% | 130 / 179 | 31.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.3% | -25.7% | 2026-11-20 | 1.21 | 935 | 49% | +24.4% | -0.2% | 15% | 3% | 192 / 313 | 43.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.1% | -25.7% | 2023-03-13 | 1.21 | 885 | 48% | +20.2% | -1.1% | 13% | 2% | 163 / 269 | 35.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.7% | -30.8% | 2026-11-20 | 1.15 | 942 | 46% | +14.7% | -1.7% | 12% | 1% | 134 / 197 | 27.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.0% | -29.1% | 2026-11-20 | 1.18 | 947 | 46% | +15.0% | -1.8% | 12% | 2% | 133 / 194 | 27.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +22.9% | -29.5% | 2026-11-20 | 1.22 | 959 | 46% | +15.3% | -1.8% | 12% | 1% | 134 / 191 | 27.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.9% | -26.7% | 2026-11-20 | 1.19 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.0% | -30.0% | 2019-03-04 | 1.08 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.5% | -29.6% | 2022-06-13 | 1.11 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.0% | -44.3% | 2008-10-09 | 1.00 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +18.9% | -33.3% | 2026-11-20 | 1.12 | 978 | 47% | +9.3% | -1.1% | 9% | 1% | 104 / 152 | 21.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +21.7% | -27.5% | 2026-11-20 | 1.21 | 956 | 46% | +11.6% | -1.6% | 11% | 1% | 122 / 170 | 23.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +22.6% | -27.8% | 2026-11-20 | 1.21 | 805 | 44% | +12.2% | -2.7% | 11% | 1% | 116 / 166 | 19.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +21.8% | -26.1% | 2023-03-13 | 1.21 | 923 | 46% | +12.8% | -1.5% | 11% | 1% | 128 / 176 | 24.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +21.8% | -27.4% | 2023-03-13 | 1.22 | 847 | 46% | +13.0% | -1.8% | 11% | 1% | 129 / 177 | 22.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.2% | -28.7% | 2023-03-13 | 1.20 | 776 | 45% | +12.9% | -2.0% | 11% | 1% | 126 / 176 | 20.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +20.8% | -27.7% | 2023-03-13 | 1.16 | 678 | 46% | +12.9% | -1.7% | 10% | 1% | 129 / 174 | 17.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +20.7% | -28.5% | 2023-10-26 | 1.16 | 872 | 46% | +12.9% | -1.4% | 11% | 1% | 129 / 177 | 22.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +23.3% | -33.1% | 2026-11-20 | 1.22 | 1026 | 47% | +13.1% | -1.3% | 11% | 1% | 128 / 175 | 26.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +24.2% | -34.0% | 2026-11-20 | 1.25 | 1167 | 47% | +14.1% | -1.5% | 12% | 1% | 128 / 174 | 30.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +23.8% | -32.9% | 2026-11-20 | 1.24 | 1138 | 47% | +14.1% | -1.4% | 12% | 1% | 128 / 175 | 29.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +21.8% | -27.8% | 2026-11-20 | 1.19 | 932 | 47% | +12.8% | -1.3% | 11% | 1% | 126 / 173 | 23.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +22.2% | -27.0% | 2026-11-20 | 1.21 | 946 | 46% | +12.9% | -1.5% | 11% | 1% | 127 / 175 | 24.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +22.5% | -27.5% | 2026-11-20 | 1.22 | 946 | 46% | +13.0% | -1.4% | 11% | 1% | 128 / 175 | 24.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +22.3% | -25.8% | 2023-03-13 | 1.21 | 949 | 47% | +12.8% | -1.4% | 11% | 1% | 126 / 173 | 24.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +22.6% | -27.5% | 2026-11-20 | 1.22 | 946 | 46% | +13.1% | -1.4% | 11% | 1% | 127 / 175 | 24.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +22.5% | -28.6% | 2026-11-20 | 1.22 | 946 | 46% | +13.0% | -1.6% | 12% | 1% | 128 / 175 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +22.5% | -28.5% | 2026-11-20 | 1.21 | 946 | 46% | +13.0% | -1.6% | 11% | 1% | 128 / 175 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +22.5% | -26.8% | 2026-11-20 | 1.22 | 946 | 46% | +13.0% | -1.4% | 11% | 1% | 127 / 175 | 24.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +22.1% | -25.7% | 2023-03-13 | 1.20 | 949 | 46% | +12.8% | -1.4% | 11% | 1% | 126 / 173 | 24.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +21.8% | -27.2% | 2026-11-20 | 1.21 | 954 | 46% | +11.9% | -1.6% | 11% | 1% | 123 / 171 | 24.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +21.7% | -26.2% | 2026-11-20 | 1.21 | 954 | 46% | +11.8% | -1.6% | 11% | 1% | 123 / 170 | 24.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +24.2% | -31.7% | 2026-11-20 | 1.26 | 1172 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 172 | 29.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +24.3% | -31.2% | 2026-11-20 | 1.27 | 1172 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 172 | 29.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +24.1% | -33.2% | 2026-11-20 | 1.26 | 1172 | 46% | +14.0% | -1.6% | 12% | 1% | 126 / 173 | 29.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +23.9% | -30.5% | 2026-11-20 | 1.26 | 1142 | 47% | +14.1% | -1.4% | 12% | 1% | 127 / 173 | 29.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +24.0% | -30.0% | 2026-11-20 | 1.26 | 1142 | 47% | +14.1% | -1.4% | 12% | 1% | 126 / 173 | 29.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +23.4% | -30.0% | 2026-11-20 | 1.24 | 1028 | 47% | +13.3% | -1.3% | 11% | 1% | 128 / 174 | 26.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +23.8% | -29.2% | 2026-11-20 | 1.26 | 1164 | 47% | +13.3% | -1.2% | 12% | 1% | 119 / 165 | 28.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +23.8% | -30.7% | 2026-11-20 | 1.26 | 1180 | 46% | +13.1% | -1.6% | 12% | 1% | 121 / 169 | 29.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +23.9% | -31.5% | 2026-11-20 | 1.26 | 1180 | 46% | +13.2% | -1.6% | 12% | 1% | 122 / 169 | 29.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +23.9% | -28.7% | 2026-11-20 | 1.27 | 1164 | 47% | +13.3% | -1.2% | 12% | 1% | 119 / 165 | 28.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +23.4% | -28.1% | 2026-11-20 | 1.26 | 1172 | 47% | +12.3% | -1.3% | 12% | 1% | 114 / 161 | 27.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +23.8% | -28.8% | 2026-11-20 | 1.27 | 1032 | 46% | +13.9% | -1.8% | 12% | 1% | 124 / 172 | 26.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +22.3% | -28.1% | 2026-11-20 | 1.22 | 960 | 46% | +13.5% | -2.1% | 11% | 1% | 124 / 172 | 24.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +23.3% | -27.9% | 2026-11-20 | 1.26 | 1050 | 46% | +13.0% | -1.6% | 11% | 1% | 116 / 165 | 25.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +24.2% | -33.5% | 2026-11-20 | 1.26 | 1171 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 173 | 29.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +23.6% | -29.6% | 2026-11-20 | 1.25 | 1188 | 47% | +12.9% | -1.3% | 12% | 1% | 119 / 165 | 29.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +23.4% | -29.0% | 2026-11-20 | 1.24 | 1028 | 47% | +13.2% | -1.3% | 11% | 1% | 127 / 174 | 26.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +23.3% | -28.3% | 2026-11-20 | 1.26 | 1043 | 46% | +12.9% | -1.8% | 12% | 1% | 119 / 168 | 25.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +23.7% | -29.3% | 2026-11-20 | 1.26 | 1080 | 46% | +13.9% | -1.8% | 12% | 1% | 123 / 172 | 27.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +23.9% | -30.3% | 2026-11-20 | 1.26 | 1110 | 46% | +14.0% | -1.6% | 12% | 1% | 126 / 172 | 28.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +24.2% | -29.9% | 2026-11-20 | 1.27 | 1133 | 46% | +14.0% | -1.5% | 12% | 1% | 126 / 172 | 28.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +24.0% | -30.8% | 2026-11-20 | 1.26 | 1146 | 46% | +14.0% | -1.6% | 12% | 1% | 126 / 173 | 29.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +24.4% | -30.9% | 2026-11-20 | 1.27 | 1158 | 46% | +14.1% | -1.5% | 12% | 1% | 126 / 173 | 29.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +24.5% | -31.6% | 2026-11-20 | 1.27 | 1164 | 47% | +14.1% | -1.4% | 12% | 1% | 126 / 172 | 29.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +22.5% | -27.1% | 2026-11-20 | 1.23 | 891 | 46% | +13.2% | -1.5% | 12% | 1% | 129 / 177 | 23.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +22.8% | -28.7% | 2026-11-20 | 1.22 | 936 | 46% | +13.1% | -1.4% | 12% | 1% | 129 / 176 | 24.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +23.9% | -30.8% | 2026-11-20 | 1.25 | 1151 | 46% | +13.9% | -1.7% | 12% | 1% | 126 / 173 | 29.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +23.8% | -31.8% | 2026-11-20 | 1.25 | 1151 | 46% | +13.8% | -1.7% | 12% | 1% | 126 / 174 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +23.8% | -31.8% | 2026-11-20 | 1.25 | 1151 | 46% | +13.8% | -1.7% | 12% | 1% | 126 / 174 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +24.3% | -32.4% | 2026-11-20 | 1.26 | 1143 | 46% | +14.5% | -1.5% | 12% | 1% | 129 / 175 | 29.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +24.0% | -31.5% | 2026-11-20 | 1.26 | 1149 | 46% | +14.0% | -1.7% | 12% | 1% | 126 / 174 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.7% | 2026-11-20 | 1.26 | 1151 | 46% | +14.0% | -1.7% | 12% | 1% | 126 / 173 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +23.9% | -30.5% | 2026-11-20 | 1.25 | 1151 | 46% | +13.9% | -1.7% | 12% | 1% | 126 / 173 | 29.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.8% | 2026-11-20 | 1.26 | 1153 | 46% | +13.9% | -1.8% | 12% | 1% | 126 / 173 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +23.5% | -29.7% | 2026-11-20 | 1.25 | 1172 | 47% | +12.8% | -1.4% | 12% | 1% | 119 / 166 | 28.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.3% | -28.2% | 2026-11-20 | 1.25 | 1183 | 46% | +12.8% | -1.7% | 12% | 1% | 119 / 166 | 28.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.9% | -29.5% | 2026-11-20 | 1.26 | 1159 | 46% | +13.7% | -1.6% | 12% | 1% | 125 / 171 | 29.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -31.3% | 2026-11-20 | 1.26 | 1153 | 46% | +14.2% | -1.5% | 12% | 1% | 126 / 173 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -32.8% | 2026-11-20 | 1.26 | 1149 | 46% | +14.1% | -1.7% | 12% | 1% | 127 / 174 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.2% | -29.2% | 2026-11-20 | 1.23 | 1183 | 46% | +12.8% | -1.7% | 11% | 1% | 120 / 166 | 29.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +23.7% | -28.2% | 2026-11-20 | 1.25 | 1177 | 47% | +12.5% | -1.2% | 11% | 1% | 116 / 164 | 28.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.8% | 2026-11-20 | 1.26 | 1153 | 46% | +13.9% | -1.8% | 12% | 1% | 126 / 173 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.5% | 2026-11-20 | 1.26 | 1153 | 46% | +13.9% | -1.8% | 12% | 1% | 126 / 173 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.8% | 2026-11-20 | 1.26 | 1188 | 46% | +14.1% | -1.7% | 13% | 1% | 126 / 174 | 30.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.8% | 2026-11-20 | 1.25 | 1200 | 46% | +13.9% | -1.8% | 12% | 1% | 126 / 173 | 30.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -30.8% | 2026-11-20 | 1.26 | 1217 | 46% | +14.0% | -1.9% | 13% | 1% | 126 / 172 | 30.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.1% | -30.5% | 2026-11-20 | 1.26 | 1188 | 46% | +14.1% | -1.7% | 13% | 1% | 126 / 174 | 30.4 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +23.9% | -31.8% | 2026-11-20 | 1.25 | 1187 | 46% | +14.0% | -1.7% | 13% | 1% | 127 / 174 | 30.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.0% | -30.8% | 2026-11-20 | 1.26 | 1163 | 46% | +13.8% | -1.8% | 12% | 1% | 126 / 173 | 29.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.2% | -30.8% | 2026-11-20 | 1.26 | 1201 | 46% | +14.1% | -1.7% | 13% | 1% | 126 / 174 | 30.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.6% | -30.6% | 2026-11-20 | 1.28 | 1240 | 46% | +14.1% | -1.8% | 13% | 1% | 125 / 171 | 31.3 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +24.5% | -30.6% | 2026-11-20 | 1.27 | 1212 | 46% | +14.2% | -1.6% | 13% | 1% | 126 / 173 | 30.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +24.6% | -30.8% | 2026-11-20 | 1.28 | 1211 | 46% | +14.3% | -1.6% | 13% | 1% | 126 / 173 | 30.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +24.3% | -30.7% | 2026-11-20 | 1.27 | 1201 | 46% | +14.1% | -1.7% | 13% | 1% | 126 / 174 | 30.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +24.3% | -32.2% | 2026-11-20 | 1.26 | 1143 | 46% | +14.6% | -1.5% | 12% | 1% | 129 / 175 | 29.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +24.8% | -33.4% | 2026-11-20 | 1.27 | 1201 | 47% | +15.3% | -1.5% | 12% | 1% | 129 / 176 | 31.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +24.3% | -31.7% | 2026-11-20 | 1.26 | 1139 | 47% | +14.7% | -1.5% | 12% | 1% | 129 / 175 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +24.2% | -31.7% | 2026-11-20 | 1.26 | 1137 | 47% | +14.3% | -1.4% | 12% | 1% | 129 / 176 | 29.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +24.2% | -32.4% | 2026-11-20 | 1.25 | 1147 | 46% | +14.1% | -1.6% | 12% | 1% | 128 / 175 | 29.6 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +24.7% | -32.5% | 2026-11-20 | 1.27 | 1194 | 47% | +15.2% | -1.5% | 12% | 1% | 129 / 176 | 31.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +24.5% | -33.1% | 2026-11-20 | 1.26 | 1200 | 47% | +14.7% | -1.5% | 12% | 1% | 129 / 176 | 31.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +24.5% | -33.5% | 2026-11-20 | 1.26 | 1200 | 47% | +14.7% | -1.5% | 12% | 1% | 129 / 176 | 31.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +24.8% | -33.0% | 2026-11-20 | 1.27 | 1201 | 47% | +15.3% | -1.5% | 12% | 1% | 129 / 176 | 31.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +24.7% | -32.6% | 2026-11-20 | 1.27 | 1196 | 47% | +14.8% | -1.4% | 13% | 1% | 129 / 176 | 31.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +24.5% | -30.6% | 2026-11-20 | 1.27 | 1212 | 46% | +14.2% | -1.6% | 13% | 1% | 126 / 173 | 30.9 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +16.6% | -26.0% | 2026-11-19 | 1.04 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +18.8% | -26.7% | 2026-11-20 | 1.12 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +16.6% | -26.9% | 2022-08-26 | 1.02 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.2% | -22.6% | 2019-01-14 | 1.15 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +29.4% | -31.3% | 2023-10-27 | 1.30 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.2% | -28.7% | 2026-11-20 | 1.25 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.6% | -28.7% | 2026-11-20 | 1.25 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +22.1% | -28.7% | 2026-11-20 | 1.21 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +22.8% | -28.7% | 2026-11-20 | 1.23 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +25.8% | -28.7% | 2026-11-20 | 1.30 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +23.4% | -28.7% | 2026-11-20 | 1.24 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +26.5% | -28.7% | 2026-11-20 | 1.31 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +26.8% | -28.7% | 2026-11-20 | 1.32 | 1074 | 46% | +12.8% | -1.6% | 11% | 1% | 118 / 165 | 25.7 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +22.4% | -28.7% | 2026-11-20 | 1.20 | 1096 | 47% | +12.4% | -1.4% | 10% | 1% | 108 / 157 | 25.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +24.7% | -30.0% | 2020-04-03 | 1.26 | 1096 | 47% | +12.4% | -1.4% | 10% | 1% | 108 / 157 | 25.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.2% | -30.9% | 2020-04-03 | 1.26 | 1096 | 47% | +12.4% | -1.4% | 10% | 1% | 108 / 157 | 25.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +25.6% | -30.8% | 2020-04-03 | 1.28 | 1096 | 47% | +12.4% | -1.4% | 10% | 1% | 108 / 157 | 25.1 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.4% | -28.7% | 2026-11-20 | 1.21 | 981 | 45% | +12.8% | -1.7% | 11% | 1% | 131 / 178 | 25.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +28.2% | -28.7% | 2026-11-20 | 1.32 | 981 | 45% | +12.8% | -1.7% | 11% | 1% | 131 / 178 | 25.0 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +27.3% | -28.7% | 2026-11-20 | 1.32 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.5% | -31.3% | 2023-10-27 | 1.19 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +27.5% | -32.6% | 2023-10-27 | 1.25 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +21.9% | -29.8% | 2023-03-13 | 1.17 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +23.7% | -31.3% | 2023-10-27 | 1.15 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +26.3% | -31.3% | 2023-10-27 | 1.22 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.3% | -30.3% | 2023-10-27 | 1.21 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +29.1% | -30.3% | 2023-10-27 | 1.32 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.3% | -31.7% | 2023-10-27 | 1.38 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +27.0% | -28.7% | 2026-11-20 | 1.31 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +28.4% | -30.3% | 2023-10-27 | 1.28 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.0% | -30.3% | 2023-10-27 | 1.35 | 945 | 46% | +12.9% | -1.5% | 11% | 1% | 129 / 176 | 24.5 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.9% | -32.7% | 2026-11-20 | 1.19 | 1108 | 46% | +12.6% | -1.8% | 11% | 2% | 129 / 177 | 28.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.4% | -30.0% | 2026-11-20 | 1.21 | 1108 | 46% | +12.6% | -1.8% | 11% | 2% | 129 / 177 | 28.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -28.0% | 2023-03-13 | 1.19 | 1121 | 45% | +11.4% | -2.5% | 10% | 1% | 119 / 165 | 27.2 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +20.9% | -42.5% | 2008-10-09 | 1.01 | 1108 | 46% | +12.6% | -1.8% | 11% | 2% | 129 / 177 | 28.8 | 47 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.6% | -30.0% | 2026-11-20 | 1.35 | 1108 | 46% | +12.6% | -1.8% | 11% | 2% | 129 / 177 | 28.8 | 47 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.6% | -31.7% | 2026-11-20 | 1.09 | 873 | 45% | +11.3% | -2.4% | 10% | 1% | 119 / 164 | 21.0 | 47 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.4% | -28.5% | 2026-11-20 | 1.11 | 873 | 45% | +11.3% | -2.4% | 10% | 1% | 119 / 164 | 21.0 | 47 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -29.2% | 2019-01-14 | 1.09 | 817 | 46% | +11.0% | -2.3% | 10% | 1% | 118 / 161 | 19.5 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +23.6% | -27.7% | 2023-03-13 | 1.20 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.8% | -26.8% | 2023-03-13 | 1.21 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -28.8% | 2023-03-13 | 1.21 | 1010 | 47% | +13.5% | -0.8% | 11% | 1% | 123 / 181 | 27.4 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.9% | -27.3% | 2018-12-24 | 1.18 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.9% | -29.4% | 2019-02-13 | 1.06 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.3% | -29.7% | 2009-07-08 | 1.09 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +20.8% | -51.7% | 2008-10-27 | 0.98 | 987 | 48% | +15.1% | -0.8% | 12% | 2% | 151 / 197 | 28.7 | 47 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +30.4% | +23.5% |
| 2010 | +38.2% | +12.8% |
| 2011 | +4.4% | -0.0% |
| 2012 | +16.4% | +13.4% |
| 2013 | +43.7% | +29.6% |
| 2014 | +17.0% | +11.4% |
| 2015 | +19.9% | -0.7% |
| 2016 | +6.7% | +9.5% |
| 2017 | +63.2% | +19.4% |
| 2018 | +9.0% | -6.2% |
| 2019 | +44.7% | +28.9% |
| 2020 | +76.9% | +16.3% |
| 2021 | +38.1% | +26.9% |
| 2022 | -16.0% | -19.4% |
| 2023 | +25.5% | +24.2% |
| 2024 | +38.8% | +23.3% |
| 2025 | +13.3% | +16.4% |
| 2026 | +0.9% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -5.3% | -38.5% |
| 2009 | +20.1% | +23.5% |
| 2010 | +35.4% | +12.8% |
| 2011 | +8.0% | -0.0% |
| 2012 | +21.1% | +13.4% |
| 2013 | +44.6% | +29.6% |
| 2014 | +18.6% | +11.4% |
| 2015 | +17.2% | -0.7% |
| 2016 | +5.4% | +9.5% |
| 2017 | +55.0% | +19.4% |
| 2018 | +5.1% | -6.2% |
| 2019 | +55.9% | +28.9% |
| 2020 | +75.0% | +16.3% |
| 2021 | +33.3% | +26.9% |
| 2022 | -16.1% | -19.4% |
| 2023 | +24.9% | +24.2% |
| 2024 | +41.6% | +23.3% |
| 2025 | +16.5% | +16.4% |
| 2026 | +13.0% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2007 | +0.0% | -0.7% |
| 2008 | -4.4% | -38.5% |
| 2009 | +30.2% | +23.5% |
| 2010 | +37.9% | +12.8% |
| 2011 | +5.3% | -0.0% |
| 2012 | +14.1% | +13.4% |
| 2013 | +44.2% | +29.6% |
| 2014 | +22.0% | +11.4% |
| 2015 | +21.1% | -0.7% |
| 2016 | +4.9% | +9.5% |
| 2017 | +64.7% | +19.4% |
| 2018 | +8.4% | -6.2% |
| 2019 | +44.4% | +28.9% |
| 2020 | +81.0% | +16.3% |
| 2021 | +39.5% | +26.9% |
| 2022 | -16.3% | -19.4% |
| 2023 | +24.5% | +24.2% |
| 2024 | +41.7% | +23.3% |
| 2025 | +13.4% | +16.4% |
| 2026 | +1.1% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +4.8% | +61.4% | +103.1% | +22.7% | +50.2% |  | +48.4% |
| G15.Q75.G67 | daily | monthly EW | storm | +4.8% | +61.4% | +102.1% | +23.9% | +48.1% |  | +48.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +21.8% | +58.8% | +112.5% | +26.0% | +41.9% |  | +52.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +22.2% | +59.2% | +110.3% | +26.5% | +39.4% |  | +51.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +24.8% | +53.6% | +112.0% | +25.4% | +37.0% |  | +50.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +25.1% | +53.8% | +107.2% | +26.5% | +34.1% |  | +49.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +23.1% | +60.8% | +107.7% | +24.8% | +35.3% |  | +50.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +23.4% | +59.0% | +107.5% | +24.6% | +35.2% |  | +49.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.4% | +61.2% | +95.3% | +24.7% | +41.6% |  | +48.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.1% | +56.4% | +103.2% | +26.2% | +42.2% |  | +49.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +22.5% | +58.2% | +106.0% | +23.9% | +37.6% |  | +49.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.5% | +56.6% | +106.0% | +23.5% | +35.0% |  | +48.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.0% | +57.2% | +106.7% | +28.8% | +35.2% |  | +50.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.2% | +36.3% | +78.6% | +22.4% | +22.2% |  | +36.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.2% | +20.3% | +53.4% | +18.3% | +10.9% |  | +25.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +26.5% | +39.9% | +87.6% | +27.3% | +25.5% |  | +41.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +29.2% | +61.9% | +127.9% | +37.8% | +41.3% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +20.2% | +26.4% | +61.8% | +21.0% | +15.5% |  | +29.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +22.2% | +32.5% | +78.6% | +30.3% | +13.7% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +23.7% | +26.4% | +57.9% | +21.8% | +15.5% |  | +29.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +25.1% | +34.5% | +80.3% | +18.0% | +11.2% |  | +33.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +54.5% | +94.4% | +182.4% | +23.8% | +61.7% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +45.9% | +66.4% | +113.5% | +20.7% | +46.5% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +41.2% | +67.5% | +113.1% | +26.4% | +38.4% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +25.1% | +57.7% | +83.6% | +26.5% | +35.7% |  | +45.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +25.1% | +57.6% | +93.0% | +26.5% | +41.8% |  | +48.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +25.1% | +87.4% | +120.9% | +26.5% | +60.7% |  | +64.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +25.1% | +57.4% | +102.3% | +26.5% | +48.6% |  | +52.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +25.1% | +87.1% | +131.1% | +26.5% | +68.2% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +25.1% | +93.7% | +131.9% | +26.5% | +70.0% |  | +69.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +25.1% | +58.2% | +99.3% | +26.5% | +34.1% |  | +48.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +25.1% | +86.3% | +119.9% | +26.5% | +47.0% |  | +61.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.1% | +85.2% | +131.2% | +26.5% | +49.9% |  | +63.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +25.1% | +93.1% | +130.4% | +26.5% | +55.4% |  | +66.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +31.8% | +53.8% | +107.2% | +29.3% | +34.1% |  | +51.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +31.8% | +94.4% | +182.4% | +29.3% | +61.7% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +25.1% | +94.4% | +182.4% | +26.5% | +61.7% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +54.5% | +53.8% | +107.2% | +23.8% | +34.1% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +54.5% | +53.8% | +107.2% | +53.0% | +34.1% |  | +60.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +20.3% | +53.8% | +107.2% | +20.1% | +34.1% |  | +47.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +54.5% | +53.8% | +107.2% | +23.8% | +34.1% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +54.5% | +53.8% | +107.2% | +50.0% | +34.1% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +48.9% | +53.8% | +107.2% | +25.0% | +34.1% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +48.9% | +94.4% | +182.4% | +25.0% | +61.7% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +48.9% | +94.4% | +182.4% | +54.6% | +61.7% |  | +88.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +20.4% | +94.4% | +182.4% | +24.6% | +61.7% |  | +76.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +48.9% | +94.4% | +182.4% | +25.0% | +61.7% |  | +82.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +48.9% | +94.4% | +182.4% | +51.5% | +61.7% |  | +87.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +25.1% | +54.8% | +115.9% | +24.1% | +44.6% |  | +52.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +25.5% | +53.7% | +111.1% | +25.7% | +40.7% |  | +51.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +29.5% | +61.8% | +134.8% | +36.5% | +48.8% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +49.9% | +91.6% | +188.9% | +44.4% | +70.3% |  | +89.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.2% | +53.9% | +104.6% | +23.1% | +45.9% |  | +49.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.4% | +52.8% | +102.2% | +23.9% | +42.7% |  | +48.4% |
| G15.Q75.G67 | month-end | drift | storm | +16.1% | +65.6% | +116.3% | +24.8% | +41.6% |  | +52.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +15.9% | +64.4% | +110.4% | +25.8% | +37.6% |  | +50.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +15.3% | +42.6% | +81.2% | +21.7% | +25.2% |  | +37.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +14.6% | +23.2% | +55.7% | +17.7% | +13.6% |  | +24.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +17.0% | +46.1% | +93.2% | +29.6% | +28.7% |  | +42.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +19.2% | +72.3% | +138.0% | +38.2% | +45.2% |  | +62.6% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -26.0% | -21.1% | -21.1% | -21.9% | -18.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.9% | -21.2% | -21.0% | -22.1% | -18.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.3% | -22.3% | -22.3% | -23.2% | -25.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.9% | -22.4% | -23.3% | -24.5% | -24.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.9% | -21.4% | -24.0% | -24.2% | -27.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -27.7% | -21.4% | -23.3% | -23.7% | -24.0% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -25.1% | -21.1% | -23.1% | -24.2% | -24.0% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.1% | -16.7% | -22.3% | -21.0% | -20.1% |
| G15.Q75.G67 | storm + trend out | 0.0% | -27.7% | -12.0% | -22.3% | -18.0% | -18.0% |
| G15.Q75.G67 | trend half | -24.7% | -27.8% | -22.4% | -29.6% | -21.6% | -20.1% |
| G15.Q75.G67 | none | -44.3% | -28.5% | -32.2% | -37.4% | -25.1% | -22.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.6% | -13.3% | -21.3% | -17.7% | -15.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.9% | -15.8% | -22.3% | -20.0% | -20.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -11.7% | -19.6% | -13.3% | -26.9% | -17.7% | -15.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.0% | -18.9% | -17.8% | -20.0% | -11.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 60; median capture 29%, median share of time held 38%, median round trips 7, median re-buy price vs the previous exit +24.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 43% | +14338% | +804% | 44% | -30% | +1% | +227% | +16% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 7 | 39% | +7782% | +473% | 40% | -63% | -13% | +227% | +23% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 41% | +7747% | +55% | 10% | -69% | -28% | +75% | +26% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 40% | +6313% | +551% | 45% | -82% | -21% | +231% | +37% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 9 | 24% | +5064% | +59% | 12% | -38% | -11% | +38% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BESI.AS | 2011-01-20 → 2021-12-16 | 10.9 | 2 | 5% | +3923% | +4% | 1% | -64% | -10% | +15% | +3778% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 36% | +3634% | +138% | 24% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 30% | +2740% | -32% | -11% | -54% | -18% | +42% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 34% | +1982% | +52% | 14% | -59% | -18% | +45% | +21% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 16 | 43% | +1834% | +131% | 28% | -46% | -13% | +43% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 9% | +1825% | -15% | -5% | -61% | -9% | -0% | +60% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 7 | 51% | +1576% | +167% | 35% | -41% | -14% | +75% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 27% | +1471% | +241% | 45% | -61% | -5% | +149% | +200% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 23% | +1465% | +154% | 34% | -57% | -23% | +102% | +111% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 33%, median share of time held 43%, median round trips 8, median re-buy price vs the previous exit +19.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 6 | 20% | +25288% | +31% | 5% | -48% | -16% | +67% | +34% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 65% | +14338% | +1411% | 55% | -30% | -19% | +227% | +15% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 10 | 54% | +7782% | +686% | 47% | -63% | -13% | +255% | +18% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 40% | +6313% | +551% | 45% | -82% | -21% | +231% | +37% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 28% | +5064% | +71% | 14% | -38% | -11% | +38% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| BESI.AS | 2011-01-20 → 2022-01-28 | 11.0 | 3 | 5% | +3646% | -12% | -4% | -64% | -15% | +15% | +1894% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 37% | +3634% | +153% | 26% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| ASM.AS | 2011-04-27 → 2024-08-08 | 13.3 | 7 | 33% | +2287% | +265% | 41% | -57% | -23% | +102% | +17% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 30% | +2059% | +52% | 14% | -73% | -34% | +71% | +409% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 10 | 36% | +1982% | +64% | 16% | -59% | -18% | +45% | +15% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 17 | 49% | +1834% | +168% | 33% | -46% | -13% | +53% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 9% | +1825% | -15% | -5% | -61% | -9% | -0% | +60% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| HEI | 2011-11-03 → 2026-12-31 | 15.2 | 11 | 45% | +1775% | +272% | 45% | -58% | -14% | +147% | +14% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 34% | +1577% | +90% | 23% | -56% | -13% | +116% | +35% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 9 | 54% | +1576% | +125% | 29% | -41% | -14% | +75% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 78; median capture 35%, median share of time held 43%, median round trips 4, median re-buy price vs the previous exit +43.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| CSU.TO | 2009-05-08 → 2025-09-30 | 16.4 | 4 | 52% | +10911% | +962% | 50% | -30% | -8% | +478% | +26% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 60% | +7941% | +894% | 52% | -63% | -10% | +264% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 69% | +7747% | +1144% | 58% | -69% | -16% | +489% | +14% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 5 | 76% | +6313% | +935% | 56% | -82% | -11% | +466% | +28% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 42% | +5064% | +147% | 23% | -38% | -18% | +41% | +36% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 44% | +4630% | +148% | 24% | -54% | -18% | +321% | +35% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 62% | +4069% | +1309% | 71% | -52% | -27% | +574% | +81% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 4 | 46% | +3946% | +974% | 64% | -66% | -22% | +887% | +22% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 69% | +3634% | +255% | 35% | -66% | -8% | +319% | +226% |
| AMZN | 2008-01-02 → 2021-12-31 | 14.0 | 6 | 60% | +3364% | +580% | 54% | -64% | -17% | +169% | +19% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 4 | 64% | +3341% | +2982% | 97% | -76% | -8% | +780% | +15% |
| BEAN.SW | 2009-06-10 → 2026-09-16 | 17.3 | 4 | 29% | +3144% | +140% | 25% | -48% | -9% | +112% | +173% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +45% | 11% | -60% | -44% | +167% | +49% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +297% | 41% | -54% | +22% | +226% | +653% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 4 | 16% | +2816% | +1% | 0% | -48% | -9% | +7% | +197% |
| NVMI.TA | 2011-07-13 → 2026-12-31 | 15.5 | 4 | 37% | +2785% | +61% | 14% | -54% | -17% | +116% | +218% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 32% | +2380% | +276% | 41% | -44% | -5% | +292% | +178% |
| KLAC | 2012-08-30 → 2024-09-18 | 12.1 | 2 | 34% | +2231% | +197% | 35% | -40% | -10% | +230% | +684% |
| BESI.AS | 2011-01-20 → 2022-09-30 | 11.7 | 2 | 22% | +2087% | -45% | -19% | -64% | -48% | +5% | +3875% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ULTA | 2010-08-20 → 2023-06-30 | 12.9 | 6 | 59% | +1937% | +484% | 59% | -65% | -6% | +295% | +26% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 2 | 37% | +1885% | +175% | 34% | -38% | +23% | +124% | +623% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 14 | 56% | +1834% | +225% | 40% | -46% | -13% | +57% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 56% | +1819% | +230% | 40% | -77% | -15% | +134% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 63% | +1668% | +301% | 48% | -70% | -9% | +141% | +19% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 3 | 39% | +1622% | +142% | 31% | -64% | -10% | +74% | +172% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 7 | 36% | +1617% | +34% | 10% | -58% | -26% | +71% | +54% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 38%, median share of time held 45%, median round trips 4, median re-buy price vs the previous exit +29.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| CSU.TO | 2009-05-08 → 2025-09-30 | 16.4 | 4 | 52% | +10911% | +962% | 50% | -30% | -8% | +478% | +26% |
| TDG | 2008-01-03 → 2025-12-31 | 18.0 | 6 | 45% | +7941% | +528% | 42% | -63% | -11% | +264% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 67% | +7747% | +945% | 54% | -69% | -16% | +196% | +14% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 5 | 76% | +6313% | +935% | 56% | -82% | -11% | +466% | +28% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 41% | +5064% | +133% | 21% | -38% | -18% | +41% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 61% | +4069% | +1105% | 67% | -52% | -27% | +406% | +25% |
| BESI.AS | 2011-01-20 → 2021-12-16 | 10.9 | 2 | 13% | +3923% | -5% | -2% | -64% | -10% | +5% | +4156% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 65% | +3634% | +275% | 36% | -66% | -8% | +277% | +217% |
| BKNG | 2008-05-30 → 2025-04-09 | 16.9 | 4 | 44% | +3369% | +821% | 63% | -66% | -22% | +887% | +22% |
| AMZN | 2008-01-02 → 2021-12-31 | 14.0 | 6 | 60% | +3364% | +580% | 54% | -64% | -17% | +169% | +19% |
| BEAN.SW | 2009-06-10 → 2026-09-16 | 17.3 | 3 | 19% | +3144% | +166% | 28% | -48% | -9% | +134% | +256% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +297% | 41% | -54% | +22% | +226% | +653% |
| RHM.DE | 2010-12-23 → 2026-03-31 | 15.3 | 2 | 7% | +2805% | -34% | -12% | -65% | -29% | -8% | +4320% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 42% | +2740% | +31% | 8% | -54% | -18% | +150% | +29% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 56% | +2082% | +2% | 1% | -60% | -44% | +167% | +49% |
| ULTA | 2010-08-20 → 2023-05-25 | 12.8 | 6 | 55% | +2000% | +406% | 53% | -65% | -9% | +295% | +26% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 3 | 33% | +1906% | +156% | 31% | -38% | -5% | +119% | +316% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 14 | 56% | +1834% | +225% | 40% | -46% | -13% | +57% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 10 | 63% | +1826% | +344% | 50% | -51% | -14% | +196% | +10% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 49% | +1819% | +129% | 28% | -77% | -20% | +134% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 57% | +1668% | +249% | 44% | -70% | -9% | +142% | +18% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 7 | 26% | +1625% | +88% | 22% | -64% | -10% | +55% | +17% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 8 | 31% | +1617% | +39% | 11% | -58% | -13% | +28% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 72% | +1497% | +518% | 66% | -51% | -29% | +574% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 52% | +1471% | +211% | 41% | -61% | -27% | +149% | +36% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 26% | +1465% | +211% | 41% | -57% | -23% | +146% | +73% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 30%, median share of time held 40%, median round trips 6, median re-buy price vs the previous exit +25.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 46% | +14338% | +1096% | 50% | -30% | +1% | +429% | +20% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 7 | 39% | +7782% | +473% | 40% | -63% | -13% | +227% | +23% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 15 | 46% | +7747% | +179% | 24% | -69% | -27% | +74% | +19% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 59% | +6313% | +207% | 27% | -82% | -11% | +155% | +33% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 31% | +5064% | +185% | 27% | -38% | -11% | +60% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| BESI.AS | 2011-01-20 → 2021-12-16 | 10.9 | 2 | 6% | +3923% | -13% | -4% | -64% | -10% | -3% | +4529% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +132% | 23% | -66% | -17% | +148% | +98% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 41% | +3268% | +277% | 38% | -64% | -17% | +142% | +19% |
| RHM.DE | 2010-12-23 → 2026-03-31 | 15.3 | 2 | 7% | +2805% | -34% | -12% | -65% | -29% | -8% | +4320% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 37% | +2783% | +20% | 5% | -59% | -22% | +45% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 20% | +2059% | -35% | -14% | -73% | -34% | +35% | +1099% |
| ULTA | 2010-08-20 → 2023-05-25 | 12.8 | 7 | 49% | +2000% | +385% | 52% | -65% | -23% | +279% | +30% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 3 | 53% | +1997% | +413% | 54% | -53% | -9% | +145% | +125% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 31% | +1971% | +9% | 3% | -61% | -9% | +18% | +519% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 4 | 28% | +1906% | +104% | 24% | -38% | -7% | +136% | +27% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 48% | +1834% | +181% | 35% | -46% | -13% | +45% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 52% | +1826% | +46% | 13% | -51% | -29% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +91% | 22% | -77% | -20% | +74% | +20% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 7 | 20% | +1617% | +24% | 8% | -58% | -13% | +24% | +48% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 54% | +1578% | +173% | 36% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 6 | 54% | +1576% | +202% | 39% | -41% | -14% | +157% | +26% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 40% | +1471% | +107% | 26% | -61% | -38% | +149% | +76% |
| ASM.AS | 2011-04-27 → 2023-09-25 | 12.4 | 4 | 26% | +1465% | +211% | 41% | -57% | -23% | +146% | +73% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 31%, median share of time held 41%, median round trips 6, median re-buy price vs the previous exit +26.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 46% | +14338% | +1096% | 50% | -30% | +1% | +429% | +20% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 7 | 39% | +7782% | +473% | 40% | -63% | -13% | +227% | +23% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 15 | 46% | +7747% | +179% | 24% | -69% | -27% | +74% | +19% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 53% | +6313% | +391% | 38% | -82% | -11% | +173% | +51% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 31% | +5064% | +185% | 27% | -38% | -11% | +60% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| BESI.AS | 2011-01-20 → 2021-12-16 | 10.9 | 2 | 6% | +3923% | -18% | -5% | -64% | -10% | -9% | +4816% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 46% | +3634% | +146% | 25% | -66% | -16% | +148% | +92% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 41% | +3268% | +277% | 38% | -64% | -17% | +142% | +19% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| RHM.DE | 2010-12-23 → 2026-03-31 | 15.3 | 2 | 7% | +2805% | -34% | -12% | -65% | -29% | -8% | +4320% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 37% | +2783% | +20% | 5% | -59% | -22% | +45% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| ULTA | 2010-08-20 → 2023-05-25 | 12.8 | 7 | 49% | +2000% | +385% | 52% | -65% | -23% | +279% | +30% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 4 | 28% | +1906% | +104% | 24% | -38% | -7% | +136% | +27% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 15 | 48% | +1834% | +181% | 35% | -46% | -13% | +45% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 52% | +1826% | +46% | 13% | -51% | -29% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +91% | 22% | -77% | -20% | +74% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 28% | +1738% | -3% | -1% | -61% | -9% | +5% | +519% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 7 | 20% | +1617% | +24% | 8% | -58% | -13% | +24% | +48% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 54% | +1578% | +173% | 36% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 6 | 54% | +1576% | +202% | 39% | -41% | -14% | +157% | +26% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 40% | +1471% | +175% | 37% | -61% | -18% | +149% | +50% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 64; median capture 32%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +27.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 43% | +14338% | +804% | 44% | -30% | +1% | +227% | +16% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 7 | 39% | +7782% | +473% | 40% | -63% | -13% | +227% | +23% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 44% | +7747% | +49% | 9% | -69% | -28% | +75% | +23% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 51% | +6313% | +631% | 48% | -82% | -11% | +195% | +30% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 9 | 24% | +5064% | +50% | 10% | -38% | -11% | +38% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 36% | +3999% | +3% | 1% | -59% | -27% | +45% | +25% |
| BESI.AS | 2011-01-20 → 2021-12-16 | 10.9 | 2 | 6% | +3923% | -18% | -5% | -64% | -10% | -9% | +4816% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +134% | 23% | -66% | -15% | +176% | +48% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 5 | 46% | +3341% | +1371% | 76% | -76% | -8% | +339% | +14% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 37% | +3268% | +147% | 26% | -64% | -17% | +139% | +28% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| RHM.DE | 2010-12-23 → 2026-03-31 | 15.3 | 2 | 8% | +2805% | -32% | -11% | -65% | -26% | -8% | +4156% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 38% | +2740% | +87% | 19% | -54% | -18% | +232% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| ULTA | 2010-08-20 → 2023-05-25 | 12.8 | 7 | 51% | +2000% | +459% | 57% | -65% | -23% | +279% | +30% |
| RMS.PA | 2010-07-26 → 2025-07-23 | 15.0 | 16 | 43% | +1834% | +131% | 28% | -46% | -13% | +43% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +50% | 14% | -51% | -23% | +83% | +23% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 28% | +1738% | -3% | -1% | -61% | -9% | +5% | +519% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 54% | +1668% | +219% | 40% | -70% | -18% | +143% | +19% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| PGHN.SW | 2010-01-08 → 2021-12-16 | 11.9 | 7 | 51% | +1576% | +167% | 35% | -41% | -14% | +75% | +21% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 6 | 50% | +1551% | +707% | 74% | -85% | -23% | +436% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 33% | +1471% | +149% | 33% | -61% | -18% | +149% | +50% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 24, 2009: 32, 2010: 37, 2011: 45, 2012: 54, 2013: 49, 2014: 53, 2015: 65, 2016: 60, 2017: 54, 2018: 62, 2019: 60, 2020: 59, 2021: 79, 2022: 75, 2023: 48, 2024: 66, 2025: 74, 2026: 65. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-11-30 | 107 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2021 |
| TDG | 2008-11-30 | 2025-10-31 | 101 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| NFLX | 2009-11-30 | 2019-11-29 | 98 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| AXON | 2013-09-30 | 2026-05-31 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| CSU.TO | 2010-02-28 | 2025-08-31 | 89 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| BKNG | 2008-11-30 | 2025-10-31 | 86 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2023, 2024, 2025 |
| MELI | 2010-08-31 | 2025-06-30 | 85 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2008-11-30 | 2025-02-28 | 82 | 2008, 2009, 2010, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2008-11-30 | 2023-02-28 | 79 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 78 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 72 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| FTNT | 2012-02-29 | 2023-05-31 | 71 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| CPRT | 2008-11-30 | 2024-11-29 | 68 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| REGN | 2011-07-31 | 2024-01-31 | 68 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| NEM.DE | 2015-05-31 | 2020-11-30 | 66 | 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2015-01-30 | 2026-12-31 | 65 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-05-31 | 2023-05-31 | 65 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 64 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| ISRG | 2008-11-30 | 2025-09-30 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 58 | 2014, 2015, 2016, 2017, 2018, 2021 |
| BEAN.SW | 2010-04-30 | 2026-07-31 | 58 | 2010, 2011, 2012, 2017, 2018, 2020, 2021, 2025, 2026 |
| ADBE | 2016-12-30 | 2021-08-31 | 57 | 2016, 2017, 2018, 2019, 2020, 2021 |
| 7453.T | 2014-12-31 | 2026-12-31 | 56 | 2014, 2015, 2016, 2017, 2024, 2025, 2026 |
| WTC.AX | 2018-07-31 | 2025-02-28 | 56 | 2018, 2019, 2020, 2022, 2023, 2024, 2025 |
| NVMI.TA | 2017-11-30 | 2026-12-31 | 55 | 2017, 2018, 2021, 2022, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| URI | 2012-12-31 | 2025-05-30 | 53 | 2012, 2013, 2014, 2015, 2023, 2024, 2025 |
| SIKA.SW | 2010-10-31 | 2022-01-31 | 52 | 2010, 2011, 2014, 2017, 2018, 2020, 2021, 2022 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| 6920.T | 2017-05-31 | 2022-11-30 | 52 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FIX | 2019-03-31 | 2026-12-31 | 51 | 2019, 2023, 2024, 2025, 2026 |
| RMS.PA | 2008-11-30 | 2024-08-30 | 50 | 2008, 2009, 2012, 2013, 2022, 2023, 2024 |
| DOL.TO | 2013-03-31 | 2026-03-31 | 49 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| GILD | 2008-11-30 | 2016-01-31 | 49 | 2008, 2009, 2013, 2014, 2015, 2016 |
| ODFL | 2012-01-31 | 2023-09-29 | 49 | 2012, 2013, 2014, 2015, 2022, 2023 |
| HEI | 2011-10-31 | 2023-09-29 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 17, 2009: 22, 2010: 21, 2011: 22, 2012: 30, 2013: 31, 2014: 35, 2015: 48, 2016: 43, 2017: 37, 2018: 44, 2019: 38, 2020: 43, 2021: 59, 2022: 54, 2023: 20, 2024: 39, 2025: 50, 2026: 48. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-11-30 | 107 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2021 |
| NFLX | 2009-11-30 | 2019-11-29 | 98 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| CSU.TO | 2010-02-28 | 2025-08-31 | 89 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| MELI | 2010-08-31 | 2025-06-30 | 77 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2015-01-30 | 2026-05-31 | 74 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-30 | 2025-02-28 | 73 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-10-31 | 63 | 2012, 2013, 2015, 2016, 2020, 2025 |
| NOW | 2015-07-31 | 2025-07-31 | 62 | 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MPWR | 2015-06-30 | 2023-02-28 | 61 | 2015, 2016, 2017, 2018, 2021, 2022, 2023 |
| NVDA | 2017-07-31 | 2026-04-30 | 61 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 59 | 2017, 2018, 2019, 2024, 2025, 2026 |
| LOTB.BR | 2016-03-31 | 2025-02-28 | 58 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| FTNT | 2015-08-31 | 2023-05-31 | 57 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| ULTA | 2010-05-31 | 2017-09-29 | 56 | 2010, 2011, 2012, 2013, 2016, 2017 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| FIX | 2019-03-31 | 2026-12-31 | 51 | 2019, 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2016-02-29 | 48 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| TSLA | 2013-11-29 | 2022-11-30 | 47 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 45 | 2015, 2016, 2017, 2018, 2021 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| CMG | 2010-09-30 | 2020-09-30 | 40 | 2010, 2011, 2012, 2014, 2015, 2020 |
| ILMN | 2008-11-30 | 2019-09-30 | 39 | 2008, 2009, 2014, 2015, 2019 |
| PANW | 2015-11-30 | 2025-06-30 | 39 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| UTHR | 2008-11-30 | 2016-04-29 | 37 | 2008, 2009, 2010, 2014, 2015, 2016 |
| PGHN.SW | 2016-04-29 | 2022-03-31 | 37 | 2016, 2017, 2018, 2021, 2022 |
| PWR | 2024-01-31 | 2026-12-31 | 36 | 2024, 2025, 2026 |
| 6920.T | 2019-08-30 | 2022-07-31 | 36 | 2019, 2020, 2021, 2022 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| WTC.AX | 2022-04-29 | 2025-02-28 | 35 | 2022, 2023, 2024, 2025 |
| CPRT | 2009-02-27 | 2020-10-30 | 34 | 2009, 2018, 2019, 2020 |
| NEM.DE | 2015-10-30 | 2020-10-30 | 34 | 2015, 2016, 2017, 2018, 2020 |
| GMAB.CO | 2015-02-27 | 2021-09-30 | 33 | 2015, 2016, 2017, 2020, 2021 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 16, 2011: 15, 2012: 19, 2013: 24, 2014: 23, 2015: 18, 2016: 21, 2017: 21, 2018: 24, 2019: 14, 2020: 15, 2021: 17, 2022: 23, 2023: 19, 2024: 21, 2025: 20, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-04-30 | 57 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| CSU.TO | 2010-02-28 | 2016-04-29 | 47 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-01-31 | 2020-12-31 | 46 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| ULTA | 2010-05-31 | 2017-02-28 | 44 | 2010, 2011, 2012, 2016, 2017 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| AMZN | 2009-05-31 | 2018-10-31 | 36 | 2009, 2010, 2011, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-06-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-07-31 | 33 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-05-31 | 32 | 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| MELI | 2010-08-31 | 2020-12-31 | 31 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-05-31 | 2026-08-31 | 26 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 25 | 2008, 2010, 2011, 2012 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| CMG | 2010-09-30 | 2012-06-29 | 22 | 2010, 2011, 2012 |
| ESLT.TA | 2008-11-30 | 2026-12-31 | 22 | 2008, 2009, 2010, 2022, 2023, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 21 | 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NEM.DE | 2015-10-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| LOTB.BR | 2016-04-29 | 2024-01-31 | 19 | 2016, 2017, 2022, 2023, 2024 |
| AVGO | 2015-06-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| WTC.AX | 2022-07-31 | 2024-02-29 | 19 | 2022, 2023, 2024 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| TDG | 2012-05-31 | 2020-02-28 | 17 | 2012, 2013, 2020 |
| REGN | 2012-12-31 | 2014-10-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-02-28 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| PNDORA.CO | 2013-11-29 | 2016-08-31 | 16 | 2013, 2014, 2015, 2016 |
| XPO | 2011-06-30 | 2015-05-31 | 16 | 2011, 2012, 2014, 2015 |
| PGHN.SW | 2016-04-29 | 2017-07-31 | 15 | 2016, 2017 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 16, 2011: 15, 2012: 19, 2013: 24, 2014: 23, 2015: 18, 2016: 21, 2017: 21, 2018: 24, 2019: 14, 2020: 15, 2021: 17, 2022: 23, 2023: 19, 2024: 21, 2025: 20, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-04-30 | 57 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| CSU.TO | 2010-02-28 | 2016-04-29 | 47 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-01-31 | 2020-12-31 | 46 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| ULTA | 2010-05-31 | 2017-02-28 | 44 | 2010, 2011, 2012, 2016, 2017 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| AMZN | 2009-05-31 | 2018-10-31 | 36 | 2009, 2010, 2011, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-06-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-07-31 | 33 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-05-31 | 32 | 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| MELI | 2010-08-31 | 2020-12-31 | 31 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-05-31 | 2026-08-31 | 26 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 25 | 2008, 2010, 2011, 2012 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| CMG | 2010-09-30 | 2012-06-29 | 22 | 2010, 2011, 2012 |
| ESLT.TA | 2008-11-30 | 2026-12-31 | 22 | 2008, 2009, 2010, 2022, 2023, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 21 | 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| NEM.DE | 2015-10-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| LOTB.BR | 2016-04-29 | 2024-01-31 | 19 | 2016, 2017, 2022, 2023, 2024 |
| AVGO | 2015-06-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| WTC.AX | 2022-07-31 | 2024-02-29 | 19 | 2022, 2023, 2024 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| TDG | 2012-05-31 | 2020-02-28 | 17 | 2012, 2013, 2020 |
| REGN | 2012-12-31 | 2014-10-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-02-28 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| PNDORA.CO | 2013-11-29 | 2016-08-31 | 16 | 2013, 2014, 2015, 2016 |
| XPO | 2011-06-30 | 2015-05-31 | 16 | 2011, 2012, 2014, 2015 |
| PGHN.SW | 2016-04-29 | 2017-07-31 | 15 | 2016, 2017 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 11, 2009: 20, 2010: 20, 2011: 22, 2012: 21, 2013: 25, 2014: 17, 2015: 21, 2016: 21, 2017: 27, 2018: 22, 2019: 18, 2020: 19, 2021: 20, 2022: 26, 2023: 27, 2024: 22, 2025: 21, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-11-30 | 2019-01-31 | 50 | 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2018, 2019 |
| ULTA | 2010-05-31 | 2023-02-28 | 47 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| SHOP.TO | 2017-08-31 | 2021-07-30 | 42 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-30 | 2025-07-31 | 42 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| BKNG | 2008-11-30 | 2012-07-31 | 41 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-01-31 | 2020-10-30 | 37 | 2014, 2015, 2016, 2019, 2020 |
| 6920.T | 2017-05-31 | 2022-03-31 | 35 | 2017, 2018, 2019, 2020, 2021, 2022 |
| TSLA | 2013-11-29 | 2022-06-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| GMAB.CO | 2013-11-29 | 2017-05-31 | 34 | 2013, 2014, 2015, 2016, 2017 |
| FIX | 2023-03-31 | 2026-12-31 | 30 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 30 | 2017, 2018, 2022, 2023, 2024, 2026 |
| AXON | 2013-09-30 | 2025-04-30 | 29 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| REGN | 2011-07-31 | 2013-11-29 | 29 | 2011, 2012, 2013 |
| GILD | 2008-11-30 | 2014-10-31 | 26 | 2008, 2009, 2013, 2014 |
| ILMN | 2008-11-30 | 2015-06-30 | 25 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| AMZN | 2009-06-30 | 2017-03-31 | 24 | 2009, 2010, 2011, 2016, 2017 |
| CSU.TO | 2010-03-31 | 2016-02-29 | 24 | 2010, 2012, 2013, 2014, 2015, 2016 |
| MELI | 2010-08-31 | 2020-11-30 | 23 | 2010, 2011, 2017, 2018, 2019, 2020 |
| NEM.DE | 2015-09-30 | 2019-03-31 | 23 | 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2018-08-31 | 22 | 2016, 2017, 2018 |
| WTC.AX | 2018-07-31 | 2023-03-31 | 22 | 2018, 2019, 2022, 2023 |
| PNDORA.CO | 2013-11-29 | 2016-08-31 | 22 | 2013, 2014, 2015, 2016 |
| TDG | 2009-09-30 | 2019-12-31 | 21 | 2009, 2010, 2012, 2013, 2019 |
| MNST | 2011-10-31 | 2016-02-29 | 20 | 2011, 2012, 2015, 2016 |
| PANW | 2015-05-31 | 2023-06-30 | 20 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-07-31 | 2020-02-28 | 20 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| LOTB.BR | 2008-12-31 | 2017-02-28 | 19 | 2008, 2009, 2016, 2017 |
| AVGO | 2015-01-30 | 2024-12-31 | 19 | 2015, 2016, 2017, 2024 |
| CMG | 2010-10-31 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| FTAI | 2023-10-31 | 2025-04-30 | 19 | 2023, 2024, 2025 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| ALL.AX | 2016-06-30 | 2017-10-31 | 16 | 2016, 2017 |
| FFIV | 2010-02-28 | 2011-05-31 | 16 | 2010, 2011 |
| FTNT | 2012-02-29 | 2022-10-31 | 15 | 2012, 2019, 2022 |
| TWLO | 2019-03-31 | 2021-07-30 | 15 | 2019, 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 15 | 2020, 2021, 2025 |
| INCY | 2014-04-30 | 2015-12-31 | 15 | 2014, 2015 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 30 | 21 / 9 | 38% | 3.8% | 50% | +12.5% | +2.9% | 15 | 12 | 7 | 7 | 36 |
| 2020-02-19 | 42 | 35 / 7 | 39% | 6.3% | 60% | +18.5% | +23.4% | 17 | 23 | 13 | 11 | 23 |
| 2025-02-19 | 38 | 26 / 12 | 40% | 4.8% | 53% | +20.1% | +19.1% | 18 | 18 | 12 | 7 | 44 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | SOBI.ST | 29.85 (2018-08-29) | 18.60 (2018-11-13) | 38% | third | 2019-01-08, 23.40 | 4.5% | 2019-02-07, 21.45 | stop | -8.3% | yes | 2x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% |  | 1x |
| 2018-08-29 | LOTB.BR | 2900.29 (2018-08-09) | 2168.65 (2018-12-18) | 25% | third | 2019-01-09, 2498.60 | 3.4% | 2019-01-14, 2403.35 | stop | -3.8% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% | yes | 2x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | CSU.TO | 810.06 (2018-07-19) | 579.41 (2019-01-03) | 28% | third | 2019-01-10, 659.77 | 0.5% | 2019-02-14, 817.34 | peak | +23.9% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% |  | 1x |
| 2018-08-29 | NVMI.TA | 3185.82 (2018-06-06) | 2131.70 (2018-12-24) | 33% | db | 2019-01-24, 2403.40 | 7.7% | 2019-09-26, 3210.01 | peak | +33.6% |  | 1x |
| 2018-08-29 | NEM.DE | 52.87 (2018-08-29) | 32.80 (2019-01-03) | 38% | third | 2019-01-25, 39.66 | 0.4% | 2019-01-28, 39.07 | stop | -1.5% |  | 1x |
| 2018-08-29 | INF.L | 11.33 (2018-07-12) | 7.58 (2019-01-03) | 33% | third | 2019-01-25, 8.85 | 0.2% | 2019-02-07, 8.80 | stop | -0.5% |  | 1x |
| 2018-08-29 | 9697.T | 5.99 (2018-08-07) | 4.10 (2018-12-26) | 31% | third | 2019-01-30, 4.80 | 1.5% | 2019-02-07, 4.66 | stop | -2.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | URI | 182.01 (2018-03-09) | 92.16 (2018-12-24) | 49% | third | 2019-02-05, 124.10 | 1.6% | 2019-02-07, 121.07 | stop | -2.4% |  | 1x |
| 2018-08-29 | AXON | 74.89 (2018-07-23) | 39.74 (2018-12-24) | 47% | third | 2019-02-05, 52.50 | 2.0% | 2019-02-08, 51.43 | stop | -2.0% | yes | 2x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | MU | 61.04 (2018-05-29) | 28.29 (2018-12-24) | 54% | third | 2019-02-13, 40.63 | 3.5% | 2019-03-05, 38.98 | stop | -4.1% | yes | 2x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2018-08-29 | 7974.T | 36.46 (2018-03-22) | 20.36 (2018-12-26) | 44% | db | 2019-04-12, 24.60 | 14.0% | 2020-04-14, 35.43 | time | +44.0% |  | 1x |
| 2018-08-29 | PAH3.DE | 66.42 (2018-01-16) | 40.16 (2019-01-03) | 40% | third | 2019-04-17, 50.58 | 3.3% | 2019-04-25, 48.82 | stop | -3.5% | yes | 2x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | ISRG | 205.00 (2020-01-23) | 122.58 (2020-03-23) | 40% | third | 2020-03-26, 167.16 | 10.2% | 2020-07-17, 216.91 | peak | +29.8% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | ASM.AS | 129.32 (2020-01-24) | 61.52 (2020-03-18) | 52% | third | 2020-03-30, 91.75 | 8.3% | 2020-04-03, 83.82 | stop | -8.6% | yes | 2x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | UBER | 86.34 (2024-10-11) | 64.62 (2025-04-04) | 25% | third | 2025-04-14, 73.10 | 1.7% | 2025-05-12, 88.10 | peak | +20.5% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% |  | 1x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | IFT.NZ | 7.56 (2024-10-29) | 5.01 (2025-04-07) | 34% | third | 2025-04-17, 6.10 | 3.9% | 2026-04-21, 7.18 | time | +17.7% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | STT | 97.59 (2025-01-30) | 72.53 (2025-04-08) | 26% | db | 2025-04-22, 80.72 | 5.8% | 2025-06-24, 99.08 | peak | +22.7% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | RCL | 265.59 (2025-01-30) | 172.58 (2025-04-04) | 35% | third | 2025-04-25, 205.59 | 1.0% | 2025-06-06, 268.78 | peak | +30.7% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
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
| 2025-02-19 | ASML.AS | 1068.14 (2024-07-12) | 595.98 (2025-04-07) | 44% | third | 2025-05-15, 754.86 | 0.2% | 2025-05-16, 740.30 | stop | -1.9% |  | 1x |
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
| PLTR | 2024 | 2021-08-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-31 | +1782% |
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
| ORLY | 2015 | 2009-09-30 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 1073; with income statements: 1065; with ≥ 40 quarters (10y): 933; median first quarter: 2001-09-30; median earnings rows: 75
- FMP errors (top): {'failed': 1}
- Tickers with usable quarters: 1065; median quarters per ticker: 77; earliest usable quarter overall: 1985-02-28

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
