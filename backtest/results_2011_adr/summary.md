# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:28 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1746 tickers with prices · 1290 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13071 | +0.1% | +0.7% | +2.2% | +5.7% | 49% | +19.0% | +0.9% |
| 2 | 13255 | +0.0% | +0.4% | +1.1% | +2.8% | 48% | +16.0% | -2.0% |
| 3 | 13481 | +0.1% | +0.4% | +0.7% | +2.3% | 48% | +15.6% | -2.5% |
| 4 | 13631 | +0.3% | +0.7% | +1.2% | +2.7% | 48% | +16.0% | -2.1% |
| 5 | 13515 | +0.3% | +0.8% | +1.5% | +2.8% | 50% | +16.1% | -2.0% |
| 6 | 13423 | +0.4% | +1.1% | +2.4% | +5.1% | 51% | +18.5% | +0.3% |
| 7 | 13389 | +0.5% | +1.3% | +2.6% | +5.7% | 53% | +19.1% | +0.9% |
| 8 | 13406 | +0.5% | +1.5% | +2.9% | +5.5% | 52% | +18.9% | +0.7% |
| 9 | 13274 | +0.6% | +1.6% | +3.5% | +7.5% | 54% | +20.8% | +2.7% |
| 10 | 13211 | +0.8% | +2.3% | +4.2% | +8.2% | 53% | +21.4% | +3.4% |

Top decile minus bottom decile, 12M excess return: **+2.5 pp**; rank correlation of decile vs 12M excess: **0.68**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 123764 | 13.3% | 3.1% | 5.0% |
| Score decile 10 | 12212 | 18.6% | 4.7% | 7.5% |
| Score decile 1 | 12139 | 14.7% | 4.1% | 5.4% |
| Score top quintile ∩ buy state | 8779 | 18.5% | 5.0% | 6.9% |
| Score top decile ∩ buy state | 4599 | 19.1% | 5.4% | 7.7% |
| Financials lane top decile ∩ buy state | 819 | 18.2% | 1.6% | 7.2% |
| Current gates proxy | 11033 | 18.0% | 5.0% | 8.4% |
| Inflection (buy state + accelerating growth) | 14813 | 16.5% | 4.4% | 5.8% |
| Score top quintile ∩ buy state OR Inflection | 19029 | 16.5% | 4.2% | 5.7% |
| Buy state, any score (all tickers) | 68038 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +10.0% / 57% (n=6463)
- 2020–22: +3.9% / 48% (n=2750)
- 2023–26: +8.2% / 48% (n=2999)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 97541 | +0.4% / +0.0% | 50% | +1.3% / +0.1% | 50% | +6.0% / -0.3% | 50% | +0.0% | +0.2% |
| Caution | 47425 | +0.2% / -0.0% | 50% | +0.5% / -0.4% | 49% | +2.9% / -1.7% | 47% | -0.1% | -1.7% |
| Ignition | 41 | +1.9% / +0.3% | 54% | +4.9% / +1.7% | 51% | +15.2% / -0.1% | 50% | +1.5% | +11.2% |
| Pullback-buy | 671 | +0.3% / -1.1% | 46% | +3.0% / +0.2% | 51% | +11.7% / -0.6% | 50% | +0.2% | +7.0% |
| Breakout | 9647 | +0.4% / -0.1% | 49% | +1.1% / -0.5% | 49% | +6.2% / -0.4% | 49% | +0.1% | +2.7% |
| Confirmed trend | 63236 | +0.4% / -0.1% | 50% | +1.2% / -0.2% | 50% | +5.7% / -0.4% | 49% | +0.2% | +1.9% |
| Base | 67499 | +0.1% / -0.1% | 49% | +0.4% / -0.4% | 49% | +2.3% / -1.4% | 48% | -0.2% | -1.4% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 7306 | +0.8% | +2.3% | +8.1% | 55% |
| Caution | 4309 | +0.6% | +1.9% | +7.5% | 53% |
| Pullback-buy | 71 | +1.4% | +4.4% | +18.2% | 65% |
| Breakout | 1157 | +0.5% | +1.3% | +9.1% | 53% |
| Confirmed trend | 8092 | +0.7% | +2.0% | +8.7% | 53% |
| Base | 5567 | +0.6% | +1.4% | +6.2% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +19.9% | +27.7% | 0.78 | -34.7% | 53% | 6 |
| Financials lane: top quintile ∩ Buy state | +13.8% | +18.1% | 0.81 | -42.0% | 58% | 10 |
| Score top decile | +23.1% | +16.8% | 1.33 | -34.0% | 69% | 73 |
| Score top quintile ∩ Buy state | +21.9% | +17.1% | 1.25 | -33.7% | 68% | 52 |
| Score top decile ∩ Buy state | +23.8% | +18.0% | 1.29 | -32.9% | 66% | 27 |
| Score top decile ∩ Confirmed trend | +24.9% | +18.2% | 1.32 | -31.3% | 67% | 23 |
| Buy state only (all tickers) | +17.8% | +13.9% | 1.25 | -23.1% | 69% | 407 |
| Inflection (buy state + accelerating growth) | +20.7% | +15.5% | 1.31 | -25.9% | 67% | 89 |
| Score top quintile ∩ Buy state OR Inflection | +21.0% | +15.1% | 1.34 | -25.9% | 67% | 114 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.2% | +17.6% | 1.47 | -21.9% | 65% | 69 |
| 12-1 momentum top decile (all) | +26.5% | +18.4% | 1.38 | -23.7% | 71% | 158 |
| Scored universe (equal weight) | +17.4% | +14.3% | 1.20 | -24.7% | 69% | 738 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -26.3% | 67% | 1580 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.5% | +17.1% | 1.33 | -19.4% | 63% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.3% | +17.4% | 1.35 | -19.2% | 64% | 23 |
| Score top decile + NDX storm-warning regime | +22.6% | +15.2% | 1.43 | -18.3% | 66% | 73 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +20.8% | +14.6% | 1.37 | -19.1% | 63% | 89 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.1% | +12.8% | 1.31 | -18.3% | 66% | 738 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.9% | +17.4% | 1.33 | -18.6% | 63% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.6% | +17.7% | 1.35 | -18.8% | 64% | 23 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.0% | +15.3% | 1.44 | -19.0% | 66% | 73 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +20.6% | +14.9% | 1.35 | -21.4% | 63% | 89 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.1% | +13.1% | 1.28 | -22.7% | 66% | 738 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2484** across 1186 tickers (1200 episodes in names with fundamentals). Median gain 180%, median length 498 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2484 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 1200 | 92% | **75%** | 43% | 46% |
| Score top quintile | with fundamentals | 1200 | 51% | **41%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1200 | 44% | **30%** | 17% | 36% |
| Current gates proxy | with fundamentals | 1200 | 32% | **22%** | 16% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1200 | 73% | **51%** | 27% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1200 | 78% | **56%** | 30% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2432): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 92 | 28% | 50% | 58% | 85% |
| 2013 | 28 | 36% | 46% | 54% | 86% |
| 2014 | 23 | 43% | 43% | 52% | 78% |
| 2015 | 23 | 52% | 65% | 78% | 91% |
| 2016 | 64 | 38% | 62% | 67% | 83% |
| 2017 | 39 | 54% | 69% | 77% | 90% |
| 2018 | 26 | 50% | 73% | 73% | 85% |
| 2019 | 53 | 55% | 74% | 85% | 89% |
| 2020 | 369 | 16% | 41% | 44% | 67% |
| 2021 | 14 | 36% | 29% | 43% | 43% |
| 2022 | 142 | 37% | 49% | 53% | 63% |
| 2023 | 78 | 40% | 68% | 72% | 82% |
| 2024 | 94 | 41% | 52% | 64% | 84% |
| 2025 | 136 | 21% | 53% | 59% | 82% |
| 2026 | 19 | 5% | 0% | 5% | 5% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2019-12-31 | 4% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2024-12-31 | 56% | yes | -66% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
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
| 1548.HK | 2015-12-30 | 2018-01-29 | +2338% | 2016-10-31 | 39% | 2016-10-31 | 39% | yes | -33% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| 6920.T | 2018-10-24 | 2021-12-28 | +2240% | 2019-07-31 | 53% | 2019-07-31 | 53% | yes | -29% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| RHM.DE | 2021-06-03 | 2025-09-24 | +2224% | 2024-12-31 | 12% | 2022-02-28 | 70% | yes | -16% |
| RR.L | 2022-07-05 | 2026-08-17 | +2111% | 2023-12-31 | 22% | 2023-02-28 | 53% | yes | -22% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +22.8% | -40.1% | 2026-11-20 | 1.18 | 1783 | 37% | +6.9% | -2.8% | 6% | 0% | 56 / 95 | 31.0 | 57 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.0% | -38.1% | 2026-11-20 | 1.18 | 1783 | 37% | +6.9% | -2.8% | 6% | 0% | 56 / 95 | 31.0 | 57 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -31.1% | 2026-11-20 | 1.23 | 1587 | 38% | +7.6% | -2.4% | 7% | 0% | 68 / 103 | 29.8 | 57 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.0% | -35.9% | 2026-11-20 | 1.28 | 1098 | 42% | +11.0% | -2.9% | 10% | 1% | 100 / 142 | 28.5 | 57 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.7% | -33.7% | 2026-11-20 | 1.27 | 1098 | 42% | +11.0% | -2.9% | 10% | 1% | 100 / 142 | 28.5 | 57 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -28.3% | 2023-10-26 | 1.28 | 997 | 42% | +10.2% | -3.1% | 10% | 0% | 102 / 143 | 26.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -30.9% | 2026-11-20 | 1.24 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.5% | -28.4% | 2026-11-20 | 1.25 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -26.3% | 2018-12-24 | 1.25 | 864 | 44% | +11.7% | -2.4% | 11% | 0% | 120 / 163 | 25.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +23.5% | -28.2% | 2018-12-24 | 1.31 | 1089 | 46% | +12.9% | -1.8% | 11% | 1% | 129 / 173 | 34.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.3% | -28.2% | 2018-12-24 | 1.31 | 1117 | 46% | +13.0% | -1.8% | 11% | 1% | 129 / 173 | 35.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.8% | -24.4% | 2026-11-20 | 1.32 | 894 | 48% | +24.5% | -1.1% | 15% | 3% | 182 / 312 | 51.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.7% | -25.7% | 2023-10-26 | 1.31 | 861 | 47% | +19.9% | -1.7% | 14% | 3% | 161 / 268 | 42.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.1% | -30.4% | 2018-12-24 | 1.25 | 914 | 46% | +14.8% | -1.9% | 12% | 1% | 134 / 188 | 31.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.1% | -29.9% | 2018-12-24 | 1.27 | 918 | 46% | +14.8% | -1.9% | 12% | 2% | 133 / 185 | 31.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.3% | -30.6% | 2026-11-20 | 1.28 | 922 | 45% | +14.8% | -2.0% | 12% | 2% | 132 / 182 | 30.6 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.0% | -28.2% | 2018-12-24 | 1.23 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.3% | -31.4% | 2019-03-06 | 1.13 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.7% | -29.3% | 2018-12-24 | 1.22 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.4% | -37.4% | 2022-06-13 | 1.17 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.5% | -33.6% | 2026-11-20 | 1.15 | 938 | 47% | +9.2% | -1.7% | 9% | 1% | 100 / 145 | 24.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +22.2% | -27.9% | 2018-12-24 | 1.22 | 921 | 45% | +11.4% | -2.2% | 11% | 1% | 118 / 163 | 27.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.0% | -27.6% | 2023-02-24 | 1.30 | 760 | 44% | +13.6% | -2.7% | 11% | 1% | 116 / 163 | 22.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.1% | -27.9% | 2018-12-24 | 1.26 | 885 | 45% | +13.3% | -2.0% | 11% | 1% | 126 / 170 | 27.6 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +22.9% | -27.7% | 2018-12-24 | 1.27 | 815 | 44% | +13.3% | -2.6% | 11% | 1% | 125 / 170 | 25.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.5% | -30.0% | 2018-12-24 | 1.22 | 736 | 43% | +12.3% | -2.8% | 11% | 1% | 126 / 169 | 22.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +24.6% | -27.1% | 2026-11-20 | 1.34 | 612 | 47% | +14.3% | -1.4% | 11% | 1% | 130 / 174 | 19.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +21.5% | -30.1% | 2026-11-20 | 1.19 | 851 | 45% | +13.1% | -2.3% | 11% | 1% | 127 / 170 | 26.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +25.2% | -33.0% | 2026-11-20 | 1.30 | 963 | 46% | +14.0% | -1.8% | 12% | 1% | 128 / 172 | 30.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +26.5% | -34.0% | 2026-11-20 | 1.33 | 1096 | 46% | +15.0% | -2.0% | 12% | 1% | 127 / 172 | 34.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +26.1% | -33.0% | 2026-11-20 | 1.33 | 1074 | 46% | +14.9% | -2.0% | 12% | 1% | 127 / 171 | 33.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +22.9% | -28.8% | 2026-11-20 | 1.24 | 897 | 46% | +13.2% | -1.9% | 11% | 1% | 123 / 167 | 27.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +23.1% | -28.0% | 2026-11-20 | 1.25 | 911 | 45% | +13.3% | -2.3% | 12% | 1% | 126 / 169 | 28.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +23.5% | -27.9% | 2018-12-24 | 1.26 | 911 | 45% | +13.4% | -2.2% | 12% | 1% | 126 / 169 | 28.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +23.3% | -27.9% | 2018-12-24 | 1.25 | 913 | 45% | +13.3% | -2.0% | 11% | 1% | 123 / 167 | 27.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +23.5% | -27.9% | 2018-12-24 | 1.26 | 911 | 45% | +13.5% | -2.2% | 12% | 1% | 126 / 169 | 28.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +23.5% | -28.3% | 2026-11-20 | 1.25 | 911 | 45% | +13.4% | -2.3% | 12% | 1% | 126 / 169 | 28.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +23.5% | -28.3% | 2026-11-20 | 1.25 | 911 | 45% | +13.4% | -2.3% | 12% | 1% | 126 / 169 | 28.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +23.4% | -27.9% | 2018-12-24 | 1.26 | 911 | 45% | +13.3% | -2.2% | 11% | 1% | 126 / 169 | 28.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +23.0% | -27.9% | 2018-12-24 | 1.24 | 913 | 45% | +13.2% | -2.0% | 11% | 1% | 123 / 167 | 27.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +22.6% | -27.9% | 2018-12-24 | 1.23 | 917 | 45% | +11.8% | -2.0% | 12% | 1% | 119 / 164 | 27.6 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +22.4% | -27.9% | 2018-12-24 | 1.23 | 917 | 45% | +11.6% | -2.2% | 11% | 1% | 119 / 164 | 27.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +26.6% | -31.7% | 2026-11-20 | 1.35 | 1101 | 46% | +15.0% | -2.0% | 13% | 1% | 126 / 170 | 34.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +26.6% | -31.1% | 2026-11-20 | 1.36 | 1101 | 46% | +15.0% | -2.0% | 13% | 1% | 126 / 169 | 34.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +26.4% | -33.2% | 2026-11-20 | 1.34 | 1101 | 46% | +14.8% | -2.0% | 13% | 1% | 126 / 170 | 34.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +26.2% | -30.5% | 2026-11-20 | 1.35 | 1078 | 46% | +14.9% | -2.0% | 13% | 1% | 126 / 170 | 33.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +26.3% | -30.0% | 2026-11-20 | 1.36 | 1078 | 46% | +14.9% | -2.0% | 13% | 1% | 126 / 170 | 33.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +25.3% | -29.9% | 2026-11-20 | 1.31 | 965 | 46% | +14.2% | -1.8% | 12% | 1% | 127 / 171 | 30.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +26.1% | -29.2% | 2026-11-20 | 1.35 | 1095 | 47% | +14.0% | -1.8% | 12% | 1% | 119 / 162 | 32.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +25.7% | -30.8% | 2026-11-20 | 1.34 | 1107 | 46% | +13.5% | -2.0% | 13% | 1% | 120 / 165 | 33.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +25.8% | -31.6% | 2026-11-20 | 1.33 | 1107 | 46% | +13.6% | -2.0% | 13% | 1% | 120 / 166 | 33.6 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +26.1% | -28.7% | 2026-11-20 | 1.36 | 1095 | 47% | +14.0% | -1.8% | 12% | 1% | 119 / 162 | 32.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +25.2% | -28.4% | 2018-12-24 | 1.34 | 1101 | 47% | +12.5% | -1.8% | 12% | 1% | 113 / 158 | 31.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +25.9% | -28.9% | 2026-11-20 | 1.36 | 975 | 45% | +14.7% | -2.5% | 12% | 1% | 122 / 168 | 29.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +24.1% | -28.5% | 2026-11-20 | 1.30 | 909 | 44% | +14.0% | -2.8% | 11% | 1% | 121 / 167 | 27.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +25.5% | -27.7% | 2026-11-20 | 1.36 | 990 | 46% | +13.7% | -2.2% | 12% | 1% | 115 / 161 | 29.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +26.5% | -33.5% | 2026-11-20 | 1.34 | 1100 | 46% | +14.9% | -2.0% | 13% | 1% | 126 / 170 | 34.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +25.6% | -29.4% | 2026-11-20 | 1.34 | 1115 | 46% | +13.6% | -1.8% | 12% | 1% | 119 / 163 | 33.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +25.3% | -28.9% | 2026-11-20 | 1.32 | 965 | 46% | +14.2% | -1.8% | 12% | 1% | 127 / 171 | 30.2 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +24.9% | -28.4% | 2026-11-20 | 1.33 | 986 | 45% | +13.1% | -2.4% | 12% | 1% | 118 / 164 | 29.5 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +25.8% | -29.1% | 2026-11-20 | 1.34 | 1020 | 45% | +14.6% | -2.5% | 12% | 1% | 122 / 168 | 31.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +26.0% | -30.1% | 2026-11-20 | 1.34 | 1048 | 45% | +14.7% | -2.3% | 12% | 1% | 123 / 169 | 32.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +26.4% | -29.7% | 2026-11-20 | 1.36 | 1066 | 46% | +14.8% | -2.1% | 13% | 1% | 125 / 169 | 33.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +26.5% | -30.1% | 2026-11-20 | 1.35 | 1080 | 46% | +14.9% | -2.0% | 13% | 1% | 126 / 171 | 33.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +26.7% | -30.8% | 2026-11-20 | 1.36 | 1092 | 46% | +15.0% | -2.0% | 13% | 1% | 126 / 170 | 34.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +26.6% | -31.7% | 2026-11-20 | 1.36 | 1097 | 46% | +15.0% | -2.0% | 13% | 1% | 126 / 169 | 34.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +23.8% | -27.3% | 2018-12-24 | 1.28 | 858 | 45% | +13.6% | -2.4% | 12% | 1% | 126 / 170 | 26.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +23.7% | -28.4% | 2026-11-20 | 1.26 | 905 | 45% | +13.4% | -2.0% | 12% | 1% | 127 / 170 | 28.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +26.3% | -30.1% | 2026-11-20 | 1.35 | 1086 | 46% | +14.9% | -2.1% | 13% | 1% | 126 / 170 | 33.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +26.3% | -31.6% | 2026-11-20 | 1.34 | 1085 | 46% | +14.8% | -2.1% | 13% | 1% | 126 / 171 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +26.3% | -31.6% | 2026-11-20 | 1.34 | 1085 | 46% | +14.8% | -2.1% | 13% | 1% | 126 / 171 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +26.5% | -32.3% | 2026-11-20 | 1.34 | 1078 | 46% | +15.4% | -2.0% | 12% | 1% | 128 / 172 | 34.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +26.4% | -31.1% | 2026-11-20 | 1.35 | 1084 | 46% | +14.9% | -2.0% | 13% | 1% | 126 / 171 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +26.4% | -30.3% | 2026-11-20 | 1.35 | 1086 | 46% | +14.9% | -2.1% | 13% | 1% | 126 / 170 | 33.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +26.3% | -30.1% | 2026-11-20 | 1.35 | 1086 | 46% | +14.9% | -2.1% | 13% | 1% | 126 / 170 | 33.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +26.4% | -30.4% | 2026-11-20 | 1.35 | 1089 | 46% | +14.8% | -2.3% | 13% | 1% | 126 / 170 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +25.4% | -29.6% | 2026-11-20 | 1.33 | 1105 | 46% | +13.6% | -1.9% | 12% | 1% | 119 / 164 | 33.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +25.4% | -27.8% | 2026-11-20 | 1.33 | 1115 | 46% | +13.7% | -2.0% | 12% | 1% | 120 / 163 | 33.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -29.8% | 2026-11-20 | 1.35 | 1096 | 46% | +14.6% | -1.9% | 13% | 1% | 124 / 168 | 33.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.5% | -31.2% | 2026-11-20 | 1.35 | 1088 | 46% | +15.0% | -2.0% | 13% | 1% | 126 / 170 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.5% | -32.1% | 2026-11-20 | 1.34 | 1082 | 46% | +15.0% | -2.0% | 13% | 1% | 127 / 172 | 34.0 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +25.3% | -29.6% | 2026-11-20 | 1.32 | 1111 | 46% | +13.7% | -2.1% | 12% | 1% | 121 / 164 | 33.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +25.6% | -28.2% | 2026-11-20 | 1.33 | 1109 | 46% | +13.3% | -1.8% | 11% | 1% | 117 / 162 | 32.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.4% | -30.4% | 2026-11-20 | 1.35 | 1089 | 46% | +14.8% | -2.3% | 13% | 1% | 126 / 170 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.3% | -30.9% | 2026-11-20 | 1.35 | 1090 | 46% | +14.8% | -2.3% | 13% | 1% | 126 / 170 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.4% | 2026-11-20 | 1.34 | 1119 | 46% | +15.0% | -2.2% | 13% | 1% | 126 / 170 | 34.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.4% | 2026-11-20 | 1.34 | 1130 | 46% | +14.8% | -2.3% | 13% | 1% | 126 / 170 | 35.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.4% | 2026-11-20 | 1.34 | 1144 | 45% | +14.8% | -2.4% | 13% | 1% | 125 / 169 | 35.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.9% | 2026-11-20 | 1.34 | 1120 | 46% | +15.0% | -2.2% | 13% | 1% | 126 / 170 | 34.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +26.1% | -32.0% | 2026-11-20 | 1.33 | 1117 | 46% | +14.9% | -2.1% | 13% | 1% | 126 / 171 | 34.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.4% | -30.4% | 2026-11-20 | 1.35 | 1089 | 46% | +14.8% | -2.3% | 13% | 1% | 126 / 170 | 33.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.4% | 2026-11-20 | 1.34 | 1119 | 46% | +15.0% | -2.2% | 13% | 1% | 126 / 170 | 34.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.4% | -31.1% | 2026-11-20 | 1.35 | 1159 | 45% | +14.8% | -2.4% | 13% | 1% | 123 / 169 | 35.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.5% | -31.1% | 2026-11-20 | 1.35 | 1135 | 46% | +14.9% | -2.2% | 13% | 1% | 125 / 170 | 35.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +26.6% | -31.5% | 2026-11-20 | 1.35 | 1135 | 46% | +15.0% | -2.2% | 13% | 1% | 125 / 170 | 35.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +26.3% | -31.2% | 2026-11-20 | 1.34 | 1120 | 46% | +15.0% | -2.2% | 13% | 1% | 126 / 170 | 34.9 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.5% | -25.5% | 2026-11-19 | 1.13 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +20.6% | -26.1% | 2026-11-20 | 1.20 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.4% | -26.6% | 2022-08-26 | 1.12 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.7% | -24.9% | 2019-01-16 | 1.18 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +29.0% | -32.7% | 2023-10-26 | 1.31 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +24.6% | -30.7% | 2023-10-26 | 1.24 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.7% | -28.4% | 2026-11-20 | 1.26 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +22.7% | -28.4% | 2026-11-20 | 1.24 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +23.8% | -28.4% | 2026-11-20 | 1.27 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +27.1% | -28.8% | 2026-11-20 | 1.35 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +24.8% | -28.4% | 2026-11-20 | 1.29 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +28.1% | -28.8% | 2026-11-20 | 1.37 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +28.4% | -28.8% | 2026-11-20 | 1.38 | 1059 | 45% | +13.1% | -2.1% | 11% | 1% | 113 / 157 | 29.8 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +24.1% | -28.4% | 2026-11-20 | 1.27 | 1077 | 45% | +12.9% | -1.8% | 10% | 1% | 103 / 149 | 29.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.3% | -28.4% | 2026-11-20 | 1.36 | 1077 | 45% | +12.9% | -1.8% | 10% | 1% | 103 / 149 | 29.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +28.1% | -28.4% | 2026-11-20 | 1.37 | 1077 | 45% | +12.9% | -1.8% | 10% | 1% | 103 / 149 | 29.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +28.4% | -28.4% | 2026-11-20 | 1.39 | 1077 | 45% | +12.9% | -1.8% | 10% | 1% | 103 / 149 | 29.1 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.6% | -28.4% | 2026-11-20 | 1.23 | 939 | 44% | +13.0% | -2.5% | 11% | 1% | 128 / 171 | 28.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +29.5% | -28.4% | 2026-11-20 | 1.37 | 939 | 44% | +13.0% | -2.5% | 11% | 1% | 128 / 171 | 28.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +29.5% | -28.4% | 2026-11-20 | 1.39 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +23.1% | -32.7% | 2023-10-26 | 1.16 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +24.9% | -33.9% | 2023-10-26 | 1.22 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +23.0% | -30.3% | 2023-02-24 | 1.22 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +23.1% | -32.7% | 2023-10-26 | 1.16 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +24.7% | -32.7% | 2023-10-26 | 1.22 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +23.3% | -31.8% | 2023-10-26 | 1.19 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +29.3% | -31.8% | 2023-10-26 | 1.34 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +31.2% | -33.0% | 2023-10-26 | 1.39 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +29.4% | -28.4% | 2026-11-20 | 1.39 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +29.3% | -31.8% | 2023-10-26 | 1.34 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.0% | -31.8% | 2023-10-26 | 1.39 | 910 | 45% | +13.3% | -2.2% | 12% | 1% | 126 / 170 | 28.3 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +23.9% | -35.2% | 2026-11-20 | 1.21 | 1040 | 46% | +13.1% | -2.2% | 11% | 2% | 126 / 171 | 32.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +23.0% | -32.8% | 2026-11-20 | 1.22 | 1040 | 46% | +13.1% | -2.2% | 11% | 2% | 126 / 171 | 32.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -30.7% | 2026-11-20 | 1.21 | 1054 | 44% | +11.6% | -2.7% | 11% | 1% | 116 / 160 | 30.7 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +23.3% | -39.8% | 2022-06-14 | 1.13 | 1040 | 46% | +13.1% | -2.2% | 11% | 2% | 126 / 171 | 32.4 | 57 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.0% | -32.8% | 2026-11-20 | 1.36 | 1040 | 46% | +13.1% | -2.2% | 11% | 2% | 126 / 171 | 32.4 | 57 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.8% | -32.6% | 2026-11-20 | 1.22 | 825 | 44% | +13.0% | -2.6% | 11% | 1% | 118 / 162 | 24.5 | 57 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.8% | -29.8% | 2023-03-13 | 1.23 | 825 | 44% | +13.0% | -2.6% | 11% | 1% | 118 / 162 | 24.5 | 57 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.0% | 2023-03-13 | 1.24 | 771 | 47% | +12.7% | -2.2% | 11% | 1% | 118 / 162 | 22.8 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.3% | -31.1% | 2026-11-20 | 1.26 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.2% | -28.6% | 2026-11-20 | 1.27 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -28.7% | 2023-03-13 | 1.27 | 934 | 48% | +14.4% | -0.7% | 12% | 1% | 123 / 180 | 30.6 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.3% | -26.6% | 2018-12-24 | 1.23 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.3% | -29.2% | 2019-02-21 | 1.11 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.7% | -30.4% | 2022-03-14 | 1.20 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.5% | -37.5% | 2022-06-14 | 1.17 | 918 | 49% | +16.1% | -0.7% | 13% | 2% | 152 / 194 | 32.4 | 57 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +29.2% | +13.4% |
| 2013 | +42.1% | +29.6% |
| 2014 | +13.0% | +11.4% |
| 2015 | +18.2% | -0.7% |
| 2016 | +6.4% | +9.5% |
| 2017 | +69.1% | +19.4% |
| 2018 | +1.1% | -6.2% |
| 2019 | +45.0% | +28.9% |
| 2020 | +80.9% | +16.3% |
| 2021 | +33.0% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +21.2% | +24.2% |
| 2024 | +38.6% | +23.3% |
| 2025 | +18.3% | +16.4% |
| 2026 | -9.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +22.0% | +13.4% |
| 2013 | +48.3% | +29.6% |
| 2014 | +14.4% | +11.4% |
| 2015 | +20.0% | -0.7% |
| 2016 | +6.0% | +9.5% |
| 2017 | +58.1% | +19.4% |
| 2018 | +3.6% | -6.2% |
| 2019 | +48.8% | +28.9% |
| 2020 | +78.6% | +16.3% |
| 2021 | +31.6% | +26.9% |
| 2022 | -16.0% | -19.4% |
| 2023 | +19.4% | +24.2% |
| 2024 | +42.6% | +23.3% |
| 2025 | +23.7% | +16.4% |
| 2026 | -2.8% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +29.2% | +13.4% |
| 2013 | +43.4% | +29.6% |
| 2014 | +18.1% | +11.4% |
| 2015 | +19.2% | -0.7% |
| 2016 | +4.8% | +9.5% |
| 2017 | +72.1% | +19.4% |
| 2018 | +1.0% | -6.2% |
| 2019 | +44.6% | +28.9% |
| 2020 | +84.7% | +16.3% |
| 2021 | +33.9% | +26.9% |
| 2022 | -16.2% | -19.4% |
| 2023 | +20.2% | +24.2% |
| 2024 | +41.0% | +23.3% |
| 2025 | +22.0% | +16.4% |
| 2026 | -7.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +53.9% | +102.7% | +15.3% | +53.0% |  | +56.2% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.7% | +101.6% | +16.2% | +48.9% |  | +55.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +53.5% | +108.5% | +21.1% | +52.1% |  | +58.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +53.1% | +105.5% | +21.5% | +45.9% |  | +56.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +54.0% | +109.1% | +21.2% | +44.9% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +54.1% | +105.3% | +22.2% | +39.9% |  | +55.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +60.8% | +104.6% | +20.9% | +40.5% |  | +56.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +58.8% | +102.0% | +21.4% | +40.6% |  | +55.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +60.8% | +94.6% | +22.9% | +43.2% |  | +55.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +57.3% | +103.5% | +22.1% | +44.0% |  | +56.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +58.4% | +106.6% | +19.5% | +44.4% |  | +57.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +54.3% | +106.6% | +19.0% | +42.4% |  | +55.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +57.3% | +106.3% | +22.0% | +43.0% |  | +57.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.8% | +80.7% | +18.7% | +27.8% |  | +41.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.0% | +58.7% | +15.2% | +16.3% |  | +27.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +40.5% | +87.8% | +21.9% | +31.5% |  | +45.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +62.2% | +121.2% | +30.4% | +48.0% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +27.3% | +64.3% | +16.6% | +22.6% |  | +32.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +32.9% | +80.4% | +25.5% | +21.2% |  | +40.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +27.3% | +60.6% | +17.8% | +22.6% |  | +32.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +31.1% | +79.9% | +17.7% | +19.1% |  | +37.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +92.8% | +170.6% | +15.9% | +71.9% |  | +87.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +68.9% | +110.5% | +12.9% | +53.8% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +69.9% | +110.2% | +18.4% | +47.1% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +52.9% | +84.0% | +22.2% | +41.7% |  | +50.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +57.8% | +95.2% | +22.2% | +46.0% |  | +55.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +78.0% | +119.0% | +22.2% | +67.5% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +62.7% | +105.8% | +22.2% | +50.8% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +83.4% | +130.6% | +22.2% | +72.7% |  | +77.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +88.2% | +128.2% | +22.2% | +73.6% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +66.2% | +104.8% | +22.2% | +40.7% |  | +58.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +93.2% | +125.9% | +22.2% | +59.8% |  | +75.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +99.2% | +138.6% | +22.2% | +61.6% |  | +80.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +104.5% | +135.2% | +22.2% | +66.0% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +54.1% | +105.3% | +23.7% | +39.9% |  | +55.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +92.8% | +170.6% | +23.7% | +71.9% |  | +89.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +92.8% | +170.6% | +22.2% | +71.9% |  | +89.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +54.1% | +105.3% | +15.9% | +39.9% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +54.1% | +105.3% | +44.1% | +39.9% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +54.1% | +105.3% | +15.6% | +39.9% |  | +53.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +54.1% | +105.3% | +15.9% | +39.9% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +54.1% | +105.3% | +41.1% | +39.9% |  | +60.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +54.1% | +105.3% | +19.6% | +39.9% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +92.8% | +170.6% | +19.6% | +71.9% |  | +88.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +92.8% | +170.6% | +48.7% | +71.9% |  | +96.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +92.8% | +170.6% | +21.1% | +71.9% |  | +89.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +92.8% | +170.6% | +19.6% | +71.9% |  | +88.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +92.8% | +170.6% | +45.5% | +71.9% |  | +95.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +53.5% | +113.8% | +19.3% | +50.6% |  | +59.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +53.3% | +110.7% | +20.6% | +45.8% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +61.3% | +127.2% | +28.4% | +54.5% |  | +67.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +89.4% | +177.7% | +36.6% | +80.8% |  | +96.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.6% | +95.9% | +19.2% | +62.7% |  | +54.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +41.0% | +94.9% | +20.0% | +54.7% |  | +52.7% |
| G15.Q75.G67 | month-end | drift | storm | +58.1% | +110.4% | +19.8% | +47.8% |  | +59.0% |
| G15.Q75.G67 | month-end | monthly EW | storm | +57.5% | +106.2% | +20.3% | +43.4% |  | +56.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +37.1% | +82.5% | +16.9% | +30.7% |  | +41.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +19.1% | +61.2% | +13.5% | +18.8% |  | +28.1% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +40.6% | +93.3% | +22.3% | +34.6% |  | +47.7% |
| G15.Q75.G67 | month-end | monthly EW | none | +65.2% | +130.5% | +29.2% | +51.8% |  | +69.2% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -28.2% | -20.9% | -21.1% | -19.2% | -18.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -28.2% | -21.0% | -21.5% | -19.2% | -18.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.6% | -21.6% | -21.5% | -21.5% | -23.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.0% | -21.5% | -22.3% | -21.8% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -30.4% | -20.8% | -21.9% | -21.6% | -26.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.9% | -20.8% | -21.3% | -21.0% | -24.7% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.5% | -20.2% | -21.3% | -21.6% | -25.0% |
| G15.Q75.G67 | storm + trend half | -28.2% | -15.9% | -21.5% | -18.9% | -20.6% |
| G15.Q75.G67 | storm + trend out | -29.2% | -11.1% | -21.5% | -16.8% | -18.1% |
| G15.Q75.G67 | trend half | -29.3% | -20.7% | -28.7% | -20.3% | -20.6% |
| G15.Q75.G67 | none | -30.0% | -29.7% | -37.4% | -23.9% | -23.2% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -21.9% | -12.5% | -20.6% | -15.9% | -16.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -23.4% | -15.0% | -21.5% | -17.1% | -20.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -21.9% | -12.5% | -26.6% | -15.9% | -16.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -24.1% | -18.3% | -18.4% | -18.5% | -14.0% |
| G15.Q75.G67 | storm, V-shape 2x all | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 1x all | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 2x top-quartile | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 2x all | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V stop-sized all | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 2x all, index exit | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in V windows | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -27.9% | -20.6% | -21.5% | -21.1% | -23.2% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 31%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +22.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 36% | +4705% | +372% | 40% | -30% | +2% | +199% | +20% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 36% | +3634% | +138% | 24% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 8 | 41% | +1771% | +319% | 49% | -44% | -18% | +58% | +19% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +201% | 39% | -51% | -14% | +112% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 48% | +1456% | +181% | 38% | -48% | -23% | +105% | +26% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 21% | +1303% | +100% | 26% | -64% | -9% | +55% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 35% | +845% | +98% | 30% | -35% | -17% | +138% | +377% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 54; median capture 34%, median share of time held 45%, median round trips 7, median re-buy price vs the previous exit +19.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 64% | +4705% | +762% | 56% | -30% | -19% | +227% | +14% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 37% | +3634% | +153% | 26% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 37% | +2783% | +79% | 17% | -59% | -18% | +45% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 7 | 49% | +2128% | +143% | 29% | -63% | -13% | +127% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| COMI.CA | 2013-10-30 → 2026-09-28 | 12.9 | 10 | 41% | +1708% | +272% | 45% | -44% | -18% | +58% | +16% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 30% | +1577% | +60% | 17% | -56% | -13% | +81% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| 1177.HK | 2012-06-25 → 2020-09-15 | 8.2 | 9 | 64% | +1155% | +399% | 64% | -65% | -13% | +131% | +11% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 60; median capture 43%, median share of time held 56%, median round trips 3, median re-buy price vs the previous exit +43.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 62% | +4069% | +1309% | 71% | -52% | -27% | +574% | +81% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 68% | +3634% | +228% | 33% | -66% | -15% | +319% | +238% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 2 | 46% | +3565% | +431% | 46% | -30% | -8% | +478% | +590% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 3 | 60% | +3341% | +3242% | 99% | -76% | +57% | +780% | +2% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +45% | 11% | -60% | -44% | +167% | +49% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 53% | +2405% | +94% | 21% | -54% | -10% | +116% | +262% |
| MELI | 2012-03-23 → 2025-09-30 | 13.5 | 9 | 64% | +2369% | +618% | 61% | -69% | -23% | +489% | +12% |
| TDG | 2012-08-22 → 2025-12-31 | 13.4 | 3 | 58% | +2173% | +234% | 39% | -63% | +7% | +153% | +161% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 12% | +2062% | -5% | -2% | -32% | -12% | +7% | +2184% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 57% | +1819% | +251% | 43% | -77% | -15% | +134% | +19% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 4 | 59% | +1771% | +738% | 73% | -44% | +7% | +145% | +21% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 2 | 37% | +1622% | +169% | 35% | -64% | +54% | +74% | +541% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| HEI | 2013-01-30 → 2026-03-10 | 13.1 | 5 | 36% | +1584% | +84% | 22% | -58% | -9% | +71% | +88% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 33% | +1576% | +113% | 27% | -38% | +23% | +74% | +688% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 75% | +1497% | +688% | 75% | -51% | -14% | +601% | +11% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 39% | +1363% | -14% | -5% | -61% | -17% | +10% | +509% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-12-30 | 9.1 | 4 | 62% | +1236% | +266% | 50% | -34% | +0% | +165% | +30% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 24% | +1130% | -40% | -20% | -56% | -34% | +7% | +237% |
| APO | 2013-06-21 → 2025-10-31 | 12.4 | 4 | 37% | +1026% | +118% | 32% | -57% | -11% | +76% | +26% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 4 | 34% | +1005% | +31% | 11% | -56% | -17% | +101% | +121% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 33%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +30.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 61% | +4069% | +1105% | 67% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 64% | +3634% | +199% | 30% | -66% | -14% | +277% | +254% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 2 | 46% | +3565% | +431% | 46% | -30% | -8% | +478% | +590% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| MELI | 2012-03-23 → 2025-09-30 | 13.5 | 10 | 61% | +2369% | +503% | 56% | -69% | -23% | +196% | +12% |
| TDG | 2012-08-22 → 2025-12-31 | 13.4 | 3 | 38% | +2173% | +111% | 24% | -63% | -11% | +153% | +386% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 56% | +2082% | +2% | 1% | -60% | -44% | +167% | +49% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 49% | +1819% | +129% | 28% | -77% | -20% | +134% | +19% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 6 | 56% | +1771% | +560% | 64% | -44% | +7% | +66% | +14% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| HEI | 2013-01-30 → 2026-03-10 | 13.1 | 5 | 26% | +1584% | +17% | 5% | -58% | -9% | +23% | +88% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 75% | +1497% | +587% | 70% | -51% | -25% | +601% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 61% | +1443% | +280% | 49% | -48% | -23% | +130% | +25% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 39% | +1363% | -14% | -5% | -61% | -17% | +10% | +509% |
| ODFL | 2013-05-14 → 2023-12-12 | 10.6 | 2 | 31% | +1350% | +84% | 23% | -38% | +23% | +50% | +688% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 21% | +1303% | +100% | 26% | -64% | -9% | +55% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-12-30 | 9.1 | 4 | 62% | +1236% | +266% | 50% | -34% | +0% | +165% | +30% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 34% | +1112% | +135% | 34% | -57% | -11% | +90% | +26% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 3 | 20% | +1005% | +96% | 28% | -56% | -17% | +183% | +219% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| DIM.PA | 2015-02-18 → 2022-05-31 | 7.3 | 4 | 38% | +923% | +21% | 8% | -54% | -26% | +76% | +9% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 35%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +25.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 38% | +4705% | +416% | 42% | -30% | +2% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +132% | 23% | -66% | -17% | +148% | +98% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +52% | 12% | -59% | -22% | +45% | +16% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 39% | +2351% | +49% | 12% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -35% | -14% | -73% | -34% | +34% | +1099% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 3 | 53% | +1997% | +413% | 54% | -53% | -9% | +145% | +125% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 4 | 17% | +1646% | +47% | 14% | -58% | -9% | +24% | +71% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| TSLA | 2014-02-13 → 2022-06-30 | 8.4 | 3 | 27% | +1587% | -7% | -3% | -61% | -5% | +2% | +515% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +203% | 39% | -51% | -14% | +112% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 80% | +1381% | +367% | 57% | -62% | -45% | +340% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 21% | +1303% | +100% | 26% | -64% | -9% | +55% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 53% | +1303% | +335% | 56% | -58% | -16% | +140% | +23% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 24% | +1185% | +213% | 45% | -75% | -4% | +158% | +125% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +146% | 35% | -34% | -13% | +142% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 52% | +986% | +16% | 6% | -51% | -29% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 60% | +856% | +93% | 29% | -37% | -21% | +50% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 34%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +26.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 38% | +4705% | +416% | 42% | -30% | +2% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 46% | +3634% | +146% | 25% | -66% | -16% | +148% | +92% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 38% | +2783% | +52% | 12% | -59% | -22% | +45% | +16% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 39% | +2351% | +49% | 12% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 26% | +1738% | +1% | 0% | -61% | -5% | +5% | +515% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 4 | 17% | +1646% | +47% | 14% | -58% | -9% | +24% | +71% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +203% | 39% | -51% | -14% | +112% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 74% | +1381% | +267% | 48% | -62% | -45% | +317% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 21% | +1303% | +100% | 26% | -64% | -9% | +55% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 52% | +1303% | +244% | 47% | -58% | -16% | +140% | +27% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +146% | 35% | -34% | -13% | +142% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 52% | +986% | +16% | 6% | -51% | -29% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 60% | +856% | +93% | 29% | -37% | -21% | +50% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 54; median capture 34%, median share of time held 44%, median round trips 6, median re-buy price vs the previous exit +23.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 36% | +4705% | +372% | 40% | -30% | +2% | +199% | +20% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 36% | +3999% | +43% | 10% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +134% | 23% | -66% | -15% | +176% | +48% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 4 | 42% | +3341% | +1495% | 78% | -76% | -4% | +339% | +15% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 39% | +2351% | +49% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 50% | +1819% | +86% | 21% | -77% | -20% | +71% | +23% |
| COMI.CA | 2013-10-30 → 2026-05-28 | 12.6 | 7 | 44% | +1771% | +499% | 61% | -44% | -6% | +61% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 26% | +1738% | +1% | 0% | -61% | -5% | +5% | +515% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +201% | 39% | -51% | -14% | +112% | +19% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 6 | 71% | +1577% | +269% | 46% | -62% | -45% | +317% | +27% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 6 | 44% | +1551% | +407% | 58% | -85% | -23% | +237% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 55% | +1456% | +122% | 29% | -48% | -23% | +54% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 80% | +1331% | +425% | 62% | -48% | -14% | +411% | +43% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 22% | +1303% | +130% | 31% | -64% | -9% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 46% | +1303% | +381% | 59% | -58% | -16% | +113% | +27% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +31% | 11% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +267% | 56% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 29, 2013: 58, 2014: 61, 2015: 72, 2016: 67, 2017: 64, 2018: 77, 2019: 70, 2020: 63, 2021: 87, 2022: 84, 2023: 58, 2024: 74, 2025: 85, 2026: 73. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 89 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 76 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-30 | 2026-12-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 72 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| TDG | 2012-11-30 | 2025-10-31 | 72 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| 2020.HK | 2014-09-30 | 2022-02-28 | 69 | 2014, 2015, 2016, 2018, 2019, 2020, 2021, 2022 |
| MELI | 2017-07-31 | 2025-07-31 | 68 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2025-08-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 65 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| NEM.DE | 2015-07-31 | 2020-12-31 | 65 | 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2015-02-27 | 2026-12-31 | 64 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| LOTB.BR | 2015-10-30 | 2025-02-28 | 63 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| FTNT | 2012-11-30 | 2023-04-30 | 61 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| AOT.BK | 2013-03-31 | 2019-04-30 | 61 | 2013, 2014, 2016, 2017, 2018, 2019 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 58 | 2014, 2015, 2016, 2017, 2018, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| WTC.AX | 2018-07-31 | 2025-03-31 | 58 | 2018, 2019, 2020, 2022, 2023, 2024, 2025 |
| ADBE | 2016-12-30 | 2021-08-31 | 57 | 2016, 2017, 2018, 2019, 2020, 2021 |
| NVMI.TA | 2017-11-30 | 2026-12-31 | 56 | 2017, 2018, 2021, 2022, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| 2331.HK | 2018-07-31 | 2022-12-30 | 54 | 2018, 2019, 2020, 2021, 2022 |
| META | 2014-09-30 | 2025-11-30 | 54 | 2014, 2015, 2016, 2017, 2024, 2025 |
| COMI.CA | 2014-02-28 | 2026-12-31 | 53 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| URI | 2012-12-31 | 2025-05-30 | 53 | 2012, 2013, 2014, 2015, 2023, 2024, 2025 |
| 6920.T | 2017-05-31 | 2022-11-30 | 52 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AMZN | 2012-11-30 | 2021-10-31 | 52 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2023-10-31 | 49 | 2012, 2013, 2014, 2015, 2016, 2023 |
| TEAM | 2018-06-29 | 2022-06-30 | 49 | 2018, 2019, 2020, 2021, 2022 |
| ALL.AX | 2015-12-31 | 2025-10-31 | 46 | 2015, 2016, 2017, 2018, 2019, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-10-31 | 46 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 7453.T | 2014-12-31 | 2026-12-31 | 46 | 2014, 2015, 2016, 2017, 2025, 2026 |
| FTAI | 2018-02-28 | 2026-12-31 | 45 | 2018, 2023, 2024, 2025, 2026 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| NTRA | 2021-02-28 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 17, 2013: 36, 2014: 35, 2015: 52, 2016: 48, 2017: 46, 2018: 51, 2019: 41, 2020: 46, 2021: 65, 2022: 59, 2023: 26, 2024: 43, 2025: 57, 2026: 57. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2015-01-30 | 2026-05-31 | 73 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-08-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| NOW | 2015-07-31 | 2025-07-31 | 65 | 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-04-30 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2025-07-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 59 | 2017, 2018, 2019, 2024, 2025, 2026 |
| FTNT | 2015-08-31 | 2023-04-30 | 57 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MPWR | 2015-06-30 | 2023-02-28 | 57 | 2015, 2016, 2017, 2018, 2021, 2022, 2023 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| LOTB.BR | 2016-08-31 | 2025-02-28 | 53 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| TDG | 2012-11-30 | 2025-10-31 | 53 | 2012, 2013, 2015, 2016, 2020, 2025 |
| AMZN | 2012-11-30 | 2021-10-31 | 52 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| 2020.HK | 2018-04-30 | 2022-02-28 | 47 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-10-31 | 46 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 45 | 2015, 2016, 2017, 2018, 2021 |
| PANW | 2015-11-30 | 2025-06-30 | 45 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| NTRA | 2021-02-28 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| CCL-B.TO | 2014-08-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| WTC.AX | 2022-04-29 | 2025-03-31 | 36 | 2022, 2023, 2024, 2025 |
| 6920.T | 2019-08-30 | 2022-07-31 | 36 | 2019, 2020, 2021, 2022 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| NEM.DE | 2015-12-31 | 2020-10-30 | 34 | 2015, 2016, 2017, 2018, 2020 |
| GMAB.CO | 2015-02-27 | 2021-09-30 | 34 | 2015, 2016, 2017, 2020, 2021 |
| PWR | 2024-03-31 | 2026-12-31 | 34 | 2024, 2025, 2026 |
| PGHN.SW | 2016-04-29 | 2022-03-31 | 33 | 2016, 2017, 2018, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-07-31 | 33 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-05-31 | 2026-12-31 | 32 | 2024, 2025, 2026 |
| COMI.CA | 2017-09-29 | 2026-12-31 | 31 | 2017, 2018, 2023, 2024, 2025, 2026 |
| RENT3.SA | 2017-11-30 | 2020-04-30 | 30 | 2017, 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-08-31 | 30 | 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 12, 2013: 25, 2014: 19, 2015: 22, 2016: 20, 2017: 25, 2018: 25, 2019: 16, 2020: 17, 2021: 18, 2022: 23, 2023: 22, 2024: 22, 2025: 19, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-05-31 | 34 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2013-12-31 | 2019-03-31 | 33 | 2013, 2014, 2015, 2016, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 32 | 2023, 2024, 2026 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-03-31 | 29 | 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2016-04-29 | 29 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-05-31 | 2026-05-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| AXON | 2015-01-30 | 2025-06-30 | 24 | 2015, 2018, 2019, 2023, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-07-31 | 23 | 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| MELI | 2017-07-31 | 2021-01-31 | 20 | 2017, 2018, 2019, 2020, 2021 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2015-12-31 | 19 | 2014, 2015 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-10-31 | 17 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-06-30 | 16 | 2015, 2016, 2017 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| 2018.HK | 2013-04-30 | 2017-12-31 | 16 | 2013, 2017 |
| AMZN | 2016-05-31 | 2018-10-31 | 16 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |
| LOTB.BR | 2016-08-31 | 2023-12-31 | 15 | 2016, 2017, 2022, 2023 |
| ASURB.MX | 2012-12-31 | 2023-08-31 | 15 | 2012, 2013, 2023 |
| NEM.DE | 2015-12-31 | 2017-04-30 | 15 | 2015, 2016, 2017 |
| REGN | 2012-12-31 | 2014-10-31 | 14 | 2012, 2013, 2014 |
| ULTA | 2012-11-30 | 2017-02-28 | 14 | 2012, 2016, 2017 |
| SMCI | 2015-01-30 | 2024-09-30 | 14 | 2015, 2023, 2024 |
| RADL3.SA | 2016-04-29 | 2017-08-31 | 14 | 2016, 2017 |
| SE | 2020-12-31 | 2021-12-31 | 13 | 2020, 2021 |
| WTC.AX | 2022-08-31 | 2024-01-31 | 13 | 2022, 2023, 2024 |
| NOW | 2018-05-31 | 2020-04-30 | 13 | 2018, 2019, 2020 |
| CCL-B.TO | 2014-08-31 | 2017-02-28 | 13 | 2014, 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 12, 2013: 25, 2014: 19, 2015: 22, 2016: 20, 2017: 25, 2018: 25, 2019: 16, 2020: 17, 2021: 18, 2022: 23, 2023: 22, 2024: 22, 2025: 19, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-05-31 | 34 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2013-12-31 | 2019-03-31 | 33 | 2013, 2014, 2015, 2016, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 32 | 2023, 2024, 2026 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-07-31 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-03-31 | 29 | 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2016-04-29 | 29 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-05-31 | 2026-05-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| AXON | 2015-01-30 | 2025-06-30 | 24 | 2015, 2018, 2019, 2023, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-07-31 | 23 | 2017, 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| MELI | 2017-07-31 | 2021-01-31 | 20 | 2017, 2018, 2019, 2020, 2021 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2015-12-31 | 19 | 2014, 2015 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-10-31 | 17 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| PANW | 2015-11-30 | 2023-03-31 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-06-30 | 16 | 2015, 2016, 2017 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| 2018.HK | 2013-04-30 | 2017-12-31 | 16 | 2013, 2017 |
| AMZN | 2016-05-31 | 2018-10-31 | 16 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |
| LOTB.BR | 2016-08-31 | 2023-12-31 | 15 | 2016, 2017, 2022, 2023 |
| ASURB.MX | 2012-12-31 | 2023-08-31 | 15 | 2012, 2013, 2023 |
| NEM.DE | 2015-12-31 | 2017-04-30 | 15 | 2015, 2016, 2017 |
| REGN | 2012-12-31 | 2014-10-31 | 14 | 2012, 2013, 2014 |
| ULTA | 2012-11-30 | 2017-02-28 | 14 | 2012, 2016, 2017 |
| SMCI | 2015-01-30 | 2024-09-30 | 14 | 2015, 2023, 2024 |
| RADL3.SA | 2016-04-29 | 2017-08-31 | 14 | 2016, 2017 |
| SE | 2020-12-31 | 2021-12-31 | 13 | 2020, 2021 |
| WTC.AX | 2022-08-31 | 2024-01-31 | 13 | 2022, 2023, 2024 |
| NOW | 2018-05-31 | 2020-04-30 | 13 | 2018, 2019, 2020 |
| CCL-B.TO | 2014-08-31 | 2017-02-28 | 13 | 2014, 2015, 2016, 2017 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 23, 2014: 20, 2015: 23, 2016: 21, 2017: 26, 2018: 21, 2019: 19, 2020: 18, 2021: 19, 2022: 27, 2023: 25, 2024: 24, 2025: 21, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-30 | 2025-07-31 | 42 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-08-31 | 2021-07-30 | 40 | 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-01-31 | 2020-10-30 | 36 | 2014, 2015, 2016, 2019, 2020 |
| GMAB.CO | 2013-11-29 | 2017-05-31 | 33 | 2013, 2014, 2015, 2016, 2017 |
| 6920.T | 2017-05-31 | 2021-12-31 | 33 | 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-11-29 | 2022-05-31 | 33 | 2013, 2014, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 27 | 2023, 2024, 2026 |
| NFLX | 2013-12-31 | 2019-01-31 | 26 | 2013, 2014, 2015, 2016, 2018, 2019 |
| ANET | 2017-08-31 | 2026-12-31 | 24 | 2017, 2018, 2022, 2023, 2024, 2026 |
| 2331.HK | 2019-06-30 | 2022-06-30 | 23 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2018-08-31 | 22 | 2016, 2017, 2018 |
| NEM.DE | 2015-09-30 | 2018-10-31 | 22 | 2015, 2016, 2017, 2018 |
| PLTR | 2024-06-30 | 2026-03-31 | 22 | 2024, 2025, 2026 |
| AXON | 2013-09-30 | 2025-04-30 | 21 | 2013, 2014, 2015, 2019, 2023, 2024, 2025 |
| WTC.AX | 2018-07-31 | 2023-03-31 | 20 | 2018, 2019, 2022, 2023 |
| PNDORA.CO | 2013-11-29 | 2016-05-31 | 20 | 2013, 2014, 2015, 2016 |
| APP | 2024-10-31 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| FTAI | 2023-10-31 | 2025-04-30 | 19 | 2023, 2024, 2025 |
| TEAM | 2018-07-31 | 2020-02-28 | 19 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| PANW | 2015-05-31 | 2023-06-30 | 18 | 2015, 2016, 2022, 2023 |
| CRDO | 2025-05-30 | 2026-11-30 | 18 | 2025, 2026 |
| 1548.HK | 2018-04-30 | 2022-09-30 | 18 | 2018, 2019, 2022 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 16 | 2025, 2026 |
| LPP.WA | 2012-12-31 | 2014-03-31 | 16 | 2012, 2013, 2014 |
| GILD | 2013-01-31 | 2014-10-31 | 16 | 2013, 2014 |
| ILMN | 2014-02-28 | 2015-06-30 | 15 | 2014, 2015 |
| INCY | 2014-04-30 | 2015-12-31 | 15 | 2014, 2015 |
| AVGO | 2015-02-27 | 2024-12-31 | 15 | 2015, 2016, 2017, 2024 |
| COMI.CA | 2017-07-31 | 2024-05-31 | 14 | 2017, 2023, 2024 |
| ZS | 2020-06-30 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| ALL.AX | 2016-06-30 | 2017-07-31 | 14 | 2016, 2017 |
| ULTA | 2012-11-30 | 2023-01-31 | 14 | 2012, 2016, 2017, 2022, 2023 |
| ASURB.MX | 2012-12-31 | 2023-06-30 | 14 | 2012, 2013, 2022, 2023 |
| OKTA | 2019-07-31 | 2020-10-30 | 14 | 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 13 | 2019, 2020, 2021 |
| XYZ | 2018-10-31 | 2021-10-31 | 13 | 2018, 2019, 2021 |
| SMCI | 2015-01-30 | 2024-09-30 | 13 | 2015, 2023, 2024 |
| 3998.HK | 2019-04-30 | 2022-06-30 | 13 | 2019, 2020, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 37 | 29 / 8 | 37% | 4.8% | 51% | +11.3% | +6.4% | 18 | 17 | 9 | 7 | 45 |
| 2020-02-19 | 48 | 37 / 11 | 39% | 6.2% | 56% | +17.4% | +21.5% | 21 | 24 | 13 | 13 | 22 |
| 2025-02-19 | 44 | 29 / 15 | 40% | 5.0% | 52% | +19.8% | +19.1% | 21 | 21 | 13 | 10 | 52 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | 2331.HK | 0.87 (2018-04-13) | 0.57 (2018-10-11) | 34% | third | 2019-01-04, 0.76 | 11.6% | 2019-01-29, 0.87 | peak | +14.7% | yes | 2x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | COMI.CA | 32.52 (2018-04-27) | 23.77 (2018-12-06) | 27% | db | 2019-01-04, 26.12 | 4.8% | 2019-04-30, 33.12 | peak | +26.8% |  | 1x |
| 2018-08-29 | GAPB.MX | 7.54 (2018-04-18) | 4.73 (2018-11-26) | 37% | third | 2019-01-04, 6.10 | 7.1% | 2019-06-11, 7.69 | peak | +26.0% | yes | 2x |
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
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | INF.L | 11.33 (2018-07-12) | 7.58 (2019-01-03) | 33% | third | 2019-01-25, 8.85 | 0.2% | 2019-02-07, 8.80 | stop | -0.5% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | 9697.T | 5.99 (2018-08-07) | 4.10 (2018-12-26) | 31% | third | 2019-01-30, 4.80 | 1.5% | 2019-02-07, 4.66 | stop | -2.9% |  | 1x |
| 2018-08-29 | 1530.HK | 2.57 (2018-06-04) | 0.97 (2019-01-03) | 62% | third | 2019-02-01, 1.53 | 1.8% | 2019-02-11, 1.49 | stop | -2.4% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 1888.HK | 1.01 (2018-03-15) | 0.39 (2018-10-29) | 61% | third | 2019-02-13, 0.63 | 5.1% | 2019-02-15, 0.59 | stop | -6.4% |  | 1x |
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
| 2020-02-19 | DNP.WA | 4.39 (2020-01-23) | 3.25 (2020-03-12) | 26% | db | 2020-03-26, 3.59 | 6.0% | 2020-04-17, 4.46 | peak | +24.1% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | ASM.AS | 129.32 (2020-01-24) | 61.52 (2020-03-18) | 52% | third | 2020-03-30, 91.75 | 8.3% | 2020-04-03, 83.82 | stop | -8.6% | yes | 2x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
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
| 2020-02-19 | GAPB.MX | 9.94 (2020-01-15) | 3.36 (2020-03-23) | 66% | db | 2020-05-06, 5.05 | 32.5% | 2021-05-06, 7.98 | time | +57.9% | yes | 2x |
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
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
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
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | BZ | 21.66 (2024-05-20) | 13.04 (2025-04-21) | 40% | third | 2025-05-13, 16.91 | 5.9% | 2025-08-21, 22.53 | peak | +33.2% | yes | 2x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-11-30 | 2014-11-30 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2013-05-31 | +17384% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2014-02-28 | +2004% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-09-30 | 2023-05-31 | +1347% |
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
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-04-29 | 2019-12-31 | +354% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2012-04-30 | 2024-12-31 | +267% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2012-05-31 | 2012-05-31 | +1588% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 1298; with income statements: 1289; with ≥ 40 quarters (10y): 1118; median first quarter: 2002-09-30; median earnings rows: 74
- FMP errors (top): {'failed': 2}
- Tickers with usable quarters: 1290; median quarters per ticker: 74; earliest usable quarter overall: 1985-02-28

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
