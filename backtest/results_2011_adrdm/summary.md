# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:48 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1746 tickers with prices · 1066 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11644 | +0.1% | +0.7% | +2.1% | +5.2% | 49% | +18.5% | +0.1% |
| 2 | 11808 | +0.1% | +0.3% | +0.9% | +2.2% | 48% | +15.4% | -2.9% |
| 3 | 11950 | +0.1% | +0.4% | +0.8% | +2.2% | 48% | +15.6% | -2.8% |
| 4 | 11977 | +0.2% | +0.7% | +1.3% | +2.9% | 49% | +16.3% | -2.1% |
| 5 | 11894 | +0.3% | +0.6% | +1.3% | +3.3% | 51% | +16.6% | -1.8% |
| 6 | 11859 | +0.5% | +1.4% | +2.8% | +5.6% | 52% | +18.9% | +0.5% |
| 7 | 11841 | +0.5% | +1.5% | +3.0% | +6.4% | 54% | +19.7% | +1.3% |
| 8 | 11841 | +0.5% | +1.5% | +3.0% | +5.7% | 53% | +19.0% | +0.7% |
| 9 | 11729 | +0.6% | +1.7% | +3.8% | +8.0% | 55% | +21.3% | +2.9% |
| 10 | 11542 | +0.8% | +2.5% | +4.7% | +9.3% | 55% | +22.6% | +4.3% |

Top decile minus bottom decile, 12M excess return: **+4.1 pp**; rank correlation of decile vs 12M excess: **0.87**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 109475 | 12.9% | 2.8% | 4.3% |
| Score decile 10 | 10688 | 18.9% | 4.4% | 6.7% |
| Score decile 1 | 10808 | 14.0% | 3.6% | 4.8% |
| Score top quintile ∩ buy state | 7915 | 18.2% | 4.8% | 6.5% |
| Score top decile ∩ buy state | 4152 | 19.4% | 5.1% | 7.3% |
| Financials lane top decile ∩ buy state | 671 | 15.1% | 1.2% | 2.5% |
| Current gates proxy | 10235 | 17.7% | 4.9% | 8.2% |
| Inflection (buy state + accelerating growth) | 13121 | 16.2% | 4.1% | 5.2% |
| Score top quintile ∩ buy state OR Inflection | 16972 | 16.1% | 3.8% | 5.1% |
| Buy state, any score (all tickers) | 68038 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.1% / 60% (n=5737)
- 2020–22: +4.4% / 49% (n=2386)
- 2023–26: +9.8% / 50% (n=2565)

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
| Exit | 6057 | +0.9% | +2.7% | +10.0% | 57% |
| Caution | 3740 | +0.6% | +2.1% | +8.2% | 54% |
| Pullback-buy | 48 | +3.4% | +5.7% | +19.5% | 71% |
| Breakout | 1060 | +0.7% | +1.6% | +10.3% | 55% |
| Confirmed trend | 7284 | +0.7% | +2.1% | +9.2% | 54% |
| Base | 5095 | +0.7% | +1.5% | +6.1% | 54% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +14.1% | +18.2% | 0.82 | -30.2% | 55% | 5 |
| Financials lane: top quintile ∩ Buy state | +17.1% | +15.8% | 1.08 | -24.7% | 64% | 8 |
| Score top decile | +23.5% | +17.6% | 1.30 | -36.7% | 68% | 64 |
| Score top quintile ∩ Buy state | +22.6% | +17.3% | 1.28 | -33.5% | 65% | 46 |
| Score top decile ∩ Buy state | +24.2% | +18.1% | 1.30 | -29.8% | 61% | 24 |
| Score top decile ∩ Confirmed trend | +25.4% | +18.2% | 1.35 | -27.5% | 66% | 21 |
| Buy state only (all tickers) | +17.8% | +13.9% | 1.25 | -23.1% | 69% | 407 |
| Inflection (buy state + accelerating growth) | +21.2% | +15.6% | 1.32 | -28.5% | 65% | 79 |
| Score top quintile ∩ Buy state OR Inflection | +21.3% | +15.3% | 1.35 | -28.4% | 66% | 101 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.7% | +18.1% | 1.45 | -23.1% | 66% | 64 |
| 12-1 momentum top decile (all) | +26.5% | +18.4% | 1.38 | -23.7% | 71% | 158 |
| Scored universe (equal weight) | +17.6% | +14.4% | 1.20 | -25.5% | 68% | 652 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -26.3% | 67% | 1580 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.4% | +17.6% | 1.29 | -21.1% | 58% | 24 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.0% | +17.7% | 1.31 | -20.8% | 62% | 21 |
| Score top decile + NDX storm-warning regime | +23.1% | +15.9% | 1.40 | -19.7% | 64% | 64 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.3% | +14.9% | 1.38 | -19.0% | 62% | 79 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.3% | +12.9% | 1.30 | -18.4% | 65% | 652 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.8% | +17.9% | 1.29 | -19.9% | 58% | 24 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.3% | +18.0% | 1.31 | -19.8% | 62% | 21 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.5% | +16.1% | 1.40 | -20.4% | 64% | 64 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.2% | +15.2% | 1.36 | -21.4% | 62% | 79 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.3% | +13.3% | 1.28 | -22.8% | 66% | 652 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2484** across 1186 tickers (946 episodes in names with fundamentals). Median gain 180%, median length 498 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2484 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 946 | 94% | **76%** | 44% | 46% |
| Score top quintile | with fundamentals | 946 | 52% | **41%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 946 | 45% | **30%** | 18% | 36% |
| Current gates proxy | with fundamentals | 946 | 38% | **25%** | 18% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 946 | 75% | **53%** | 27% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 946 | 80% | **58%** | 30% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2432): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 73 | 21% | 48% | 52% | 82% |
| 2013 | 23 | 43% | 52% | 57% | 87% |
| 2014 | 14 | 57% | 57% | 71% | 93% |
| 2015 | 14 | 64% | 71% | 86% | 86% |
| 2016 | 53 | 38% | 64% | 70% | 81% |
| 2017 | 28 | 57% | 71% | 82% | 93% |
| 2018 | 16 | 69% | 94% | 94% | 100% |
| 2019 | 43 | 53% | 77% | 86% | 91% |
| 2020 | 319 | 16% | 42% | 45% | 66% |
| 2021 | 10 | 30% | 10% | 30% | 30% |
| 2022 | 102 | 42% | 57% | 62% | 73% |
| 2023 | 62 | 42% | 69% | 74% | 84% |
| 2024 | 61 | 43% | 52% | 64% | 84% |
| 2025 | 110 | 24% | 57% | 63% | 85% |
| 2026 | 18 | 6% | 0% | 6% | 6% |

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
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2023-10-31 | 38% | 2023-01-31 | 51% | yes | -37% |
| 5801.T | 2024-01-21 | 2026-05-26 | +2356% | – |  | 2024-04-30 | 72% | yes | -48% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| 6920.T | 2018-10-24 | 2021-12-28 | +2240% | 2019-07-31 | 53% | 2019-07-31 | 53% | yes | -29% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| RHM.DE | 2021-06-03 | 2025-09-24 | +2224% | 2024-12-31 | 12% | 2022-02-28 | 70% | yes | -16% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.5% | -36.5% | 2026-11-20 | 1.19 | 1566 | 39% | +7.3% | -2.4% | 7% | 0% | 64 / 102 | 29.3 | 50 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.9% | -34.6% | 2026-11-20 | 1.20 | 1566 | 39% | +7.3% | -2.4% | 7% | 0% | 64 / 102 | 29.3 | 50 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -29.6% | 2026-11-20 | 1.21 | 1413 | 40% | +7.9% | -2.1% | 7% | 0% | 76 / 109 | 28.2 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.4% | -35.0% | 2026-11-20 | 1.25 | 957 | 44% | +11.3% | -2.2% | 11% | 0% | 108 / 151 | 26.4 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -32.8% | 2026-11-20 | 1.26 | 957 | 44% | +11.3% | -2.2% | 11% | 0% | 108 / 151 | 26.4 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -26.2% | 2023-03-13 | 1.24 | 878 | 44% | +10.3% | -2.3% | 10% | 0% | 110 / 151 | 24.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.5% | -31.7% | 2026-11-20 | 1.23 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -29.3% | 2026-11-20 | 1.25 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -26.5% | 2023-03-13 | 1.21 | 767 | 47% | +11.8% | -1.7% | 11% | 0% | 125 / 171 | 24.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +24.3% | -26.0% | 2018-12-24 | 1.31 | 964 | 48% | +13.0% | -0.8% | 12% | 1% | 134 / 181 | 31.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +24.0% | -25.9% | 2018-12-24 | 1.30 | 988 | 48% | +12.9% | -0.9% | 12% | 1% | 134 / 182 | 32.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.2% | -25.7% | 2026-11-20 | 1.27 | 783 | 50% | +25.4% | +0.2% | 15% | 3% | 197 / 321 | 45.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.9% | -25.7% | 2023-03-13 | 1.25 | 748 | 49% | +20.6% | -0.2% | 14% | 3% | 168 / 278 | 38.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.5% | -31.4% | 2026-11-20 | 1.21 | 798 | 48% | +15.3% | -1.0% | 13% | 1% | 141 / 201 | 29.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.4% | -29.8% | 2026-11-20 | 1.23 | 803 | 48% | +15.3% | -1.1% | 13% | 2% | 137 / 197 | 28.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.3% | -30.1% | 2026-11-20 | 1.27 | 813 | 47% | +15.7% | -1.1% | 12% | 1% | 141 / 194 | 28.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.9% | -27.3% | 2026-11-20 | 1.22 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.8% | -30.0% | 2019-03-04 | 1.11 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -29.6% | 2022-06-13 | 1.23 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -37.4% | 2022-06-13 | 1.20 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.6% | -32.3% | 2026-11-20 | 1.16 | 827 | 49% | +9.9% | -0.3% | 10% | 1% | 107 / 155 | 23.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +23.7% | -28.1% | 2026-11-20 | 1.25 | 812 | 47% | +11.9% | -0.9% | 12% | 1% | 124 / 171 | 25.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.4% | -28.6% | 2026-11-20 | 1.27 | 674 | 45% | +13.2% | -2.1% | 12% | 1% | 120 / 171 | 21.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.9% | -26.1% | 2023-03-13 | 1.25 | 781 | 48% | +13.4% | -0.8% | 12% | 1% | 132 / 179 | 25.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +23.8% | -27.4% | 2023-03-13 | 1.26 | 705 | 47% | +13.6% | -1.3% | 12% | 1% | 132 / 181 | 23.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +22.9% | -28.7% | 2023-03-13 | 1.23 | 641 | 46% | +13.5% | -1.4% | 12% | 1% | 131 / 178 | 20.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +22.8% | -27.7% | 2023-03-13 | 1.20 | 561 | 48% | +13.1% | -0.9% | 11% | 1% | 133 / 177 | 18.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +22.4% | -28.4% | 2023-10-26 | 1.19 | 734 | 48% | +13.3% | -0.8% | 11% | 1% | 132 / 179 | 24.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +26.1% | -33.6% | 2026-11-20 | 1.29 | 854 | 48% | +14.2% | -0.5% | 12% | 1% | 134 / 181 | 28.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +27.2% | -34.4% | 2026-11-20 | 1.32 | 981 | 48% | +15.3% | -0.9% | 13% | 1% | 133 / 179 | 32.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +26.8% | -33.3% | 2026-11-20 | 1.32 | 957 | 48% | +15.2% | -0.8% | 13% | 1% | 132 / 179 | 31.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +24.2% | -28.6% | 2026-11-20 | 1.24 | 789 | 48% | +13.3% | -0.6% | 12% | 1% | 128 / 175 | 25.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +24.4% | -27.6% | 2026-11-20 | 1.25 | 802 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +24.8% | -28.1% | 2026-11-20 | 1.26 | 802 | 48% | +13.6% | -0.8% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +24.7% | -25.9% | 2026-11-20 | 1.26 | 805 | 48% | +13.4% | -0.8% | 12% | 1% | 129 / 175 | 25.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +24.8% | -28.0% | 2026-11-20 | 1.26 | 802 | 48% | +13.6% | -0.8% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +24.8% | -29.2% | 2026-11-20 | 1.26 | 802 | 47% | +13.6% | -0.9% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +24.8% | -29.2% | 2026-11-20 | 1.26 | 802 | 47% | +13.6% | -0.9% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +24.7% | -27.3% | 2026-11-20 | 1.26 | 802 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +24.3% | -25.7% | 2023-03-13 | 1.25 | 805 | 48% | +13.3% | -0.8% | 12% | 1% | 128 / 175 | 25.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +23.9% | -27.9% | 2026-11-20 | 1.25 | 810 | 47% | +12.2% | -0.9% | 12% | 1% | 126 / 173 | 25.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +23.7% | -26.8% | 2026-11-20 | 1.25 | 810 | 47% | +12.1% | -1.0% | 12% | 1% | 126 / 172 | 25.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +27.3% | -32.1% | 2026-11-20 | 1.34 | 986 | 48% | +15.2% | -0.8% | 13% | 1% | 131 / 176 | 31.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +27.3% | -31.5% | 2026-11-20 | 1.35 | 986 | 48% | +15.2% | -0.8% | 13% | 1% | 130 / 176 | 31.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +27.2% | -33.6% | 2026-11-20 | 1.33 | 986 | 48% | +15.1% | -1.0% | 13% | 1% | 131 / 177 | 31.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +26.9% | -30.9% | 2026-11-20 | 1.34 | 961 | 48% | +15.2% | -0.8% | 13% | 1% | 132 / 177 | 31.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +27.0% | -30.4% | 2026-11-20 | 1.34 | 961 | 48% | +15.2% | -0.8% | 13% | 1% | 131 / 177 | 31.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +26.2% | -30.5% | 2026-11-20 | 1.31 | 856 | 48% | +14.4% | -0.4% | 12% | 1% | 132 / 179 | 28.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +26.9% | -29.7% | 2026-11-20 | 1.34 | 979 | 49% | +14.2% | -0.4% | 12% | 1% | 122 / 169 | 30.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +26.7% | -31.1% | 2026-11-20 | 1.34 | 994 | 47% | +14.1% | -1.0% | 13% | 1% | 125 / 172 | 31.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +26.8% | -31.9% | 2026-11-20 | 1.33 | 994 | 47% | +14.1% | -1.0% | 13% | 1% | 126 / 172 | 31.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +26.9% | -29.1% | 2026-11-20 | 1.35 | 979 | 49% | +14.2% | -0.4% | 12% | 1% | 121 / 168 | 30.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +26.3% | -28.5% | 2026-11-20 | 1.34 | 987 | 48% | +13.0% | -0.6% | 12% | 1% | 117 / 164 | 29.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +26.6% | -29.3% | 2026-11-20 | 1.33 | 860 | 47% | +14.9% | -1.4% | 13% | 1% | 127 / 175 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +24.6% | -28.7% | 2026-11-20 | 1.28 | 797 | 46% | +14.3% | -1.8% | 11% | 1% | 126 / 175 | 25.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +26.1% | -28.3% | 2026-11-20 | 1.34 | 875 | 47% | +13.8% | -1.2% | 12% | 1% | 119 / 168 | 26.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +27.2% | -33.9% | 2026-11-20 | 1.33 | 985 | 48% | +15.2% | -0.9% | 13% | 1% | 132 / 177 | 31.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +26.4% | -30.0% | 2026-11-20 | 1.32 | 1000 | 48% | +13.7% | -0.7% | 13% | 1% | 122 / 169 | 30.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +26.2% | -29.6% | 2026-11-20 | 1.31 | 856 | 48% | +14.3% | -0.4% | 12% | 1% | 132 / 179 | 28.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +25.9% | -29.0% | 2026-11-20 | 1.32 | 871 | 47% | +13.7% | -1.4% | 13% | 1% | 121 / 171 | 27.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +26.5% | -29.8% | 2026-11-20 | 1.32 | 904 | 47% | +14.9% | -1.4% | 13% | 1% | 126 / 175 | 29.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +26.8% | -30.8% | 2026-11-20 | 1.33 | 930 | 47% | +15.0% | -1.2% | 13% | 1% | 128 / 176 | 29.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +27.3% | -30.3% | 2026-11-20 | 1.35 | 950 | 48% | +15.1% | -1.0% | 13% | 1% | 128 / 176 | 30.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +26.9% | -31.8% | 2026-11-20 | 1.33 | 961 | 47% | +15.0% | -1.0% | 13% | 1% | 132 / 178 | 31.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +27.5% | -31.4% | 2026-11-20 | 1.35 | 972 | 48% | +15.2% | -1.0% | 13% | 1% | 132 / 177 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +27.5% | -32.4% | 2026-11-20 | 1.35 | 977 | 48% | +15.3% | -0.9% | 13% | 1% | 131 / 177 | 31.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +24.8% | -27.8% | 2026-11-20 | 1.27 | 747 | 48% | +13.9% | -1.0% | 12% | 1% | 133 / 180 | 24.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +25.1% | -29.3% | 2026-11-20 | 1.27 | 792 | 48% | +13.7% | -0.8% | 12% | 1% | 133 / 179 | 26.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +26.7% | -31.8% | 2026-11-20 | 1.32 | 966 | 47% | +15.0% | -1.1% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +26.7% | -32.6% | 2026-11-20 | 1.32 | 965 | 47% | +14.9% | -1.0% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +26.7% | -32.6% | 2026-11-20 | 1.32 | 965 | 47% | +14.9% | -1.0% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +27.4% | -32.6% | 2026-11-20 | 1.33 | 956 | 48% | +15.8% | -0.8% | 13% | 1% | 134 / 180 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +27.0% | -32.0% | 2026-11-20 | 1.33 | 963 | 47% | +15.1% | -1.0% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +26.9% | -31.6% | 2026-11-20 | 1.33 | 965 | 47% | +15.1% | -1.0% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +26.9% | -30.9% | 2026-11-20 | 1.33 | 965 | 47% | +15.0% | -1.0% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +26.9% | -31.8% | 2026-11-20 | 1.33 | 968 | 47% | +15.0% | -1.2% | 13% | 1% | 131 / 177 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +26.2% | -30.6% | 2026-11-20 | 1.32 | 984 | 48% | +13.7% | -0.8% | 12% | 1% | 122 / 170 | 30.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.1% | -28.7% | 2026-11-20 | 1.32 | 995 | 47% | +13.7% | -1.0% | 13% | 1% | 123 / 169 | 30.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.8% | -30.1% | 2026-11-20 | 1.33 | 973 | 47% | +14.7% | -1.0% | 13% | 1% | 128 / 175 | 31.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.3% | -31.8% | 2026-11-20 | 1.34 | 967 | 48% | +15.3% | -0.9% | 13% | 1% | 132 / 178 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +27.3% | -33.0% | 2026-11-20 | 1.33 | 962 | 48% | +15.3% | -1.0% | 13% | 1% | 132 / 179 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +25.9% | -29.2% | 2026-11-20 | 1.30 | 989 | 47% | +13.8% | -1.2% | 12% | 1% | 126 / 171 | 30.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +26.5% | -28.8% | 2026-11-20 | 1.32 | 989 | 48% | +13.3% | -0.6% | 12% | 1% | 119 / 168 | 30.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -31.8% | 2026-11-20 | 1.33 | 968 | 47% | +15.0% | -1.2% | 13% | 1% | 131 / 177 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +27.0% | -30.9% | 2026-11-20 | 1.33 | 967 | 47% | +15.0% | -1.2% | 13% | 1% | 131 / 177 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.8% | -31.8% | 2026-11-20 | 1.32 | 998 | 47% | +15.2% | -1.2% | 13% | 1% | 130 / 178 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.7% | -31.8% | 2026-11-20 | 1.32 | 1009 | 47% | +14.9% | -1.3% | 13% | 1% | 130 / 177 | 32.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +26.8% | -31.8% | 2026-11-20 | 1.32 | 1023 | 47% | +15.0% | -1.4% | 13% | 1% | 128 / 176 | 32.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -30.9% | 2026-11-20 | 1.33 | 997 | 47% | +15.2% | -1.2% | 13% | 1% | 130 / 178 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +26.6% | -32.6% | 2026-11-20 | 1.31 | 996 | 47% | +15.1% | -1.1% | 13% | 1% | 132 / 178 | 32.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -31.8% | 2026-11-20 | 1.33 | 976 | 47% | +14.8% | -1.3% | 13% | 1% | 130 / 177 | 31.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +26.9% | -31.8% | 2026-11-20 | 1.33 | 1008 | 47% | +15.1% | -1.2% | 13% | 1% | 128 / 177 | 32.7 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.4% | -31.1% | 2026-11-20 | 1.34 | 1036 | 47% | +15.2% | -1.4% | 13% | 1% | 128 / 175 | 33.3 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +27.4% | -31.1% | 2026-11-20 | 1.35 | 1012 | 48% | +15.3% | -1.0% | 14% | 1% | 128 / 177 | 32.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +27.7% | -31.4% | 2026-11-20 | 1.35 | 1011 | 48% | +15.4% | -1.0% | 14% | 1% | 128 / 177 | 32.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +27.1% | -31.6% | 2026-11-20 | 1.33 | 1007 | 47% | +15.2% | -1.2% | 14% | 1% | 129 / 177 | 32.7 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +27.4% | -33.0% | 2026-11-20 | 1.33 | 957 | 48% | +15.9% | -0.9% | 13% | 1% | 134 / 180 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +27.9% | -33.9% | 2026-11-20 | 1.34 | 1002 | 48% | +16.7% | -1.0% | 13% | 1% | 133 / 180 | 33.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +27.4% | -31.7% | 2026-11-20 | 1.34 | 955 | 48% | +15.9% | -0.8% | 13% | 1% | 133 / 180 | 31.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +27.2% | -32.2% | 2026-11-20 | 1.34 | 954 | 48% | +15.4% | -0.8% | 13% | 1% | 134 / 180 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +27.3% | -32.6% | 2026-11-20 | 1.33 | 960 | 48% | +15.3% | -0.9% | 13% | 1% | 133 / 179 | 31.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +27.8% | -32.5% | 2026-11-20 | 1.35 | 997 | 48% | +16.5% | -0.8% | 13% | 1% | 133 / 180 | 32.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +27.5% | -33.6% | 2026-11-20 | 1.33 | 1000 | 48% | +16.0% | -0.9% | 13% | 1% | 133 / 180 | 33.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +27.5% | -33.9% | 2026-11-20 | 1.33 | 1000 | 48% | +16.0% | -0.9% | 13% | 1% | 133 / 180 | 33.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +27.8% | -33.6% | 2026-11-20 | 1.34 | 1002 | 48% | +16.6% | -1.0% | 13% | 1% | 133 / 180 | 33.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +27.7% | -33.1% | 2026-11-20 | 1.35 | 997 | 48% | +16.0% | -0.8% | 14% | 1% | 133 / 180 | 32.9 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +27.4% | -31.1% | 2026-11-20 | 1.35 | 1012 | 48% | +15.3% | -1.0% | 14% | 1% | 128 / 177 | 32.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +19.3% | -26.8% | 2026-11-19 | 1.12 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +21.5% | -27.4% | 2026-11-20 | 1.19 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.7% | -26.9% | 2022-08-26 | 1.13 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.2% | -22.6% | 2019-01-14 | 1.19 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.8% | -31.6% | 2023-10-27 | 1.32 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +26.0% | -29.3% | 2026-11-20 | 1.25 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +26.0% | -29.3% | 2026-11-20 | 1.26 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +24.3% | -29.3% | 2026-11-20 | 1.25 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +25.1% | -29.3% | 2026-11-20 | 1.27 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.1% | -29.3% | 2026-11-20 | 1.36 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +26.0% | -29.3% | 2026-11-20 | 1.29 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.9% | -29.3% | 2026-11-20 | 1.37 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.4% | -29.3% | 2026-11-20 | 1.39 | 930 | 47% | +13.3% | -1.3% | 12% | 1% | 119 / 166 | 27.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +24.7% | -29.3% | 2026-11-20 | 1.24 | 952 | 48% | +12.7% | -0.8% | 11% | 1% | 110 / 156 | 26.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.6% | -30.0% | 2020-04-03 | 1.31 | 952 | 48% | +12.7% | -0.8% | 11% | 1% | 110 / 156 | 26.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +28.2% | -30.9% | 2020-04-03 | 1.31 | 952 | 48% | +12.7% | -0.8% | 11% | 1% | 110 / 156 | 26.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +28.8% | -30.8% | 2020-04-03 | 1.33 | 952 | 48% | +12.7% | -0.8% | 11% | 1% | 110 / 156 | 26.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +25.0% | -29.3% | 2026-11-20 | 1.24 | 822 | 47% | +13.3% | -1.1% | 12% | 1% | 136 / 182 | 26.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +31.2% | -29.3% | 2026-11-20 | 1.37 | 822 | 47% | +13.3% | -1.1% | 12% | 1% | 136 / 182 | 26.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +31.0% | -29.3% | 2026-11-20 | 1.39 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.6% | -31.6% | 2023-10-27 | 1.18 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +26.4% | -33.0% | 2023-10-27 | 1.23 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.3% | -29.8% | 2023-03-13 | 1.23 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +24.6% | -31.6% | 2023-10-27 | 1.18 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +26.2% | -31.6% | 2023-10-27 | 1.23 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.7% | -30.7% | 2023-10-27 | 1.20 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +30.9% | -30.7% | 2023-10-27 | 1.34 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.8% | -32.1% | 2023-10-27 | 1.39 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.9% | -29.3% | 2026-11-20 | 1.38 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +30.9% | -30.7% | 2023-10-27 | 1.34 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.6% | -30.7% | 2023-10-27 | 1.39 | 801 | 48% | +13.5% | -0.8% | 12% | 1% | 132 / 178 | 26.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +24.6% | -33.3% | 2026-11-20 | 1.21 | 934 | 48% | +13.4% | -0.9% | 12% | 2% | 134 / 179 | 30.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.0% | -30.6% | 2026-11-20 | 1.23 | 934 | 48% | +13.4% | -0.9% | 12% | 2% | 134 / 179 | 30.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -28.0% | 2023-03-13 | 1.20 | 951 | 47% | +12.0% | -1.5% | 11% | 1% | 123 / 168 | 29.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +25.5% | -35.7% | 2022-06-14 | 1.18 | 934 | 48% | +13.4% | -0.9% | 12% | 2% | 134 / 179 | 30.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.4% | -30.6% | 2026-11-20 | 1.37 | 934 | 48% | +13.4% | -0.9% | 12% | 2% | 134 / 179 | 30.6 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.1% | -32.0% | 2026-11-20 | 1.15 | 741 | 45% | +11.6% | -2.4% | 10% | 1% | 126 / 166 | 22.6 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -28.9% | 2026-11-20 | 1.17 | 741 | 45% | +11.6% | -2.4% | 10% | 1% | 126 / 166 | 22.6 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -29.5% | 2019-01-14 | 1.17 | 700 | 47% | +11.4% | -1.5% | 11% | 1% | 124 / 165 | 21.1 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.6% | -27.7% | 2023-03-13 | 1.24 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.8% | -26.8% | 2023-03-13 | 1.25 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -28.8% | 2023-03-13 | 1.20 | 855 | 49% | +14.2% | -0.3% | 12% | 1% | 148 / 187 | 29.2 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.6% | -27.3% | 2018-12-24 | 1.21 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -29.4% | 2019-02-13 | 1.07 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -28.3% | 2018-12-24 | 1.21 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.4% | -33.9% | 2020-03-18 | 1.20 | 833 | 50% | +16.2% | +0.0% | 12% | 2% | 153 / 202 | 30.8 | 50 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +21.5% | +13.4% |
| 2013 | +45.1% | +29.6% |
| 2014 | +17.0% | +11.4% |
| 2015 | +20.2% | -0.7% |
| 2016 | +7.4% | +9.5% |
| 2017 | +63.1% | +19.4% |
| 2018 | +9.0% | -6.2% |
| 2019 | +44.7% | +28.9% |
| 2020 | +76.9% | +16.3% |
| 2021 | +38.1% | +26.9% |
| 2022 | -16.0% | -19.4% |
| 2023 | +25.8% | +24.2% |
| 2024 | +37.5% | +23.3% |
| 2025 | +13.6% | +16.4% |
| 2026 | +0.3% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +14.2% | +13.4% |
| 2013 | +45.5% | +29.6% |
| 2014 | +18.0% | +11.4% |
| 2015 | +17.3% | -0.7% |
| 2016 | +5.7% | +9.5% |
| 2017 | +54.4% | +19.4% |
| 2018 | +5.1% | -6.2% |
| 2019 | +55.3% | +28.9% |
| 2020 | +75.0% | +16.3% |
| 2021 | +33.3% | +26.9% |
| 2022 | -16.1% | -19.4% |
| 2023 | +25.0% | +24.2% |
| 2024 | +41.6% | +23.3% |
| 2025 | +16.1% | +16.4% |
| 2026 | +13.0% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +21.1% | +13.4% |
| 2013 | +45.5% | +29.6% |
| 2014 | +21.9% | +11.4% |
| 2015 | +21.4% | -0.7% |
| 2016 | +5.6% | +9.5% |
| 2017 | +64.6% | +19.4% |
| 2018 | +8.4% | -6.2% |
| 2019 | +44.4% | +28.9% |
| 2020 | +81.0% | +16.3% |
| 2021 | +39.5% | +26.9% |
| 2022 | -16.3% | -19.4% |
| 2023 | +24.7% | +24.2% |
| 2024 | +40.5% | +23.3% |
| 2025 | +13.7% | +16.4% |
| 2026 | +0.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +60.8% | +103.1% | +23.1% | +51.9% |  | +59.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +60.8% | +102.1% | +24.2% | +49.9% |  | +59.3% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +58.8% | +112.5% | +25.9% | +42.8% |  | +60.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +59.2% | +110.3% | +26.4% | +40.4% |  | +59.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +53.6% | +112.0% | +25.7% | +37.9% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +53.8% | +107.2% | +26.8% | +35.3% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +60.8% | +107.7% | +24.9% | +35.6% |  | +57.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +59.0% | +107.4% | +24.7% | +35.3% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +61.2% | +95.3% | +24.9% | +42.5% |  | +56.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +56.4% | +103.2% | +26.5% | +43.4% |  | +57.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +58.2% | +106.0% | +24.2% | +39.7% |  | +57.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +56.6% | +106.0% | +23.8% | +36.9% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +57.2% | +106.7% | +29.1% | +37.1% |  | +57.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.3% | +78.6% | +22.6% | +23.5% |  | +40.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.3% | +53.4% | +18.5% | +12.4% |  | +26.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +39.9% | +87.6% | +27.5% | +26.9% |  | +45.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +61.9% | +127.9% | +38.0% | +42.6% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +26.4% | +61.8% | +21.2% | +16.9% |  | +31.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +32.5% | +78.6% | +30.6% | +15.0% |  | +39.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +26.4% | +57.9% | +22.0% | +16.9% |  | +30.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +34.5% | +80.3% | +18.2% | +15.3% |  | +37.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +94.4% | +182.4% | +24.2% | +63.1% |  | +91.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +66.4% | +113.5% | +21.2% | +47.8% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +67.5% | +113.1% | +27.2% | +39.7% |  | +61.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +57.7% | +83.6% | +26.8% | +37.0% |  | +51.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +57.6% | +93.0% | +26.8% | +43.1% |  | +55.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +87.4% | +120.9% | +26.8% | +62.5% |  | +74.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +57.4% | +102.3% | +26.8% | +49.8% |  | +59.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +87.1% | +131.1% | +26.8% | +69.9% |  | +78.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +93.7% | +131.9% | +26.8% | +71.8% |  | +81.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +58.2% | +99.3% | +26.8% | +35.0% |  | +54.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +86.3% | +119.9% | +26.8% | +48.3% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +85.2% | +131.2% | +26.8% | +50.8% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +93.1% | +130.4% | +26.8% | +56.8% |  | +76.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +53.8% | +107.2% | +30.3% | +35.3% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +94.4% | +182.4% | +30.3% | +63.1% |  | +92.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +94.4% | +182.4% | +26.8% | +63.1% |  | +91.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +53.8% | +107.2% | +24.2% | +35.3% |  | +55.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +53.8% | +107.2% | +53.7% | +35.3% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +53.8% | +107.2% | +20.3% | +35.3% |  | +54.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +53.8% | +107.2% | +24.2% | +35.3% |  | +55.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +53.8% | +107.2% | +50.7% | +35.3% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +53.8% | +107.2% | +25.3% | +35.3% |  | +55.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +94.4% | +182.4% | +25.3% | +63.1% |  | +91.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +94.4% | +182.4% | +55.1% | +63.1% |  | +98.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +94.4% | +182.4% | +24.9% | +63.1% |  | +91.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +94.4% | +182.4% | +25.3% | +63.1% |  | +91.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +94.4% | +182.4% | +52.1% | +63.1% |  | +98.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +53.6% | +115.9% | +24.5% | +45.2% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +52.5% | +111.1% | +26.1% | +41.4% |  | +57.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +60.5% | +134.8% | +36.8% | +49.5% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +90.1% | +188.9% | +45.3% | +71.2% |  | +98.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.9% | +104.6% | +23.1% | +46.1% |  | +56.7% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.8% | +102.2% | +23.9% | +43.1% |  | +55.2% |
| G15.Q75.G67 | month-end | drift | storm | +64.8% | +116.3% | +24.9% | +41.0% |  | +61.8% |
| G15.Q75.G67 | month-end | monthly EW | storm | +63.8% | +110.4% | +25.8% | +37.0% |  | +59.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +42.0% | +81.2% | +21.8% | +24.7% |  | +42.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +22.7% | +55.7% | +17.7% | +13.1% |  | +27.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +45.5% | +93.2% | +29.6% | +28.1% |  | +49.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +71.6% | +138.0% | +38.3% | +44.6% |  | +73.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -26.0% | -21.1% | -21.1% | -21.9% | -18.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.9% | -21.2% | -21.0% | -22.1% | -18.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.3% | -22.3% | -22.3% | -23.2% | -25.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.9% | -22.4% | -23.3% | -24.5% | -24.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.9% | -21.4% | -24.0% | -24.2% | -27.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -27.7% | -21.4% | -23.3% | -23.7% | -24.0% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -25.1% | -21.1% | -23.1% | -24.2% | -24.0% |
| G15.Q75.G67 | storm + trend half | -26.1% | -16.7% | -22.3% | -21.0% | -20.1% |
| G15.Q75.G67 | storm + trend out | -27.7% | -12.0% | -22.3% | -18.0% | -18.0% |
| G15.Q75.G67 | trend half | -27.8% | -22.4% | -29.6% | -21.6% | -20.1% |
| G15.Q75.G67 | none | -28.5% | -32.2% | -37.4% | -25.1% | -22.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.6% | -13.3% | -21.3% | -17.7% | -15.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.9% | -15.8% | -22.3% | -20.0% | -20.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.6% | -13.3% | -26.9% | -17.7% | -15.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.0% | -18.9% | -17.8% | -20.0% | -11.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 1x all | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x all | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.1% | -21.0% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all | -25.1% | -21.4% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in V windows | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.1% | -21.3% | -22.3% | -24.1% | -22.3% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 31%, median share of time held 40%, median round trips 6, median re-buy price vs the previous exit +22.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 38% | +4705% | +416% | 42% | -30% | +2% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 36% | +3634% | +138% | 24% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 4 | 33% | +2997% | +168% | 29% | -63% | -13% | +215% | +28% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 38% | +2351% | +51% | 13% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 14% | +2059% | -11% | -4% | -73% | -34% | +35% | +2332% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 9 | 34% | +1982% | +52% | 14% | -59% | -18% | +45% | +21% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 9% | +1825% | -15% | -5% | -61% | -9% | -0% | +60% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 38% | +845% | +157% | 42% | -35% | +8% | +138% | +268% |
| LRCX | 2014-10-20 → 2023-10-25 | 9.0 | 4 | 16% | +836% | +16% | 7% | -56% | -8% | +22% | +133% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 35%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +19.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 64% | +4705% | +762% | 56% | -30% | -19% | +227% | +14% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 37% | +3634% | +153% | 26% | -66% | -15% | +120% | +36% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 7 | 51% | +2997% | +238% | 35% | -63% | -13% | +215% | +30% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 30% | +2059% | +52% | 14% | -73% | -34% | +71% | +409% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 10 | 36% | +1982% | +64% | 16% | -59% | -18% | +45% | +15% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 9% | +1825% | -15% | -5% | -61% | -9% | -0% | +60% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 34% | +1577% | +90% | 23% | -56% | -13% | +116% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| ASM.AS | 2019-06-03 → 2024-08-08 | 5.2 | 5 | 69% | +1022% | +363% | 63% | -57% | +13% | +102% | +15% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +177% | 43% | -60% | -8% | +59% | +31% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 40%, median share of time held 54%, median round trips 4, median re-buy price vs the previous exit +38.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 62% | +4069% | +1309% | 71% | -52% | -27% | +574% | +81% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 69% | +3634% | +255% | 35% | -66% | -8% | +319% | +226% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 2 | 46% | +3565% | +431% | 46% | -30% | -8% | +478% | +590% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 4 | 64% | +3341% | +2982% | 97% | -76% | -8% | +780% | +15% |
| TDG | 2012-01-12 → 2025-12-31 | 14.0 | 3 | 60% | +3060% | +364% | 44% | -63% | +7% | +251% | +161% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 8 | 59% | +3002% | +45% | 11% | -60% | -44% | +167% | +49% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +297% | 41% | -54% | +22% | +226% | +653% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 53% | +2405% | +94% | 21% | -54% | -10% | +116% | +262% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 64% | +2351% | +457% | 54% | -69% | -23% | +489% | +13% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 3 | 33% | +1906% | +156% | 31% | -38% | -5% | +119% | +316% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 56% | +1819% | +230% | 40% | -77% | -15% | +134% | +19% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 7 | 36% | +1779% | +70% | 18% | -58% | -13% | +71% | +54% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 3 | 39% | +1622% | +142% | 31% | -64% | -10% | +74% | +172% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 76% | +1497% | +658% | 73% | -51% | -14% | +574% | +11% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-12-31 | 9.1 | 5 | 57% | +1221% | +203% | 43% | -34% | -10% | +165% | +25% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-10-06 | 12.3 | 4 | 37% | +1048% | +123% | 33% | -57% | -11% | +80% | +26% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 4 | 35% | +1005% | +51% | 17% | -56% | -17% | +131% | +121% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| 9435.T | 2012-02-10 → 2020-06-30 | 8.4 | 2 | 15% | +962% | +62% | 20% | -42% | -8% | +75% | +557% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 5 | 27% | +946% | -2% | -1% | -50% | -21% | +29% | +85% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 73% | +931% | +224% | 50% | -68% | -28% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 54; median capture 37%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +29.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 61% | +4069% | +1105% | 67% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 65% | +3634% | +275% | 36% | -66% | -8% | +277% | +217% |
| CSU.TO | 2012-01-24 → 2025-09-30 | 13.7 | 2 | 46% | +3565% | +431% | 46% | -30% | -8% | +478% | +590% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-12-31 | 14.0 | 3 | 41% | +3060% | +193% | 31% | -63% | -11% | +251% | +386% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +297% | 41% | -54% | +22% | +226% | +653% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 61% | +2351% | +368% | 48% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 8 | 56% | +2082% | +2% | 1% | -60% | -44% | +167% | +49% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 3 | 33% | +1906% | +156% | 31% | -38% | -5% | +119% | +316% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 49% | +1819% | +129% | 28% | -77% | -20% | +134% | +19% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 8 | 34% | +1779% | +38% | 11% | -58% | -13% | +28% | +25% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 7 | 26% | +1625% | +88% | 22% | -64% | -10% | +55% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 72% | +1497% | +518% | 66% | -51% | -29% | +574% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 61% | +1443% | +280% | 49% | -48% | -23% | +130% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-12-31 | 9.1 | 5 | 57% | +1221% | +203% | 43% | -34% | -10% | +165% | +25% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 34% | +1112% | +135% | 34% | -57% | -11% | +90% | +26% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 3 | 20% | +1005% | +96% | 28% | -56% | -17% | +183% | +219% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 8 | 64% | +986% | +270% | 55% | -51% | -14% | +196% | +10% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| DIM.PA | 2015-02-18 → 2022-05-31 | 7.3 | 4 | 38% | +923% | +21% | 8% | -54% | -26% | +76% | +9% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 4 | 88% | +892% | +433% | 73% | -44% | -11% | +466% | +26% |
| 0700.HK | 2012-08-22 → 2021-09-30 | 9.1 | 7 | 74% | +861% | +186% | 46% | -47% | -8% | +56% | +20% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 35%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +25.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 39% | +4705% | +499% | 46% | -30% | +2% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +132% | 23% | -66% | -17% | +148% | +98% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 4 | 33% | +2997% | +168% | 29% | -63% | -13% | +215% | +28% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 37% | +2783% | +20% | 5% | -59% | -22% | +45% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 41% | +2351% | +98% | 21% | -69% | -27% | +74% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 20% | +2059% | -35% | -14% | -73% | -34% | +35% | +1099% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 3 | 53% | +1997% | +413% | 54% | -53% | -9% | +145% | +125% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 31% | +1971% | +9% | 3% | -61% | -9% | +18% | +519% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 4 | 28% | +1906% | +104% | 24% | -38% | -7% | +136% | +27% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +91% | 22% | -77% | -20% | +74% | +20% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 6 | 20% | +1779% | +31% | 9% | -58% | -13% | +24% | +71% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 54% | +1578% | +173% | 36% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 59% | +1456% | +283% | 49% | -48% | -23% | +130% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 56% | +1303% | +502% | 68% | -58% | -16% | +140% | +17% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 24% | +1185% | +213% | 45% | -75% | -4% | +158% | +125% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +146% | 35% | -34% | -13% | +142% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 52% | +986% | +22% | 8% | -51% | -29% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 6 | 67% | +892% | +132% | 37% | -44% | -11% | +155% | +33% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 35%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +25.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 39% | +4705% | +499% | 46% | -30% | +2% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 46% | +3634% | +146% | 25% | -66% | -16% | +148% | +92% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 4 | 33% | +2997% | +168% | 29% | -63% | -13% | +215% | +28% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 37% | +2783% | +20% | 5% | -59% | -22% | +45% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 41% | +2351% | +98% | 21% | -69% | -27% | +74% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 4 | 28% | +1906% | +104% | 24% | -38% | -7% | +136% | +27% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +91% | 22% | -77% | -20% | +74% | +20% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 6 | 20% | +1779% | +31% | 9% | -58% | -13% | +24% | +71% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 28% | +1738% | -3% | -1% | -61% | -9% | +5% | +519% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 6 | 50% | +1638% | +881% | 80% | -85% | -23% | +661% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 54% | +1578% | +173% | 36% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 59% | +1456% | +283% | 49% | -48% | -23% | +130% | +25% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +146% | 35% | -34% | -13% | +142% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 52% | +986% | +22% | 8% | -51% | -29% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 6 | 59% | +892% | +80% | 26% | -44% | -11% | +98% | +33% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 36%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +27.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 38% | +4705% | +416% | 42% | -30% | +2% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 36% | +3999% | +3% | 1% | -59% | -27% | +45% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +134% | 23% | -66% | -15% | +176% | +48% |
| 6920.T | 2017-07-12 → 2026-08-20 | 9.1 | 5 | 46% | +3341% | +1371% | 76% | -76% | -8% | +339% | +14% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| TDG | 2012-01-12 → 2025-08-21 | 13.6 | 4 | 33% | +2997% | +168% | 29% | -63% | -13% | +215% | +28% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +51% | 13% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 28% | +1738% | -3% | -1% | -61% | -9% | +5% | +519% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 53% | +1578% | +171% | 35% | -51% | -14% | +104% | +19% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 6 | 50% | +1551% | +707% | 74% | -85% | -23% | +436% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 56% | +1456% | +121% | 29% | -48% | -23% | +54% | +28% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 6 | 72% | +1381% | +225% | 44% | -62% | -45% | +317% | +27% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 25% | +1303% | +119% | 30% | -64% | -10% | +101% | +67% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 46% | +1303% | +381% | 59% | -58% | -16% | +113% | +27% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 4% | +1005% | -31% | -15% | -56% | -17% | -16% | +1497% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +25% | 9% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +267% | 56% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 6 | 56% | +892% | +168% | 43% | -44% | -11% | +195% | +26% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 25, 2013: 50, 2014: 55, 2015: 63, 2016: 59, 2017: 54, 2018: 62, 2019: 60, 2020: 59, 2021: 79, 2022: 76, 2023: 48, 2024: 66, 2025: 74, 2026: 65. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-04-30 | 78 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-30 | 2023-02-28 | 76 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2023 |
| NOW | 2014-12-31 | 2025-07-31 | 72 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| TDG | 2012-11-30 | 2025-10-31 | 72 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-08-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| NEM.DE | 2015-05-31 | 2020-11-30 | 66 | 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2015-01-30 | 2026-12-31 | 65 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 64 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| MELI | 2017-07-31 | 2025-06-30 | 64 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2015-10-30 | 2025-02-28 | 63 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| FTNT | 2012-11-30 | 2023-05-31 | 62 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| PANW | 2015-05-31 | 2025-06-30 | 62 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-11-30 | 59 | 2012, 2013, 2016, 2017, 2018, 2019, 2021 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 58 | 2014, 2015, 2016, 2017, 2018, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 58 | 2017, 2018, 2019, 2020, 2021, 2024 |
| 7453.T | 2014-12-31 | 2026-12-31 | 58 | 2014, 2015, 2016, 2017, 2024, 2025, 2026 |
| ADBE | 2016-12-30 | 2021-08-31 | 57 | 2016, 2017, 2018, 2019, 2020, 2021 |
| WTC.AX | 2018-07-31 | 2025-03-31 | 57 | 2018, 2019, 2020, 2022, 2023, 2024, 2025 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| NVMI.TA | 2017-11-30 | 2026-12-31 | 55 | 2017, 2018, 2021, 2022, 2025, 2026 |
| URI | 2012-12-31 | 2025-05-30 | 53 | 2012, 2013, 2014, 2015, 2023, 2024, 2025 |
| REGN | 2012-11-30 | 2024-01-31 | 52 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| 6920.T | 2017-05-31 | 2022-11-30 | 52 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FIX | 2019-03-31 | 2026-12-31 | 51 | 2019, 2023, 2024, 2025, 2026 |
| DOL.TO | 2013-03-31 | 2026-03-31 | 49 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-06-29 | 2022-06-30 | 49 | 2018, 2019, 2020, 2021, 2022 |
| ALL.AX | 2015-12-31 | 2025-11-30 | 47 | 2015, 2016, 2017, 2018, 2019, 2025 |
| TSLA | 2013-11-29 | 2022-11-30 | 47 | 2013, 2014, 2015, 2020, 2021, 2022 |
| HEI | 2014-06-30 | 2023-09-29 | 46 | 2014, 2017, 2018, 2019, 2020, 2023 |
| FTAI | 2018-02-28 | 2026-12-31 | 45 | 2018, 2023, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-09-30 | 45 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| NIBE-B.ST | 2014-11-30 | 2022-10-31 | 41 | 2014, 2015, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 17, 2013: 31, 2014: 36, 2015: 45, 2016: 43, 2017: 37, 2018: 44, 2019: 38, 2020: 43, 2021: 59, 2022: 55, 2023: 20, 2024: 39, 2025: 50, 2026: 48. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2015-01-30 | 2026-05-31 | 74 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-11-29 | 72 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CSU.TO | 2012-11-30 | 2025-08-31 | 67 | 2012, 2013, 2014, 2015, 2016, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2015-06-30 | 2023-02-28 | 63 | 2015, 2016, 2017, 2018, 2021, 2022, 2023 |
| NOW | 2015-07-31 | 2025-07-31 | 62 | 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NVDA | 2017-07-31 | 2026-04-30 | 61 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2012-11-30 | 2021-11-30 | 59 | 2012, 2013, 2016, 2017, 2018, 2019, 2021 |
| ANET | 2017-08-31 | 2026-12-31 | 59 | 2017, 2018, 2019, 2024, 2025, 2026 |
| LOTB.BR | 2016-03-31 | 2025-02-28 | 58 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| FTNT | 2015-08-31 | 2023-05-31 | 57 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2025-06-30 | 56 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 53 | 2012, 2013, 2015, 2016, 2020, 2025 |
| FIX | 2019-03-31 | 2026-12-31 | 51 | 2019, 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-11-30 | 47 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 45 | 2015, 2016, 2017, 2018, 2021 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| PME.AX | 2021-02-28 | 2026-03-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-05-31 | 42 | 2012, 2013, 2014, 2015, 2016 |
| PANW | 2015-11-30 | 2025-06-30 | 39 | 2015, 2016, 2019, 2022, 2023, 2024, 2025 |
| PGHN.SW | 2016-04-29 | 2022-03-31 | 37 | 2016, 2017, 2018, 2021, 2022 |
| PWR | 2024-01-31 | 2026-12-31 | 36 | 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| WTC.AX | 2022-04-29 | 2025-03-31 | 36 | 2022, 2023, 2024, 2025 |
| 6920.T | 2019-08-30 | 2022-07-31 | 36 | 2019, 2020, 2021, 2022 |
| NEM.DE | 2015-10-30 | 2020-10-30 | 34 | 2015, 2016, 2017, 2018, 2020 |
| GMAB.CO | 2015-02-27 | 2021-09-30 | 33 | 2015, 2016, 2017, 2020, 2021 |
| PLTR | 2024-05-31 | 2026-12-31 | 32 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| DOL.TO | 2013-03-31 | 2024-01-31 | 31 | 2013, 2014, 2016, 2017, 2023, 2024 |
| INCY | 2014-03-31 | 2016-08-31 | 30 | 2014, 2015, 2016 |
| ALL.AX | 2017-05-31 | 2025-10-31 | 29 | 2017, 2018, 2019, 2025 |
| XYZ | 2018-10-31 | 2022-03-31 | 29 | 2018, 2019, 2021, 2022 |
| HEI | 2014-06-30 | 2020-05-31 | 29 | 2014, 2017, 2018, 2019, 2020 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 24, 2014: 22, 2015: 19, 2016: 21, 2017: 21, 2018: 24, 2019: 14, 2020: 15, 2021: 17, 2022: 23, 2023: 19, 2024: 21, 2025: 20, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 46 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-06-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2013-12-31 | 2019-04-30 | 34 | 2013, 2014, 2015, 2016, 2018, 2019 |
| NVDA | 2017-07-31 | 2025-07-31 | 33 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-05-31 | 32 | 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2016-04-29 | 30 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-05-31 | 2026-08-31 | 26 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 22 | 2014, 2015, 2016 |
| AVGO | 2015-06-30 | 2017-06-30 | 20 | 2015, 2016, 2017 |
| MELI | 2017-07-31 | 2020-12-31 | 20 | 2017, 2018, 2019, 2020 |
| NEM.DE | 2015-10-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| WTC.AX | 2022-07-31 | 2024-02-29 | 19 | 2022, 2023, 2024 |
| LOTB.BR | 2016-04-29 | 2024-01-31 | 19 | 2016, 2017, 2022, 2023, 2024 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| REGN | 2012-12-31 | 2014-10-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-02-28 | 17 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| AMZN | 2016-05-31 | 2018-10-31 | 16 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |
| ULTA | 2012-11-30 | 2017-02-28 | 14 | 2012, 2016, 2017 |
| PGHN.SW | 2016-04-29 | 2017-07-31 | 14 | 2016, 2017 |
| PME.AX | 2022-03-31 | 2025-09-30 | 14 | 2022, 2024, 2025 |
| NOW | 2018-05-31 | 2020-04-30 | 14 | 2018, 2019, 2020 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| GMAB.CO | 2015-02-27 | 2017-05-31 | 13 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2024-09-30 | 13 | 2015, 2024 |
| SPOT | 2024-06-30 | 2025-06-30 | 13 | 2024, 2025 |
| CVNA | 2020-08-31 | 2021-11-30 | 13 | 2020, 2021 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 24, 2014: 22, 2015: 19, 2016: 21, 2017: 21, 2018: 24, 2019: 14, 2020: 15, 2021: 17, 2022: 23, 2023: 19, 2024: 21, 2025: 20, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 46 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2022-06-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2013-12-31 | 2019-04-30 | 34 | 2013, 2014, 2015, 2016, 2018, 2019 |
| NVDA | 2017-07-31 | 2025-07-31 | 33 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-05-31 | 32 | 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-07-30 | 32 | 2018, 2019, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2016-04-29 | 30 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-05-31 | 2026-08-31 | 26 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 25 | 2015, 2018, 2019, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2026-12-31 | 23 | 2017, 2018, 2024, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 22 | 2014, 2015, 2016 |
| AVGO | 2015-06-30 | 2017-06-30 | 20 | 2015, 2016, 2017 |
| MELI | 2017-07-31 | 2020-12-31 | 20 | 2017, 2018, 2019, 2020 |
| NEM.DE | 2015-10-30 | 2017-06-30 | 19 | 2015, 2016, 2017 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| WTC.AX | 2022-07-31 | 2024-02-29 | 19 | 2022, 2023, 2024 |
| LOTB.BR | 2016-04-29 | 2024-01-31 | 19 | 2016, 2017, 2022, 2023, 2024 |
| ILMN | 2014-02-28 | 2015-07-31 | 18 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| FTAI | 2023-12-31 | 2025-04-30 | 17 | 2023, 2024, 2025 |
| REGN | 2012-12-31 | 2014-10-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-02-28 | 17 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-05-31 | 17 | 2018, 2019, 2020 |
| AMZN | 2016-05-31 | 2018-10-31 | 16 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2022-11-30 | 15 | 2015, 2019, 2022 |
| ULTA | 2012-11-30 | 2017-02-28 | 14 | 2012, 2016, 2017 |
| PGHN.SW | 2016-04-29 | 2017-07-31 | 14 | 2016, 2017 |
| PME.AX | 2022-03-31 | 2025-09-30 | 14 | 2022, 2024, 2025 |
| NOW | 2018-05-31 | 2020-04-30 | 14 | 2018, 2019, 2020 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| GMAB.CO | 2015-02-27 | 2017-05-31 | 13 | 2015, 2016, 2017 |
| SMCI | 2015-01-30 | 2024-09-30 | 13 | 2015, 2024 |
| SPOT | 2024-06-30 | 2025-06-30 | 13 | 2024, 2025 |
| CVNA | 2020-08-31 | 2021-11-30 | 13 | 2020, 2021 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 25, 2014: 17, 2015: 21, 2016: 21, 2017: 27, 2018: 22, 2019: 18, 2020: 19, 2021: 20, 2022: 26, 2023: 27, 2024: 22, 2025: 21, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-08-31 | 2021-07-30 | 42 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-30 | 2025-07-31 | 42 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| DXCM | 2014-01-31 | 2020-10-30 | 37 | 2014, 2015, 2016, 2019, 2020 |
| 6920.T | 2017-05-31 | 2022-03-31 | 35 | 2017, 2018, 2019, 2020, 2021, 2022 |
| GMAB.CO | 2013-11-29 | 2017-05-31 | 34 | 2013, 2014, 2015, 2016, 2017 |
| TSLA | 2013-11-29 | 2022-06-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 30 | 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 30 | 2017, 2018, 2022, 2023, 2024, 2026 |
| AXON | 2013-09-30 | 2025-04-30 | 29 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-01-31 | 28 | 2013, 2014, 2015, 2016, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| NEM.DE | 2015-09-30 | 2019-03-31 | 23 | 2015, 2016, 2017, 2018, 2019 |
| PNDORA.CO | 2013-11-29 | 2016-08-31 | 22 | 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-08-31 | 22 | 2016, 2017, 2018 |
| WTC.AX | 2018-07-31 | 2023-03-31 | 22 | 2018, 2019, 2022, 2023 |
| TEAM | 2018-07-31 | 2020-02-28 | 20 | 2018, 2019, 2020 |
| PANW | 2015-05-31 | 2023-06-30 | 20 | 2015, 2016, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| FTAI | 2023-10-31 | 2025-04-30 | 19 | 2023, 2024, 2025 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| AVGO | 2015-01-30 | 2024-12-31 | 19 | 2015, 2016, 2017, 2024 |
| APP | 2024-11-29 | 2026-05-31 | 18 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-02-28 | 17 | 2012, 2016, 2017, 2022, 2023 |
| GILD | 2013-01-31 | 2014-10-31 | 17 | 2013, 2014 |
| MELI | 2017-07-31 | 2020-11-30 | 16 | 2017, 2018, 2019, 2020 |
| ALL.AX | 2016-06-30 | 2017-10-31 | 16 | 2016, 2017 |
| 8136.T | 2023-02-28 | 2025-08-31 | 15 | 2023, 2024, 2025 |
| ILMN | 2014-02-28 | 2015-06-30 | 15 | 2014, 2015 |
| XYZ | 2018-10-31 | 2021-10-31 | 15 | 2018, 2019, 2021 |
| TWLO | 2019-03-31 | 2021-07-30 | 15 | 2019, 2020, 2021 |
| SE | 2020-12-31 | 2025-09-30 | 15 | 2020, 2021, 2025 |
| INCY | 2014-04-30 | 2015-12-31 | 15 | 2014, 2015 |
| VRT | 2024-04-30 | 2026-06-30 | 14 | 2024, 2025, 2026 |
| OKTA | 2019-07-31 | 2020-10-30 | 14 | 2019, 2020 |
| ZS | 2020-06-30 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-03-31 | 13 | 2017, 2018, 2019, 2020 |
| REGN | 2012-11-30 | 2013-11-29 | 13 | 2012, 2013 |
| FTNT | 2019-01-31 | 2022-10-31 | 13 | 2019, 2022 |
| CSU.TO | 2012-11-30 | 2016-02-29 | 13 | 2012, 2013, 2014, 2015, 2016 |
| RHM.DE | 2025-02-28 | 2026-02-27 | 12 | 2025, 2026 |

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
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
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
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-08-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2019-12-31 | +354% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2012-04-30 | 2024-12-31 | +267% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2011-12-30 | 2011-12-30 | +1923% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 1073; with income statements: 1066; with ≥ 40 quarters (10y): 934; median first quarter: 2001-09-30; median earnings rows: 75
- Tickers with usable quarters: 1066; median quarters per ticker: 77; earliest usable quarter overall: 1985-02-28

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
