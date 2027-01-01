# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 20:03 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1746 tickers with prices · 636 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6643 | +0.5% | +2.0% | +4.3% | +9.2% | 53% | +22.5% | +1.4% |
| 2 | 6844 | +0.3% | +0.8% | +1.7% | +4.0% | 52% | +17.3% | -3.8% |
| 3 | 6952 | +0.3% | +0.8% | +1.7% | +4.1% | 52% | +17.5% | -3.6% |
| 4 | 6988 | +0.4% | +1.2% | +2.3% | +5.1% | 54% | +18.4% | -2.7% |
| 5 | 6948 | +0.6% | +1.5% | +2.8% | +6.2% | 55% | +19.6% | -1.5% |
| 6 | 6897 | +0.6% | +1.9% | +3.9% | +8.2% | 56% | +21.5% | +0.4% |
| 7 | 6865 | +0.6% | +2.0% | +4.2% | +9.4% | 58% | +22.8% | +1.6% |
| 8 | 6872 | +0.8% | +2.4% | +4.7% | +8.7% | 55% | +22.0% | +1.0% |
| 9 | 6767 | +0.7% | +1.8% | +4.6% | +10.1% | 57% | +23.5% | +2.4% |
| 10 | 6592 | +1.0% | +3.2% | +6.4% | +12.9% | 58% | +26.1% | +5.2% |

Top decile minus bottom decile, 12M excess return: **+3.7 pp**; rank correlation of decile vs 12M excess: **0.72**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 63262 | 14.5% | 3.4% | 4.1% |
| Score decile 10 | 6089 | 21.8% | 5.5% | 6.8% |
| Score decile 1 | 6164 | 15.9% | 4.9% | 5.2% |
| Score top quintile ∩ buy state | 5051 | 19.8% | 5.1% | 5.8% |
| Score top decile ∩ buy state | 2620 | 20.5% | 5.5% | 6.9% |
| Financials lane top decile ∩ buy state | 407 | 12.0% | 1.0% | 3.2% |
| Current gates proxy | 8164 | 18.1% | 5.3% | 8.3% |
| Inflection (buy state + accelerating growth) | 9114 | 17.0% | 4.5% | 4.6% |
| Score top quintile ∩ buy state OR Inflection | 11211 | 16.9% | 4.3% | 4.6% |
| Buy state, any score (all tickers) | 68038 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.2% / 63% (n=3208)
- 2020–22: +1.9% / 46% (n=1365)
- 2023–26: +17.8% / 56% (n=1516)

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
| Exit | 3324 | +1.0% | +2.9% | +13.0% | 59% |
| Caution | 2108 | +0.8% | +2.7% | +11.7% | 58% |
| Breakout | 656 | +0.7% | +0.9% | +10.5% | 54% |
| Confirmed trend | 4654 | +0.8% | +2.7% | +11.9% | 57% |
| Base | 2626 | +0.7% | +1.9% | +8.7% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +20.7% | +27.9% | 0.80 | -27.5% | 52% | 3 |
| Financials lane: top quintile ∩ Buy state | +16.5% | +18.6% | 0.92 | -35.3% | 63% | 5 |
| Score top decile | +25.7% | +19.7% | 1.27 | -32.7% | 68% | 36 |
| Score top quintile ∩ Buy state | +24.1% | +19.7% | 1.20 | -30.2% | 65% | 30 |
| Score top decile ∩ Buy state | +25.0% | +20.7% | 1.19 | -27.2% | 67% | 15 |
| Score top decile ∩ Confirmed trend | +26.4% | +21.7% | 1.20 | -27.0% | 68% | 13 |
| Buy state only (all tickers) | +17.8% | +13.9% | 1.25 | -23.1% | 69% | 407 |
| Inflection (buy state + accelerating growth) | +23.2% | +17.2% | 1.31 | -26.4% | 62% | 54 |
| Score top quintile ∩ Buy state OR Inflection | +22.5% | +16.8% | 1.30 | -25.1% | 62% | 66 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.1% | +19.1% | 1.40 | -21.2% | 67% | 51 |
| 12-1 momentum top decile (all) | +26.5% | +18.4% | 1.38 | -23.7% | 71% | 158 |
| Scored universe (equal weight) | +20.3% | +15.3% | 1.29 | -25.0% | 68% | 377 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -26.3% | 67% | 1580 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.1% | +20.6% | 1.16 | -26.4% | 63% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.0% | +21.5% | 1.15 | -29.7% | 64% | 13 |
| Score top decile + NDX storm-warning regime | +24.9% | +18.5% | 1.30 | -21.7% | 64% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.9% | +16.6% | 1.33 | -20.6% | 60% | 54 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.7% | +13.9% | 1.37 | -18.2% | 65% | 377 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.6% | +20.6% | 1.18 | -23.5% | 63% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.5% | +21.5% | 1.17 | -27.0% | 65% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.5% | +18.5% | 1.33 | -19.2% | 64% | 36 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.9% | +16.8% | 1.32 | -21.2% | 60% | 54 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.8% | +14.2% | 1.35 | -22.8% | 66% | 377 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2484** across 1186 tickers (595 episodes in names with fundamentals). Median gain 180%, median length 498 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2484 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 595 | 93% | **76%** | 44% | 44% |
| Score top quintile | with fundamentals | 595 | 53% | **43%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 595 | 46% | **32%** | 19% | 36% |
| Current gates proxy | with fundamentals | 595 | 49% | **33%** | 24% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 595 | 81% | **58%** | 31% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 595 | 84% | **62%** | 34% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2432): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 32 | 28% | 59% | 59% | 84% |
| 2013 | 14 | 64% | 86% | 86% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 33 | 55% | 85% | 91% | 91% |
| 2017 | 23 | 57% | 74% | 87% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 31 | 58% | 81% | 90% | 94% |
| 2020 | 196 | 15% | 48% | 50% | 70% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 63 | 43% | 56% | 59% | 65% |
| 2023 | 45 | 36% | 76% | 76% | 82% |
| 2024 | 41 | 49% | 51% | 63% | 76% |
| 2025 | 72 | 19% | 54% | 57% | 81% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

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
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | – |  | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2024-10-31 | 13% | 2023-01-31 | 51% | yes | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2014-02-28 | 36% | 2013-02-28 | 51% | yes | -19% |
| 000660.KS | 2024-11-25 | 2026-06-22 | +1430% | 2025-06-30 | 56% | 2025-12-31 | 22% | yes | -37% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.1% | -43.7% | 2026-11-23 | 1.12 | 1001 | 38% | +8.1% | -2.6% | 7% | 0% | 57 / 98 | 17.9 | 30 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.4% | -42.6% | 2026-11-23 | 1.11 | 1001 | 38% | +8.1% | -2.6% | 7% | 0% | 57 / 98 | 17.9 | 30 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -37.8% | 2026-12-16 | 1.13 | 883 | 41% | +8.8% | -1.9% | 7% | 0% | 76 / 106 | 17.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.7% | -36.8% | 2026-11-20 | 1.20 | 592 | 45% | +13.3% | -1.9% | 12% | 1% | 106 / 149 | 16.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -34.3% | 2026-11-20 | 1.20 | 592 | 45% | +13.3% | -1.9% | 12% | 1% | 106 / 149 | 16.1 | 30 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.1% | 2025-04-07 | 1.13 | 535 | 46% | +11.4% | -1.6% | 11% | 0% | 105 / 149 | 14.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.5% | -34.2% | 2026-11-20 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.7% | -32.2% | 2026-11-20 | 1.19 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -28.6% | 2025-04-08 | 1.09 | 456 | 48% | +13.3% | -0.7% | 12% | 0% | 122 / 171 | 14.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.8% | -28.0% | 2025-04-07 | 1.22 | 588 | 49% | +15.7% | -0.7% | 13% | 2% | 134 / 181 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.3% | -28.0% | 2026-11-20 | 1.21 | 596 | 49% | +15.8% | -0.3% | 13% | 2% | 134 / 182 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.2% | -31.5% | 2026-11-20 | 1.09 | 478 | 52% | +27.9% | +1.5% | 16% | 4% | 206 / 332 | 29.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +26.0% | -30.7% | 2023-05-02 | 1.12 | 451 | 51% | +23.2% | +0.9% | 16% | 4% | 174 / 292 | 24.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.7% | -34.7% | 2026-11-20 | 1.13 | 470 | 52% | +20.7% | +1.3% | 15% | 3% | 154 / 221 | 19.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +28.2% | -33.3% | 2026-11-20 | 1.17 | 475 | 51% | +20.6% | +1.3% | 15% | 3% | 150 / 214 | 18.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.8% | -33.9% | 2026-11-20 | 1.15 | 507 | 50% | +19.0% | -0.2% | 14% | 3% | 149 / 206 | 19.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.2% | -29.6% | 2026-11-20 | 1.15 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -30.9% | 2019-10-02 | 1.03 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.9% | -29.6% | 2026-11-20 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.9% | -34.7% | 2020-03-20 | 1.20 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.3% | -40.2% | 2026-11-20 | 1.04 | 498 | 52% | +10.7% | +1.3% | 9% | 2% | 97 / 150 | 13.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +27.3% | -29.5% | 2026-11-20 | 1.17 | 491 | 50% | +13.5% | -0.2% | 13% | 2% | 119 / 169 | 15.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +28.4% | -32.5% | 2026-11-20 | 1.17 | 411 | 46% | +15.0% | -1.7% | 12% | 2% | 114 / 168 | 12.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.4% | -29.0% | 2026-03-30 | 1.17 | 461 | 50% | +15.8% | +0.0% | 13% | 2% | 132 / 181 | 15.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.9% | -29.3% | 2026-11-20 | 1.22 | 427 | 50% | +16.8% | -0.1% | 12% | 1% | 132 / 182 | 14.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +28.3% | -28.0% | 2025-04-07 | 1.19 | 382 | 49% | +17.1% | -0.2% | 13% | 2% | 132 / 181 | 12.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +28.9% | -31.8% | 2026-11-25 | 1.20 | 372 | 51% | +17.9% | +0.6% | 13% | 1% | 138 / 184 | 12.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +25.8% | -29.2% | 2023-05-03 | 1.12 | 435 | 50% | +16.7% | +0.1% | 12% | 2% | 132 / 183 | 14.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +29.9% | -35.5% | 2026-11-20 | 1.22 | 531 | 50% | +17.2% | +0.1% | 13% | 2% | 134 / 184 | 17.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +31.0% | -35.5% | 2026-11-20 | 1.27 | 648 | 50% | +18.5% | -0.2% | 14% | 2% | 134 / 181 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +30.2% | -34.1% | 2026-11-20 | 1.26 | 632 | 50% | +18.1% | -0.3% | 13% | 1% | 132 / 180 | 20.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +28.2% | -31.2% | 2026-11-20 | 1.18 | 473 | 51% | +16.4% | +0.2% | 13% | 2% | 128 / 179 | 15.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +28.0% | -30.9% | 2026-11-20 | 1.18 | 481 | 50% | +16.5% | -0.2% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +28.8% | -30.4% | 2026-11-20 | 1.20 | 481 | 50% | +16.9% | -0.1% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +28.4% | -28.4% | 2025-04-07 | 1.19 | 483 | 50% | +16.6% | +0.0% | 13% | 2% | 129 / 179 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +28.8% | -29.7% | 2026-11-20 | 1.20 | 481 | 50% | +16.8% | -0.1% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +28.8% | -30.9% | 2026-11-20 | 1.20 | 481 | 49% | +16.7% | -0.2% | 13% | 2% | 129 / 180 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +28.8% | -32.2% | 2026-11-20 | 1.19 | 481 | 49% | +16.7% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +28.7% | -29.5% | 2026-11-20 | 1.20 | 481 | 50% | +16.6% | -0.1% | 13% | 2% | 129 / 180 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +27.9% | -28.4% | 2025-04-07 | 1.18 | 483 | 50% | +16.5% | -0.1% | 13% | 2% | 128 / 178 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +27.9% | -30.3% | 2026-11-20 | 1.18 | 488 | 50% | +14.1% | -0.2% | 13% | 2% | 121 / 172 | 15.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +28.0% | -28.1% | 2026-11-20 | 1.19 | 488 | 49% | +14.1% | -0.2% | 13% | 2% | 121 / 171 | 15.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +30.6% | -32.9% | 2026-11-20 | 1.27 | 652 | 50% | +17.6% | -0.2% | 14% | 2% | 128 / 178 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +30.7% | -32.5% | 2026-11-20 | 1.28 | 652 | 50% | +17.6% | -0.2% | 14% | 2% | 128 / 177 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +30.5% | -34.5% | 2026-11-20 | 1.27 | 652 | 50% | +17.4% | -0.2% | 14% | 2% | 128 / 178 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +29.9% | -31.2% | 2026-11-20 | 1.26 | 635 | 50% | +17.2% | -0.2% | 14% | 1% | 128 / 177 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +30.0% | -30.9% | 2026-11-20 | 1.27 | 635 | 50% | +17.3% | -0.2% | 14% | 1% | 128 / 177 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +29.9% | -32.1% | 2026-11-20 | 1.24 | 533 | 50% | +17.5% | +0.2% | 13% | 2% | 132 / 182 | 17.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +30.4% | -30.8% | 2026-11-20 | 1.28 | 649 | 51% | +16.6% | +0.3% | 13% | 1% | 119 / 168 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +30.4% | -31.8% | 2026-11-20 | 1.28 | 659 | 49% | +15.7% | -0.3% | 14% | 1% | 121 / 171 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +30.0% | -32.6% | 2026-11-20 | 1.26 | 659 | 50% | +15.5% | -0.2% | 14% | 1% | 123 / 171 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +30.5% | -30.5% | 2026-11-20 | 1.28 | 649 | 51% | +16.6% | +0.3% | 13% | 1% | 119 / 168 | 19.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +30.1% | -29.8% | 2026-11-20 | 1.28 | 656 | 50% | +14.7% | +0.2% | 13% | 1% | 112 / 162 | 19.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +31.0% | -30.9% | 2026-11-20 | 1.30 | 571 | 49% | +17.8% | -0.7% | 14% | 2% | 128 / 177 | 18.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +28.7% | -30.6% | 2026-11-20 | 1.23 | 527 | 48% | +16.5% | -0.8% | 13% | 1% | 125 / 175 | 16.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +30.8% | -29.1% | 2026-11-20 | 1.31 | 583 | 50% | +16.8% | -0.2% | 13% | 1% | 117 / 167 | 17.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +30.6% | -34.3% | 2026-11-20 | 1.27 | 652 | 50% | +17.6% | -0.2% | 14% | 2% | 129 / 178 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +28.9% | -32.0% | 2026-11-20 | 1.24 | 663 | 50% | +15.6% | -0.2% | 13% | 1% | 120 / 168 | 20.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +29.9% | -30.6% | 2026-11-20 | 1.24 | 533 | 50% | +17.4% | +0.2% | 13% | 2% | 131 / 182 | 17.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +30.6% | -30.5% | 2026-11-20 | 1.29 | 582 | 49% | +15.8% | -0.5% | 14% | 1% | 120 / 171 | 18.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +30.4% | -32.0% | 2026-11-20 | 1.28 | 604 | 49% | +17.5% | -0.7% | 14% | 1% | 126 / 176 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +30.5% | -31.8% | 2026-11-20 | 1.27 | 621 | 49% | +17.6% | -0.4% | 14% | 2% | 128 / 178 | 20.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +30.8% | -32.4% | 2026-11-20 | 1.28 | 632 | 50% | +17.7% | -0.2% | 14% | 2% | 128 / 178 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +30.0% | -33.2% | 2026-11-25 | 1.27 | 609 | 50% | +17.8% | +0.1% | 14% | 2% | 132 / 180 | 20.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +30.6% | -32.2% | 2026-11-20 | 1.28 | 626 | 50% | +17.6% | -0.2% | 14% | 2% | 129 / 180 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +30.6% | -34.0% | 2026-11-20 | 1.28 | 635 | 50% | +17.5% | -0.1% | 14% | 2% | 128 / 178 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +29.1% | -30.5% | 2026-11-20 | 1.22 | 450 | 50% | +17.2% | -0.2% | 13% | 2% | 134 / 184 | 15.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +28.5% | -33.8% | 2026-11-20 | 1.18 | 468 | 49% | +16.2% | -0.2% | 13% | 2% | 128 / 180 | 15.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +31.1% | -31.4% | 2026-11-20 | 1.29 | 623 | 51% | +18.2% | +0.3% | 14% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +30.8% | -32.7% | 2026-11-20 | 1.28 | 621 | 51% | +17.9% | +0.5% | 14% | 2% | 132 / 181 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +30.8% | -32.7% | 2026-11-20 | 1.28 | 621 | 51% | +17.9% | +0.5% | 14% | 2% | 132 / 181 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +31.2% | -34.5% | 2026-11-20 | 1.28 | 616 | 51% | +19.3% | +0.4% | 14% | 2% | 137 / 183 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +31.1% | -32.2% | 2026-11-20 | 1.29 | 622 | 51% | +18.0% | +0.4% | 15% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +31.3% | -31.4% | 2026-11-20 | 1.30 | 622 | 51% | +18.3% | +0.4% | 15% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +31.1% | -31.1% | 2026-11-20 | 1.30 | 622 | 51% | +18.2% | +0.4% | 14% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +31.1% | -32.7% | 2026-11-20 | 1.29 | 625 | 50% | +18.1% | +0.2% | 15% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +29.5% | -31.6% | 2026-11-20 | 1.26 | 638 | 51% | +16.3% | +0.6% | 13% | 1% | 123 / 171 | 20.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.2% | -31.1% | 2026-11-20 | 1.25 | 646 | 50% | +16.1% | -0.2% | 14% | 1% | 124 / 170 | 20.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.0% | -32.0% | 2026-11-20 | 1.27 | 632 | 50% | +17.2% | +0.2% | 14% | 2% | 128 / 176 | 20.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +31.0% | -32.6% | 2026-11-20 | 1.29 | 626 | 51% | +18.0% | +0.4% | 14% | 2% | 132 / 179 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.8% | -35.2% | 2026-11-20 | 1.27 | 622 | 50% | +18.1% | +0.3% | 14% | 2% | 134 / 181 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.3% | -31.0% | 2026-11-20 | 1.25 | 643 | 50% | +16.3% | -0.2% | 13% | 1% | 128 / 172 | 20.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.1% | -31.5% | 2026-11-20 | 1.24 | 644 | 51% | +15.5% | +0.4% | 12% | 1% | 119 / 167 | 19.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.1% | -32.7% | 2026-11-20 | 1.29 | 625 | 50% | +18.1% | +0.2% | 15% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +31.1% | -32.3% | 2026-11-20 | 1.29 | 624 | 50% | +18.1% | +0.3% | 14% | 2% | 132 / 180 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -32.7% | 2026-11-20 | 1.28 | 648 | 50% | +18.4% | +0.3% | 15% | 2% | 132 / 181 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +30.6% | -32.7% | 2026-11-20 | 1.28 | 652 | 51% | +18.2% | +0.5% | 15% | 2% | 134 / 181 | 21.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +30.7% | -32.7% | 2026-11-20 | 1.28 | 665 | 50% | +18.2% | +0.0% | 15% | 2% | 132 / 179 | 21.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -32.3% | 2026-11-20 | 1.28 | 647 | 51% | +18.4% | +0.3% | 15% | 2% | 132 / 182 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -32.8% | 2026-11-20 | 1.27 | 643 | 51% | +18.5% | +0.3% | 15% | 2% | 134 / 183 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +31.0% | -32.7% | 2026-11-20 | 1.29 | 636 | 50% | +17.7% | -0.2% | 14% | 2% | 130 / 178 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +30.3% | -32.8% | 2026-11-20 | 1.27 | 659 | 50% | +18.1% | +0.1% | 15% | 2% | 132 / 181 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -32.8% | 2026-11-20 | 1.27 | 680 | 50% | +17.9% | -0.2% | 15% | 2% | 129 / 178 | 22.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +30.4% | -32.8% | 2026-11-20 | 1.27 | 662 | 50% | +18.1% | +0.2% | 15% | 2% | 132 / 181 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +31.1% | -33.6% | 2026-11-20 | 1.29 | 664 | 50% | +18.3% | +0.2% | 15% | 2% | 130 / 180 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +30.8% | -32.7% | 2026-11-20 | 1.29 | 661 | 50% | +18.2% | +0.0% | 15% | 2% | 132 / 181 | 21.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +30.9% | -34.4% | 2026-11-20 | 1.28 | 618 | 51% | +18.8% | +0.4% | 14% | 2% | 137 / 183 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +31.1% | -35.3% | 2026-11-20 | 1.27 | 657 | 50% | +20.0% | +0.0% | 14% | 2% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +30.8% | -33.2% | 2026-11-20 | 1.28 | 617 | 51% | +18.9% | +0.7% | 14% | 2% | 135 / 182 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +30.7% | -35.1% | 2026-11-20 | 1.28 | 617 | 51% | +18.9% | +0.7% | 14% | 2% | 135 / 182 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +30.9% | -34.0% | 2026-11-20 | 1.28 | 620 | 51% | +18.1% | +0.4% | 14% | 2% | 135 / 182 | 20.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +30.7% | -34.1% | 2026-11-20 | 1.27 | 654 | 50% | +19.5% | +0.1% | 15% | 2% | 134 / 183 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +30.4% | -34.5% | 2026-11-20 | 1.26 | 656 | 50% | +18.8% | -0.1% | 14% | 2% | 137 / 184 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +30.4% | -34.7% | 2026-11-20 | 1.26 | 656 | 50% | +18.8% | -0.1% | 14% | 2% | 137 / 184 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +31.1% | -34.8% | 2026-11-20 | 1.27 | 657 | 50% | +19.8% | +0.0% | 14% | 2% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +31.3% | -35.4% | 2026-11-20 | 1.29 | 653 | 50% | +19.9% | +0.2% | 15% | 2% | 137 / 184 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +30.4% | -32.8% | 2026-11-20 | 1.27 | 662 | 50% | +18.1% | +0.2% | 15% | 2% | 132 / 181 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape + cap max(4, 25%) | monthly EW | storm | +31.4% | -35.2% | 2026-11-20 | 1.28 | 657 | 50% | +20.9% | -0.1% | 14% | 2% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock re-entry + cap max(4, 25%) | monthly EW | storm | +31.4% | -35.2% | 2026-11-20 | 1.28 | 657 | 50% | +20.9% | -0.1% | 14% | 2% | 137 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm | +31.5% | -35.7% | 2026-11-20 | 1.28 | 658 | 50% | +20.9% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB (USD tape), shock re-entry + cap max(4, 25%) | monthly EW | storm | +31.3% | -36.1% | 2026-11-20 | 1.28 | 658 | 50% | +20.1% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L3 + cap max(4, 25%) | monthly EW | storm | +31.8% | -34.8% | 2026-11-20 | 1.31 | 640 | 51% | +19.1% | +0.6% | 14% | 1% | 139 / 184 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L2 + cap max(4, 25%) | monthly EW | storm | +30.5% | -31.4% | 2026-11-20 | 1.29 | 639 | 51% | +17.7% | +0.6% | 14% | 1% | 132 / 181 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -20% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +29.9% | -33.9% | 2026-11-20 | 1.27 | 691 | 49% | +16.3% | -0.8% | 14% | 1% | 121 / 170 | 21.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -25% from the 250-day high + cap max(4, 25%) | monthly EW | storm | +30.3% | -37.2% | 2026-11-20 | 1.26 | 678 | 49% | +17.9% | -0.5% | 14% | 1% | 128 / 176 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3; lane: PCB local, shock re-entry + cap max(4, 25%) | monthly EW | storm | +30.4% | -36.4% | 2026-12-16 | 1.26 | 624 | 50% | +16.5% | -0.1% | 13% | 0% | 127 / 175 | 20.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 50% | monthly EW | storm | +29.8% | -34.2% | 2026-11-20 | 1.24 | 651 | 50% | +20.1% | -0.2% | 14% | 2% | 135 / 184 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% | monthly EW | storm | +29.3% | -35.6% | 2026-11-20 | 1.23 | 612 | 50% | +19.5% | +0.2% | 14% | 2% | 138 / 185 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% | monthly EW | storm | +29.1% | -33.1% | 2026-11-20 | 1.23 | 568 | 51% | +19.2% | +0.2% | 14% | 2% | 137 / 185 | 19.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 2x its share | monthly EW | storm | +31.5% | -35.7% | 2026-11-20 | 1.28 | 658 | 50% | +20.9% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 1.5x its share | monthly EW | storm | +31.4% | -35.7% | 2026-11-20 | 1.28 | 658 | 50% | +20.9% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim cyclicals at 2x their share | monthly EW | storm | +31.5% | -35.7% | 2026-11-20 | 1.28 | 658 | 50% | +20.9% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% + trim any name at 2x its share | monthly EW | storm | +29.3% | -35.6% | 2026-11-20 | 1.23 | 612 | 50% | +19.5% | +0.2% | 14% | 2% | 138 / 185 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) | monthly EW | storm | +29.1% | -28.7% | 2026-11-20 | 1.20 | 473 | 50% | +17.0% | +0.0% | 13% | 2% | 134 / 183 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; trim any name at 2x its share (no lane) | monthly EW | storm | +28.7% | -32.2% | 2026-11-20 | 1.19 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit [attributed] | monthly EW | storm | +28.7% | -32.2% | 2026-11-20 | 1.19 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex cap 40% (no lane) [attributed] | monthly EW | storm | +29.1% | -28.7% | 2026-11-20 | 1.20 | 473 | 50% | +17.0% | +0.0% | 13% | 2% | 134 / 183 | 15.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries + cap max(4, 25%) [attributed] | monthly EW | storm | +31.5% | -35.7% | 2026-11-20 | 1.28 | 658 | 50% | +20.9% | -0.1% | 15% | 2% | 136 / 184 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 40% [attributed] | monthly EW | storm | +29.3% | -35.6% | 2026-11-20 | 1.23 | 612 | 50% | +19.5% | +0.2% | 14% | 2% | 138 / 185 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane PCB local + re-entries; complex cap 30% [attributed] | monthly EW | storm | +29.1% | -33.1% | 2026-11-20 | 1.23 | 568 | 51% | +19.2% | +0.2% | 14% | 2% | 137 / 185 | 19.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 10% under its high | monthly EW | storm | +32.4% | -35.6% | 2026-11-20 | 1.31 | 632 | 51% | +21.6% | +0.6% | 15% | 2% | 144 / 188 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 15% under its high | monthly EW | storm | +32.2% | -35.7% | 2026-11-20 | 1.30 | 640 | 51% | +21.3% | +0.4% | 15% | 2% | 141 / 187 | 21.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is 20% under its high | monthly EW | storm | +31.7% | -35.6% | 2026-11-20 | 1.29 | 649 | 50% | +21.1% | +0.2% | 15% | 2% | 138 / 185 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no lane entries while the complex is under its 150-day | monthly EW | storm | +32.4% | -35.6% | 2026-11-20 | 1.31 | 639 | 51% | +21.3% | +0.3% | 15% | 2% | 141 / 186 | 21.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm | +33.3% | -31.7% | 2026-11-20 | 1.35 | 622 | 52% | +21.9% | +1.3% | 15% | 1% | 146 / 189 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high | monthly EW | storm | +32.6% | -34.7% | 2026-11-20 | 1.32 | 635 | 51% | +21.5% | +0.7% | 15% | 2% | 141 / 187 | 21.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 20% under its high | monthly EW | storm | +31.8% | -35.6% | 2026-11-20 | 1.29 | 648 | 50% | +21.2% | +0.3% | 15% | 2% | 140 / 185 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 25% under its high | monthly EW | storm | +31.7% | -35.6% | 2026-11-20 | 1.29 | 652 | 50% | +21.2% | +0.3% | 15% | 2% | 138 / 185 | 22.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is under its 150-day | monthly EW | storm | +32.5% | -35.6% | 2026-11-20 | 1.32 | 638 | 51% | +21.3% | +0.4% | 15% | 2% | 141 / 186 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 15% under its high and under its 150-day | monthly EW | storm | +32.1% | -35.6% | 2026-11-20 | 1.30 | 644 | 50% | +21.1% | +0.2% | 15% | 2% | 140 / 186 | 21.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 126 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +32.2% | -31.7% | 2026-11-20 | 1.32 | 642 | 51% | +21.8% | +1.2% | 15% | 1% | 142 / 188 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries for 252 sessions after 2 PCB exits in 20 sessions | monthly EW | storm | +32.2% | -31.7% | 2026-11-20 | 1.32 | 642 | 51% | +21.8% | +1.2% | 15% | 1% | 142 / 188 | 22.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 15% under its high (no lane) | monthly EW | storm | +29.2% | -31.4% | 2026-11-20 | 1.21 | 475 | 50% | +16.9% | +0.0% | 13% | 2% | 132 / 183 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is under its 150-day (no lane) | monthly EW | storm | +28.8% | -32.2% | 2026-11-20 | 1.19 | 478 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 182 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 8% under its high | monthly EW | storm | +34.0% | -31.7% | 2026-11-20 | 1.37 | 618 | 51% | +22.0% | +1.3% | 15% | 1% | 146 / 188 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 12% under its high | monthly EW | storm | +33.2% | -31.7% | 2026-11-20 | 1.35 | 627 | 52% | +22.0% | +1.3% | 15% | 1% | 146 / 189 | 21.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 50% | monthly EW | storm | +32.5% | -32.7% | 2026-11-20 | 1.33 | 618 | 51% | +21.2% | +0.6% | 15% | 1% | 141 / 188 | 21.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 40% | monthly EW | storm | +31.3% | -31.9% | 2026-11-20 | 1.30 | 584 | 52% | +20.4% | +1.4% | 14% | 2% | 148 / 190 | 20.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 30% | monthly EW | storm | +30.7% | -31.5% | 2026-11-20 | 1.29 | 543 | 52% | +20.0% | +1.4% | 15% | 2% | 148 / 190 | 18.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + complex cap 25% | monthly EW | storm | +31.3% | -31.0% | 2023-05-04 | 1.30 | 516 | 52% | +20.5% | +1.2% | 15% | 2% | 148 / 190 | 18.0 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; PCB lock 126 + complex cap 40% | monthly EW | storm | +29.3% | -35.6% | 2026-11-20 | 1.23 | 612 | 50% | +19.5% | +0.2% | 14% | 2% | 138 / 185 | 20.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15% + complex cap 40% | monthly EW | storm | +30.2% | -35.7% | 2026-11-20 | 1.26 | 595 | 51% | +19.9% | +1.1% | 14% | 2% | 147 / 188 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10% + PCB lock 126 | monthly EW | storm | +33.3% | -31.7% | 2026-11-20 | 1.35 | 622 | 52% | +21.9% | +1.3% | 15% | 1% | 146 / 189 | 21.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10% + complex cap 40% (no lane) | monthly EW | storm | +29.4% | -29.2% | 2026-11-20 | 1.22 | 466 | 51% | +17.1% | +0.4% | 13% | 2% | 135 / 183 | 15.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no cyclical entries while the complex is 10% under its high (no lane) | monthly EW | storm | +29.5% | -29.3% | 2026-11-20 | 1.22 | 472 | 50% | +16.8% | +0.2% | 13% | 2% | 134 / 182 | 15.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day | monthly EW | storm | +33.6% | -33.2% | 2026-11-20 | 1.36 | 635 | 51% | +19.6% | +0.7% | 15% | 1% | 134 / 181 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +33.7% | -29.0% | 2026-11-20 | 1.37 | 667 | 51% | +16.6% | +0.2% | 13% | 1% | 118 / 162 | 19.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA | monthly EW | storm | +32.5% | -30.3% | 2026-11-20 | 1.34 | 673 | 51% | +15.7% | +0.2% | 12% | 1% | 112 / 159 | 19.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high | monthly EW | storm | +32.6% | -28.1% | 2025-04-07 | 1.35 | 642 | 51% | +17.2% | +0.5% | 14% | 1% | 128 / 174 | 20.4 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold | monthly EW | storm | +32.1% | -30.0% | 2026-11-20 | 1.33 | 673 | 51% | +15.4% | +0.3% | 12% | 1% | 112 / 158 | 19.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +33.9% | -31.3% | 2026-11-20 | 1.37 | 641 | 51% | +21.8% | +0.4% | 15% | 1% | 132 / 181 | 21.2 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 15%: no entries, all cyclicals sold | monthly EW | storm | +34.0% | -31.6% | 2026-11-20 | 1.38 | 643 | 51% | +21.9% | +0.3% | 15% | 1% | 131 / 180 | 21.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 12%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +33.7% | -29.4% | 2026-11-20 | 1.37 | 659 | 51% | +17.4% | +0.5% | 14% | 1% | 123 / 170 | 20.5 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 8%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +33.6% | -28.1% | 2025-04-07 | 1.38 | 679 | 51% | +15.7% | +0.3% | 11% | 1% | 112 / 154 | 19.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane) | monthly EW | storm | +28.9% | -29.7% | 2026-11-20 | 1.21 | 480 | 49% | +16.3% | -0.2% | 13% | 2% | 126 / 174 | 15.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.3% | -28.8% | 2026-11-05 | 1.06 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.6% | -30.6% | 2026-11-20 | 1.12 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.4% | -28.8% | 2026-11-05 | 1.06 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.0% | -25.2% | 2026-11-02 | 1.10 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.2% | -32.9% | 2023-05-02 | 1.27 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.1% | -32.2% | 2026-11-20 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.6% | -32.2% | 2026-11-20 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.1% | -32.2% | 2026-11-20 | 1.14 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.1% | -32.2% | 2026-11-20 | 1.16 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.9% | -34.6% | 2020-04-03 | 1.20 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.1% | -32.5% | 2020-04-03 | 1.18 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.9% | -36.0% | 2020-04-03 | 1.21 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +31.8% | -35.6% | 2020-04-03 | 1.21 | 549 | 49% | +15.2% | -0.4% | 13% | 2% | 123 / 169 | 16.7 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.5% | -32.2% | 2026-11-20 | 1.17 | 555 | 50% | +15.3% | +0.0% | 12% | 2% | 112 / 162 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +31.4% | -33.9% | 2020-04-03 | 1.22 | 555 | 50% | +15.3% | +0.0% | 12% | 2% | 112 / 162 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.0% | -35.3% | 2020-04-03 | 1.22 | 555 | 50% | +15.3% | +0.0% | 12% | 2% | 112 / 162 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.3% | -34.9% | 2020-04-03 | 1.23 | 555 | 50% | +15.3% | +0.0% | 12% | 2% | 112 / 162 | 16.3 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.6% | -32.2% | 2026-11-20 | 1.16 | 493 | 48% | +16.1% | -0.6% | 13% | 2% | 135 / 183 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.6% | -32.2% | 2026-11-20 | 1.29 | 493 | 48% | +16.1% | -0.6% | 13% | 2% | 135 / 183 | 16.1 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.8% | -32.2% | 2026-11-20 | 1.32 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.2% | -32.9% | 2023-05-02 | 1.13 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.0% | -32.9% | 2023-05-02 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.5% | -32.2% | 2026-11-20 | 1.17 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.2% | -32.9% | 2023-05-02 | 1.13 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.8% | -32.9% | 2023-05-02 | 1.18 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.8% | -32.2% | 2026-11-20 | 1.16 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -32.2% | 2026-11-20 | 1.30 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.7% | -32.2% | 2026-11-20 | 1.34 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.8% | -32.2% | 2026-11-20 | 1.32 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.9% | -32.2% | 2026-11-20 | 1.30 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.6% | -32.2% | 2026-11-20 | 1.33 | 480 | 50% | +16.6% | -0.2% | 13% | 2% | 132 / 181 | 15.9 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.6% | -36.8% | 2026-11-20 | 1.16 | 568 | 49% | +16.2% | -0.4% | 12% | 3% | 137 / 181 | 18.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -34.4% | 2026-11-20 | 1.16 | 568 | 49% | +16.2% | -0.4% | 12% | 3% | 137 / 181 | 18.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -32.2% | 2026-11-23 | 1.13 | 576 | 49% | +14.0% | -0.4% | 11% | 1% | 125 / 168 | 17.6 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +29.9% | -34.4% | 2026-11-20 | 1.15 | 568 | 49% | +16.2% | -0.4% | 12% | 3% | 137 / 181 | 18.8 | 30 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.1% | -34.4% | 2026-11-20 | 1.29 | 568 | 49% | +16.2% | -0.4% | 12% | 3% | 137 / 181 | 18.8 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.0% | -37.1% | 2026-11-23 | 1.10 | 469 | 46% | +13.5% | -1.7% | 11% | 1% | 121 / 164 | 14.0 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.8% | -33.9% | 2026-11-23 | 1.09 | 469 | 46% | +13.5% | -1.7% | 11% | 1% | 121 / 164 | 14.0 | 30 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -34.1% | 2026-12-21 | 1.10 | 446 | 49% | +13.0% | -0.2% | 11% | 0% | 120 / 162 | 13.2 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.8% | -31.6% | 2026-11-20 | 1.17 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.7% | -29.7% | 2026-11-20 | 1.17 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -29.1% | 2018-12-24 | 1.13 | 520 | 50% | +16.6% | +0.0% | 12% | 1% | 151 / 185 | 17.6 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.1% | -28.9% | 2018-12-24 | 1.12 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -34.7% | 2019-10-02 | 1.00 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -30.0% | 2018-12-24 | 1.13 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +29.5% | -34.1% | 2020-03-18 | 1.14 | 512 | 50% | +18.4% | +0.0% | 13% | 2% | 153 / 200 | 18.7 | 30 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +14.8% | +13.4% |
| 2013 | +56.9% | +29.6% |
| 2014 | +18.3% | +11.4% |
| 2015 | +22.7% | -0.7% |
| 2016 | +12.0% | +9.5% |
| 2017 | +62.0% | +19.4% |
| 2018 | +18.2% | -6.2% |
| 2019 | +39.5% | +28.9% |
| 2020 | +101.6% | +16.3% |
| 2021 | +35.4% | +26.9% |
| 2022 | -15.1% | -19.4% |
| 2023 | +35.7% | +24.2% |
| 2024 | +30.5% | +23.3% |
| 2025 | +22.3% | +16.4% |
| 2026 | +12.8% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +6.4% | +13.4% |
| 2013 | +54.2% | +29.6% |
| 2014 | +22.6% | +11.4% |
| 2015 | +18.4% | -0.7% |
| 2016 | +9.0% | +9.5% |
| 2017 | +53.6% | +19.4% |
| 2018 | +13.8% | -6.2% |
| 2019 | +42.3% | +28.9% |
| 2020 | +88.6% | +16.3% |
| 2021 | +28.8% | +26.9% |
| 2022 | -14.9% | -19.4% |
| 2023 | +42.3% | +24.2% |
| 2024 | +44.0% | +23.3% |
| 2025 | +26.8% | +16.4% |
| 2026 | +13.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +14.6% | +13.4% |
| 2013 | +57.4% | +29.6% |
| 2014 | +25.1% | +11.4% |
| 2015 | +23.7% | -0.7% |
| 2016 | +9.6% | +9.5% |
| 2017 | +64.3% | +19.4% |
| 2018 | +18.3% | -6.2% |
| 2019 | +38.3% | +28.9% |
| 2020 | +109.8% | +16.3% |
| 2021 | +36.3% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +34.3% | +24.2% |
| 2024 | +29.8% | +23.3% |
| 2025 | +22.4% | +16.4% |
| 2026 | +14.1% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +47.5% | +118.6% | +36.1% | +69.3% |  | +67.9% |
| G15.Q75.G67 | daily | monthly EW | storm | +49.5% | +116.0% | +38.3% | +65.9% |  | +67.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +48.4% | +134.2% | +36.6% | +60.0% |  | +69.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +49.8% | +128.5% | +37.0% | +56.3% |  | +67.9% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +49.3% | +138.0% | +35.4% | +58.4% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +50.5% | +129.6% | +36.9% | +54.6% |  | +67.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +62.3% | +131.6% | +34.5% | +47.9% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +60.4% | +127.4% | +34.5% | +47.6% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +59.0% | +111.9% | +36.0% | +41.5% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +54.8% | +126.0% | +37.9% | +47.6% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +59.4% | +131.3% | +37.9% | +49.1% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +60.7% | +123.9% | +37.3% | +49.1% |  | +67.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +52.6% | +120.6% | +33.9% | +49.2% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.2% | +95.0% | +31.9% | +38.2% |  | +49.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.7% | +64.7% | +26.8% | +22.8% |  | +32.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.4% | +104.2% | +30.0% | +42.8% |  | +53.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +59.9% | +151.0% | +42.1% | +64.5% |  | +79.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +21.2% | +72.0% | +29.9% | +28.2% |  | +37.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +28.4% | +92.3% | +38.2% | +24.9% |  | +46.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +21.2% | +64.9% | +27.8% | +28.2% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +20.0% | +94.2% | +27.2% | +18.5% |  | +40.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +86.3% | +221.1% | +44.5% | +97.8% |  | +112.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +60.8% | +135.9% | +29.1% | +74.8% |  | +75.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +62.5% | +136.0% | +33.9% | +57.1% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +46.1% | +101.7% | +36.9% | +49.3% |  | +58.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +48.8% | +116.8% | +36.9% | +54.0% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +62.9% | +134.9% | +36.9% | +79.7% |  | +78.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +51.8% | +132.4% | +36.9% | +58.5% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +66.0% | +151.2% | +36.9% | +84.7% |  | +84.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +66.8% | +141.9% | +36.9% | +87.7% |  | +83.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +67.4% | +115.6% | +36.9% | +43.6% |  | +65.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +93.3% | +133.6% | +36.9% | +59.8% |  | +80.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +97.3% | +147.2% | +36.9% | +59.1% |  | +85.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +97.2% | +142.6% | +36.9% | +67.6% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +50.5% | +129.6% | +34.2% | +54.6% |  | +67.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +86.3% | +221.1% | +34.2% | +97.8% |  | +109.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +86.3% | +221.1% | +36.9% | +97.8% |  | +110.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +50.5% | +129.6% | +44.5% | +54.6% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +50.5% | +129.6% | +77.4% | +54.6% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +50.5% | +129.6% | +33.6% | +54.6% |  | +67.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +50.5% | +129.6% | +44.5% | +54.6% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +50.5% | +129.6% | +73.9% | +54.6% |  | +77.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +50.5% | +129.6% | +54.5% | +54.6% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +86.3% | +221.1% | +54.5% | +97.8% |  | +114.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +86.3% | +221.1% | +89.6% | +97.8% |  | +123.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +86.3% | +221.1% | +37.7% | +97.8% |  | +110.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +86.3% | +221.1% | +54.5% | +97.8% |  | +114.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +86.3% | +221.1% | +85.9% | +97.8% |  | +122.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +42.2% | +136.9% | +37.5% | +75.4% |  | +73.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +43.1% | +130.6% | +39.7% | +69.9% |  | +70.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +52.0% | +153.0% | +44.7% | +80.8% |  | +82.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +74.5% | +221.0% | +69.0% | +118.3% |  | +120.7% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +43.2% | +121.0% | +33.6% | +81.1% |  | +69.7% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.0% | +116.9% | +34.6% | +73.3% |  | +67.2% |
| G15.Q75.G67 | month-end | drift | storm | +51.0% | +125.5% | +42.1% | +72.5% |  | +72.8% |
| G15.Q75.G67 | month-end | monthly EW | storm | +51.7% | +117.2% | +43.3% | +67.5% |  | +69.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +31.3% | +86.7% | +37.4% | +49.1% |  | +51.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +13.1% | +59.7% | +31.5% | +32.0% |  | +34.1% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +34.8% | +98.4% | +40.9% | +54.0% |  | +57.0% |
| G15.Q75.G67 | month-end | monthly EW | none | +59.6% | +144.3% | +51.0% | +78.3% |  | +83.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.0% | -23.9% | -23.0% | -26.5% | -24.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.4% | -23.9% | -23.0% | -26.5% | -24.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.9% | -24.6% | -25.9% | -27.9% | -31.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.2% | -25.0% | -27.0% | -27.7% | -30.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.9% | -24.9% | -25.7% | -26.7% | -33.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.4% | -24.9% | -24.5% | -25.8% | -29.7% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.3% | -24.6% | -24.5% | -27.6% | -29.7% |
| G15.Q75.G67 | storm + trend half | -26.3% | -20.7% | -22.8% | -24.8% | -25.9% |
| G15.Q75.G67 | storm + trend out | -28.4% | -16.5% | -22.8% | -22.5% | -25.5% |
| G15.Q75.G67 | trend half | -28.2% | -25.7% | -26.3% | -25.0% | -25.9% |
| G15.Q75.G67 | none | -28.8% | -34.7% | -32.2% | -27.7% | -28.5% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.3% | -16.3% | -21.7% | -21.2% | -21.4% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.1% | -18.6% | -22.8% | -23.9% | -26.9% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.3% | -16.3% | -25.8% | -21.2% | -21.4% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.5% | -20.7% | -18.3% | -22.7% | -14.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 1x all | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 2x all | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all | -24.8% | -25.4% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in V windows | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.8% | -25.0% | -22.8% | -27.2% | -28.5% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 34; median capture 36%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +24.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 35% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 31% | +1982% | +75% | 19% | -59% | -18% | +45% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 8 | 39% | +1291% | +122% | 30% | -85% | -23% | +137% | +24% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 39% | +1184% | +135% | 34% | -34% | -13% | +97% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 12% | +1130% | +1% | 0% | -56% | -13% | +9% | +251% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 43% | +986% | +97% | 29% | -51% | -19% | +83% | +19% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 35% | +845% | +98% | 30% | -35% | -17% | +138% | +377% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 25% | +819% | +120% | 35% | -57% | +12% | +44% | +133% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 6 | 43% | +694% | +149% | 44% | -48% | -21% | +98% | +17% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 58% | +687% | +157% | 46% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 52% | +668% | +112% | 37% | -31% | -15% | +74% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 41%, median share of time held 47%, median round trips 6, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -49% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 31% | +1982% | +75% | 19% | -59% | -18% | +45% | +15% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 36% | +1638% | +157% | 33% | -85% | -23% | +137% | +21% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 33% | +1577% | +112% | 27% | -56% | -13% | +116% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 6 | 73% | +845% | +257% | 57% | -35% | -8% | +138% | +8% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 26% | +819% | +107% | 33% | -57% | -6% | +44% | +25% |
| TDG | 2012-01-12 → 2020-03-11 | 8.2 | 4 | 74% | +813% | +318% | 65% | -31% | -5% | +215% | +18% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| NFLX | 2014-10-09 → 2022-01-05 | 7.2 | 6 | 40% | +761% | +101% | 32% | -44% | -19% | +132% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 41%, median share of time held 56%, median round trips 3, median re-buy price vs the previous exit +66.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 64% | +3634% | +183% | 29% | -66% | -23% | +296% | +264% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 50% | +3341% | +636% | 56% | -48% | +63% | +352% | +367% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 51% | +3206% | +131% | 24% | -52% | -19% | +116% | +280% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 3 | 50% | +3009% | +288% | 39% | -63% | -9% | +307% | +188% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 56% | +3002% | +81% | 17% | -60% | -44% | +167% | +39% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-12-20 → 2024-09-30 | 11.8 | 2 | 7% | +1908% | -15% | -5% | -32% | -13% | -1% | +2249% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +100% | 24% | -64% | -9% | +64% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +797% | 79% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 32% | +1370% | +96% | 25% | -58% | -9% | +71% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 56% | +1163% | +190% | 42% | -34% | -14% | +165% | +25% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -26% | -12% | -56% | -26% | +9% | +210% |
| APO | 2013-06-21 → 2025-10-06 | 12.3 | 3 | 36% | +1048% | +151% | 38% | -57% | +12% | +80% | +149% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 24% | +946% | +14% | 6% | -50% | -13% | +24% | +153% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 73% | +931% | +224% | 50% | -68% | -28% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| 0700.HK | 2012-08-22 → 2021-09-30 | 9.1 | 5 | 78% | +861% | +317% | 63% | -47% | +2% | +122% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 37%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +38.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-10-31 | 13.8 | 2 | 38% | +3009% | +257% | 37% | -63% | -12% | +307% | +771% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 7 | 52% | +2082% | +27% | 8% | -60% | -44% | +167% | +39% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| PANW | 2014-02-07 → 2025-04-30 | 11.2 | 8 | 57% | +1606% | +299% | 49% | -48% | -23% | +130% | +27% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ODFL | 2013-01-08 → 2023-06-30 | 10.5 | 2 | 30% | +1518% | +124% | 29% | -38% | +18% | +89% | +623% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 19% | +1503% | +48% | 14% | -64% | -9% | +55% | +48% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +778% | 78% | -51% | -14% | +609% | +16% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 21% | +1370% | +24% | 8% | -58% | -9% | +23% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-12-04 → 2021-10-04 | 8.8 | 5 | 56% | +1163% | +190% | 42% | -34% | -14% | +165% | +25% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -26% | -12% | -56% | -26% | +9% | +210% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 3 | 32% | +1112% | +165% | 39% | -57% | +12% | +90% | +149% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 9 | 62% | +986% | +166% | 41% | -51% | -19% | +111% | +16% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 16% | +946% | -15% | -7% | -50% | -13% | +6% | +210% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| 0700.HK | 2012-08-22 → 2021-09-30 | 9.1 | 7 | 72% | +861% | +173% | 44% | -47% | -8% | +56% | +23% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 48% | +845% | +61% | 21% | -35% | -17% | +94% | +486% |
| VEEV | 2015-02-10 → 2021-11-30 | 6.8 | 3 | 82% | +840% | +529% | 82% | -37% | -19% | +468% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 37%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +32.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 40% | +2783% | +132% | 25% | -59% | -18% | +101% | +16% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 41% | +1971% | +373% | 51% | -61% | -9% | +411% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 63% | +1578% | +540% | 66% | -51% | -14% | +474% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| ODFL | 2013-03-19 → 2023-06-30 | 10.3 | 2 | 25% | +1434% | +129% | 30% | -38% | +18% | +93% | +571% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 18% | +1370% | +35% | 11% | -58% | -9% | +23% | +83% |
| SMCI | 2014-06-11 → 2024-11-29 | 10.5 | 3 | 26% | +1341% | +261% | 48% | -85% | +7% | +158% | +121% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 58% | +1303% | +472% | 66% | -58% | -16% | +140% | +18% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 43% | +1184% | +170% | 39% | -34% | -13% | +142% | +31% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 12% | +1130% | +1% | 0% | -56% | -13% | +9% | +251% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +141% | 37% | -51% | -19% | +104% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 71% | +856% | +184% | 46% | -37% | -21% | +180% | +22% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 46% | +845% | +91% | 29% | -35% | -17% | +130% | +395% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 27% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 5 | 49% | +694% | +228% | 57% | -48% | -21% | +98% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 37%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +31.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 40% | +2783% | +132% | 25% | -59% | -18% | +101% | +16% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 63% | +1578% | +540% | 66% | -51% | -14% | +474% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| ODFL | 2013-03-19 → 2023-06-30 | 10.3 | 2 | 25% | +1434% | +129% | 30% | -38% | +18% | +93% | +571% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 18% | +1370% | +35% | 11% | -58% | -9% | +23% | +83% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 43% | +1184% | +170% | 39% | -34% | -13% | +142% | +31% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 12% | +1130% | +1% | 0% | -56% | -13% | +9% | +251% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 10 | 54% | +986% | +141% | 37% | -51% | -19% | +104% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 71% | +856% | +184% | 46% | -37% | -21% | +180% | +22% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 46% | +845% | +91% | 29% | -35% | -17% | +130% | +395% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 27% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 5 | 49% | +694% | +228% | 57% | -48% | -21% | +98% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 31%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +31.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 35% | +3999% | +2% | 0% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 43% | +3634% | +96% | 19% | -66% | -16% | +161% | +86% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 37% | +3131% | +181% | 30% | -48% | -12% | +107% | +95% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +75% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +441% | 64% | -58% | -16% | +140% | +23% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 5 | 42% | +1184% | +166% | 38% | -34% | -13% | +139% | +32% |
| SHOP.TO | 2017-10-20 → 2026-01-30 | 8.3 | 5 | 57% | +1181% | +669% | 80% | -85% | -23% | +527% | +22% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 12% | +1130% | +1% | 0% | -56% | -13% | +9% | +251% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| NVMI.TA | 2016-05-11 → 2022-04-05 | 5.9 | 2 | 43% | +825% | +94% | 30% | -35% | -19% | +138% | +378% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 25% | +819% | +117% | 35% | -57% | +12% | +44% | +135% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 3 | 18% | +797% | +59% | 21% | -64% | -9% | +61% | +203% |
| NOVO-B.CO | 2013-04-30 → 2024-09-24 | 11.4 | 2 | 12% | +791% | +49% | 18% | -46% | -6% | +58% | +498% |
| GMAB.CO | 2014-02-21 → 2023-02-16 | 9.0 | 5 | 52% | +777% | +264% | 60% | -48% | -21% | +321% | +17% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 21, 2013: 30, 2014: 37, 2015: 46, 2016: 37, 2017: 32, 2018: 33, 2019: 35, 2020: 36, 2021: 49, 2022: 45, 2023: 35, 2024: 45, 2025: 48, 2026: 45. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-05-31 | 72 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-12-31 | 2026-12-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-09-30 | 67 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| NOW | 2014-12-31 | 2025-07-31 | 65 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| MPWR | 2014-11-30 | 2022-10-31 | 64 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| GMAB.CO | 2013-11-29 | 2021-10-31 | 63 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| FTNT | 2012-11-30 | 2023-03-31 | 60 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-03-31 | 2021-10-31 | 56 | 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2024-10-31 | 56 | 2017, 2018, 2019, 2020, 2021, 2024 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| NVMI.TA | 2017-11-30 | 2026-08-31 | 51 | 2017, 2018, 2021, 2022, 2025, 2026 |
| ADBE | 2016-09-30 | 2021-08-31 | 50 | 2016, 2017, 2018, 2019, 2020, 2021 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 50 | 2014, 2015, 2017, 2018, 2021 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-11-30 | 2023-10-31 | 48 | 2012, 2013, 2014, 2015, 2016, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 45 | 2016, 2017, 2018, 2019, 2021 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| NFLX | 2014-02-28 | 2019-10-31 | 45 | 2014, 2015, 2016, 2017, 2018, 2019 |
| URI | 2013-07-31 | 2025-05-30 | 45 | 2013, 2014, 2015, 2023, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-09-30 | 42 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| KLAC | 2020-05-31 | 2023-10-31 | 38 | 2020, 2021, 2022, 2023 |
| HEI | 2017-08-31 | 2023-09-29 | 38 | 2017, 2018, 2019, 2020, 2023 |
| APO | 2013-11-29 | 2025-07-31 | 37 | 2013, 2014, 2020, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-06-30 | 35 | 2012, 2013, 2016, 2017, 2022, 2023 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| VRT | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-05-31 | 33 | 2012, 2013, 2014, 2015, 2022, 2023 |
| BKNG | 2012-11-30 | 2025-09-30 | 33 | 2012, 2014, 2015, 2024, 2025 |
| CRWD | 2021-09-30 | 2026-12-31 | 33 | 2021, 2022, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 19, 2014: 25, 2015: 36, 2016: 24, 2017: 20, 2018: 28, 2019: 24, 2020: 23, 2021: 37, 2022: 32, 2023: 15, 2024: 29, 2025: 35, 2026: 34. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-10-31 | 54 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 53 | 2018, 2019, 2020, 2021, 2024, 2025 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| MPWR | 2015-06-30 | 2022-10-31 | 48 | 2015, 2016, 2017, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| NFLX | 2014-02-28 | 2019-10-31 | 45 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AMZN | 2016-05-31 | 2021-08-31 | 45 | 2016, 2017, 2018, 2019, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-09-30 | 45 | 2012, 2013, 2015, 2016, 2020, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 37 | 2015, 2017, 2018, 2021 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| GMAB.CO | 2014-11-30 | 2021-08-31 | 35 | 2014, 2015, 2016, 2017, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| ILMN | 2014-01-31 | 2019-09-30 | 32 | 2014, 2015, 2019 |
| CPRT | 2017-06-30 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-03-31 | 30 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ODFL | 2012-12-31 | 2023-05-31 | 28 | 2012, 2013, 2014, 2015, 2022, 2023 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| SPOT | 2021-02-28 | 2026-01-30 | 27 | 2021, 2024, 2025, 2026 |
| SMCI | 2015-01-30 | 2025-03-31 | 27 | 2015, 2024, 2025 |
| ADBE | 2018-07-31 | 2021-07-30 | 27 | 2018, 2019, 2020, 2021 |
| ISRG | 2012-11-30 | 2025-09-30 | 26 | 2012, 2013, 2018, 2019, 2024, 2025 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| APO | 2013-11-29 | 2025-01-31 | 25 | 2013, 2014, 2023, 2024, 2025 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 20, 2015: 21, 2016: 18, 2017: 19, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 19, 2023: 15, 2024: 20, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2014-02-28 | 2019-04-30 | 35 | 2014, 2015, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2025-11-30 | 27 | 2015, 2016, 2017, 2025 |
| NOW | 2018-06-29 | 2020-10-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| MPWR | 2015-09-30 | 2022-09-30 | 22 | 2015, 2016, 2017, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2023-04-30 | 20 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| TFII.TO | 2012-11-30 | 2023-05-31 | 18 | 2012, 2013, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ODFL | 2013-02-28 | 2023-05-31 | 17 | 2013, 2014, 2022, 2023 |
| ULTA | 2012-11-30 | 2017-05-31 | 17 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| APO | 2013-11-29 | 2024-05-31 | 16 | 2013, 2014, 2023, 2024 |
| CNC | 2014-12-31 | 2016-06-30 | 16 | 2014, 2015, 2016 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| META | 2016-01-31 | 2017-03-31 | 15 | 2016, 2017 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2016, 2020 |
| SMCI | 2015-01-30 | 2024-10-31 | 15 | 2015, 2024 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| SPOT | 2024-07-31 | 2025-08-31 | 14 | 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 20, 2015: 21, 2016: 18, 2017: 19, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 19, 2023: 15, 2024: 20, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2014-02-28 | 2019-04-30 | 35 | 2014, 2015, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| AVGO | 2015-06-30 | 2025-11-30 | 27 | 2015, 2016, 2017, 2025 |
| NOW | 2018-06-29 | 2020-10-30 | 26 | 2018, 2019, 2020 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| MPWR | 2015-09-30 | 2022-09-30 | 22 | 2015, 2016, 2017, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2023-04-30 | 20 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| TFII.TO | 2012-11-30 | 2023-05-31 | 18 | 2012, 2013, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ODFL | 2013-02-28 | 2023-05-31 | 17 | 2013, 2014, 2022, 2023 |
| ULTA | 2012-11-30 | 2017-05-31 | 17 | 2012, 2013, 2016, 2017 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| APO | 2013-11-29 | 2024-05-31 | 16 | 2013, 2014, 2023, 2024 |
| CNC | 2014-12-31 | 2016-06-30 | 16 | 2014, 2015, 2016 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| META | 2016-01-31 | 2017-03-31 | 15 | 2016, 2017 |
| TDG | 2012-11-30 | 2020-02-28 | 15 | 2012, 2013, 2016, 2020 |
| SMCI | 2015-01-30 | 2024-10-31 | 15 | 2015, 2024 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| SPOT | 2024-07-31 | 2025-08-31 | 14 | 2024, 2025 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 24, 2014: 19, 2015: 18, 2016: 22, 2017: 19, 2018: 22, 2019: 15, 2020: 18, 2021: 21, 2022: 22, 2023: 24, 2024: 20, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-08-31 | 2025-12-31 | 47 | 2017, 2018, 2019, 2020, 2021, 2025 |
| NVDA | 2017-04-30 | 2025-07-31 | 44 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| DXCM | 2014-01-31 | 2020-12-31 | 43 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| GMAB.CO | 2013-11-29 | 2017-06-30 | 35 | 2013, 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| ANET | 2017-07-31 | 2026-12-31 | 33 | 2017, 2018, 2022, 2023, 2024, 2026 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2014-12-31 | 2025-11-30 | 31 | 2014, 2015, 2016, 2017, 2023, 2024, 2025 |
| VEEV | 2017-03-31 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| NFLX | 2014-02-28 | 2019-02-28 | 26 | 2014, 2015, 2016, 2018, 2019 |
| PANW | 2015-05-31 | 2023-08-31 | 25 | 2015, 2016, 2022, 2023 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| ULTA | 2012-11-30 | 2023-04-30 | 22 | 2012, 2016, 2017, 2022, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| MELI | 2017-07-31 | 2020-11-30 | 21 | 2017, 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 18 | 2014, 2015, 2016 |
| GILD | 2013-03-31 | 2014-10-31 | 18 | 2013, 2014 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| ILMN | 2014-01-31 | 2015-06-30 | 17 | 2014, 2015 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| FTNT | 2015-09-30 | 2022-10-31 | 16 | 2015, 2019, 2022 |
| NVMI.TA | 2017-11-30 | 2022-07-31 | 15 | 2017, 2018, 2021, 2022 |
| REGN | 2012-11-30 | 2014-09-30 | 15 | 2012, 2013, 2014 |
| NOVO-B.CO | 2013-04-30 | 2024-04-30 | 15 | 2013, 2023, 2024 |
| 0700.HK | 2014-07-31 | 2018-02-28 | 14 | 2014, 2017, 2018 |
| META | 2014-09-30 | 2024-10-31 | 14 | 2014, 2015, 2016, 2017, 2024 |
| AMZN | 2016-05-31 | 2018-09-30 | 14 | 2016, 2017, 2018 |
| ZS | 2020-06-30 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| VRT | 2024-04-30 | 2026-04-30 | 14 | 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2020-02-28 | 14 | 2012, 2013, 2019, 2020 |
| CVNA | 2020-08-31 | 2021-10-31 | 13 | 2020, 2021 |
| BX | 2013-12-31 | 2022-10-31 | 13 | 2013, 2014, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 15 | 8 / 7 | 41% | 7.8% | 60% | +14.0% | +15.8% | 6 | 8 | 5 | 1 | 93 |
| 2020-02-19 | 23 | 18 / 5 | 38% | 7.3% | 57% | +17.4% | +18.9% | 10 | 13 | 7 | 8 | 20 |
| 2025-02-19 | 24 | 16 / 8 | 40% | 5.3% | 46% | +19.1% | -1.6% | 13 | 11 | 8 | 8 | 38 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% | yes | 2x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | KKR | 25.21 (2018-07-26) | 17.10 (2018-12-24) | 32% | db | 2019-01-08, 19.35 | 11.5% | 2019-07-24, 25.26 | peak | +30.5% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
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
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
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
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-31 | 2023-05-31 | +1347% |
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
| FIX | 2023 | 2015-09-30 | 2015-09-30 | +8021% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2019-12-31 | +354% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | – |  |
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

- FMP symbols requested: 643; with income statements: 636; with ≥ 40 quarters (10y): 567; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 636; median quarters per ticker: 120; earliest usable quarter overall: 1985-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
