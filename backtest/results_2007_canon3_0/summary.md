# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 02:34 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1734 tickers with prices · 530 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7136 | +0.8% | +2.6% | +5.4% | +11.0% | 55% | +23.0% | +2.3% |
| 2 | 7336 | +0.6% | +1.4% | +2.8% | +5.8% | 55% | +17.6% | -2.9% |
| 3 | 7451 | +0.4% | +1.2% | +2.7% | +5.5% | 55% | +17.3% | -3.3% |
| 4 | 7429 | +0.5% | +1.7% | +3.3% | +7.3% | 57% | +19.2% | -1.5% |
| 5 | 7445 | +0.6% | +1.7% | +3.2% | +6.8% | 57% | +18.7% | -2.0% |
| 6 | 7378 | +0.7% | +2.2% | +4.2% | +8.5% | 59% | +20.4% | -0.3% |
| 7 | 7350 | +0.7% | +2.0% | +4.4% | +9.1% | 58% | +21.0% | +0.3% |
| 8 | 7362 | +0.8% | +2.6% | +5.0% | +9.3% | 56% | +21.2% | +0.5% |
| 9 | 7275 | +0.7% | +2.0% | +4.9% | +9.9% | 58% | +21.6% | +1.2% |
| 10 | 7046 | +1.1% | +3.5% | +7.0% | +14.8% | 59% | +26.5% | +6.1% |

Top decile minus bottom decile, 12M excess return: **+3.8 pp**; rank correlation of decile vs 12M excess: **0.54**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 68685 | 14.7% | 3.4% | 5.1% |
| Score decile 10 | 6605 | 23.3% | 6.4% | 7.8% |
| Score decile 1 | 6706 | 17.1% | 5.1% | 6.2% |
| Score top quintile ∩ buy state | 5381 | 19.7% | 5.0% | 6.6% |
| Score top decile ∩ buy state | 2798 | 22.2% | 6.4% | 8.1% |
| Financials lane top decile ∩ buy state | 332 | 9.0% | 1.2% | 5.4% |
| Current gates proxy | 8380 | 16.8% | 4.9% | 9.8% |
| Inflection (buy state + accelerating growth) | 9378 | 16.4% | 4.2% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 11627 | 16.5% | 4.0% | 5.3% |
| Buy state, any score (all tickers) | 81792 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.6% / 63% (n=4077)
- 2020–22: +2.6% / 47% (n=1198)
- 2023–26: +17.2% / 57% (n=1330)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 125455 | +0.6% / +0.1% | 51% | +2.0% / +0.5% | 51% | +8.1% / +0.7% | 51% | +0.1% | +0.1% |
| Caution | 56140 | +0.2% / -0.1% | 50% | +0.5% / -0.3% | 49% | +2.6% / -1.6% | 47% | -0.1% | -1.7% |
| Ignition | 49 | +1.2% / +0.3% | 53% | +4.0% / +0.1% | 51% | +13.4% / -1.0% | 48% | +0.7% | +9.0% |
| Pullback-buy | 826 | +0.3% / -0.9% | 46% | +2.4% / -0.0% | 50% | +9.6% / -0.6% | 49% | +0.1% | +5.3% |
| Breakout | 11178 | +0.3% / -0.2% | 49% | +1.0% / -0.5% | 48% | +5.7% / -0.4% | 49% | -0.0% | +2.1% |
| Confirmed trend | 75290 | +0.4% / -0.0% | 50% | +1.2% / -0.1% | 50% | +5.8% / +0.1% | 50% | +0.2% | +2.1% |
| Base | 78158 | +0.1% / -0.1% | 49% | +0.3% / -0.4% | 48% | +2.3% / -1.1% | 48% | -0.2% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3888 | +1.2% | +3.7% | +14.7% | 60% |
| Caution | 2197 | +0.6% | +2.4% | +11.3% | 58% |
| Pullback-buy | 38 | +3.5% | +4.6% | +8.8% | 70% |
| Breakout | 696 | +0.6% | +0.6% | +9.3% | 54% |
| Confirmed trend | 4896 | +0.9% | +2.7% | +12.6% | 58% |
| Base | 2660 | +0.7% | +2.1% | +9.7% | 59% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +12.9% | +23.9% | 0.61 | -24.4% | 43% | 2 |
| Financials lane: top quintile ∩ Buy state | +12.0% | +23.1% | 0.59 | -37.0% | 51% | 3 |
| Score top decile | +22.1% | +21.5% | 1.04 | -45.3% | 64% | 31 |
| Score top quintile ∩ Buy state | +18.8% | +20.4% | 0.95 | -40.5% | 61% | 25 |
| Score top decile ∩ Buy state | +19.7% | +22.3% | 0.92 | -49.0% | 62% | 13 |
| Score top decile ∩ Confirmed trend | +21.2% | +23.3% | 0.95 | -48.9% | 63% | 11 |
| Buy state only (all tickers) | +13.3% | +15.9% | 0.87 | -47.3% | 65% | 382 |
| Inflection (buy state + accelerating growth) | +16.8% | +18.7% | 0.93 | -45.4% | 62% | 43 |
| Score top quintile ∩ Buy state OR Inflection | +17.0% | +18.3% | 0.95 | -43.9% | 61% | 54 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.6% | +23.0% | 1.01 | -57.6% | 64% | 41 |
| 12-1 momentum top decile (all) | +20.0% | +20.9% | 0.98 | -53.7% | 69% | 151 |
| Scored universe (equal weight) | +17.9% | +17.8% | 1.02 | -43.5% | 66% | 319 |
| All tickers (equal weight) | +13.4% | +17.9% | 0.80 | -48.9% | 63% | 1515 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.3% | +20.0% | 1.11 | -27.0% | 57% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.9% | +21.1% | 1.13 | -31.1% | 59% | 11 |
| Score top decile + NDX storm-warning regime | +23.1% | +18.6% | 1.22 | -22.0% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.0% | +16.7% | 1.13 | -21.9% | 57% | 43 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.4% | +14.5% | 1.24 | -18.4% | 59% | 319 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.7% | +20.0% | 1.13 | -24.7% | 58% | 13 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.3% | +21.1% | 1.14 | -28.1% | 59% | 11 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.6% | +18.6% | 1.24 | -22.0% | 58% | 31 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.0% | +16.8% | 1.13 | -20.6% | 57% | 43 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.5% | +14.7% | 1.23 | -22.9% | 60% | 319 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3451** across 1359 tickers (727 episodes in names with fundamentals). Median gain 183%, median length 506 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3451 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 727 | 90% | **70%** | 37% | 41% |
| Score top quintile | with fundamentals | 727 | 51% | **41%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 727 | 43% | **28%** | 16% | 32% |
| Current gates proxy | with fundamentals | 727 | 46% | **30%** | 21% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 727 | 77% | **53%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 727 | 80% | **57%** | 29% | 35% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3400): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 110 | 20% | 35% | 40% | 52% |
| 2009 | 60 | 10% | 42% | 43% | 55% |
| 2010 | 16 | 56% | 56% | 62% | 69% |
| 2011 | 18 | 22% | 56% | 61% | 67% |
| 2012 | 26 | 35% | 65% | 65% | 88% |
| 2013 | 11 | 73% | 100% | 100% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 27 | 44% | 81% | 85% | 89% |
| 2017 | 22 | 59% | 77% | 91% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 29 | 55% | 79% | 90% | 93% |
| 2020 | 165 | 14% | 50% | 52% | 72% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 57 | 40% | 53% | 56% | 63% |
| 2023 | 42 | 36% | 74% | 74% | 81% |
| 2024 | 37 | 49% | 51% | 62% | 73% |
| 2025 | 62 | 18% | 48% | 50% | 77% |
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
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-08-30 | 30% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2024-09-30 | 12% | 2023-01-31 | 51% | yes | -37% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +26.7% | -44.0% | 2026-11-23 | 1.09 | 1046 | 35% | +8.0% | -2.8% | 8% | 0% | 51 / 96 | 14.7 | 25 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +25.9% | -43.6% | 2026-11-23 | 1.09 | 1046 | 35% | +8.0% | -2.8% | 8% | 0% | 51 / 96 | 14.7 | 25 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -37.5% | 2026-11-23 | 1.09 | 922 | 37% | +8.7% | -2.5% | 8% | 0% | 68 / 104 | 14.1 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.5% | -36.4% | 2026-11-20 | 1.14 | 611 | 43% | +13.9% | -2.7% | 12% | 1% | 98 / 145 | 13.1 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -34.2% | 2025-04-21 | 1.14 | 611 | 43% | +13.9% | -2.7% | 12% | 1% | 98 / 145 | 13.1 | 25 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -38.4% | 2025-04-21 | 1.13 | 551 | 44% | +12.4% | -2.8% | 12% | 0% | 99 / 144 | 11.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -32.1% | 2026-11-20 | 1.15 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -30.2% | 2026-11-20 | 1.16 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.7% | -31.2% | 2025-04-07 | 1.13 | 492 | 48% | +18.2% | -1.0% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -32.6% | 2025-04-08 | 1.13 | 466 | 48% | +15.1% | -1.2% | 13% | 0% | 122 / 168 | 11.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.0% | -29.2% | 2025-04-07 | 1.17 | 606 | 48% | +17.0% | -1.4% | 14% | 1% | 129 / 181 | 16.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.8% | -29.2% | 2025-04-07 | 1.16 | 613 | 48% | +17.0% | -1.4% | 14% | 1% | 128 / 181 | 16.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.5% | -30.9% | 2026-11-20 | 1.06 | 495 | 52% | +29.4% | +1.2% | 17% | 4% | 206 / 328 | 24.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.9% | -29.3% | 2026-11-20 | 1.11 | 462 | 50% | +26.6% | -0.2% | 17% | 3% | 168 / 286 | 19.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.1% | -32.4% | 2026-11-20 | 1.08 | 486 | 50% | +21.9% | -0.2% | 16% | 3% | 148 / 223 | 16.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.8% | -30.9% | 2026-11-20 | 1.11 | 492 | 50% | +21.7% | -0.2% | 16% | 3% | 144 / 216 | 15.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.2% | -31.8% | 2026-11-20 | 1.10 | 526 | 49% | +20.1% | -0.5% | 14% | 3% | 144 / 209 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.7% | 2025-04-07 | 1.13 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.6% | -34.3% | 2019-10-08 | 1.03 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.6% | -28.8% | 2009-07-08 | 1.10 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.9% | -46.6% | 2009-07-08 | 1.05 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.5% | -51.9% | 2026-11-20 | 0.97 | 518 | 50% | +11.6% | +0.1% | 10% | 2% | 88 / 144 | 11.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +26.8% | -29.6% | 2026-11-20 | 1.12 | 503 | 48% | +14.9% | -0.9% | 13% | 2% | 113 / 168 | 12.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.6% | -34.4% | 2020-03-12 | 1.05 | 421 | 45% | +15.3% | -2.3% | 12% | 2% | 108 / 166 | 10.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.6% | -36.9% | 2026-03-30 | 1.14 | 473 | 48% | +17.2% | -0.8% | 14% | 2% | 125 / 179 | 12.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.8% | -30.4% | 2025-04-07 | 1.18 | 452 | 48% | +18.6% | -1.0% | 14% | 1% | 128 / 180 | 12.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +27.3% | -30.5% | 2025-04-07 | 1.13 | 413 | 47% | +18.3% | -1.7% | 14% | 1% | 125 / 180 | 10.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +28.3% | -32.4% | 2026-12-14 | 1.15 | 401 | 50% | +19.8% | +0.0% | 14% | 1% | 131 / 183 | 10.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm | +30.5% | -34.8% | 2026-11-20 | 1.22 | 675 | 49% | +20.3% | -0.6% | 14% | 1% | 132 / 179 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day | monthly EW | storm | +31.7% | -32.3% | 2026-11-20 | 1.27 | 657 | 49% | +19.3% | -0.4% | 14% | 1% | 128 / 175 | 17.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day | monthly EW | storm | +31.8% | -29.2% | 2025-04-07 | 1.27 | 697 | 48% | +16.2% | -1.4% | 12% | 1% | 108 / 158 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA | monthly EW | storm | +30.6% | -29.2% | 2025-04-07 | 1.24 | 701 | 48% | +15.5% | -1.2% | 12% | 1% | 104 / 155 | 16.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high | monthly EW | storm | +31.4% | -29.2% | 2025-04-07 | 1.27 | 675 | 49% | +16.8% | -0.7% | 13% | 1% | 117 / 166 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold | monthly EW | storm | +30.4% | -29.2% | 2025-04-07 | 1.24 | 702 | 48% | +15.2% | -0.9% | 12% | 1% | 103 / 155 | 16.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane) | monthly EW | storm | +28.5% | -31.7% | 2026-03-30 | 1.16 | 490 | 48% | +17.9% | -1.0% | 14% | 1% | 124 / 175 | 12.7 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10%: block + leash (50-day), branded exempt | monthly EW | storm | +32.1% | -29.2% | 2025-04-07 | 1.28 | 694 | 48% | +17.2% | -1.5% | 12% | 1% | 112 / 158 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +31.8% | -29.9% | 2025-04-07 | 1.27 | 670 | 50% | +20.7% | -0.1% | 14% | 1% | 128 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse on every market fall | monthly EW | storm | +31.8% | -29.9% | 2025-04-07 | 1.27 | 670 | 50% | +20.7% | -0.1% | 14% | 1% | 128 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB without excuse | monthly EW | storm | +31.7% | -29.9% | 2025-04-07 | 1.26 | 673 | 50% | +19.9% | -0.1% | 15% | 1% | 126 / 172 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 8% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +32.8% | -29.2% | 2025-04-07 | 1.30 | 671 | 51% | +20.7% | +0.3% | 14% | 1% | 123 / 170 | 16.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 12% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm | +31.9% | -29.9% | 2025-04-07 | 1.27 | 661 | 50% | +21.5% | +0.0% | 15% | 1% | 131 / 178 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block only | monthly EW | storm | +31.1% | -31.5% | 2026-11-20 | 1.24 | 650 | 50% | +21.1% | +0.1% | 15% | 1% | 136 / 183 | 17.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10%: block + leash after 10 sessions, branded exempt | monthly EW | storm | +32.4% | -29.2% | 2026-11-20 | 1.29 | 651 | 49% | +20.9% | -0.4% | 14% | 1% | 128 / 177 | 16.9 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm | +31.4% | -29.2% | 2025-04-07 | 1.26 | 686 | 49% | +17.6% | -1.1% | 14% | 1% | 114 / 163 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm [executed one close later] | +30.9% | -30.3% | 2025-04-07 | 1.24 | 686 | 48% | +17.5% | -0.7% | 14% | 1% | 114 / 163 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -29.2% | 2025-04-07 | 1.27 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.1% | -30.3% | 2025-04-07 | 1.25 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 2-session grace before a crash is confirmed | monthly EW | storm | +31.7% | -29.2% | 2025-04-07 | 1.27 | 684 | 49% | +18.6% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 12%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -29.2% | 2025-04-07 | 1.27 | 692 | 48% | +17.6% | -1.2% | 13% | 1% | 112 / 159 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 15%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -29.2% | 2025-04-07 | 1.28 | 694 | 48% | +17.1% | -1.5% | 12% | 1% | 112 / 158 | 16.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only | monthly EW | storm | +31.5% | -29.9% | 2025-04-07 | 1.26 | 672 | 50% | +19.7% | -0.1% | 15% | 1% | 126 / 172 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm | +31.7% | -29.9% | 2025-04-07 | 1.27 | 670 | 50% | +20.6% | -0.1% | 14% | 1% | 126 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm [executed one close later] | +31.2% | -31.1% | 2025-04-07 | 1.25 | 670 | 50% | +20.7% | -0.1% | 14% | 1% | 126 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 8% only | monthly EW | storm | +31.6% | -29.9% | 2025-04-07 | 1.26 | 671 | 50% | +20.5% | -0.1% | 14% | 1% | 126 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; PCB excuse on exogenous falls | monthly EW | storm | +31.7% | -29.2% | 2025-04-07 | 1.27 | 684 | 49% | +18.6% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.4% | -29.2% | 2011-10-03 | 1.01 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +24.2% | -29.5% | 2026-03-30 | 1.08 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.4% | -29.2% | 2011-10-03 | 0.99 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.1% | -29.2% | 2026-11-05 | 1.06 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +37.3% | -32.6% | 2023-10-26 | 1.25 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +31.5% | -30.2% | 2026-11-20 | 1.18 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +30.9% | -30.2% | 2026-11-20 | 1.19 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.4% | -30.2% | 2026-11-20 | 1.13 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.1% | -30.2% | 2026-11-20 | 1.14 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.8% | -34.8% | 2020-04-03 | 1.18 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.8% | -31.3% | 2025-04-21 | 1.15 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.5% | -34.9% | 2020-04-03 | 1.19 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +31.4% | -35.7% | 2020-04-03 | 1.19 | 558 | 48% | +16.8% | -1.4% | 13% | 2% | 117 / 168 | 13.6 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.6% | -30.2% | 2026-11-20 | 1.15 | 563 | 49% | +17.0% | -0.6% | 13% | 2% | 105 / 162 | 13.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +31.4% | -32.2% | 2020-04-03 | 1.21 | 563 | 49% | +17.0% | -0.6% | 13% | 2% | 105 / 162 | 13.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.7% | -32.4% | 2020-04-03 | 1.20 | 563 | 49% | +17.0% | -0.6% | 13% | 2% | 105 / 162 | 13.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.0% | -33.2% | 2020-04-03 | 1.21 | 563 | 49% | +17.0% | -0.6% | 13% | 2% | 105 / 162 | 13.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +30.6% | -30.2% | 2026-11-20 | 1.18 | 507 | 47% | +18.0% | -1.4% | 14% | 2% | 127 / 180 | 13.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.0% | -30.2% | 2026-11-20 | 1.28 | 507 | 47% | +18.0% | -1.4% | 14% | 2% | 127 / 180 | 13.2 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.8% | -30.2% | 2026-11-20 | 1.26 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +31.8% | -32.6% | 2023-10-26 | 1.15 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +35.6% | -33.9% | 2023-10-26 | 1.20 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.8% | -30.2% | 2026-11-20 | 1.12 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +31.0% | -32.6% | 2023-10-26 | 1.12 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.5% | -32.6% | 2023-10-26 | 1.17 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.2% | -31.8% | 2023-10-26 | 1.16 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.6% | -31.8% | 2023-10-26 | 1.26 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.6% | -32.7% | 2023-10-26 | 1.30 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.2% | -30.2% | 2026-11-20 | 1.23 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.8% | -31.8% | 2023-10-26 | 1.22 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.4% | -31.8% | 2023-10-26 | 1.27 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.4% | -30.2% | 2026-11-20 | 1.13 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.3% | -31.8% | 2023-10-26 | 1.19 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.7% | -31.8% | 2023-10-26 | 1.23 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.2% | -31.8% | 2023-10-26 | 1.26 | 492 | 48% | +18.1% | -0.8% | 14% | 2% | 127 / 179 | 13.0 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +37.0% | -29.2% | 2025-04-07 | 1.36 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.3% | -32.5% | 2023-10-26 | 1.37 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +40.6% | -32.6% | 2023-10-26 | 1.33 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +37.2% | -29.9% | 2025-04-07 | 1.36 | 670 | 50% | +20.7% | -0.1% | 14% | 1% | 128 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.5% | -32.2% | 2023-10-26 | 1.37 | 670 | 50% | +20.7% | -0.1% | 14% | 1% | 128 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.7% | -31.5% | 2026-11-20 | 1.35 | 644 | 50% | +20.8% | -0.2% | 15% | 1% | 134 / 182 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.9% | -32.2% | 2023-10-26 | 1.35 | 644 | 50% | +20.8% | -0.2% | 15% | 1% | 134 / 182 | 17.3 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +35.9% | -34.8% | 2026-11-20 | 1.32 | 675 | 49% | +20.3% | -0.6% | 14% | 1% | 132 / 179 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.2% | -34.8% | 2026-11-20 | 1.32 | 675 | 49% | +20.3% | -0.6% | 14% | 1% | 132 / 179 | 17.8 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.0% | -30.4% | 2023-10-26 | 1.23 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.4% | -30.5% | 2023-10-26 | 1.21 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.5% | -32.5% | 2023-10-26 | 1.31 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +36.2% | -32.6% | 2023-10-26 | 1.27 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +40.0% | -32.5% | 2023-10-26 | 1.35 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +38.6% | -32.6% | 2023-10-26 | 1.31 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.6% | -32.5% | 2023-10-26 | 1.38 | 684 | 49% | +18.5% | -1.1% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.3% | -32.6% | 2023-10-26 | 1.34 | 684 | 48% | +18.3% | -0.7% | 14% | 1% | 114 / 164 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.4% | -32.4% | 2023-10-26 | 1.37 | 686 | 49% | +17.6% | -1.1% | 14% | 1% | 114 / 163 | 16.5 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.7% | -32.5% | 2023-10-26 | 1.37 | 670 | 50% | +20.6% | -0.1% | 14% | 1% | 126 / 173 | 17.1 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.3% | -35.4% | 2026-11-20 | 1.14 | 580 | 47% | +17.0% | -2.0% | 13% | 3% | 132 / 180 | 15.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -33.9% | 2026-11-20 | 1.14 | 580 | 47% | +17.0% | -2.0% | 13% | 3% | 132 / 180 | 15.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -34.1% | 2025-04-08 | 1.13 | 589 | 47% | +14.8% | -1.9% | 12% | 1% | 122 / 166 | 14.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +27.6% | -44.3% | 2009-07-08 | 1.03 | 580 | 47% | +17.0% | -2.0% | 13% | 3% | 132 / 180 | 15.4 | 25 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.5% | -33.9% | 2026-11-20 | 1.26 | 580 | 47% | +17.0% | -2.0% | 13% | 3% | 132 / 180 | 15.4 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -36.9% | 2026-11-23 | 1.05 | 489 | 46% | +14.1% | -1.8% | 11% | 1% | 118 / 164 | 11.8 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.6% | -34.7% | 2026-11-23 | 1.05 | 489 | 46% | +14.1% | -1.8% | 11% | 1% | 118 / 164 | 11.8 | 25 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -34.7% | 2026-12-21 | 1.08 | 458 | 48% | +14.2% | -0.8% | 12% | 1% | 118 / 163 | 11.1 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.2% | -34.3% | 2026-11-20 | 1.13 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -33.2% | 2026-11-20 | 1.12 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -33.0% | 2025-04-08 | 1.13 | 527 | 48% | +17.9% | -0.5% | 13% | 1% | 123 / 184 | 14.4 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.6% | -30.7% | 2026-11-20 | 1.09 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -36.2% | 2019-10-02 | 0.97 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -30.7% | 2026-11-20 | 1.04 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.0% | -50.8% | 2008-10-27 | 1.01 | 518 | 48% | +20.1% | -0.5% | 14% | 2% | 152 / 200 | 15.3 | 25 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +27.6% | -41.6% | 2026-11-23 | 1.12 | 962 | 36% | +8.1% | -2.8% | 7% | 0% | 53 / 96 | 13.6 | 22 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +26.9% | -40.4% | 2026-11-25 | 1.12 | 962 | 36% | +8.1% | -2.8% | 7% | 0% | 53 / 96 | 13.6 | 22 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -40.3% | 2025-04-10 | 1.09 | 849 | 38% | +8.5% | -2.4% | 8% | 0% | 69 / 103 | 13.0 | 22 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -37.2% | 2026-11-20 | 1.16 | 562 | 43% | +13.5% | -2.7% | 12% | 0% | 99 / 145 | 12.1 | 22 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -34.8% | 2025-04-21 | 1.17 | 562 | 43% | +13.5% | -2.7% | 12% | 0% | 99 / 145 | 12.1 | 22 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -41.2% | 2025-04-21 | 1.13 | 507 | 43% | +12.5% | -2.9% | 12% | 0% | 99 / 144 | 10.9 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.1% | -33.3% | 2026-11-20 | 1.17 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -31.1% | 2025-04-08 | 1.19 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.6% | -32.5% | 2025-04-08 | 1.18 | 461 | 49% | +17.9% | -0.3% | 13% | 2% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -36.8% | 2025-04-08 | 1.16 | 433 | 47% | +14.6% | -1.6% | 13% | 0% | 118 / 167 | 10.9 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.0% | -28.7% | 2025-04-08 | 1.15 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.9% | -37.3% | 2019-10-22 | 1.03 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.2% | -31.6% | 2009-07-07 | 1.08 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.2% | -52.0% | 2008-10-09 | 1.03 | 461 | 49% | +17.9% | -0.5% | 13% | 1% | 125 / 178 | 12.2 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.3% | -31.1% | 2025-04-08 | 1.28 | 650 | 49% | +18.1% | -0.7% | 13% | 1% | 112 / 162 | 15.7 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.2% | -32.5% | 2025-04-08 | 1.28 | 650 | 48% | +17.7% | -0.7% | 13% | 1% | 112 / 162 | 15.7 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.4% | -34.3% | 2023-10-26 | 1.38 | 650 | 49% | +18.1% | -0.7% | 13% | 1% | 112 / 162 | 15.7 | 22 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.8% | -35.6% | 2023-10-26 | 1.35 | 650 | 48% | +17.7% | -0.7% | 13% | 1% | 112 / 162 | 15.7 | 22 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.6% | -32.8% | 2025-04-08 | 1.14 | 544 | 48% | +16.4% | -1.5% | 12% | 1% | 132 / 180 | 14.6 | 22 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -31.2% | 2025-04-08 | 1.15 | 544 | 48% | +16.4% | -1.5% | 12% | 1% | 132 / 180 | 14.6 | 22 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -37.5% | 2025-04-08 | 1.13 | 551 | 47% | +14.0% | -1.6% | 12% | 0% | 120 / 165 | 13.6 | 22 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.3% | -36.4% | 2026-12-14 | 0.98 | 453 | 46% | +12.9% | -2.1% | 11% | 1% | 118 / 161 | 10.8 | 22 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -34.5% | 2025-04-11 | 0.98 | 453 | 46% | +12.9% | -2.1% | 11% | 1% | 118 / 161 | 10.8 | 22 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -36.9% | 2025-04-11 | 1.00 | 427 | 47% | +12.2% | -1.5% | 11% | 0% | 117 / 158 | 10.0 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +28.6% | -33.7% | 2025-04-08 | 1.13 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.9% | -31.8% | 2025-04-08 | 1.14 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -38.9% | 2025-04-11 | 1.11 | 490 | 48% | +16.4% | -0.6% | 13% | 1% | 123 / 182 | 13.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -30.1% | 2026-11-05 | 1.11 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.8% | -34.0% | 2020-05-28 | 1.00 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.2% | -30.2% | 2008-10-27 | 1.05 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +26.8% | -53.2% | 2008-10-27 | 0.99 | 485 | 48% | +19.5% | -0.7% | 14% | 2% | 151 / 199 | 14.3 | 22 |
| G11.G67 | daily | Caution/Exit | drift | storm | +25.1% | -48.0% | 2026-11-20 | 1.02 | 1039 | 35% | +7.6% | -3.2% | 7% | 0% | 45 / 91 | 14.0 | 24 |
| G11.G67 | daily | Caution/Exit | monthly EW | storm | +24.3% | -47.2% | 2026-11-20 | 1.01 | 1039 | 35% | +7.6% | -3.2% | 7% | 0% | 45 / 91 | 14.0 | 24 |
| G11.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -43.6% | 2026-11-20 | 1.01 | 899 | 37% | +8.2% | -2.8% | 8% | 0% | 63 / 99 | 13.3 | 24 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.1% | -37.0% | 2026-11-20 | 1.07 | 602 | 42% | +12.3% | -2.8% | 12% | 1% | 94 / 137 | 12.5 | 24 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -35.8% | 2023-02-21 | 1.06 | 602 | 42% | +12.3% | -2.8% | 12% | 1% | 94 / 137 | 12.5 | 24 |
| G11.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -39.2% | 2025-04-21 | 0.98 | 538 | 41% | +10.7% | -3.9% | 11% | 0% | 92 / 135 | 11.2 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.0% | -37.5% | 2026-11-20 | 1.06 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -35.9% | 2026-11-20 | 1.06 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.8% | -36.5% | 2023-05-02 | 1.01 | 488 | 47% | +15.6% | -1.2% | 13% | 3% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.4% | 2023-05-02 | 0.98 | 455 | 44% | +12.9% | -2.8% | 12% | 1% | 111 / 156 | 10.9 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.9% | -33.4% | 2023-05-02 | 1.03 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.3% | -33.6% | 2019-02-13 | 0.92 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -37.1% | 2023-05-02 | 0.96 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.7% | -51.1% | 2009-07-08 | 0.91 | 488 | 47% | +15.7% | -2.0% | 13% | 2% | 120 / 168 | 12.5 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -33.1% | 2025-04-08 | 1.19 | 686 | 47% | +16.8% | -1.7% | 13% | 1% | 106 / 156 | 16.3 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.7% | -34.2% | 2025-04-08 | 1.15 | 686 | 47% | +16.5% | -0.9% | 13% | 2% | 106 / 156 | 16.3 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -33.4% | 2023-10-26 | 1.31 | 686 | 47% | +16.8% | -1.7% | 13% | 1% | 106 / 156 | 16.3 | 24 |
| G11.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.4% | -34.2% | 2025-04-08 | 1.25 | 686 | 47% | +16.5% | -0.9% | 13% | 2% | 106 / 156 | 16.3 | 24 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.4% | -34.4% | 2026-11-20 | 1.09 | 564 | 47% | +15.4% | -2.6% | 13% | 2% | 126 / 172 | 14.5 | 24 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -32.9% | 2026-11-20 | 1.09 | 564 | 47% | +15.4% | -2.6% | 13% | 2% | 126 / 172 | 14.5 | 24 |
| G11.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -33.7% | 2026-11-20 | 1.07 | 571 | 44% | +13.6% | -2.6% | 12% | 1% | 113 / 158 | 13.5 | 24 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.4% | -37.4% | 2026-12-14 | 0.98 | 480 | 46% | +13.2% | -1.8% | 11% | 1% | 116 / 158 | 11.5 | 24 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -34.9% | 2025-04-11 | 0.97 | 480 | 46% | +13.2% | -1.8% | 11% | 1% | 116 / 158 | 11.5 | 24 |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -36.1% | 2025-04-11 | 0.97 | 443 | 49% | +13.6% | -0.5% | 12% | 1% | 120 / 157 | 10.7 | 24 |
| G11.G67 | month-end | Caution/Exit | drift | storm | +27.4% | -33.9% | 2026-11-20 | 1.08 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -32.6% | 2026-11-20 | 1.07 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| G11.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -31.7% | 2025-04-08 | 1.10 | 502 | 47% | +16.3% | -0.7% | 13% | 1% | 123 / 174 | 13.2 | 24 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.7% | -29.8% | 2026-11-05 | 1.06 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| G11.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.4% | -33.8% | 2019-02-13 | 0.96 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| G11.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.4% | -36.1% | 2022-06-14 | 0.97 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| G11.G67 | month-end | Caution/Exit | monthly EW | none | +23.8% | -53.9% | 2008-10-27 | 0.89 | 493 | 48% | +18.1% | -0.7% | 14% | 2% | 151 / 192 | 14.1 | 24 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +39.3% | +47.7% | +23.7% | +23.5% |
| 2010 | +54.4% | +64.5% | +56.2% | +12.8% |
| 2011 | +11.5% | +3.2% | +3.2% | -0.0% |
| 2012 | +11.5% | +11.7% | +3.7% | +13.4% |
| 2013 | +57.3% | +56.2% | +54.8% | +29.6% |
| 2014 | +17.6% | +14.8% | +17.4% | +11.4% |
| 2015 | +15.1% | +17.7% | +18.8% | -0.7% |
| 2016 | +12.4% | +15.1% | +6.8% | +9.5% |
| 2017 | +65.9% | +62.2% | +74.1% | +19.4% |
| 2018 | +21.3% | +25.8% | +25.3% | -6.2% |
| 2019 | +43.9% | +27.4% | +65.1% | +28.9% |
| 2020 | +89.8% | +45.3% | +99.2% | +16.3% |
| 2021 | +39.4% | +53.0% | +16.7% | +26.9% |
| 2022 | -15.5% | -14.4% | -16.8% | -19.4% |
| 2023 | +44.6% | +60.7% | +45.4% | +24.2% |
| 2024 | +40.7% | +50.1% | +36.5% | +23.3% |
| 2025 | +23.3% | +27.7% | +17.6% | +16.4% |
| 2026 | +18.4% | +43.6% | +10.8% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.2% | -5.4% | -6.2% | -38.5% |
| 2009 | +38.9% | +36.0% | +31.9% | +23.5% |
| 2010 | +55.4% | +51.2% | +54.0% | +12.8% |
| 2011 | +16.0% | +11.1% | +0.0% | -0.0% |
| 2012 | +17.2% | +13.8% | +13.4% | +13.4% |
| 2013 | +53.8% | +63.1% | +53.3% | +29.6% |
| 2014 | +21.5% | +21.1% | +18.6% | +11.4% |
| 2015 | +14.8% | +13.7% | +14.7% | -0.7% |
| 2016 | +5.8% | +4.0% | +0.9% | +9.5% |
| 2017 | +56.7% | +51.9% | +64.1% | +19.4% |
| 2018 | +16.5% | +22.3% | +20.2% | -6.2% |
| 2019 | +39.2% | +31.8% | +48.5% | +28.9% |
| 2020 | +79.4% | +54.3% | +80.7% | +16.3% |
| 2021 | +29.0% | +35.2% | +29.5% | +26.9% |
| 2022 | -15.7% | -14.5% | -17.2% | -19.4% |
| 2023 | +47.8% | +69.4% | +59.2% | +24.2% |
| 2024 | +52.5% | +51.7% | +46.7% | +23.3% |
| 2025 | +23.9% | +27.1% | +21.3% | +16.4% |
| 2026 | +11.0% | +31.2% | +19.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U75.G67 | G11.G67 | S&P 500 |
|---|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +38.8% | +46.5% | +24.1% | +23.5% |
| 2010 | +54.6% | +64.3% | +56.3% | +12.8% |
| 2011 | +12.7% | +4.0% | +2.7% | -0.0% |
| 2012 | +11.5% | +11.8% | +3.9% | +13.4% |
| 2013 | +57.4% | +56.8% | +54.8% | +29.6% |
| 2014 | +25.4% | +22.6% | +26.8% | +11.4% |
| 2015 | +13.9% | +16.3% | +18.0% | -0.7% |
| 2016 | +11.8% | +14.4% | +5.9% | +9.5% |
| 2017 | +67.9% | +64.7% | +75.0% | +19.4% |
| 2018 | +21.2% | +25.9% | +26.9% | -6.2% |
| 2019 | +42.4% | +26.6% | +63.9% | +28.9% |
| 2020 | +98.1% | +51.4% | +107.2% | +16.3% |
| 2021 | +41.3% | +55.1% | +17.5% | +26.9% |
| 2022 | -15.7% | -15.0% | -17.1% | -19.4% |
| 2023 | +43.8% | +65.1% | +46.6% | +24.2% |
| 2024 | +39.9% | +46.2% | +36.7% | +23.3% |
| 2025 | +21.6% | +25.4% | +16.9% | +16.4% |
| 2026 | +20.4% | +36.8% | +11.7% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +32.0% | +49.4% | +112.9% | +45.8% | +68.5% |  | +61.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +32.9% | +51.3% | +109.6% | +47.2% | +64.4% |  | +61.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +29.8% | +53.1% | +132.6% | +51.4% | +58.5% |  | +65.1% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +30.2% | +54.3% | +125.2% | +50.1% | +52.7% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +28.1% | +53.9% | +132.1% | +44.9% | +60.5% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.1% | +55.4% | +124.0% | +45.8% | +55.0% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +17.5% | +50.4% | +124.4% | +47.0% | +50.7% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +27.8% | +59.8% | +117.4% | +42.8% | +56.1% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +28.1% | +58.4% | +119.6% | +42.8% | +53.5% |  | +60.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +19.6% | +55.1% | +117.0% | +42.7% | +41.6% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.9% | +48.3% | +127.0% | +49.0% | +49.7% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.9% | +52.0% | +127.9% | +49.0% | +50.3% |  | +60.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +21.9% | +53.5% | +122.3% | +49.0% | +51.1% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +22.8% | +47.0% | +119.9% | +40.0% | +56.7% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.2% | +36.5% | +97.8% | +40.6% | +38.4% |  | +48.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.2% | +19.4% | +74.0% | +35.4% | +22.3% |  | +35.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.1% | +40.8% | +110.0% | +40.8% | +42.8% |  | +52.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +28.7% | +65.0% | +151.7% | +53.5% | +64.7% |  | +72.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +34.4% | +25.1% | +75.8% | +34.1% | +27.2% |  | +39.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +37.0% | +32.6% | +95.9% | +44.6% | +22.8% |  | +46.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +37.8% | +25.1% | +68.7% | +33.3% | +27.2% |  | +38.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +28.1% | +25.4% | +89.9% | +35.6% | +14.7% |  | +38.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +59.7% | +92.4% | +194.8% | +57.2% | +106.0% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +50.5% | +66.0% | +131.4% | +36.5% | +69.6% |  | +70.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +53.4% | +67.0% | +131.4% | +42.3% | +55.6% |  | +69.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +28.1% | +45.1% | +113.3% | +45.8% | +47.1% |  | +55.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +28.1% | +45.1% | +131.3% | +45.8% | +51.9% |  | +60.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +28.1% | +60.5% | +156.1% | +45.8% | +82.0% |  | +74.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +28.1% | +45.1% | +150.0% | +45.8% | +56.4% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +28.1% | +60.5% | +176.1% | +45.8% | +87.2% |  | +79.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +28.1% | +64.5% | +160.1% | +45.8% | +91.4% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +28.1% | +70.3% | +129.3% | +45.8% | +40.4% |  | +62.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +28.1% | +101.0% | +157.2% | +45.8% | +59.6% |  | +78.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +28.1% | +101.0% | +171.6% | +45.8% | +58.4% |  | +81.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +28.1% | +105.2% | +161.4% | +45.8% | +68.5% |  | +81.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +54.8% | +55.4% | +124.0% | +48.9% | +55.0% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +54.8% | +92.4% | +194.8% | +48.9% | +106.0% |  | +99.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +28.1% | +92.4% | +194.8% | +45.8% | +106.0% |  | +93.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +59.7% | +55.4% | +124.0% | +57.2% | +55.0% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +59.7% | +55.4% | +124.0% | +99.6% | +55.0% |  | +78.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +13.7% | +55.4% | +124.0% | +48.1% | +55.0% |  | +59.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +59.7% | +55.4% | +124.0% | +57.2% | +55.0% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +59.7% | +55.4% | +124.0% | +95.6% | +55.0% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +58.2% | +55.4% | +124.0% | +44.6% | +55.0% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +58.2% | +92.4% | +194.8% | +44.6% | +106.0% |  | +99.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +58.2% | +92.4% | +194.8% | +84.5% | +106.0% |  | +107.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +12.7% | +92.4% | +194.8% | +51.4% | +106.0% |  | +91.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +58.2% | +92.4% | +194.8% | +44.6% | +106.0% |  | +99.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +58.2% | +92.4% | +194.8% | +80.0% | +106.0% |  | +106.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.8% | +55.1% | +132.5% | +47.3% | +55.0% |  | +64.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +54.5% | +57.9% | +150.9% | +69.2% | +62.2% |  | +78.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +61.2% | +69.1% | +163.7% | +78.2% | +77.8% |  | +90.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +64.8% | +80.4% | +172.4% | +79.8% | +93.3% |  | +98.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +29.8% | +45.8% | +124.9% | +47.4% | +69.4% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +30.0% | +46.8% | +117.0% | +48.9% | +66.4% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +30.6% | +55.9% | +144.2% | +56.7% | +76.8% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +62.8% | +78.9% | +184.3% | +87.2% | +121.3% |  | +106.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.3% | +48.9% | +129.1% | +43.3% | +51.9% |  | +62.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.9% | +50.0% | +123.8% | +44.0% | +47.2% |  | +60.6% |
| G15.Q75.G67 | month-end | drift | storm | +29.3% | +48.5% | +119.6% | +49.1% | +73.6% |  | +64.0% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.2% | +49.1% | +109.8% | +48.9% | +69.7% |  | +61.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.0% | +29.1% | +84.1% | +42.2% | +48.9% |  | +46.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.7% | +11.4% | +61.0% | +35.6% | +29.4% |  | +32.8% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +31.7% | +32.6% | +96.4% | +47.7% | +54.3% |  | +52.5% |
| G15.Q75.G67 | month-end | monthly EW | none | +36.5% | +56.9% | +137.7% | +59.7% | +81.6% |  | +74.5% |
| G15.U75.G67 | daily | drift | storm | +29.6% | +49.1% | +86.7% | +51.9% | +80.6% |  | +59.6% |
| G15.U75.G67 | daily | monthly EW | storm | +30.0% | +50.6% | +81.0% | +49.2% | +77.4% |  | +57.6% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +34.8% | +34.9% | +79.7% | +65.5% | +83.7% |  | +59.7% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +35.6% | +35.0% | +72.1% | +59.1% | +80.4% |  | +56.4% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +35.6% | +36.4% | +79.9% | +67.0% | +83.5% |  | +60.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +36.4% | +37.0% | +73.0% | +62.5% | +82.7% |  | +58.3% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +34.4% | +29.4% | +74.2% | +64.7% | +82.8% |  | +57.1% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.5% | +20.3% | +56.5% | +54.1% | +63.2% |  | +45.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.7% | +5.2% | +40.9% | +45.8% | +44.6% |  | +33.4% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +33.5% | +24.0% | +74.0% | +53.8% | +68.6% |  | +50.8% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +36.4% | +45.2% | +112.7% | +70.2% | +94.3% |  | +71.8% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +26.5% | +39.6% | +79.7% | +65.8% | +80.8% |  | +58.5% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.9% | +39.8% | +72.3% | +62.5% | +79.0% |  | +56.1% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +35.2% | +38.2% | +80.3% | +41.0% | +53.0% |  | +49.5% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.5% | +37.8% | +73.6% | +40.2% | +49.6% |  | +47.3% |
| G15.U75.G67 | month-end | drift | storm | +26.4% | +40.3% | +92.4% | +74.7% | +84.5% |  | +63.7% |
| G15.U75.G67 | month-end | monthly EW | storm | +26.4% | +40.6% | +85.1% | +71.2% | +81.1% |  | +60.9% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +25.2% | +22.9% | +65.4% | +62.2% | +61.1% |  | +47.3% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +24.0% | +7.0% | +47.2% | +53.4% | +42.1% |  | +34.7% |
| G15.U75.G67 | month-end | monthly EW | trend half | +28.9% | +26.2% | +77.6% | +69.2% | +67.2% |  | +53.8% |
| G15.U75.G67 | month-end | monthly EW | none | +33.6% | +47.8% | +112.6% | +81.7% | +94.6% |  | +74.0% |
| G11.G67 | daily | drift | storm | +18.5% | +72.3% | +113.5% | +46.0% | +68.8% |  | +63.8% |
| G11.G67 | daily | monthly EW | storm | +18.1% | +74.8% | +112.3% | +46.3% | +65.2% |  | +63.3% |
| G11.G67 | daily, 3-day confirmation | drift | storm | +18.7% | +75.0% | +126.5% | +48.4% | +59.0% |  | +65.5% |
| G11.G67 | daily, 3-day confirmation | monthly EW | storm | +18.0% | +77.0% | +122.4% | +46.0% | +54.9% |  | +63.7% |
| G11.G67 | daily, 5-day confirmation | drift | storm | +15.2% | +77.2% | +129.7% | +48.5% | +61.8% |  | +66.5% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm | +14.6% | +78.4% | +125.5% | +47.2% | +58.1% |  | +64.7% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.1% | +73.7% | +124.6% | +45.2% | +55.2% |  | +60.2% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.9% | +55.8% | +99.2% | +39.5% | +42.4% |  | +50.2% |
| G11.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.3% | +35.5% | +75.3% | +32.0% | +27.0% |  | +36.6% |
| G11.G67 | daily, 5-day confirmation | monthly EW | trend half | +14.8% | +60.9% | +111.6% | +34.2% | +46.8% |  | +53.6% |
| G11.G67 | daily, 5-day confirmation | monthly EW | none | +15.1% | +89.7% | +153.4% | +51.7% | +67.5% |  | +75.5% |
| G11.G67 | daily, 5-day confirmation, list join | drift | storm | +15.2% | +71.9% | +116.8% | +51.2% | +68.6% |  | +64.7% |
| G11.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +14.6% | +72.4% | +112.4% | +52.3% | +65.5% |  | +63.5% |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.1% | +75.3% | +121.8% | +35.6% | +43.1% |  | +60.4% |
| G11.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.0% | +77.1% | +119.6% | +34.9% | +39.9% |  | +59.3% |
| G11.G67 | month-end | drift | storm | +24.1% | +58.5% | +114.7% | +59.5% | +67.6% |  | +64.9% |
| G11.G67 | month-end | monthly EW | storm | +23.7% | +59.0% | +107.5% | +61.1% | +63.2% |  | +62.9% |
| G11.G67 | month-end | monthly EW | storm + trend half | +21.9% | +38.6% | +83.8% | +53.5% | +45.8% |  | +48.7% |
| G11.G67 | month-end | monthly EW | storm + trend out | +20.1% | +20.4% | +62.3% | +46.0% | +29.3% |  | +35.6% |
| G11.G67 | month-end | monthly EW | trend half | +23.7% | +42.4% | +96.1% | +56.3% | +50.8% |  | +53.9% |
| G11.G67 | month-end | monthly EW | none | +27.2% | +67.4% | +135.2% | +67.3% | +74.0% |  | +74.2% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -25.8% | -24.2% | -22.8% | -29.4% | -28.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.5% | -25.0% | -22.9% | -27.2% | -25.7% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.5% | -25.0% | -22.9% | -27.2% | -25.7% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.1% | -24.9% | -26.3% | -27.3% | -30.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -23.9% | -25.2% | -27.1% | -26.4% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.0% | -25.2% | -26.0% | -26.9% | -32.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -26.9% | -25.2% | -24.8% | -26.8% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.1% | -25.8% | -24.7% | -28.7% | -30.0% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.4% | -21.5% | -22.6% | -25.8% | -25.7% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.6% | -17.3% | -22.6% | -23.6% | -25.4% |
| G15.Q75.G67 | trend half | -23.8% | -28.3% | -26.1% | -27.6% | -26.0% | -25.7% |
| G15.Q75.G67 | none | -43.6% | -28.8% | -34.8% | -31.2% | -28.6% | -28.4% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.4% | -16.9% | -21.4% | -22.4% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.2% | -19.1% | -22.6% | -25.1% | -26.8% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -13.6% | -19.4% | -16.9% | -27.3% | -22.4% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.6% | -21.5% | -18.0% | -19.5% | -19.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -24.9% | -25.7% | -22.6% | -28.2% | -28.4% |
| G15.U75.G67 | storm | -4.4% | -23.2% | -23.9% | -20.4% | -28.0% | -27.1% |
| G15.U75.G67 | storm [executed one close later] | -7.2% | -24.1% | -22.3% | -20.5% | -29.5% | -26.3% |
| G15.U75.G67 | storm + trend half | -2.2% | -26.1% | -20.6% | -20.4% | -25.5% | -24.4% |
| G15.U75.G67 | storm + trend out | 0.0% | -29.7% | -17.4% | -20.4% | -23.1% | -24.4% |
| G15.U75.G67 | trend half | -29.7% | -27.8% | -26.6% | -27.3% | -25.8% | -24.4% |
| G15.U75.G67 | none | -52.0% | -26.8% | -35.4% | -33.3% | -28.6% | -27.1% |
| G11.G67 | storm | -4.4% | -25.0% | -24.8% | -25.8% | -28.9% | -30.7% |
| G11.G67 | storm [executed one close later] | -7.2% | -26.1% | -23.5% | -27.1% | -30.2% | -30.5% |
| G11.G67 | storm + trend half | -2.2% | -28.3% | -20.6% | -25.8% | -26.5% | -27.5% |
| G11.G67 | storm + trend out | 0.0% | -32.3% | -16.5% | -25.8% | -24.2% | -26.5% |
| G11.G67 | trend half | -23.6% | -29.5% | -25.8% | -34.2% | -26.7% | -27.5% |
| G11.G67 | none | -42.3% | -27.5% | -34.8% | -42.2% | -29.4% | -30.7% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 35; median capture 40%, median share of time held 44%, median round trips 7, median re-buy price vs the previous exit +23.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 38% | +7747% | +20% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 40% | +5612% | +560% | 47% | -82% | -19% | +231% | +39% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1328% | 75% | -72% | +36% | +306% | +59% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 30% | +3268% | +155% | 27% | -64% | -17% | +97% | +19% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 27% | +2740% | -31% | -11% | -54% | -18% | +42% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 26% | +1982% | +75% | 18% | -59% | -16% | +45% | +20% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 44% | +1826% | +137% | 29% | -51% | -19% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 10 | 65% | +1682% | +318% | 50% | -39% | -23% | +250% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +7% | 3% | -58% | -9% | +23% | +539% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 38% | +1061% | +17% | 7% | -31% | -15% | +57% | +15% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 9 | 59% | +1015% | +239% | 51% | -51% | -14% | +104% | +16% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 2 | 31% | +816% | +45% | 17% | -48% | -28% | +102% | +530% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 40%, median share of time held 47%, median round trips 8, median re-buy price vs the previous exit +19.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 7 | 20% | +25288% | +9% | 2% | -48% | -17% | +67% | +32% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 8 | 41% | +6313% | +474% | 42% | -82% | -21% | +231% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1328% | 75% | -72% | +36% | +306% | +59% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 29% | +2740% | -26% | -9% | -54% | -18% | +42% | +15% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 7 | 70% | +2223% | +871% | 72% | -47% | -10% | +255% | +11% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 26% | +1982% | +75% | 18% | -59% | -16% | +45% | +20% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 11 | 68% | +1682% | +268% | 45% | -39% | -23% | +250% | +18% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 10 | 55% | +1061% | +130% | 34% | -31% | -15% | +74% | +16% |
| UTHR | 2008-06-27 → 2026-07-01 | 18.0 | 8 | 24% | +1035% | +142% | 36% | -60% | -8% | +59% | +31% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 9 | 59% | +1015% | +239% | 51% | -51% | -14% | +104% | +16% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 41%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +37.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 7 | 51% | +7870% | +597% | 44% | -63% | -10% | +239% | +21% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 63% | +5612% | +288% | 34% | -82% | -10% | +149% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 44% | +3729% | +909% | 63% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 34% | +3376% | +1183% | 72% | -72% | +22% | +306% | +70% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 53% | +3214% | +351% | 43% | -64% | -17% | +158% | +26% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 5 | 19% | +2816% | -20% | -7% | -48% | -12% | +2% | +170% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 34% | +2380% | +307% | 44% | -44% | -5% | +324% | +163% |
| ULTA | 2010-02-26 → 2023-07-31 | 13.4 | 7 | 58% | +2354% | +437% | 53% | -65% | -23% | +401% | +28% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 34% | +1648% | +169% | 35% | -41% | +10% | +61% | +159% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +83% | 21% | -64% | -9% | +50% | +28% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 10 | 67% | +1479% | +338% | 54% | -70% | -8% | +141% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| NOW | 2015-01-15 → 2025-09-30 | 10.7 | 5 | 75% | +1346% | +862% | 85% | -51% | -14% | +609% | +15% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| ISRG | 2008-02-07 → 2025-09-30 | 17.6 | 6 | 28% | +1248% | +51% | 16% | -76% | -17% | +36% | +17% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 33% | +1244% | +45% | 14% | -58% | -24% | +71% | +96% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 40%, median share of time held 53%, median round trips 4, median re-buy price vs the previous exit +30.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| TDG | 2008-01-03 → 2025-09-30 | 17.7 | 6 | 41% | +7870% | +541% | 42% | -63% | -12% | +239% | +20% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 65% | +7747% | +811% | 51% | -69% | -16% | +196% | +17% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 63% | +5612% | +288% | 34% | -82% | -10% | +149% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 5 | 42% | +3732% | +910% | 63% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 51% | +3634% | -17% | -5% | -66% | -41% | +54% | +617% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 34% | +3376% | +1183% | 72% | -72% | +22% | +306% | +70% |
| AMZN | 2008-01-02 → 2021-10-04 | 13.8 | 7 | 53% | +3214% | +351% | 43% | -64% | -17% | +158% | +26% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 39% | +2740% | +42% | 10% | -54% | -18% | +170% | +13% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 6 | 52% | +2082% | +25% | 7% | -60% | -44% | +167% | +40% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 11 | 61% | +1826% | +220% | 39% | -51% | -19% | +111% | +16% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 75% | +1682% | +443% | 59% | -39% | -23% | +401% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 5 | 21% | +1625% | +65% | 17% | -64% | -9% | +55% | +45% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 60% | +1479% | +282% | 49% | -70% | -8% | +142% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 58% | +1443% | +236% | 44% | -48% | -23% | +130% | +27% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| ISRG | 2008-02-07 → 2025-09-30 | 17.6 | 6 | 22% | +1248% | +13% | 5% | -76% | -17% | +36% | +17% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 3 | 13% | +1244% | -15% | -6% | -58% | -24% | +23% | +553% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 2 | 33% | +1156% | +228% | 47% | -44% | -5% | +247% | +283% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 7 | 70% | +1153% | +256% | 50% | -47% | -8% | +56% | +23% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 38% | +1061% | +17% | 7% | -31% | -15% | +57% | +15% |
| NOW | 2015-11-24 → 2025-09-30 | 9.9 | 4 | 75% | +961% | +763% | 91% | -51% | -14% | +609% | +11% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 41; median capture 37%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 60% | +5612% | +292% | 34% | -82% | -10% | +151% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 35% | +3634% | -28% | -9% | -66% | -17% | +13% | +223% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 26% | +3376% | +1272% | 74% | -72% | +31% | +306% | +63% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 43% | +3268% | +250% | 36% | -64% | -17% | +115% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 35% | +2783% | +176% | 30% | -59% | -13% | +101% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +349% | 46% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 54% | +1826% | +201% | 37% | -51% | -19% | +104% | +12% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 70% | +1682% | +560% | 66% | -39% | -23% | +389% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +58% | 16% | -64% | -9% | +55% | +45% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 59% | +1303% | +378% | 59% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 28% | +1156% | +162% | 38% | -44% | -5% | +71% | +154% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 38% | +1061% | +17% | 7% | -31% | -15% | +57% | +15% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 6 | 66% | +1015% | +529% | 76% | -51% | -14% | +474% | +12% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 42%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +29.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 48% | +7747% | +378% | 36% | -69% | -23% | +131% | +14% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 54% | +5612% | +527% | 45% | -82% | -10% | +173% | +69% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | -24% | -7% | -66% | -16% | +13% | +221% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 26% | +3376% | +1272% | 74% | -72% | +31% | +306% | +63% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 43% | +3268% | +250% | 36% | -64% | -17% | +115% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 35% | +2783% | +176% | 30% | -59% | -13% | +101% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +349% | 46% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 54% | +1826% | +201% | 37% | -51% | -19% | +104% | +12% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +179% | 35% | -38% | +18% | +136% | +571% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 70% | +1682% | +560% | 66% | -39% | -23% | +389% | +26% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +58% | 16% | -64% | -9% | +55% | +45% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +5% | 2% | -58% | -9% | +23% | +540% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 4 | 25% | +1156% | +76% | 22% | -44% | -7% | +62% | +49% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 38% | +1061% | +17% | 7% | -31% | -15% | +57% | +15% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 6 | 66% | +1015% | +529% | 76% | -51% | -14% | +474% | +12% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 36%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +29.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 44% | +7747% | +123% | 18% | -69% | -28% | +74% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 53% | +5612% | +536% | 46% | -82% | -10% | +173% | +69% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 31% | +3999% | +1% | 0% | -59% | -27% | +45% | +37% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 24% | +3376% | +1234% | 73% | -72% | +27% | +306% | +66% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 7 | 38% | +3268% | +308% | 40% | -64% | -17% | +139% | +32% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 39% | +2740% | +85% | 18% | -54% | -29% | +251% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| ULTA | 2010-02-26 → 2023-05-31 | 13.3 | 7 | 53% | +2161% | +478% | 56% | -65% | -23% | +384% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 56% | +1626% | +116% | 27% | -77% | -20% | +134% | +25% |
| TDG | 2008-01-03 → 2020-03-16 | 12.2 | 6 | 56% | +1601% | +340% | 52% | -49% | -37% | +227% | +22% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 57% | +1479% | +251% | 45% | -70% | -18% | +144% | +19% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 21% | +1303% | +94% | 25% | -64% | -9% | +61% | +28% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 23% | +1250% | +84% | 23% | -58% | -9% | +41% | +37% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ODFL | 2013-05-14 → 2023-05-09 | 10.0 | 2 | 22% | +1080% | +65% | 20% | -38% | -6% | +76% | +613% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 38% | +1061% | +17% | 7% | -31% | -15% | +57% | +15% |
| NOW | 2015-11-24 → 2025-07-16 | 9.6 | 8 | 60% | +1015% | +278% | 55% | -51% | -14% | +104% | +19% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 18, 2009: 25, 2010: 24, 2011: 29, 2012: 35, 2013: 26, 2014: 32, 2015: 38, 2016: 29, 2017: 27, 2018: 30, 2019: 34, 2020: 31, 2021: 43, 2022: 39, 2023: 26, 2024: 40, 2025: 47, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2008-11-30 | 2025-08-31 | 86 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-30 | 2021-08-31 | 83 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| BKNG | 2008-11-30 | 2025-09-30 | 81 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-08-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| CPRT | 2008-11-30 | 2024-10-31 | 70 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| FTNT | 2012-02-29 | 2023-03-31 | 69 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-30 | 2026-05-31 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2008-11-30 | 2022-10-31 | 66 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| ULTA | 2010-05-31 | 2023-06-30 | 64 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| NOW | 2014-12-31 | 2025-07-31 | 63 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| AVGO | 2015-04-30 | 2026-12-31 | 62 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 62 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| ISRG | 2008-11-30 | 2025-08-31 | 50 | 2008, 2009, 2010, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| HEI | 2011-08-31 | 2023-09-29 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| GILD | 2008-11-30 | 2015-12-31 | 46 | 2008, 2009, 2013, 2014, 2015 |
| ADBE | 2017-01-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NFLX | 2011-04-29 | 2019-10-31 | 46 | 2011, 2014, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| URI | 2013-07-31 | 2025-05-30 | 44 | 2013, 2014, 2015, 2023, 2024, 2025 |
| ODFL | 2012-01-31 | 2023-12-31 | 44 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-08-30 | 43 | 2008, 2009, 2014, 2015, 2019 |
| MA | 2009-04-30 | 2020-11-30 | 42 | 2009, 2012, 2013, 2019, 2020 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 40 | 2014, 2015, 2017, 2018, 2021 |
| MNST | 2011-10-31 | 2026-12-31 | 40 | 2011, 2012, 2013, 2015, 2016, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| STZ | 2014-06-30 | 2017-04-30 | 35 | 2014, 2015, 2016, 2017 |
| UTHR | 2008-11-30 | 2016-03-31 | 35 | 2008, 2009, 2010, 2014, 2015, 2016 |
| KLAC | 2020-06-30 | 2023-03-31 | 34 | 2020, 2021, 2022, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 13, 2009: 17, 2010: 13, 2011: 18, 2012: 21, 2013: 17, 2014: 21, 2015: 31, 2016: 23, 2017: 19, 2018: 25, 2019: 24, 2020: 20, 2021: 31, 2022: 26, 2023: 12, 2024: 26, 2025: 35, 2026: 30. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-08-31 | 83 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| BKNG | 2008-11-30 | 2025-03-31 | 71 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| MELI | 2010-08-31 | 2024-11-29 | 71 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2010-05-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| NOW | 2018-06-29 | 2025-07-31 | 52 | 2018, 2019, 2020, 2021, 2024, 2025 |
| CPRT | 2009-02-27 | 2020-10-30 | 48 | 2009, 2017, 2018, 2019, 2020 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NFLX | 2011-04-29 | 2019-10-31 | 46 | 2011, 2014, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-08-31 | 45 | 2012, 2013, 2015, 2016, 2020, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| MPWR | 2015-11-30 | 2022-10-31 | 42 | 2015, 2016, 2017, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-04-29 | 39 | 2012, 2013, 2014, 2015, 2016 |
| ISRG | 2008-11-30 | 2025-08-31 | 38 | 2008, 2009, 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| ILMN | 2008-11-30 | 2019-06-30 | 37 | 2008, 2009, 2014, 2015, 2019 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| UTHR | 2008-11-30 | 2016-02-29 | 34 | 2008, 2009, 2010, 2014, 2015, 2016 |
| ODFL | 2012-08-31 | 2023-05-31 | 33 | 2012, 2013, 2014, 2015, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| CMG | 2010-09-30 | 2015-05-31 | 31 | 2010, 2011, 2012, 2014, 2015 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-05-30 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| MTZ | 2009-12-31 | 2026-11-30 | 28 | 2009, 2010, 2012, 2013, 2014, 2017, 2018, 2026 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ADBE | 2018-07-31 | 2021-07-30 | 27 | 2018, 2019, 2020, 2021 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 25 | 2015, 2017, 2018, 2021 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 14, 2010: 13, 2011: 17, 2012: 16, 2013: 14, 2014: 20, 2015: 20, 2016: 16, 2017: 18, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2024-06-30 | 50 | 2008, 2009, 2010, 2011, 2012, 2014, 2024 |
| ULTA | 2010-05-31 | 2017-06-30 | 50 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-11-30 | 49 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NFLX | 2011-04-29 | 2019-04-30 | 39 | 2011, 2014, 2016, 2017, 2018, 2019 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| CPRT | 2009-02-27 | 2020-10-30 | 35 | 2009, 2017, 2018, 2019, 2020 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2025-11-30 | 33 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AAPL | 2008-11-30 | 2015-10-30 | 30 | 2008, 2010, 2011, 2012, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ODFL | 2012-08-31 | 2023-05-31 | 25 | 2012, 2013, 2014, 2022, 2023 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| CMG | 2010-09-30 | 2012-07-31 | 23 | 2010, 2011, 2012 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| CNC | 2012-04-30 | 2016-06-30 | 23 | 2012, 2014, 2015, 2016 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2015-03-31 | 21 | 2008, 2009, 2010, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| WAB | 2008-11-30 | 2013-11-29 | 19 | 2008, 2009, 2012, 2013 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 14, 2010: 13, 2011: 17, 2012: 16, 2013: 14, 2014: 20, 2015: 20, 2016: 16, 2017: 18, 2018: 21, 2019: 14, 2020: 17, 2021: 15, 2022: 15, 2023: 12, 2024: 19, 2025: 19, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2024-06-30 | 50 | 2008, 2009, 2010, 2011, 2012, 2014, 2024 |
| ULTA | 2010-05-31 | 2017-06-30 | 50 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-11-30 | 49 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NFLX | 2011-04-29 | 2019-04-30 | 39 | 2011, 2014, 2016, 2017, 2018, 2019 |
| NVDA | 2017-07-31 | 2025-07-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| MELI | 2010-08-31 | 2021-04-30 | 38 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| CPRT | 2009-02-27 | 2020-10-30 | 35 | 2009, 2017, 2018, 2019, 2020 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2025-11-30 | 33 | 2015, 2016, 2017, 2025 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AAPL | 2008-11-30 | 2015-10-30 | 30 | 2008, 2010, 2011, 2012, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 30 | 2015, 2018, 2019, 2023, 2024, 2025 |
| TWLO | 2019-03-31 | 2021-08-31 | 29 | 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2020-11-30 | 28 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 26 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MPWR | 2015-11-30 | 2022-09-30 | 26 | 2015, 2016, 2017, 2021, 2022 |
| ODFL | 2012-08-31 | 2023-05-31 | 25 | 2012, 2013, 2014, 2022, 2023 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| TDG | 2012-01-31 | 2020-02-28 | 25 | 2012, 2013, 2020 |
| REGN | 2012-12-31 | 2016-01-31 | 25 | 2012, 2013, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| CMG | 2010-09-30 | 2012-07-31 | 23 | 2010, 2011, 2012 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| CNC | 2012-04-30 | 2016-06-30 | 23 | 2012, 2014, 2015, 2016 |
| NTRA | 2021-01-31 | 2026-10-30 | 22 | 2021, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2015-03-31 | 21 | 2008, 2009, 2010, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-08-31 | 21 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 21 | 2015, 2020, 2021, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| WAB | 2008-11-30 | 2013-11-29 | 19 | 2008, 2009, 2012, 2013 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| DLTR | 2010-01-31 | 2012-07-31 | 18 | 2010, 2011, 2012 |
| PANW | 2015-11-30 | 2023-03-31 | 18 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| META | 2015-12-31 | 2017-04-30 | 17 | 2015, 2016, 2017 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 20, 2010: 19, 2011: 18, 2012: 18, 2013: 20, 2014: 19, 2015: 18, 2016: 19, 2017: 18, 2018: 22, 2019: 15, 2020: 17, 2021: 19, 2022: 23, 2023: 23, 2024: 22, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-05-31 | 2023-04-30 | 53 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| DXCM | 2014-01-31 | 2020-12-31 | 49 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2014-05-30 | 44 | 2008, 2009, 2010, 2011, 2012, 2014 |
| NVDA | 2017-04-30 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ANET | 2017-08-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| REGN | 2011-07-31 | 2023-10-31 | 37 | 2011, 2012, 2013, 2014, 2015, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| AMZN | 2009-01-30 | 2018-09-30 | 35 | 2009, 2010, 2011, 2016, 2017, 2018 |
| TDG | 2008-12-31 | 2024-02-29 | 34 | 2008, 2009, 2010, 2012, 2013, 2019, 2020, 2024 |
| MELI | 2010-08-31 | 2021-01-31 | 34 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 34 | 2013, 2014, 2020, 2021, 2022 |
| NFLX | 2011-04-29 | 2019-02-28 | 32 | 2011, 2014, 2016, 2018, 2019 |
| AXON | 2013-09-30 | 2025-06-30 | 31 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| PANW | 2015-05-31 | 2024-01-31 | 31 | 2015, 2016, 2022, 2023, 2024 |
| VEEV | 2017-03-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 29 | 2008, 2009, 2014, 2015 |
| AVGO | 2015-04-30 | 2025-11-30 | 28 | 2015, 2016, 2017, 2024, 2025 |
| GILD | 2008-11-30 | 2014-10-31 | 28 | 2008, 2009, 2013, 2014 |
| MNST | 2011-10-31 | 2016-05-31 | 25 | 2011, 2012, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| TEAM | 2018-06-29 | 2020-05-31 | 24 | 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TWLO | 2019-03-31 | 2021-07-30 | 23 | 2019, 2020, 2021 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 21 | 2014, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| CMG | 2010-10-31 | 2012-06-29 | 20 | 2010, 2011, 2012 |
| FTNT | 2012-02-29 | 2022-10-31 | 19 | 2012, 2015, 2019, 2022 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| VRT | 2024-04-30 | 2026-11-30 | 19 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 18 | 2008, 2010, 2011, 2012 |
| META | 2014-09-30 | 2024-10-31 | 18 | 2014, 2015, 2016, 2017, 2024 |
| TSCO | 2011-08-31 | 2023-02-28 | 18 | 2011, 2012, 2013, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| FFIV | 2010-02-28 | 2011-06-30 | 17 | 2010, 2011 |
| NOW | 2018-10-31 | 2020-10-30 | 17 | 2018, 2019, 2020 |
| ZS | 2020-06-30 | 2022-02-28 | 17 | 2020, 2021, 2022 |
| HEI | 2017-08-31 | 2023-09-29 | 17 | 2017, 2018, 2019, 2023 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 14 | 8 / 6 | 42% | 7.1% | 57% | +12.8% | +11.1% | 6 | 7 | 4 | 0 | 85 |
| 2020-02-19 | 22 | 17 / 5 | 37% | 7.7% | 59% | +19.4% | +20.6% | 9 | 13 | 7 | 6 | 20 |
| 2025-02-19 | 24 | 16 / 8 | 42% | 5.3% | 46% | +18.9% | -1.6% | 13 | 11 | 8 | 8 | 38 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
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
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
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
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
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
| AVGO | 2016 | 2010-06-30 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
| SMCI | 2023 | 2008-01-31 | 2010-02-28 | +7815% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2010-03-31 | +14738% |
| FICO | 2021 | 2016-01-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-02-29 | 2008-08-31 | +2407% |
| CLS.TO | 2024 | no fundamentals | – |  |
| SHOP.TO | 2017 | no fundamentals | – |  |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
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

- FMP symbols requested: 535; with income statements: 530; with ≥ 40 quarters (10y): 471; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 530; median quarters per ticker: 120; earliest usable quarter overall: 1986-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
