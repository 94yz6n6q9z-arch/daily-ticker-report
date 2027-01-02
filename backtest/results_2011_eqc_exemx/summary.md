# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:52 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1574 tickers with prices · 1668 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15945 | +0.4% | +1.3% | +3.0% | +7.8% | 49% | +21.0% | +2.1% |
| 2 | 16483 | +0.2% | +0.6% | +1.4% | +3.5% | 47% | +16.9% | -2.1% |
| 3 | 16671 | +0.3% | +0.7% | +1.2% | +2.9% | 48% | +16.3% | -2.7% |
| 4 | 16888 | +0.2% | +0.6% | +1.2% | +2.5% | 48% | +15.8% | -3.1% |
| 5 | 16957 | +0.3% | +0.8% | +1.5% | +3.5% | 50% | +16.8% | -2.2% |
| 6 | 16881 | +0.5% | +1.4% | +2.9% | +6.0% | 52% | +19.4% | +0.4% |
| 7 | 16691 | +0.3% | +1.0% | +2.3% | +5.6% | 52% | +19.0% | -0.1% |
| 8 | 16680 | +0.6% | +1.7% | +3.7% | +7.3% | 52% | +20.7% | +1.6% |
| 9 | 16489 | +0.5% | +1.6% | +3.6% | +8.2% | 53% | +21.5% | +2.5% |
| 10 | 16015 | +0.8% | +2.4% | +4.9% | +9.6% | 54% | +22.9% | +3.9% |

Top decile minus bottom decile, 12M excess return: **+1.8 pp**; rank correlation of decile vs 12M excess: **0.56**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 153046 | 14.3% | 3.8% | 5.4% |
| Score decile 10 | 14830 | 19.7% | 5.7% | 8.0% |
| Score decile 1 | 14696 | 17.4% | 5.4% | 6.5% |
| Score top quintile ∩ buy state | 10704 | 20.3% | 6.2% | 7.3% |
| Score top decile ∩ buy state | 5587 | 21.4% | 6.9% | 8.1% |
| Financials lane top decile ∩ buy state | 952 | 18.4% | 2.1% | 5.1% |
| Current gates proxy | 13884 | 18.0% | 5.9% | 8.2% |
| Inflection (buy state + accelerating growth) | 18963 | 17.6% | 5.2% | 6.3% |
| Score top quintile ∩ buy state OR Inflection | 23958 | 17.6% | 4.9% | 6.0% |
| Buy state, any score (all tickers) | 61803 | 14.9% | 4.0% | 5.6% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +10.8% / 57% (n=7847)
- 2020–22: +5.1% / 49% (n=3309)
- 2023–26: +11.0% / 49% (n=3674)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 86361 | +0.5% / +0.1% | 50% | +1.3% / +0.2% | 51% | +6.4% / +0.1% | 50% | +0.1% | +0.5% |
| Caution | 42721 | +0.2% / +0.0% | 50% | +0.6% / -0.3% | 49% | +3.2% / -1.4% | 48% | -0.1% | -1.7% |
| Ignition | 34 | +2.9% / +2.0% | 59% | +5.8% / -0.0% | 50% | +18.6% / +1.7% | 52% | +2.4% | +14.2% |
| Pullback-buy | 584 | +0.4% / -1.0% | 46% | +2.8% / +0.2% | 51% | +12.1% / -1.3% | 49% | +0.3% | +7.0% |
| Breakout | 8606 | +0.5% / -0.1% | 50% | +1.2% / -0.4% | 49% | +7.0% / +0.2% | 50% | +0.2% | +2.9% |
| Confirmed trend | 57493 | +0.5% / -0.0% | 50% | +1.3% / -0.1% | 50% | +6.1% / -0.0% | 50% | +0.2% | +1.9% |
| Base | 62032 | +0.1% / -0.1% | 49% | +0.5% / -0.3% | 49% | +2.4% / -1.2% | 48% | -0.2% | -1.7% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 9163 | +0.6% | +1.8% | +8.5% | 54% |
| Caution | 5240 | +0.5% | +2.0% | +8.3% | 53% |
| Pullback-buy | 121 | +2.0% | +4.1% | +20.3% | 56% |
| Breakout | 1428 | +0.6% | +1.6% | +10.2% | 54% |
| Confirmed trend | 9800 | +0.9% | +2.6% | +11.0% | 54% |
| Base | 6774 | +0.6% | +1.3% | +6.2% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +6.8% | +27.9% | 0.40 | -67.0% | 52% | 7 |
| Financials lane: top quintile ∩ Buy state | +10.0% | +20.2% | 0.59 | -56.5% | 60% | 12 |
| Score top decile | +23.4% | +16.7% | 1.35 | -31.7% | 66% | 89 |
| Score top quintile ∩ Buy state | +24.3% | +16.7% | 1.39 | -26.9% | 68% | 63 |
| Score top decile ∩ Buy state | +27.1% | +17.3% | 1.49 | -21.7% | 68% | 33 |
| Score top decile ∩ Confirmed trend | +28.4% | +17.4% | 1.54 | -23.0% | 70% | 28 |
| Buy state only (all tickers) | +18.0% | +13.8% | 1.28 | -21.3% | 72% | 369 |
| Inflection (buy state + accelerating growth) | +21.9% | +15.5% | 1.36 | -21.3% | 67% | 113 |
| Score top quintile ∩ Buy state OR Inflection | +21.5% | +15.1% | 1.38 | -21.8% | 68% | 142 |
| Current gates proxy (beat≥2Q, rev≥20%) | +24.9% | +16.9% | 1.41 | -22.3% | 68% | 88 |
| 12-1 momentum top decile (all) | +26.6% | +18.3% | 1.39 | -24.0% | 71% | 142 |
| Scored universe (equal weight) | +17.9% | +14.4% | 1.22 | -24.2% | 68% | 915 |
| All tickers (equal weight) | +16.9% | +14.5% | 1.15 | -24.9% | 68% | 1424 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +25.8% | +16.8% | 1.46 | -21.3% | 64% | 33 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +27.3% | +16.9% | 1.52 | -18.2% | 67% | 28 |
| Score top decile + NDX storm-warning regime | +23.2% | +15.0% | 1.47 | -17.5% | 63% | 89 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +22.0% | +14.7% | 1.44 | -17.4% | 64% | 113 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.8% | +12.9% | 1.35 | -17.2% | 65% | 915 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.0% | +17.1% | 1.46 | -19.0% | 64% | 33 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +27.5% | +17.1% | 1.52 | -16.3% | 67% | 28 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.4% | +15.2% | 1.47 | -18.1% | 63% | 89 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +22.0% | +14.9% | 1.42 | -19.0% | 64% | 113 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.9% | +13.2% | 1.32 | -21.6% | 66% | 915 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2397** across 1165 tickers (1821 episodes in names with fundamentals). Median gain 172%, median length 577 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2397 | 94% | **80%** | 49% | 50% |
| Technical buy state (any) | with fundamentals | 1821 | 95% | **80%** | 49% | 50% |
| Score top quintile | with fundamentals | 1821 | 51% | **41%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 1821 | 43% | **31%** | 19% | 37% |
| Current gates proxy | with fundamentals | 1821 | 32% | **22%** | 15% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1821 | 75% | **54%** | 30% | 40% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1821 | 80% | **60%** | 34% | 42% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2334): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 132 | 32% | 49% | 56% | 89% |
| 2013 | 78 | 40% | 35% | 50% | 88% |
| 2014 | 40 | 48% | 38% | 62% | 90% |
| 2015 | 37 | 51% | 78% | 84% | 95% |
| 2016 | 127 | 32% | 68% | 71% | 88% |
| 2017 | 52 | 48% | 65% | 71% | 87% |
| 2018 | 43 | 56% | 77% | 79% | 91% |
| 2019 | 96 | 52% | 62% | 72% | 86% |
| 2020 | 543 | 19% | 45% | 49% | 71% |
| 2021 | 12 | 17% | 50% | 50% | 58% |
| 2022 | 192 | 41% | 58% | 61% | 70% |
| 2023 | 145 | 37% | 68% | 72% | 90% |
| 2024 | 149 | 40% | 69% | 77% | 89% |
| 2025 | 151 | 15% | 50% | 52% | 82% |
| 2026 | 23 | 0% | 4% | 4% | 9% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-04-30 | 4% | 2022-07-29 | 37% | yes | -28% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-10-31 | 22% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| CGPOWER.NS | 2019-11-18 | 2024-10-11 | +4843% | 2023-05-31 | 2% | 2020-11-30 | 36% | yes | -17% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| GVT&D.NS | 2022-05-19 | 2026-06-19 | +4258% | 2024-07-31 | 5% | 2023-06-30 | 49% | yes | -25% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2020-03-31 | 15% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |
| 000150.KS | 2022-09-28 | 2026-06-01 | +2799% | – |  | 2025-07-31 | 9% | yes | -34% |
| 010120.KS | 2022-08-05 | 2026-05-07 | +2716% | – |  | 2023-04-28 | 88% | yes | -41% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LONN.SW | 2012-05-22 | 2021-09-06 | +2599% | 2014-08-29 | 29% | 2012-12-31 | 71% | yes | -21% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| SRT3.DE | 2014-08-20 | 2021-09-08 | +2500% | 2016-02-29 | 40% | 2015-06-30 | 57% | yes | -24% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +24.2% | -36.0% | 2026-11-23 | 1.35 | 2349 | 37% | +8.2% | -2.6% | 7% | 0% | 59 / 97 | 41.5 | 75 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -33.6% | 2026-11-23 | 1.36 | 2349 | 37% | +8.2% | -2.6% | 7% | 0% | 59 / 97 | 41.5 | 75 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -27.3% | 2026-11-23 | 1.42 | 2101 | 38% | +8.7% | -2.3% | 7% | 0% | 74 / 104 | 39.8 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.5% | -30.1% | 2026-11-20 | 1.40 | 1441 | 42% | +12.5% | -3.1% | 10% | 1% | 99 / 141 | 37.1 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.3% | -27.5% | 2026-11-20 | 1.41 | 1441 | 42% | +12.5% | -3.1% | 10% | 1% | 99 / 141 | 37.1 | 75 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -25.5% | 2023-03-13 | 1.38 | 1324 | 42% | +10.9% | -3.3% | 10% | 0% | 99 / 141 | 34.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.0% | -28.6% | 2026-11-20 | 1.48 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -25.9% | 2023-03-13 | 1.50 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -27.2% | 2023-03-13 | 1.49 | 1179 | 47% | +16.3% | -1.5% | 13% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -25.4% | 2023-03-13 | 1.43 | 1132 | 45% | +13.1% | -2.5% | 12% | 0% | 118 / 161 | 33.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.4% | -25.5% | 2018-12-24 | 1.51 | 1431 | 46% | +15.5% | -2.0% | 12% | 1% | 125 / 171 | 44.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.7% | -25.3% | 2018-12-24 | 1.54 | 1482 | 46% | +15.5% | -1.7% | 12% | 1% | 127 / 173 | 46.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.6% | -24.1% | 2026-11-20 | 1.52 | 1169 | 49% | +27.5% | -0.6% | 16% | 4% | 184 / 317 | 67.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.8% | -24.8% | 2026-11-20 | 1.49 | 1108 | 47% | +22.5% | -1.7% | 15% | 3% | 157 / 268 | 54.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.0% | -27.0% | 2018-12-24 | 1.49 | 1182 | 47% | +17.0% | -1.7% | 12% | 2% | 130 / 183 | 39.5 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.1% | -26.7% | 2018-12-24 | 1.52 | 1186 | 47% | +17.2% | -1.7% | 13% | 2% | 130 / 180 | 39.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.5% | -25.9% | 2018-12-24 | 1.53 | 1189 | 47% | +17.8% | -1.7% | 13% | 2% | 130 / 181 | 39.5 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -26.1% | 2018-12-24 | 1.53 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.0% | -28.0% | 2019-02-13 | 1.45 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.8% | -28.7% | 2022-06-13 | 1.49 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.1% | -34.3% | 2022-08-01 | 1.38 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.7% | -26.9% | 2023-03-13 | 1.37 | 1228 | 48% | +9.8% | -1.2% | 10% | 1% | 98 / 141 | 31.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.2% | -25.4% | 2023-03-13 | 1.44 | 1199 | 46% | +13.1% | -1.9% | 12% | 1% | 113 / 161 | 35.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +26.6% | -27.6% | 2023-02-24 | 1.51 | 998 | 44% | +15.2% | -2.7% | 11% | 1% | 112 / 161 | 29.4 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +26.1% | -25.9% | 2023-03-13 | 1.51 | 1149 | 46% | +16.1% | -1.9% | 12% | 1% | 124 / 170 | 35.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +26.4% | -26.3% | 2023-02-24 | 1.52 | 1044 | 45% | +16.3% | -2.5% | 12% | 1% | 122 / 169 | 32.3 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.8% | -26.8% | 2018-12-24 | 1.54 | 935 | 45% | +17.0% | -2.6% | 13% | 1% | 123 / 170 | 29.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +26.8% | -27.0% | 2023-02-24 | 1.51 | 699 | 48% | +17.9% | -1.2% | 13% | 1% | 126 / 173 | 22.1 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -24.5% | 2018-12-24 | 1.62 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -25.0% | 2018-12-24 | 1.62 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +22.1% | -22.8% | 2023-05-02 | 1.43 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.7% | -23.5% | 2023-02-21 | 1.47 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +22.4% | -26.2% | 2022-02-18 | 1.43 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.0% | -25.4% | 2019-01-14 | 1.46 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +33.1% | -29.9% | 2023-03-13 | 1.60 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.4% | -28.2% | 2023-02-24 | 1.51 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +27.8% | -27.6% | 2023-02-24 | 1.50 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.1% | -25.9% | 2023-03-13 | 1.50 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.3% | -25.9% | 2023-03-13 | 1.53 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.4% | -26.7% | 2020-04-03 | 1.61 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.5% | -25.9% | 2023-03-13 | 1.56 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.6% | -27.7% | 2020-04-03 | 1.63 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +31.5% | -27.5% | 2020-04-03 | 1.63 | 1343 | 45% | +16.4% | -2.4% | 12% | 1% | 113 / 160 | 38.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.4% | -25.9% | 2023-03-13 | 1.53 | 1374 | 46% | +15.9% | -1.9% | 11% | 1% | 103 / 151 | 37.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.8% | -27.1% | 2020-04-03 | 1.62 | 1374 | 46% | +15.9% | -1.9% | 11% | 1% | 103 / 151 | 37.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.0% | -28.2% | 2020-04-03 | 1.64 | 1374 | 46% | +15.9% | -1.9% | 11% | 1% | 103 / 151 | 37.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.2% | -27.9% | 2020-04-03 | 1.65 | 1374 | 46% | +15.9% | -1.9% | 11% | 1% | 103 / 151 | 37.6 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +26.4% | -29.3% | 2023-03-13 | 1.46 | 1220 | 45% | +15.8% | -2.5% | 12% | 1% | 125 / 171 | 37.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +32.6% | -29.3% | 2023-03-13 | 1.63 | 1220 | 45% | +15.8% | -2.5% | 12% | 1% | 125 / 171 | 37.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.9% | -25.9% | 2023-03-13 | 1.67 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +26.8% | -29.9% | 2023-03-13 | 1.43 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +28.2% | -29.9% | 2023-03-13 | 1.48 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.2% | -29.9% | 2023-03-13 | 1.47 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +26.8% | -29.9% | 2023-03-13 | 1.43 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +28.1% | -29.9% | 2023-03-13 | 1.48 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +27.1% | -26.3% | 2023-03-13 | 1.47 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +33.4% | -26.3% | 2023-03-13 | 1.64 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +34.8% | -26.3% | 2023-03-13 | 1.69 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +32.9% | -26.3% | 2023-03-13 | 1.67 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +33.4% | -26.3% | 2023-03-13 | 1.64 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.7% | -26.3% | 2023-03-13 | 1.68 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.6% | -26.3% | 2023-03-13 | 1.64 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.9% | -26.3% | 2023-03-13 | 1.67 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.5% | -26.3% | 2023-03-13 | 1.68 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +34.6% | -26.3% | 2023-03-13 | 1.68 | 1179 | 46% | +16.4% | -1.9% | 12% | 1% | 125 / 170 | 36.7 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +36.1% | -24.5% | 2018-12-24 | 1.78 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.9% | -24.5% | 2018-12-24 | 1.79 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +37.2% | -25.0% | 2018-12-24 | 1.76 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +36.3% | -24.5% | 2018-12-24 | 1.78 | 1381 | 47% | +18.8% | -1.4% | 13% | 1% | 123 / 168 | 42.5 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.1% | -24.5% | 2018-12-24 | 1.79 | 1381 | 47% | +18.8% | -1.4% | 13% | 1% | 123 / 168 | 42.5 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.1% | -26.3% | 2026-11-20 | 1.75 | 1346 | 47% | +19.1% | -1.6% | 13% | 1% | 129 / 175 | 43.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.9% | -26.3% | 2026-11-20 | 1.76 | 1346 | 47% | +19.1% | -1.6% | 13% | 1% | 129 / 175 | 43.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +35.5% | -27.8% | 2026-11-20 | 1.73 | 1374 | 47% | +18.9% | -1.7% | 13% | 1% | 128 / 174 | 43.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.3% | -27.8% | 2026-11-20 | 1.74 | 1374 | 47% | +18.9% | -1.7% | 13% | 1% | 128 / 174 | 43.8 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +36.1% | -24.5% | 2018-12-24 | 1.75 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +35.6% | -25.0% | 2018-12-24 | 1.73 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.2% | -24.5% | 2018-12-24 | 1.78 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +36.8% | -25.0% | 2018-12-24 | 1.76 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +37.7% | -24.5% | 2018-12-24 | 1.79 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.3% | -25.0% | 2018-12-24 | 1.77 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.8% | -24.5% | 2018-12-24 | 1.79 | 1376 | 47% | +18.2% | -1.4% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.3% | -25.0% | 2018-12-24 | 1.77 | 1376 | 48% | +17.9% | -1.1% | 13% | 1% | 124 / 168 | 42.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.5% | -31.3% | 2026-11-20 | 1.47 | 1362 | 47% | +16.3% | -1.4% | 12% | 1% | 128 / 173 | 43.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.4% | -25.8% | 2026-11-20 | 1.50 | 1362 | 47% | +16.3% | -1.4% | 12% | 1% | 128 / 173 | 43.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -25.6% | 2026-11-20 | 1.47 | 1372 | 46% | +13.8% | -2.1% | 11% | 0% | 120 / 163 | 40.9 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.5% | -33.7% | 2020-03-23 | 1.37 | 1362 | 47% | +16.3% | -1.4% | 12% | 1% | 128 / 173 | 43.2 | 75 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.2% | -26.0% | 2023-03-13 | 1.68 | 1362 | 47% | +16.3% | -1.4% | 12% | 1% | 128 / 173 | 43.2 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -31.8% | 2026-11-23 | 1.36 | 1107 | 44% | +13.5% | -3.1% | 11% | 1% | 117 / 158 | 32.0 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -28.7% | 2026-11-20 | 1.38 | 1107 | 44% | +13.5% | -3.1% | 11% | 1% | 117 / 158 | 32.0 | 75 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -28.4% | 2026-11-23 | 1.40 | 1029 | 46% | +12.9% | -2.3% | 11% | 1% | 118 / 159 | 29.9 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.3% | -29.5% | 2026-11-20 | 1.45 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -26.2% | 2026-11-20 | 1.49 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -26.8% | 2023-03-13 | 1.47 | 1210 | 49% | +16.3% | -0.3% | 12% | 1% | 124 / 183 | 40.5 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -26.4% | 2018-12-24 | 1.48 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -28.2% | 2019-02-13 | 1.38 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.3% | -27.7% | 2022-06-13 | 1.45 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.0% | -34.5% | 2022-06-13 | 1.37 | 1186 | 49% | +18.2% | -0.1% | 13% | 1% | 153 / 198 | 42.8 | 75 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +31.8% | -35.8% | 2026-11-20 | 1.41 | 1109 | 38% | +9.9% | -2.7% | 8% | 0% | 56 / 98 | 19.7 | 32 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +30.4% | -33.7% | 2026-11-20 | 1.41 | 1109 | 38% | +9.9% | -2.7% | 8% | 0% | 56 / 98 | 19.7 | 32 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +31.3% | -31.9% | 2026-11-20 | 1.44 | 967 | 40% | +10.7% | -2.3% | 9% | 0% | 77 / 107 | 18.8 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.1% | -32.4% | 2023-02-22 | 1.48 | 652 | 46% | +16.5% | -1.6% | 13% | 0% | 100 / 145 | 17.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.8% | -32.6% | 2023-02-22 | 1.50 | 652 | 46% | +16.5% | -1.6% | 13% | 0% | 100 / 145 | 17.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -31.4% | 2023-02-24 | 1.40 | 586 | 45% | +13.1% | -2.3% | 11% | 0% | 101 / 145 | 15.5 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.5% | -30.8% | 2026-11-20 | 1.46 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.2% | -30.0% | 2023-02-22 | 1.51 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.3% | -30.3% | 2023-02-22 | 1.51 | 536 | 50% | +21.1% | +0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -31.0% | 2023-02-24 | 1.36 | 502 | 48% | +15.7% | -0.8% | 13% | 1% | 127 / 167 | 15.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.8% | -30.0% | 2023-02-22 | 1.50 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.3% | -31.7% | 2019-02-21 | 1.40 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.9% | -31.3% | 2022-02-22 | 1.53 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.7% | -34.4% | 2022-06-13 | 1.49 | 536 | 50% | +21.1% | -0.2% | 14% | 1% | 134 / 177 | 17.4 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.3% | -27.1% | 2026-11-20 | 1.62 | 743 | 51% | +22.9% | +0.7% | 15% | 1% | 133 / 171 | 23.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.5% | -28.6% | 2025-04-07 | 1.63 | 743 | 51% | +22.4% | +0.9% | 15% | 1% | 133 / 171 | 23.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.8% | -28.2% | 2023-10-26 | 1.75 | 743 | 51% | +22.9% | +0.7% | 15% | 1% | 133 / 171 | 23.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.3% | -28.6% | 2025-04-07 | 1.74 | 743 | 51% | +22.4% | +0.9% | 15% | 1% | 133 / 171 | 23.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.8% | -32.0% | 2026-11-20 | 1.46 | 651 | 48% | +20.8% | -1.3% | 15% | 2% | 133 / 178 | 21.1 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +32.0% | -27.0% | 2023-03-13 | 1.49 | 651 | 48% | +20.8% | -1.3% | 15% | 2% | 133 / 178 | 21.1 | 32 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +31.0% | -27.8% | 2023-02-24 | 1.45 | 653 | 48% | +16.8% | -1.3% | 13% | 1% | 125 / 165 | 19.6 | 32 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.3% | -32.3% | 2023-03-20 | 1.27 | 508 | 48% | +17.4% | -0.8% | 12% | 0% | 124 / 164 | 15.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -32.0% | 2023-03-20 | 1.27 | 508 | 48% | +17.4% | -0.8% | 12% | 0% | 124 / 164 | 15.3 | 32 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -31.6% | 2016-04-05 | 1.26 | 474 | 50% | +16.6% | -0.0% | 13% | 1% | 125 / 163 | 14.2 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +33.0% | -30.0% | 2026-11-20 | 1.43 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +31.4% | -28.4% | 2023-03-13 | 1.46 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.0% | -31.2% | 2023-03-13 | 1.42 | 585 | 49% | +19.3% | -0.2% | 14% | 2% | 149 / 180 | 19.3 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.2% | -27.5% | 2023-03-20 | 1.44 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.8% | -30.8% | 2019-02-20 | 1.34 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.4% | -30.4% | 2022-06-13 | 1.44 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.6% | -34.3% | 2022-06-13 | 1.40 | 572 | 51% | +22.5% | +0.7% | 15% | 2% | 153 / 199 | 20.7 | 32 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +30.2% | -34.0% | 2026-11-20 | 1.34 | 987 | 37% | +9.4% | -2.9% | 8% | 0% | 56 / 96 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.8% | -31.1% | 2026-11-20 | 1.34 | 987 | 37% | +9.4% | -2.9% | 8% | 0% | 56 / 96 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -29.7% | 2023-03-13 | 1.35 | 858 | 39% | +10.2% | -2.5% | 9% | 0% | 75 / 106 | 16.6 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.5% | -32.9% | 2023-02-22 | 1.47 | 573 | 46% | +16.3% | -1.6% | 13% | 1% | 100 / 145 | 15.3 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.3% | -31.9% | 2023-02-22 | 1.50 | 573 | 46% | +16.3% | -1.6% | 13% | 1% | 100 / 145 | 15.3 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +31.4% | -29.7% | 2023-02-24 | 1.44 | 512 | 46% | +13.3% | -2.0% | 12% | 0% | 102 / 146 | 13.7 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.7% | -31.9% | 2023-02-22 | 1.44 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.3% | -30.8% | 2023-02-22 | 1.49 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.4% | -31.2% | 2023-02-22 | 1.49 | 470 | 49% | +20.4% | -0.4% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -30.8% | 2023-02-24 | 1.38 | 438 | 48% | +15.2% | -1.3% | 13% | 1% | 128 / 166 | 13.3 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +30.3% | -30.8% | 2023-02-22 | 1.50 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +27.0% | -31.9% | 2019-02-26 | 1.40 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +32.2% | -31.8% | 2022-02-22 | 1.52 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.6% | -37.0% | 2020-03-23 | 1.47 | 470 | 49% | +20.5% | -0.8% | 14% | 2% | 134 / 176 | 15.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.7% | -26.8% | 2025-04-07 | 1.59 | 679 | 50% | +22.2% | -0.2% | 15% | 1% | 130 / 168 | 20.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.8% | -28.5% | 2025-04-07 | 1.58 | 679 | 50% | +21.6% | -0.2% | 15% | 1% | 130 / 168 | 20.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.6% | -26.8% | 2023-02-22 | 1.72 | 679 | 50% | +22.2% | -0.2% | 15% | 1% | 130 / 168 | 20.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.9% | -28.5% | 2025-04-07 | 1.69 | 679 | 50% | +21.6% | -0.2% | 15% | 1% | 130 / 168 | 20.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.9% | -29.9% | 2023-03-13 | 1.38 | 584 | 48% | +19.4% | -1.8% | 15% | 2% | 133 / 176 | 18.8 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.6% | -28.3% | 2023-03-13 | 1.42 | 584 | 48% | +19.4% | -1.8% | 15% | 2% | 133 / 176 | 18.8 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -28.8% | 2023-02-24 | 1.35 | 584 | 47% | +15.7% | -2.4% | 13% | 1% | 122 / 163 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.5% | -32.1% | 2023-05-02 | 1.19 | 450 | 48% | +16.3% | -0.9% | 12% | 1% | 124 / 162 | 13.5 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.4% | -31.4% | 2023-05-02 | 1.19 | 450 | 48% | +16.3% | -0.9% | 12% | 1% | 124 / 162 | 13.5 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -32.8% | 2016-04-05 | 1.20 | 423 | 50% | +15.7% | -0.3% | 13% | 1% | 126 / 161 | 12.6 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +32.0% | -31.3% | 2023-03-13 | 1.38 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.7% | -29.8% | 2023-03-13 | 1.41 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -32.8% | 2023-03-13 | 1.31 | 523 | 47% | +17.5% | -0.8% | 12% | 2% | 123 / 176 | 16.8 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.3% | -28.9% | 2023-03-20 | 1.39 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.7% | -31.3% | 2019-02-20 | 1.27 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.6% | -30.2% | 2022-06-13 | 1.40 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.0% | -34.0% | 2022-06-13 | 1.37 | 514 | 49% | +21.5% | -0.4% | 14% | 2% | 153 / 195 | 18.3 | 27 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +30.3% | -34.0% | 2026-11-20 | 1.34 | 1042 | 38% | +9.4% | -2.9% | 8% | 0% | 56 / 96 | 18.3 | 29 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.9% | -31.1% | 2026-11-20 | 1.34 | 1042 | 38% | +9.4% | -2.9% | 8% | 0% | 56 / 96 | 18.3 | 29 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -30.8% | 2023-03-13 | 1.34 | 904 | 40% | +10.1% | -2.5% | 8% | 0% | 76 / 106 | 17.4 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.3% | -33.3% | 2023-02-22 | 1.50 | 613 | 45% | +16.2% | -1.6% | 13% | 0% | 101 / 144 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +34.0% | -32.3% | 2023-02-22 | 1.53 | 613 | 45% | +16.2% | -1.6% | 13% | 0% | 101 / 144 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +31.5% | -31.0% | 2023-02-24 | 1.45 | 550 | 45% | +12.9% | -2.6% | 11% | 0% | 102 / 144 | 14.5 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.5% | -31.7% | 2023-02-22 | 1.44 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.2% | -30.4% | 2023-02-22 | 1.49 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.3% | -30.7% | 2023-02-22 | 1.49 | 501 | 49% | +20.9% | -0.4% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -30.5% | 2023-02-24 | 1.37 | 469 | 48% | +15.1% | -1.2% | 13% | 1% | 127 / 165 | 14.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +30.1% | -30.4% | 2023-02-22 | 1.49 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.8% | -31.7% | 2019-02-21 | 1.40 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +32.0% | -31.5% | 2022-02-22 | 1.52 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.6% | -34.7% | 2022-06-13 | 1.48 | 501 | 49% | +20.9% | -0.6% | 14% | 2% | 134 / 176 | 16.2 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.2% | -26.9% | 2025-04-07 | 1.61 | 704 | 51% | +22.8% | +0.4% | 15% | 1% | 132 / 170 | 22.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.3% | -28.6% | 2025-04-07 | 1.61 | 704 | 51% | +22.3% | +0.4% | 15% | 1% | 132 / 170 | 22.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.3% | -28.0% | 2023-10-26 | 1.74 | 704 | 51% | +22.8% | +0.4% | 15% | 1% | 132 / 170 | 22.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.9% | -28.6% | 2025-04-07 | 1.72 | 704 | 51% | +22.3% | +0.4% | 15% | 1% | 132 / 170 | 22.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.5% | -29.9% | 2026-11-20 | 1.37 | 610 | 47% | +19.3% | -1.9% | 14% | 2% | 132 / 175 | 19.5 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.1% | -28.0% | 2023-03-13 | 1.40 | 610 | 47% | +19.3% | -1.9% | 14% | 2% | 132 / 175 | 19.5 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -28.6% | 2023-02-24 | 1.33 | 611 | 46% | +15.4% | -2.4% | 13% | 1% | 122 / 163 | 18.1 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.3% | -32.1% | 2023-05-02 | 1.22 | 485 | 47% | +16.3% | -1.5% | 12% | 1% | 120 / 160 | 14.4 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.0% | -31.4% | 2023-05-02 | 1.21 | 485 | 47% | +16.3% | -1.5% | 12% | 1% | 120 / 160 | 14.4 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -32.8% | 2016-04-05 | 1.22 | 452 | 49% | +15.5% | -0.6% | 13% | 1% | 124 / 159 | 13.3 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +30.7% | -30.7% | 2023-03-13 | 1.35 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.4% | -29.2% | 2023-03-13 | 1.37 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -32.4% | 2023-03-13 | 1.28 | 547 | 48% | +17.1% | -0.7% | 12% | 2% | 123 / 175 | 17.5 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -28.3% | 2023-03-20 | 1.35 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.8% | -31.4% | 2019-02-20 | 1.24 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.5% | -29.7% | 2022-06-13 | 1.36 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.7% | -33.6% | 2022-06-13 | 1.33 | 541 | 49% | +20.8% | -0.3% | 14% | 2% | 153 / 193 | 19.1 | 29 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | drift | storm | +31.0% | -35.4% | 2026-11-20 | 1.38 | 1042 | 38% | +9.9% | -2.7% | 9% | 0% | 56 / 98 | 18.7 | 29 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | monthly EW | storm | +29.8% | -32.7% | 2026-11-20 | 1.39 | 1042 | 38% | +9.9% | -2.7% | 9% | 0% | 56 / 98 | 18.7 | 29 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -29.9% | 2026-11-20 | 1.42 | 910 | 40% | +10.6% | -2.2% | 9% | 0% | 76 / 108 | 17.9 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | drift | storm | +35.0% | -31.1% | 2023-03-20 | 1.50 | 599 | 46% | +17.9% | -1.5% | 14% | 1% | 102 / 150 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.8% | -31.2% | 2023-03-20 | 1.53 | 599 | 46% | +17.9% | -1.5% | 14% | 1% | 102 / 150 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +31.1% | -29.3% | 2023-03-20 | 1.44 | 539 | 47% | +14.4% | -1.6% | 12% | 0% | 105 / 149 | 14.7 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | drift | storm | +35.0% | -31.4% | 2026-11-20 | 1.48 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.8% | -30.8% | 2023-02-24 | 1.53 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +34.2% | -30.8% | 2023-02-24 | 1.54 | 495 | 51% | +22.7% | +0.5% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -33.2% | 2023-02-24 | 1.36 | 463 | 49% | +16.9% | -0.3% | 14% | 1% | 131 / 171 | 14.5 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +30.5% | -30.8% | 2023-02-24 | 1.53 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +27.0% | -31.9% | 2019-02-26 | 1.42 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +32.3% | -32.0% | 2022-02-22 | 1.55 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.7% | -36.0% | 2020-03-23 | 1.49 | 495 | 50% | +22.6% | +0.0% | 15% | 2% | 137 / 182 | 16.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.4% | -27.2% | 2026-11-20 | 1.62 | 706 | 51% | +23.8% | +0.6% | 16% | 1% | 134 / 174 | 22.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.8% | -28.1% | 2025-04-07 | 1.63 | 706 | 52% | +23.4% | +1.0% | 16% | 1% | 134 / 174 | 22.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.6% | -27.2% | 2026-11-20 | 1.76 | 706 | 51% | +23.8% | +0.6% | 16% | 1% | 134 / 174 | 22.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.5% | -28.1% | 2025-04-07 | 1.75 | 706 | 52% | +23.4% | +1.0% | 16% | 1% | 134 / 174 | 22.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.0% | -31.3% | 2026-11-20 | 1.40 | 615 | 47% | +20.0% | -1.9% | 15% | 2% | 134 / 179 | 20.1 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.6% | -29.0% | 2023-03-13 | 1.44 | 615 | 47% | +20.0% | -1.9% | 15% | 2% | 134 / 179 | 20.1 | 29 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -30.3% | 2023-03-13 | 1.36 | 617 | 47% | +16.2% | -1.9% | 13% | 1% | 126 / 166 | 18.7 | 29 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.2% | -33.1% | 2023-03-20 | 1.24 | 472 | 48% | +17.6% | -0.8% | 13% | 0% | 126 / 166 | 14.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.1% | -32.8% | 2023-03-20 | 1.24 | 472 | 48% | +17.6% | -0.8% | 13% | 0% | 126 / 166 | 14.4 | 29 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -31.6% | 2016-04-05 | 1.23 | 441 | 50% | +17.1% | +0.1% | 14% | 1% | 127 / 166 | 13.5 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | drift | storm | +31.8% | -30.4% | 2023-03-13 | 1.40 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm | +30.6% | -28.8% | 2023-03-13 | 1.43 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.7% | -32.2% | 2023-03-13 | 1.38 | 551 | 48% | +18.1% | -0.5% | 14% | 2% | 124 / 180 | 18.1 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.4% | -27.9% | 2023-03-20 | 1.42 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.0% | -30.8% | 2019-02-20 | 1.31 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | trend half | +28.7% | -29.5% | 2022-06-13 | 1.42 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | none | +32.9% | -33.3% | 2022-06-13 | 1.38 | 538 | 50% | +21.8% | +0.4% | 15% | 2% | 153 / 199 | 19.6 | 29 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | drift | storm | +31.7% | -33.0% | 2026-11-20 | 1.39 | 971 | 37% | +10.1% | -2.7% | 9% | 0% | 57 / 99 | 17.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | monthly EW | storm | +30.5% | -30.6% | 2016-02-09 | 1.40 | 971 | 37% | +10.1% | -2.7% | 9% | 0% | 57 / 99 | 17.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +31.3% | -30.6% | 2016-02-09 | 1.42 | 852 | 39% | +10.8% | -2.4% | 9% | 0% | 75 / 108 | 16.8 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | drift | storm | +36.3% | -31.7% | 2023-03-20 | 1.52 | 557 | 46% | +18.4% | -1.6% | 14% | 1% | 103 / 150 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +35.1% | -31.7% | 2023-03-20 | 1.55 | 557 | 46% | +18.4% | -1.6% | 14% | 1% | 103 / 150 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +32.4% | -30.8% | 2023-03-20 | 1.46 | 502 | 47% | +14.7% | -2.0% | 12% | 1% | 106 / 150 | 13.7 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | drift | storm | +36.2% | -31.4% | 2026-11-20 | 1.49 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +34.9% | -30.8% | 2023-03-13 | 1.55 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +35.4% | -31.6% | 2023-03-13 | 1.56 | 462 | 50% | +23.4% | +0.3% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +31.1% | -33.6% | 2023-03-20 | 1.39 | 434 | 50% | +17.2% | -0.2% | 14% | 1% | 130 / 170 | 13.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +31.5% | -30.4% | 2023-02-22 | 1.55 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +27.9% | -33.3% | 2019-02-26 | 1.44 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +33.6% | -31.2% | 2022-02-22 | 1.58 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +38.0% | -36.0% | 2020-03-23 | 1.52 | 462 | 50% | +23.3% | +0.2% | 16% | 2% | 138 / 181 | 15.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.1% | -26.9% | 2026-11-20 | 1.63 | 667 | 51% | +24.4% | +0.6% | 16% | 1% | 134 / 173 | 21.1 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.6% | -28.1% | 2025-04-07 | 1.64 | 667 | 51% | +23.9% | +0.6% | 16% | 1% | 134 / 173 | 21.1 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.2% | -26.9% | 2026-11-20 | 1.77 | 667 | 51% | +24.4% | +0.6% | 16% | 1% | 134 / 173 | 21.1 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.3% | -28.1% | 2025-04-07 | 1.77 | 667 | 51% | +23.9% | +0.6% | 16% | 1% | 134 / 173 | 21.1 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.4% | -31.5% | 2023-03-13 | 1.40 | 580 | 47% | +20.4% | -1.9% | 15% | 2% | 134 / 178 | 18.9 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.0% | -30.0% | 2023-03-13 | 1.44 | 580 | 47% | +20.4% | -1.9% | 15% | 2% | 134 / 178 | 18.9 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -31.6% | 2023-03-13 | 1.36 | 584 | 46% | +16.3% | -2.5% | 13% | 1% | 126 / 165 | 17.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.2% | -36.3% | 2023-03-13 | 1.22 | 442 | 48% | +18.2% | -0.9% | 13% | 0% | 123 / 167 | 13.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.2% | -35.7% | 2023-03-13 | 1.23 | 442 | 48% | +18.2% | -0.9% | 13% | 0% | 123 / 167 | 13.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.5% | -32.7% | 2023-03-13 | 1.26 | 414 | 50% | +17.7% | +0.1% | 14% | 1% | 126 / 167 | 12.7 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | drift | storm | +32.1% | -31.2% | 2023-03-13 | 1.40 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm | +30.8% | -29.5% | 2023-03-13 | 1.43 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.7% | -32.7% | 2023-03-13 | 1.37 | 522 | 48% | +18.2% | -0.9% | 14% | 2% | 124 / 180 | 17.2 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.5% | -28.7% | 2023-03-20 | 1.42 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.1% | -32.5% | 2019-02-20 | 1.30 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | trend half | +28.8% | -30.0% | 2022-06-13 | 1.42 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | none | +33.0% | -33.6% | 2022-06-13 | 1.38 | 507 | 50% | +22.4% | +0.0% | 15% | 2% | 153 / 201 | 18.6 | 26 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +30.7% | -33.9% | 2026-11-20 | 1.34 | 1049 | 37% | +9.4% | -2.8% | 8% | 0% | 56 / 96 | 18.4 | 30 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +29.7% | -31.3% | 2026-11-20 | 1.35 | 1049 | 37% | +9.4% | -2.8% | 8% | 0% | 56 / 96 | 18.4 | 30 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.0% | 2023-03-13 | 1.37 | 912 | 39% | +10.2% | -2.4% | 9% | 0% | 75 / 105 | 17.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.0% | -33.1% | 2023-02-22 | 1.42 | 624 | 45% | +16.0% | -2.1% | 13% | 0% | 100 / 144 | 16.4 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.2% | -32.3% | 2023-02-22 | 1.44 | 624 | 45% | +16.0% | -2.1% | 13% | 0% | 100 / 144 | 16.4 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -31.0% | 2023-02-24 | 1.37 | 560 | 45% | +12.8% | -2.5% | 11% | 0% | 101 / 143 | 14.6 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.3% | -30.8% | 2023-02-22 | 1.38 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.7% | -29.7% | 2023-02-22 | 1.43 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.0% | -30.1% | 2023-02-22 | 1.44 | 519 | 49% | +19.8% | -0.6% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -29.6% | 2023-02-24 | 1.32 | 487 | 47% | +14.8% | -1.9% | 12% | 1% | 126 / 163 | 14.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.8% | -29.7% | 2023-02-22 | 1.43 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.6% | -31.4% | 2019-02-21 | 1.34 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.7% | -30.5% | 2022-02-22 | 1.46 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.1% | -34.0% | 2020-03-23 | 1.42 | 519 | 48% | +19.7% | -0.8% | 14% | 2% | 132 / 174 | 16.5 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.2% | -26.8% | 2025-04-07 | 1.56 | 721 | 50% | +21.9% | +0.2% | 15% | 1% | 128 / 168 | 22.2 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.8% | -28.3% | 2025-04-07 | 1.58 | 721 | 50% | +21.5% | +0.4% | 15% | 1% | 128 / 168 | 22.2 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.3% | -27.6% | 2023-10-26 | 1.69 | 721 | 50% | +21.9% | +0.2% | 15% | 1% | 128 / 168 | 22.2 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.2% | -28.3% | 2025-04-07 | 1.69 | 721 | 50% | +21.5% | +0.4% | 15% | 1% | 128 / 168 | 22.2 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.5% | -28.2% | 2026-11-20 | 1.36 | 616 | 47% | +19.4% | -1.7% | 14% | 2% | 130 / 175 | 19.6 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.2% | -26.8% | 2023-03-13 | 1.39 | 616 | 47% | +19.4% | -1.7% | 14% | 2% | 130 / 175 | 19.6 | 30 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -27.1% | 2023-02-24 | 1.36 | 620 | 46% | +15.7% | -2.0% | 13% | 1% | 122 / 161 | 18.2 | 30 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.4% | -32.0% | 2023-05-02 | 1.24 | 486 | 47% | +16.0% | -1.7% | 11% | 1% | 118 / 158 | 14.1 | 30 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -31.4% | 2023-05-02 | 1.23 | 486 | 47% | +16.0% | -1.7% | 11% | 1% | 118 / 158 | 14.1 | 30 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -31.6% | 2016-04-05 | 1.21 | 453 | 49% | +14.9% | -0.3% | 12% | 1% | 118 / 156 | 13.0 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.9% | -34.1% | 2016-02-09 | 1.36 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.5% | -33.6% | 2016-02-09 | 1.38 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -31.9% | 2016-02-09 | 1.34 | 548 | 48% | +18.6% | -0.7% | 14% | 2% | 123 / 177 | 17.7 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.6% | -27.0% | 2023-03-20 | 1.38 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.4% | -30.1% | 2019-02-20 | 1.29 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.0% | -29.4% | 2022-06-13 | 1.39 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +32.8% | -34.2% | 2022-06-13 | 1.34 | 540 | 50% | +21.6% | +0.0% | 15% | 2% | 153 / 195 | 19.2 | 30 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +30.3% | -34.8% | 2026-11-20 | 1.37 | 1001 | 37% | +9.2% | -2.8% | 8% | 0% | 57 / 99 | 18.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +29.2% | -32.0% | 2026-11-20 | 1.38 | 1001 | 37% | +9.2% | -2.8% | 8% | 0% | 57 / 99 | 18.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -29.3% | 2026-11-20 | 1.40 | 883 | 40% | +9.7% | -2.4% | 8% | 0% | 76 / 107 | 17.2 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.0% | -27.9% | 2023-02-22 | 1.48 | 591 | 45% | +15.5% | -2.0% | 12% | 1% | 102 / 147 | 15.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.2% | -27.2% | 2023-02-22 | 1.52 | 591 | 45% | +15.5% | -2.0% | 12% | 1% | 102 / 147 | 15.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -26.2% | 2023-02-24 | 1.41 | 530 | 44% | +12.4% | -2.9% | 11% | 0% | 102 / 146 | 14.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +35.8% | -29.5% | 2026-11-20 | 1.51 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +34.9% | -26.2% | 2023-02-22 | 1.58 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +34.9% | -26.2% | 2025-04-07 | 1.58 | 491 | 52% | +21.1% | +0.9% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.1% | -26.6% | 2023-02-24 | 1.41 | 457 | 49% | +15.1% | -0.8% | 13% | 0% | 131 / 167 | 14.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +31.1% | -26.9% | 2018-12-24 | 1.57 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +27.1% | -31.9% | 2019-02-13 | 1.45 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +33.0% | -29.2% | 2022-02-22 | 1.59 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +38.1% | -32.9% | 2022-06-13 | 1.54 | 491 | 51% | +21.1% | +1.3% | 14% | 1% | 137 / 179 | 16.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.2% | -26.0% | 2026-11-20 | 1.66 | 701 | 51% | +22.7% | +0.7% | 15% | 1% | 130 / 170 | 21.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.2% | -26.8% | 2025-04-07 | 1.66 | 701 | 51% | +22.1% | +0.9% | 15% | 1% | 130 / 170 | 21.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.1% | -26.9% | 2023-10-26 | 1.80 | 701 | 51% | +22.7% | +0.7% | 15% | 1% | 130 / 170 | 21.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.1% | -27.2% | 2023-10-26 | 1.77 | 701 | 51% | +22.1% | +0.9% | 15% | 1% | 130 / 170 | 21.9 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.8% | -29.5% | 2026-11-20 | 1.47 | 592 | 50% | +20.6% | -0.1% | 14% | 1% | 140 / 180 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +32.3% | -24.7% | 2023-03-13 | 1.52 | 592 | 50% | +20.6% | -0.1% | 14% | 1% | 140 / 180 | 19.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -26.1% | 2023-03-13 | 1.43 | 601 | 49% | +15.7% | -0.8% | 13% | 0% | 127 / 165 | 18.1 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.0% | -27.7% | 2023-10-26 | 1.24 | 448 | 49% | +16.0% | -0.4% | 10% | 0% | 128 / 164 | 13.6 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.7% | -27.3% | 2018-12-24 | 1.23 | 448 | 49% | +16.0% | -0.4% | 10% | 0% | 128 / 164 | 13.6 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -34.0% | 2018-12-24 | 1.18 | 420 | 50% | +14.8% | +0.2% | 11% | 0% | 128 / 161 | 12.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +32.5% | -27.7% | 2026-11-20 | 1.43 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +31.4% | -26.4% | 2016-02-09 | 1.47 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -29.3% | 2023-03-13 | 1.40 | 526 | 50% | +17.9% | +0.1% | 14% | 2% | 151 / 182 | 17.5 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.9% | -25.2% | 2018-12-24 | 1.46 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.2% | -30.9% | 2019-02-13 | 1.34 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +29.1% | -29.5% | 2022-06-13 | 1.46 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.5% | -34.6% | 2022-06-13 | 1.41 | 512 | 52% | +22.3% | +1.4% | 15% | 2% | 153 / 203 | 19.0 | 29 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +29.3% | -34.8% | 2026-11-20 | 1.33 | 1043 | 37% | +8.7% | -2.8% | 8% | 0% | 58 / 99 | 18.8 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.2% | -32.0% | 2026-11-20 | 1.34 | 1043 | 37% | +8.7% | -2.8% | 8% | 0% | 58 / 99 | 18.8 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -29.3% | 2026-11-20 | 1.36 | 925 | 39% | +9.2% | -2.3% | 8% | 0% | 76 / 106 | 17.8 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.8% | -27.9% | 2023-02-22 | 1.41 | 620 | 45% | +14.6% | -2.1% | 12% | 0% | 102 / 146 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -27.2% | 2023-02-22 | 1.44 | 620 | 45% | +14.6% | -2.1% | 12% | 0% | 102 / 146 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -26.2% | 2023-02-24 | 1.36 | 559 | 43% | +12.1% | -2.9% | 11% | 0% | 101 / 145 | 14.8 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.0% | -29.5% | 2026-11-20 | 1.45 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.9% | -26.2% | 2023-02-22 | 1.50 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.7% | -26.2% | 2025-04-07 | 1.49 | 516 | 51% | +19.5% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -26.6% | 2023-02-24 | 1.35 | 484 | 48% | +14.2% | -1.1% | 12% | 0% | 126 / 163 | 14.5 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.7% | -26.9% | 2018-12-24 | 1.51 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.3% | -32.1% | 2019-02-21 | 1.41 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.5% | -29.2% | 2022-02-22 | 1.53 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.0% | -34.3% | 2020-03-23 | 1.47 | 516 | 51% | +19.6% | +0.6% | 13% | 1% | 133 / 175 | 16.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.8% | -26.0% | 2026-11-20 | 1.61 | 722 | 51% | +21.7% | +0.7% | 15% | 1% | 127 / 169 | 22.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.5% | -26.8% | 2025-04-07 | 1.59 | 722 | 51% | +21.1% | +0.9% | 15% | 1% | 127 / 169 | 22.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.7% | -27.8% | 2023-10-26 | 1.72 | 722 | 51% | +21.7% | +0.7% | 15% | 1% | 127 / 169 | 22.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.4% | -28.2% | 2023-10-26 | 1.68 | 722 | 51% | +21.1% | +0.9% | 15% | 1% | 127 / 169 | 22.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.8% | -29.6% | 2026-11-20 | 1.43 | 614 | 50% | +19.5% | +0.1% | 14% | 1% | 138 / 180 | 20.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.1% | -25.2% | 2023-03-13 | 1.47 | 614 | 50% | +19.5% | +0.1% | 14% | 1% | 138 / 180 | 20.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -26.7% | 2023-03-13 | 1.38 | 621 | 48% | +14.8% | -0.8% | 13% | 0% | 126 / 164 | 18.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -29.4% | 2016-05-05 | 1.16 | 473 | 49% | +14.9% | -0.7% | 10% | 0% | 126 / 163 | 14.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -30.0% | 2016-05-05 | 1.15 | 473 | 49% | +14.9% | -0.7% | 10% | 0% | 126 / 163 | 14.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -36.2% | 2016-05-05 | 1.09 | 443 | 50% | +13.8% | -0.3% | 11% | 1% | 128 / 161 | 13.2 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +31.9% | -27.8% | 2026-11-20 | 1.41 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.8% | -26.6% | 2023-03-13 | 1.46 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -29.7% | 2023-03-13 | 1.34 | 546 | 50% | +17.2% | +0.3% | 14% | 1% | 152 / 183 | 18.2 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.5% | -26.4% | 2018-12-24 | 1.45 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.0% | -30.9% | 2019-02-13 | 1.33 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.8% | -29.9% | 2022-06-13 | 1.44 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.0% | -34.5% | 2022-06-13 | 1.40 | 534 | 52% | +21.9% | +1.6% | 15% | 1% | 154 / 204 | 19.9 | 30 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +29.5% | +42.2% | +31.8% | +36.0% | +42.2% | +42.4% | +37.2% | +38.8% | +34.2% | +13.4% |
| 2013 | +45.4% | +62.0% | +64.5% | +62.0% | +62.0% | +62.0% | +70.3% | +57.8% | +57.3% | +29.6% |
| 2014 | +24.4% | +32.9% | +34.3% | +36.0% | +35.1% | +35.2% | +31.9% | +35.2% | +30.9% | +11.4% |
| 2015 | +17.1% | +14.1% | +17.2% | +15.0% | +13.3% | +12.7% | +12.5% | +15.2% | +15.6% | -0.7% |
| 2016 | +4.4% | +9.8% | +11.8% | +11.4% | +9.8% | +10.2% | +5.9% | +7.8% | +7.6% | +9.5% |
| 2017 | +68.5% | +80.6% | +75.4% | +83.0% | +81.1% | +82.1% | +81.2% | +68.5% | +67.4% | +19.4% |
| 2018 | -0.8% | +7.0% | +5.4% | +7.0% | +6.2% | +3.9% | +6.2% | +13.6% | +13.8% | -6.2% |
| 2019 | +44.3% | +46.6% | +45.9% | +45.5% | +45.0% | +46.8% | +44.2% | +37.3% | +34.8% | +28.9% |
| 2020 | +84.5% | +123.9% | +124.3% | +119.1% | +131.9% | +153.7% | +118.6% | +122.8% | +92.2% | +16.3% |
| 2021 | +31.6% | +32.5% | +36.2% | +31.0% | +33.6% | +32.9% | +31.1% | +57.8% | +57.8% | +26.9% |
| 2022 | -16.2% | -20.4% | -19.6% | -19.2% | -21.6% | -21.5% | -18.4% | -17.4% | -17.4% | -19.4% |
| 2023 | +23.4% | +32.2% | +31.8% | +31.2% | +32.7% | +32.2% | +29.3% | +36.3% | +35.1% | +24.2% |
| 2024 | +39.6% | +44.1% | +51.7% | +49.1% | +48.3% | +50.9% | +44.5% | +52.4% | +53.3% | +23.3% |
| 2025 | +34.0% | +23.4% | +22.5% | +22.3% | +23.7% | +24.8% | +19.5% | +22.1% | +25.2% | +16.4% |
| 2026 | +6.8% | +22.1% | +21.1% | +21.1% | +23.1% | +25.7% | +16.6% | +25.8% | +24.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +24.8% | +22.5% | +13.7% | +13.9% | +22.5% | +22.5% | +19.2% | +14.3% | +11.9% | +13.4% |
| 2013 | +46.9% | +57.4% | +63.3% | +61.8% | +57.4% | +57.4% | +66.8% | +55.3% | +52.8% | +29.6% |
| 2014 | +26.0% | +20.4% | +19.5% | +17.4% | +19.9% | +21.8% | +22.5% | +17.2% | +18.5% | +11.4% |
| 2015 | +19.0% | +16.3% | +13.0% | +13.6% | +16.6% | +13.6% | +12.5% | +16.8% | +19.0% | -0.7% |
| 2016 | +3.6% | +8.7% | +12.0% | +10.2% | +8.7% | +9.2% | +10.0% | +2.8% | +2.0% | +9.5% |
| 2017 | +66.3% | +81.1% | +79.9% | +81.7% | +81.8% | +82.6% | +83.1% | +71.1% | +70.8% | +19.4% |
| 2018 | -0.6% | +8.5% | +8.2% | +7.6% | +8.7% | +7.1% | +8.6% | +16.4% | +15.0% | -6.2% |
| 2019 | +47.8% | +51.3% | +48.6% | +45.7% | +53.8% | +54.4% | +46.0% | +47.4% | +45.9% | +28.9% |
| 2020 | +84.8% | +122.0% | +125.0% | +112.9% | +113.5% | +120.1% | +103.3% | +116.1% | +104.8% | +16.3% |
| 2021 | +30.2% | +29.2% | +29.5% | +25.7% | +29.6% | +26.4% | +27.7% | +37.7% | +37.3% | +26.9% |
| 2022 | -15.2% | -17.4% | -18.1% | -17.5% | -18.2% | -18.7% | -17.0% | -17.0% | -17.2% | -19.4% |
| 2023 | +21.9% | +31.0% | +32.3% | +30.9% | +28.7% | +32.4% | +30.2% | +39.5% | +43.1% | +24.2% |
| 2024 | +45.9% | +59.2% | +62.2% | +60.0% | +54.6% | +53.6% | +54.7% | +61.3% | +60.1% | +23.3% |
| 2025 | +34.0% | +28.1% | +23.3% | +23.7% | +24.0% | +25.3% | +30.0% | +29.3% | +30.4% | +16.4% |
| 2026 | +1.0% | +9.5% | +8.3% | +8.3% | +9.9% | +10.6% | +9.4% | +14.5% | +14.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +29.3% | +42.4% | +32.5% | +36.4% | +42.4% | +42.6% | +38.0% | +38.5% | +33.8% | +13.4% |
| 2013 | +50.2% | +70.5% | +73.7% | +71.3% | +70.5% | +70.5% | +79.8% | +63.9% | +63.3% | +29.6% |
| 2014 | +27.8% | +40.0% | +43.0% | +44.4% | +42.5% | +42.8% | +37.8% | +42.6% | +38.0% | +11.4% |
| 2015 | +17.3% | +15.8% | +19.2% | +17.2% | +15.1% | +14.6% | +14.6% | +16.2% | +16.2% | -0.7% |
| 2016 | +3.3% | +7.9% | +9.1% | +8.8% | +7.9% | +8.1% | +2.9% | +5.7% | +5.6% | +9.5% |
| 2017 | +72.1% | +81.7% | +77.7% | +84.0% | +82.1% | +83.1% | +82.6% | +69.5% | +68.7% | +19.4% |
| 2018 | -1.3% | +7.9% | +5.3% | +7.9% | +7.3% | +5.4% | +7.2% | +14.2% | +14.4% | -6.2% |
| 2019 | +43.8% | +44.4% | +43.5% | +43.2% | +42.5% | +44.5% | +42.0% | +35.7% | +33.4% | +28.9% |
| 2020 | +87.7% | +127.2% | +130.1% | +124.7% | +135.0% | +155.4% | +125.7% | +126.3% | +97.6% | +16.3% |
| 2021 | +31.9% | +31.0% | +33.3% | +28.2% | +31.3% | +29.8% | +28.7% | +53.4% | +53.8% | +26.9% |
| 2022 | -16.4% | -20.9% | -20.2% | -19.8% | -22.0% | -22.0% | -19.0% | -17.8% | -17.7% | -19.4% |
| 2023 | +22.8% | +31.1% | +30.9% | +29.9% | +32.0% | +31.2% | +28.2% | +35.8% | +34.7% | +24.2% |
| 2024 | +41.8% | +45.0% | +52.0% | +49.9% | +48.8% | +51.3% | +45.3% | +50.4% | +51.1% | +23.3% |
| 2025 | +37.2% | +21.5% | +20.7% | +20.4% | +21.8% | +23.1% | +16.9% | +20.6% | +23.6% | +16.4% |
| 2026 | +12.4% | +30.8% | +29.3% | +29.3% | +31.6% | +35.9% | +16.2% | +34.6% | +33.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +46.1% | +118.5% | +21.2% | +58.5% |  | +61.1% |
| G15.Q75.G67 | daily | monthly EW | storm | +45.6% | +116.5% | +21.8% | +55.2% |  | +59.8% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +44.9% | +130.9% | +19.2% | +57.9% |  | +63.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +45.8% | +126.9% | +19.1% | +52.7% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +50.8% | +124.8% | +22.9% | +62.5% |  | +65.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +51.1% | +121.8% | +23.5% | +57.6% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +49.4% | +120.2% | +23.6% | +56.4% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +51.7% | +109.7% | +24.3% | +52.5% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +53.1% | +115.7% | +24.7% | +51.3% |  | +61.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +55.2% | +103.7% | +33.1% | +43.9% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +52.6% | +110.4% | +31.4% | +49.6% |  | +61.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +54.0% | +129.2% | +27.5% | +59.2% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +52.0% | +127.6% | +28.5% | +56.7% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +56.5% | +127.6% | +25.4% | +56.9% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.6% | +93.7% | +22.5% | +45.9% |  | +49.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.3% | +68.8% | +21.5% | +34.5% |  | +37.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +39.6% | +106.0% | +26.7% | +50.9% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +57.7% | +150.4% | +33.8% | +68.6% |  | +77.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +29.3% | +81.7% | +17.8% | +37.8% |  | +41.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.1% | +95.3% | +26.6% | +35.7% |  | +47.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +29.3% | +79.6% | +20.1% | +37.8% |  | +41.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +33.7% | +101.1% | +24.9% | +47.5% |  | +51.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +88.5% | +201.7% | +25.4% | +91.7% |  | +101.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +64.5% | +135.0% | +22.0% | +69.1% |  | +72.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +63.7% | +133.7% | +19.5% | +63.2% |  | +70.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +50.7% | +104.8% | +23.5% | +57.6% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +55.6% | +121.7% | +23.5% | +61.4% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +73.3% | +153.8% | +23.5% | +78.7% |  | +82.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +60.4% | +139.3% | +23.5% | +65.4% |  | +72.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +78.5% | +173.3% | +23.5% | +83.1% |  | +89.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +78.7% | +171.1% | +23.5% | +84.0% |  | +89.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +55.9% | +128.5% | +23.5% | +62.5% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +76.7% | +167.2% | +23.5% | +82.3% |  | +87.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +81.1% | +187.2% | +23.5% | +88.4% |  | +95.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +83.4% | +187.5% | +23.5% | +91.0% |  | +96.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +51.1% | +121.8% | +19.2% | +57.6% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +88.5% | +201.7% | +19.2% | +91.7% |  | +100.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +88.5% | +201.7% | +23.5% | +91.7% |  | +101.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +51.1% | +121.8% | +25.4% | +57.6% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +51.1% | +121.8% | +48.3% | +57.6% |  | +69.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +51.1% | +121.8% | +16.9% | +57.6% |  | +61.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +51.1% | +121.8% | +25.4% | +57.6% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +51.1% | +121.8% | +46.3% | +57.6% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +51.1% | +121.8% | +29.7% | +57.6% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +88.5% | +201.7% | +29.7% | +91.7% |  | +102.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +88.5% | +201.7% | +52.6% | +91.7% |  | +108.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +88.5% | +201.7% | +22.9% | +91.7% |  | +101.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +88.5% | +201.7% | +29.7% | +91.7% |  | +102.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +88.5% | +201.7% | +50.7% | +91.7% |  | +108.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +63.9% | +173.7% | +50.6% | +91.7% |  | +95.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +75.1% | +197.2% | +50.7% | +91.7% |  | +103.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +84.7% | +201.2% | +50.7% | +91.7% |  | +107.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +87.3% | +201.7% | +50.7% | +91.7% |  | +107.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +48.3% | +128.0% | +23.1% | +64.7% |  | +66.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +48.2% | +125.1% | +24.3% | +59.8% |  | +64.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +53.8% | +153.2% | +33.1% | +70.6% |  | +77.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +82.9% | +212.6% | +45.7% | +95.8% |  | +109.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +41.7% | +126.3% | +16.1% | +64.7% |  | +62.2% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +41.3% | +124.4% | +16.0% | +60.0% |  | +60.4% |
| G15.Q75.G67 | month-end | drift | storm | +54.4% | +122.2% | +21.0% | +62.4% |  | +65.0% |
| G15.Q75.G67 | month-end | monthly EW | storm | +54.4% | +118.3% | +21.6% | +58.6% |  | +63.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +38.6% | +87.8% | +20.3% | +45.7% |  | +48.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +24.2% | +61.2% | +18.9% | +33.4% |  | +34.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +41.4% | +100.7% | +26.1% | +51.0% |  | +54.8% |
| G15.Q75.G67 | month-end | monthly EW | none | +60.5% | +148.5% | +31.0% | +70.3% |  | +77.6% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +51.8% | +173.8% | +32.4% | +67.9% |  | +81.5% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +53.8% | +172.8% | +33.5% | +59.9% |  | +80.0% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +57.0% | +184.2% | +30.2% | +54.9% |  | +81.6% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +59.2% | +180.3% | +29.1% | +50.0% |  | +79.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +53.2% | +169.1% | +31.7% | +64.8% |  | +79.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +55.4% | +166.8% | +32.9% | +60.7% |  | +79.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +53.0% | +163.6% | +33.4% | +59.3% |  | +77.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +39.2% | +123.4% | +30.3% | +47.1% |  | +60.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.5% | +86.3% | +27.7% | +34.1% |  | +43.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +42.9% | +135.0% | +36.6% | +51.0% |  | +66.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +63.4% | +194.6% | +46.1% | +69.3% |  | +93.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +51.9% | +175.2% | +33.8% | +81.5% |  | +85.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +53.4% | +170.6% | +35.9% | +73.0% |  | +83.2% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.5% | +179.7% | +19.6% | +32.0% |  | +71.7% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +57.8% | +178.2% | +19.2% | +28.8% |  | +71.0% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +58.8% | +170.7% | +30.0% | +84.4% |  | +86.0% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +60.7% | +160.8% | +31.6% | +75.0% |  | +82.0% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +42.9% | +119.0% | +28.7% | +59.7% |  | +62.6% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +26.8% | +83.2% | +25.8% | +45.4% |  | +45.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +46.5% | +133.6% | +34.6% | +65.2% |  | +70.0% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +68.6% | +195.7% | +41.0% | +87.0% |  | +98.1% |
| Db6x3.Q75x50.Dn30 | daily | drift | storm | +47.8% | +157.5% | +30.7% | +57.0% |  | +73.2% |
| Db6x3.Q75x50.Dn30 | daily | monthly EW | storm | +50.3% | +154.5% | +31.8% | +50.7% |  | +71.8% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +55.9% | +181.5% | +29.1% | +55.5% |  | +80.5% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +58.5% | +176.6% | +28.0% | +49.9% |  | +78.2% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +52.8% | +170.6% | +31.6% | +60.7% |  | +78.9% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +55.1% | +165.3% | +32.6% | +56.0% |  | +77.3% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +52.9% | +162.2% | +32.9% | +54.4% |  | +75.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.6% | +126.2% | +30.9% | +43.0% |  | +59.7% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.6% | +92.2% | +29.0% | +30.5% |  | +43.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +42.3% | +140.6% | +36.9% | +46.8% |  | +66.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +63.1% | +199.2% | +44.7% | +64.3% |  | +92.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +47.6% | +149.4% | +33.6% | +64.1% |  | +73.7% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +49.6% | +142.6% | +35.5% | +59.1% |  | +71.7% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +53.6% | +157.2% | +16.8% | +32.6% |  | +65.1% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +55.9% | +155.3% | +16.2% | +29.2% |  | +64.2% |
| Db6x3.Q75x50.Dn30 | month-end | drift | storm | +55.7% | +169.2% | +31.7% | +69.6% |  | +81.5% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm | +58.0% | +161.1% | +33.1% | +62.1% |  | +78.6% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +40.2% | +117.0% | +30.3% | +48.8% |  | +59.1% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +24.1% | +79.6% | +27.5% | +36.2% |  | +41.9% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +43.7% | +130.8% | +36.3% | +53.7% |  | +66.1% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | none | +65.8% | +194.5% | +42.7% | +72.7% |  | +93.9% |
| Db7x3.Q75x50.Dn30 | daily | drift | storm | +49.3% | +151.7% | +30.2% | +56.4% |  | +71.9% |
| Db7x3.Q75x50.Dn30 | daily | monthly EW | storm | +51.7% | +149.1% | +31.5% | +50.1% |  | +70.6% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +56.6% | +174.3% | +29.0% | +53.6% |  | +78.4% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +59.0% | +169.9% | +28.2% | +48.1% |  | +76.3% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +52.4% | +161.6% | +30.7% | +60.5% |  | +76.3% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +54.6% | +156.4% | +32.1% | +56.0% |  | +74.8% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +52.3% | +152.6% | +32.0% | +54.4% |  | +72.8% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.5% | +119.0% | +29.7% | +42.8% |  | +57.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.8% | +86.4% | +27.3% | +30.3% |  | +41.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +42.2% | +132.4% | +35.5% | +46.6% |  | +64.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +62.6% | +187.9% | +43.5% | +64.3% |  | +89.6% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +48.9% | +145.7% | +32.2% | +64.8% |  | +72.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +50.7% | +140.3% | +34.3% | +59.8% |  | +71.3% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.7% | +152.9% | +18.9% | +31.1% |  | +63.9% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +55.0% | +151.3% | +18.3% | +28.2% |  | +63.2% |
| Db7x3.Q75x50.Dn30 | month-end | drift | storm | +53.1% | +154.7% | +30.1% | +69.3% |  | +76.8% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm | +54.9% | +146.5% | +31.7% | +62.3% |  | +73.8% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +37.8% | +107.3% | +29.1% | +48.5% |  | +55.7% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +22.2% | +73.7% | +26.5% | +35.5% |  | +39.5% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +41.2% | +120.3% | +35.1% | +53.5% |  | +62.5% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | none | +62.6% | +177.5% | +41.2% | +73.2% |  | +88.6% |
| Db8x4.Q75x50.Dn25 | daily | drift | storm | +50.2% | +175.9% | +28.9% | +57.5% |  | +78.1% |
| Db8x4.Q75x50.Dn25 | daily | monthly EW | storm | +52.3% | +174.7% | +29.8% | +51.3% |  | +77.0% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | drift | storm | +52.5% | +191.6% | +29.7% | +60.7% |  | +83.6% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | monthly EW | storm | +55.1% | +188.5% | +28.5% | +55.4% |  | +81.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | drift | storm | +51.2% | +177.3% | +32.6% | +66.5% |  | +81.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm | +53.7% | +175.2% | +33.4% | +62.1% |  | +81.1% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.6% | +171.6% | +33.9% | +61.6% |  | +79.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.3% | +128.6% | +31.8% | +49.0% |  | +61.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.5% | +89.2% | +30.2% | +36.3% |  | +44.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | trend half | +40.9% | +139.8% | +38.6% | +52.7% |  | +68.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | none | +61.6% | +201.8% | +45.6% | +70.2% |  | +94.8% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | drift | storm | +52.2% | +165.8% | +31.3% | +66.7% |  | +79.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | monthly EW | storm | +53.7% | +162.8% | +33.2% | +61.5% |  | +77.8% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | drift | storm | +51.6% | +177.8% | +16.6% | +32.4% |  | +69.6% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +53.9% | +177.1% | +16.3% | +28.5% |  | +68.9% |
| Db8x4.Q75x50.Dn25 | month-end | drift | storm | +61.2% | +160.7% | +27.5% | +71.5% |  | +80.2% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm | +63.4% | +152.6% | +29.2% | +63.5% |  | +77.2% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend half | +45.0% | +111.3% | +26.9% | +50.2% |  | +58.4% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend out | +28.4% | +76.0% | +24.6% | +37.7% |  | +41.7% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | trend half | +48.7% | +125.0% | +34.1% | +55.2% |  | +65.7% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | none | +71.5% | +185.5% | +40.6% | +74.3% |  | +93.0% |
| Db8x4.Q75x50.Dn22 | daily | drift | storm | +50.7% | +190.6% | +28.7% | +57.6% |  | +81.9% |
| Db8x4.Q75x50.Dn22 | daily | monthly EW | storm | +53.1% | +190.8% | +29.9% | +51.2% |  | +81.2% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | drift | storm | +59.2% | +223.2% | +27.5% | +61.1% |  | +92.8% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | monthly EW | storm | +61.9% | +222.2% | +26.6% | +55.8% |  | +91.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | drift | storm | +52.3% | +206.8% | +31.8% | +67.3% |  | +89.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm | +54.6% | +206.4% | +32.9% | +62.6% |  | +89.1% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.9% | +202.6% | +33.2% | +61.3% |  | +87.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend half | +39.8% | +149.0% | +30.9% | +49.7% |  | +67.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.2% | +101.5% | +28.8% | +37.2% |  | +48.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | trend half | +43.0% | +163.4% | +37.6% | +53.4% |  | +74.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | none | +61.4% | +241.8% | +45.1% | +70.8% |  | +104.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | drift | storm | +51.9% | +181.4% | +32.1% | +67.0% |  | +83.1% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | monthly EW | storm | +53.6% | +179.5% | +33.9% | +61.5% |  | +82.1% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | drift | storm | +54.7% | +198.4% | +17.6% | +32.4% |  | +75.8% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +56.5% | +199.2% | +17.9% | +28.5% |  | +75.5% |
| Db8x4.Q75x50.Dn22 | month-end | drift | storm | +61.8% | +167.9% | +31.4% | +70.5% |  | +82.9% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm | +64.3% | +159.1% | +32.9% | +62.8% |  | +79.8% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend half | +45.7% | +115.2% | +30.2% | +50.0% |  | +60.3% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend out | +28.8% | +78.1% | +27.4% | +37.7% |  | +43.0% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | trend half | +49.4% | +128.6% | +37.0% | +54.9% |  | +67.5% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | none | +72.6% | +191.2% | +42.5% | +73.5% |  | +95.0% |
| Db8x2.Q75x50.Dn30 | daily | drift | storm | +49.8% | +153.2% | +30.0% | +60.6% |  | +73.4% |
| Db8x2.Q75x50.Dn30 | daily | monthly EW | storm | +51.9% | +151.4% | +31.2% | +57.9% |  | +73.1% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +56.5% | +178.0% | +29.3% | +39.4% |  | +75.8% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +58.7% | +173.2% | +28.4% | +38.7% |  | +74.7% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +51.1% | +165.7% | +28.9% | +52.6% |  | +74.6% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +53.3% | +159.5% | +30.1% | +51.6% |  | +73.6% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.5% | +155.0% | +29.8% | +49.7% |  | +71.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.9% | +123.4% | +27.5% | +38.3% |  | +56.8% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.7% | +91.7% | +24.9% | +25.6% |  | +41.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +41.5% | +135.1% | +33.2% | +42.0% |  | +62.9% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +61.2% | +186.5% | +41.8% | +59.7% |  | +87.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +48.3% | +153.1% | +30.8% | +73.1% |  | +76.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +50.0% | +147.2% | +32.8% | +68.6% |  | +74.7% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.8% | +161.4% | +19.8% | +38.1% |  | +68.1% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +55.0% | +159.6% | +19.3% | +36.1% |  | +67.5% |
| Db8x2.Q75x50.Dn30 | month-end | drift | storm | +54.0% | +150.4% | +29.6% | +76.0% |  | +77.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm | +55.8% | +139.5% | +31.2% | +70.6% |  | +74.3% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +38.7% | +106.6% | +28.2% | +54.7% |  | +57.1% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +23.2% | +77.7% | +25.2% | +39.9% |  | +41.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | trend half | +42.2% | +120.4% | +34.1% | +59.9% |  | +64.1% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | none | +63.5% | +171.3% | +40.6% | +82.2% |  | +89.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +48.7% | +168.4% | +33.1% | +65.9% |  | +79.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +49.7% | +165.6% | +32.8% | +58.0% |  | +76.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +44.3% | +179.2% | +32.3% | +52.2% |  | +77.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +45.4% | +173.5% | +29.6% | +47.4% |  | +74.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +44.2% | +174.1% | +36.7% | +63.7% |  | +79.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +45.6% | +174.1% | +37.2% | +58.9% |  | +79.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +44.4% | +169.6% | +39.0% | +57.7% |  | +77.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.5% | +129.3% | +33.5% | +45.1% |  | +59.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.7% | +91.1% | +29.9% | +31.9% |  | +42.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +34.1% | +142.4% | +41.2% | +48.7% |  | +66.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +53.3% | +205.3% | +51.4% | +66.8% |  | +94.2% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +49.9% | +156.2% | +37.2% | +79.8% |  | +80.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +50.6% | +153.3% | +38.5% | +70.9% |  | +78.3% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.2% | +173.7% | +18.9% | +32.9% |  | +68.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.9% | +168.9% | +18.4% | +28.6% |  | +66.5% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +55.4% | +154.5% | +39.5% | +81.6% |  | +82.7% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +56.1% | +149.8% | +40.5% | +71.4% |  | +79.5% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +39.2% | +109.5% | +36.4% | +56.3% |  | +60.3% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +23.9% | +75.1% | +32.3% | +42.0% |  | +43.3% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +42.8% | +125.1% | +44.0% | +61.6% |  | +68.4% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +63.8% | +187.4% | +52.2% | +83.3% |  | +96.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +46.7% | +144.1% | +35.4% | +70.2% |  | +74.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +47.6% | +140.8% | +35.1% | +62.2% |  | +71.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +42.0% | +150.5% | +32.4% | +55.7% |  | +70.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +42.9% | +145.5% | +29.8% | +50.8% |  | +67.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +42.2% | +147.4% | +35.7% | +67.9% |  | +73.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +43.5% | +144.5% | +36.1% | +62.9% |  | +71.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +41.7% | +139.9% | +38.3% | +61.5% |  | +70.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.4% | +113.3% | +32.4% | +48.7% |  | +55.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.5% | +85.4% | +28.8% | +35.2% |  | +41.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +31.9% | +125.5% | +40.0% | +52.4% |  | +62.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +51.1% | +172.3% | +50.1% | +70.9% |  | +86.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +46.7% | +133.5% | +38.0% | +84.0% |  | +75.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +47.4% | +128.4% | +39.2% | +74.7% |  | +72.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +48.5% | +146.8% | +19.1% | +38.7% |  | +63.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.2% | +143.6% | +18.6% | +34.0% |  | +61.3% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +53.8% | +146.0% | +43.1% | +83.3% |  | +81.5% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +54.7% | +141.0% | +44.0% | +72.9% |  | +78.2% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +38.0% | +104.3% | +39.0% | +57.6% |  | +59.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +22.9% | +72.6% | +34.0% | +43.3% |  | +43.2% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +41.5% | +119.3% | +46.7% | +63.0% |  | +67.6% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +62.3% | +176.6% | +56.0% | +84.9% |  | +94.9% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm [executed one close later] | -25.5% | -19.4% | -23.6% | -20.0% | -21.8% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.5% | -19.8% | -20.1% | -17.0% | -22.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.3% | -19.5% | -19.4% | -16.9% | -21.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.3% | -19.6% | -19.7% | -14.9% | -23.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -22.3% | -19.5% | -20.6% | -16.8% | -24.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.0% | -20.4% | -22.8% | -16.7% | -26.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.7% | -20.4% | -22.3% | -16.7% | -22.9% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -25.9% | -20.3% | -22.3% | -16.8% | -22.9% |
| G15.Q75.G67 | storm + trend half | -26.1% | -15.1% | -21.9% | -14.1% | -20.2% |
| G15.Q75.G67 | storm + trend out | -27.7% | -10.1% | -21.9% | -12.4% | -18.1% |
| G15.Q75.G67 | trend half | -27.6% | -22.4% | -28.7% | -16.0% | -20.2% |
| G15.Q75.G67 | none | -28.0% | -33.4% | -34.3% | -20.1% | -22.5% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.3% | -12.3% | -20.7% | -11.5% | -16.0% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.7% | -14.6% | -21.9% | -12.1% | -20.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.3% | -12.3% | -26.2% | -11.5% | -16.0% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -25.1% | -17.8% | -18.7% | -16.4% | -20.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 1x all | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 2x all | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V stop-sized all | -25.0% | -19.8% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in V windows | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -25.0% | -20.0% | -21.9% | -16.4% | -22.5% |
| Db8x4.Q75x50.Dn30 | storm | -25.2% | -21.7% | -26.6% | -23.4% | -22.4% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -27.1% | -20.2% | -27.7% | -25.4% | -21.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -27.7% | -17.6% | -26.6% | -19.8% | -19.8% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -30.7% | -13.6% | -26.6% | -16.2% | -17.9% |
| Db8x4.Q75x50.Dn30 | trend half | -28.7% | -23.4% | -31.1% | -20.7% | -19.8% |
| Db8x4.Q75x50.Dn30 | none | -27.4% | -32.7% | -34.3% | -25.1% | -22.4% |
| Db6x3.Q75x50.Dn30 | storm | -25.2% | -21.4% | -26.9% | -23.4% | -20.9% |
| Db6x3.Q75x50.Dn30 | storm [executed one close later] | -27.1% | -19.9% | -28.0% | -25.3% | -19.9% |
| Db6x3.Q75x50.Dn30 | storm + trend half | -27.7% | -17.2% | -26.9% | -19.7% | -18.3% |
| Db6x3.Q75x50.Dn30 | storm + trend out | -30.7% | -12.9% | -26.9% | -16.1% | -16.3% |
| Db6x3.Q75x50.Dn30 | trend half | -28.7% | -24.6% | -31.5% | -20.6% | -18.3% |
| Db6x3.Q75x50.Dn30 | none | -27.4% | -35.3% | -34.8% | -25.0% | -20.9% |
| Db7x3.Q75x50.Dn30 | storm | -25.2% | -21.7% | -26.6% | -23.4% | -20.9% |
| Db7x3.Q75x50.Dn30 | storm [executed one close later] | -27.1% | -20.1% | -27.5% | -25.4% | -19.9% |
| Db7x3.Q75x50.Dn30 | storm + trend half | -27.7% | -17.7% | -26.6% | -19.8% | -18.3% |
| Db7x3.Q75x50.Dn30 | storm + trend out | -30.7% | -13.7% | -26.6% | -16.2% | -16.3% |
| Db7x3.Q75x50.Dn30 | trend half | -28.7% | -23.4% | -31.2% | -20.7% | -18.3% |
| Db7x3.Q75x50.Dn30 | none | -27.4% | -32.7% | -34.5% | -25.1% | -20.9% |
| Db8x4.Q75x50.Dn25 | storm | -25.5% | -21.7% | -27.5% | -23.2% | -23.4% |
| Db8x4.Q75x50.Dn25 | storm [executed one close later] | -27.3% | -20.2% | -28.3% | -24.8% | -21.9% |
| Db8x4.Q75x50.Dn25 | storm + trend half | -27.7% | -17.5% | -27.5% | -19.2% | -20.7% |
| Db8x4.Q75x50.Dn25 | storm + trend out | -30.7% | -13.4% | -27.5% | -15.1% | -20.0% |
| Db8x4.Q75x50.Dn25 | trend half | -28.8% | -24.0% | -32.0% | -20.1% | -20.7% |
| Db8x4.Q75x50.Dn25 | none | -27.6% | -33.8% | -35.1% | -25.0% | -23.4% |
| Db8x4.Q75x50.Dn22 | storm | -25.7% | -21.7% | -27.2% | -23.2% | -23.7% |
| Db8x4.Q75x50.Dn22 | storm [executed one close later] | -27.6% | -20.2% | -28.3% | -24.8% | -22.1% |
| Db8x4.Q75x50.Dn22 | storm + trend half | -28.3% | -17.5% | -27.2% | -19.2% | -21.0% |
| Db8x4.Q75x50.Dn22 | storm + trend out | -31.7% | -13.4% | -27.2% | -15.1% | -20.7% |
| Db8x4.Q75x50.Dn22 | trend half | -29.3% | -24.0% | -31.2% | -20.1% | -21.0% |
| Db8x4.Q75x50.Dn22 | none | -27.8% | -33.8% | -34.3% | -25.0% | -23.7% |
| Db8x2.Q75x50.Dn30 | storm | -25.1% | -22.1% | -25.7% | -23.7% | -22.3% |
| Db8x2.Q75x50.Dn30 | storm [executed one close later] | -26.9% | -20.5% | -26.6% | -25.4% | -21.3% |
| Db8x2.Q75x50.Dn30 | storm + trend half | -27.5% | -18.2% | -25.7% | -20.2% | -19.9% |
| Db8x2.Q75x50.Dn30 | storm + trend out | -30.6% | -14.2% | -25.7% | -16.6% | -18.7% |
| Db8x2.Q75x50.Dn30 | trend half | -28.5% | -23.8% | -30.3% | -20.9% | -19.9% |
| Db8x2.Q75x50.Dn30 | none | -27.2% | -33.0% | -33.5% | -25.2% | -22.3% |
| Db8x4.Q100x50.U75x100.Dn30 | storm | -23.5% | -19.0% | -23.4% | -23.0% | -22.4% |
| Db8x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -24.9% | -17.4% | -23.5% | -25.0% | -21.2% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend half | -26.9% | -15.8% | -23.4% | -19.3% | -19.8% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend out | -31.1% | -12.7% | -23.4% | -15.6% | -18.3% |
| Db8x4.Q100x50.U75x100.Dn30 | trend half | -28.0% | -22.4% | -29.1% | -20.2% | -19.8% |
| Db8x4.Q100x50.U75x100.Dn30 | none | -25.8% | -31.5% | -32.8% | -24.8% | -22.4% |
| Db9x4.Q100x50.U75x100.Dn30 | storm | -23.5% | -20.7% | -23.4% | -23.0% | -22.4% |
| Db9x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -24.9% | -19.4% | -23.5% | -25.0% | -21.2% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend half | -26.9% | -17.1% | -23.4% | -19.3% | -19.8% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend out | -31.1% | -13.6% | -23.4% | -15.6% | -18.3% |
| Db9x4.Q100x50.U75x100.Dn30 | trend half | -28.0% | -23.6% | -29.1% | -20.2% | -19.8% |
| Db9x4.Q100x50.U75x100.Dn30 | none | -25.8% | -33.1% | -32.8% | -24.8% | -22.4% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 30%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +29.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 2 | 17% | +13115% | +121% | 16% | -45% | +1% | +118% | +5882% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +583% | 49% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 26% | +3634% | +11% | 3% | -66% | -15% | +25% | +104% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +88% | 18% | -65% | -14% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 24% | +3131% | +15% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 59% | +1895% | +249% | 42% | -38% | -14% | +71% | +12% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| TDG | 2012-10-05 → 2024-11-27 | 12.1 | 3 | 30% | +1714% | +100% | 24% | -63% | -6% | +106% | +326% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 16% | +1431% | +233% | 44% | -81% | -10% | +284% | +133% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 8 | 24% | +1394% | +88% | 23% | -65% | -16% | +78% | +13% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 35% | +1303% | +234% | 46% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 42% | +1265% | +104% | 27% | -53% | -11% | +59% | +20% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 76; median capture 37%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +23.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-02 | 10.0 | 3 | 19% | +13115% | +139% | 18% | -45% | +1% | +118% | +1820% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +583% | 49% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 31% | +3634% | +46% | 11% | -66% | -15% | +40% | +89% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +88% | 18% | -65% | -14% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 30% | +3131% | +57% | 13% | -48% | -16% | +67% | +39% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PERSISTENT.NS | 2013-02-25 → 2026-12-31 | 13.8 | 5 | 21% | +2827% | +82% | 18% | -56% | -10% | +58% | +59% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 39% | +2783% | +55% | 13% | -59% | -18% | +45% | +16% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| TDG | 2012-10-05 → 2025-08-21 | 12.9 | 7 | 48% | +1923% | +121% | 26% | -63% | -13% | +106% | +30% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 12 | 64% | +1895% | +308% | 47% | -38% | -14% | +71% | +11% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-12-11 | 5.7 | 4 | 18% | +1397% | +182% | 38% | -81% | -15% | +284% | +42% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 11 | 43% | +1394% | +358% | 56% | -65% | -16% | +78% | +25% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 79; median capture 37%, median share of time held 56%, median round trips 3, median re-buy price vs the previous exit +56.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -10%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 3 | 24% | +9748% | +246% | 27% | -70% | -30% | +166% | +610% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 3 | 77% | +9097% | +2683% | 74% | -64% | -3% | +773% | +90% |
| 6920.T | 2012-02-06 → 2022-09-30 | 10.6 | 3 | 46% | +6346% | +1241% | 62% | -67% | +1% | +446% | +167% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +125% | 20% | -59% | -16% | +81% | +383% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 68% | +5097% | +1086% | 63% | -85% | +3% | +234% | +19% |
| NVDA | 2017-05-16 → 2026-11-30 | 9.5 | 3 | 70% | +4433% | +262% | 34% | -66% | -9% | +252% | +255% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 8 | 65% | +4028% | +132% | 23% | -60% | -44% | +114% | +34% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 3 | 76% | +3464% | +1662% | 80% | -34% | +29% | +819% | +46% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 4 | 62% | +3333% | +856% | 64% | -65% | -13% | +1179% | +36% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 35% | +2576% | +216% | 35% | -56% | -8% | +118% | +255% |
| MELI | 2012-03-23 → 2025-10-31 | 13.6 | 10 | 67% | +2359% | +346% | 47% | -69% | -23% | +325% | +14% |
| LRCX | 2016-04-07 → 2026-12-31 | 10.7 | 3 | 35% | +2327% | -32% | -12% | -60% | -48% | +75% | +504% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 3 | 51% | +2011% | +126% | 27% | -63% | -11% | +133% | +208% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| LOTB.BR | 2013-08-20 → 2026-12-31 | 13.4 | 4 | 46% | +1944% | +265% | 43% | -38% | +36% | +41% | +63% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 3 | 95% | +1895% | +1168% | 85% | -38% | +13% | +624% | +25% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 75% | +1591% | +257% | 45% | -48% | -34% | +204% | +26% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 33% | +1576% | +113% | 27% | -38% | +23% | +74% | +688% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 78% | +1495% | +546% | 67% | -51% | -14% | +475% | +15% |
| META | 2013-08-15 → 2026-03-31 | 12.6 | 8 | 62% | +1477% | +213% | 41% | -77% | -15% | +153% | +17% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 44% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 86% | +1437% | +855% | 83% | -64% | -10% | +996% | +30% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 55% | +1394% | +224% | 44% | -65% | -16% | +235% | +11% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| URI | 2012-12-24 → 2025-04-30 | 12.3 | 5 | 37% | +1340% | -14% | -6% | -64% | -14% | +34% | +113% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 70; median capture 34%, median share of time held 52%, median round trips 3, median re-buy price vs the previous exit +46.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 3 | 77% | +9097% | +2683% | 74% | -64% | -3% | +773% | +90% |
| 6920.T | 2012-02-06 → 2022-07-29 | 10.5 | 2 | 26% | +9014% | +207% | 25% | -64% | +1% | +203% | +2872% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 64% | +5097% | +803% | 56% | -85% | +3% | +191% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 3 | 76% | +3464% | +1662% | 80% | -34% | +29% | +819% | +46% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 3 | 38% | +3341% | +161% | 27% | -48% | +5% | +63% | +432% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 5 | 36% | +3333% | +101% | 20% | -65% | -13% | +146% | +90% |
| NVDA | 2017-12-27 → 2026-11-30 | 8.9 | 3 | 56% | +3037% | -14% | -4% | -66% | -21% | +30% | +545% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 35% | +2576% | +216% | 35% | -56% | -8% | +118% | +255% |
| MELI | 2012-03-23 → 2025-10-31 | 13.6 | 10 | 67% | +2359% | +346% | 47% | -69% | -23% | +325% | +14% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 3 | 38% | +2011% | +99% | 23% | -63% | -9% | +133% | +379% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 3 | 95% | +1895% | +1168% | 85% | -38% | +13% | +624% | +25% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 8 | 60% | +1647% | -2% | -1% | -60% | -44% | +114% | +34% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 54% | +1626% | +151% | 32% | -77% | -20% | +153% | +17% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 9 | 61% | +1591% | +218% | 41% | -48% | -34% | +105% | +24% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 78% | +1495% | +546% | 67% | -51% | -14% | +475% | +15% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 44% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 7 | 40% | +1394% | +117% | 29% | -65% | -16% | +235% | +11% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 68% | +1303% | +546% | 71% | -58% | -16% | +173% | +25% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 13 | 55% | +1252% | +104% | 27% | -48% | -19% | +47% | +15% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 19% | +1218% | +22% | 8% | -58% | -9% | +23% | +273% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 67; median capture 29%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +30.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-28 | 10.1 | 2 | 23% | +11279% | +283% | 28% | -45% | +1% | +278% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 55% | +5097% | +2346% | 81% | -85% | -23% | +532% | +19% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | -3% | -1% | -66% | -15% | +18% | +50% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +5% | 1% | -65% | -47% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 40% | +2783% | +10% | 3% | -59% | -22% | +45% | +17% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +15% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -44% | -19% | -73% | -37% | +34% | +1111% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 32% | +1971% | +26% | 8% | -61% | -5% | +18% | +507% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 59% | +1895% | +249% | 42% | -38% | -14% | +71% | +12% |
| TDG | 2012-10-05 → 2024-11-27 | 12.1 | 3 | 30% | +1714% | +100% | 24% | -63% | -6% | +106% | +326% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +259% | 45% | -51% | -14% | +119% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +712% | 77% | -64% | -10% | +413% | +22% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 8 | 24% | +1394% | +88% | 23% | -65% | -16% | +78% | +13% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 36% | +1382% | +103% | 26% | -81% | -10% | +135% | +228% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 3 | 84% | +1372% | +478% | 65% | -62% | -45% | +340% | +62% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 44% | +1303% | +377% | 59% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +217% | 44% | -53% | -16% | +153% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 52% | +1184% | +173% | 39% | -34% | -13% | +139% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 31%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-22 | 10.0 | 2 | 23% | +11164% | +279% | 28% | -45% | +1% | +274% | +2872% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 55% | +5097% | +2346% | 81% | -85% | -23% | +532% | +19% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | -3% | -1% | -66% | -15% | +18% | +50% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 29% | +3333% | +31% | 8% | -65% | -35% | +146% | +29% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 40% | +2783% | +10% | 3% | -59% | -22% | +45% | +17% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +15% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 59% | +1895% | +249% | 42% | -38% | -14% | +71% | +12% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| TDG | 2012-10-05 → 2024-11-27 | 12.1 | 3 | 30% | +1714% | +100% | 24% | -63% | -6% | +106% | +326% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +259% | 45% | -51% | -14% | +119% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 8 | 24% | +1394% | +88% | 23% | -65% | -16% | +78% | +13% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 77% | +1372% | +355% | 56% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 44% | +1303% | +377% | 59% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +217% | 44% | -53% | -16% | +153% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 30%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2022-02-22 | 10.0 | 3 | 20% | +11164% | +80% | 12% | -45% | -4% | +86% | +751% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 37% | +5296% | +56% | 11% | -66% | -15% | +55% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 60% | +5097% | +3114% | 88% | -85% | -23% | +884% | +18% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | -5% | -2% | -59% | -27% | +45% | +18% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 8 | 49% | +3333% | +421% | 47% | -65% | -14% | +320% | +23% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 3 | 50% | +2985% | +655% | 59% | -46% | -9% | +240% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 2313.HK | 2012-01-26 → 2021-07-28 | 9.5 | 11 | 59% | +1895% | +249% | 42% | -38% | -14% | +71% | +12% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| TDG | 2012-10-05 → 2024-11-27 | 12.1 | 3 | 30% | +1714% | +100% | 24% | -63% | -6% | +106% | +326% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 2020.HK | 2013-02-14 → 2026-12-31 | 13.9 | 8 | 24% | +1394% | +88% | 23% | -65% | -16% | +78% | +13% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 71% | +1372% | +355% | 56% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +31% | 10% | -48% | -14% | +28% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 42% | +1303% | +344% | 56% | -58% | -16% | +143% | +13% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 43% | +1265% | +135% | 33% | -53% | -11% | +79% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 42% | +1252% | -2% | -1% | -48% | -19% | +25% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 37, 2013: 61, 2014: 64, 2015: 89, 2016: 83, 2017: 89, 2018: 93, 2019: 92, 2020: 93, 2021: 110, 2022: 126, 2023: 81, 2024: 97, 2025: 122, 2026: 108. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 92 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2015-01-30 | 2025-01-31 | 86 | 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| TDG | 2012-11-30 | 2025-10-31 | 83 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-10-30 | 82 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 82 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| 2313.HK | 2012-11-30 | 2020-04-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| CSU.TO | 2012-11-30 | 2025-09-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2020.HK | 2014-11-28 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2026-09-30 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 72 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| MELI | 2017-07-31 | 2025-09-30 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| BAJFINANCE.NS | 2014-08-29 | 2020-05-29 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2013-06-28 | 2025-02-28 | 68 | 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NOW | 2015-04-30 | 2025-09-30 | 64 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ADBE | 2016-09-30 | 2021-11-30 | 63 | 2016, 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-06-30 | 2025-07-31 | 63 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2019-03-29 | 63 | 2014, 2015, 2016, 2017, 2018, 2019 |
| NVMI.TA | 2017-12-29 | 2026-12-31 | 61 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| CPRT | 2017-05-31 | 2024-09-30 | 60 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| VEEV | 2017-03-31 | 2022-02-28 | 60 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-10-31 | 59 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SOLARINDS.NS | 2015-06-30 | 2026-04-30 | 59 | 2015, 2016, 2022, 2023, 2024, 2025, 2026 |
| DOL.TO | 2013-02-28 | 2026-04-30 | 58 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 6920.T | 2017-06-30 | 2022-08-31 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| URI | 2012-11-30 | 2025-03-31 | 58 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| META | 2015-01-30 | 2026-02-27 | 55 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NEM.DE | 2015-11-30 | 2021-01-29 | 54 | 2015, 2016, 2017, 2018, 2019, 2020, 2021 |
| PAGEIND.NS | 2014-08-29 | 2023-07-31 | 53 | 2014, 2015, 2016, 2017, 2018, 2019, 2022, 2023 |
| TSLA | 2013-11-29 | 2023-01-31 | 52 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| LRCX | 2015-02-27 | 2026-12-31 | 52 | 2015, 2016, 2017, 2018, 2021, 2022, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| ASM.AS | 2020-03-31 | 2025-04-30 | 50 | 2020, 2021, 2022, 2023, 2024, 2025 |
| BKNG | 2012-11-30 | 2025-09-30 | 50 | 2012, 2013, 2014, 2015, 2024, 2025 |
| KLAC | 2012-11-30 | 2026-05-29 | 50 | 2012, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 23, 2013: 36, 2014: 42, 2015: 61, 2016: 57, 2017: 56, 2018: 61, 2019: 66, 2020: 64, 2021: 76, 2022: 73, 2023: 43, 2024: 56, 2025: 76, 2026: 76. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2012-11-30 | 2025-09-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2313.HK | 2012-11-30 | 2020-04-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2026-04-30 | 76 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 72 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| MELI | 2017-07-31 | 2025-09-30 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| NVDA | 2017-07-31 | 2026-10-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| LOTB.BR | 2015-12-31 | 2025-02-28 | 64 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-09-30 | 63 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2015-08-31 | 2022-11-30 | 63 | 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| NOW | 2015-07-31 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| TDG | 2012-11-30 | 2025-10-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| VEEV | 2017-06-30 | 2022-02-28 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| FTNT | 2015-11-30 | 2023-10-31 | 54 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TSLA | 2013-11-29 | 2023-01-31 | 52 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| 2020.HK | 2016-11-30 | 2022-01-31 | 50 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| 2018.HK | 2012-11-30 | 2018-07-31 | 49 | 2012, 2013, 2014, 2016, 2017, 2018 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 49 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 003230.KS | 2018-07-31 | 2026-12-31 | 45 | 2018, 2019, 2023, 2024, 2025, 2026 |
| XYZ | 2018-10-31 | 2022-05-31 | 44 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-12-29 | 2021-07-30 | 44 | 2017, 2018, 2019, 2020, 2021 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |
| NTRA | 2021-03-31 | 2026-12-31 | 42 | 2021, 2022, 2024, 2025, 2026 |
| VBL.NS | 2019-11-29 | 2025-05-30 | 42 | 2019, 2020, 2022, 2023, 2024, 2025 |
| PANW | 2015-11-30 | 2025-07-31 | 42 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| PGHN.SW | 2016-06-30 | 2022-03-31 | 40 | 2016, 2017, 2018, 2021, 2022 |
| HTHT | 2014-07-31 | 2019-09-30 | 39 | 2014, 2016, 2017, 2018, 2019 |
| 068270.KS | 2012-11-30 | 2019-04-30 | 38 | 2012, 2013, 2015, 2016, 2017, 2018, 2019 |
| 0175.HK | 2017-04-28 | 2026-11-30 | 37 | 2017, 2018, 2019, 2025, 2026 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 21, 2015: 22, 2016: 22, 2017: 20, 2018: 22, 2019: 20, 2020: 17, 2021: 17, 2022: 21, 2023: 21, 2024: 24, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-07-29 | 37 | 2013, 2014, 2015, 2020, 2021, 2022 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| SHOP.TO | 2018-10-31 | 2021-10-29 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-02-28 | 29 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-01-31 | 28 | 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-03-29 | 27 | 2014, 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 26 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 24 | 2018, 2023, 2024, 2025, 2026 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 24 | 2016, 2018, 2019 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| FIX | 2023-03-31 | 2026-09-30 | 24 | 2023, 2024, 2026 |
| VBL.NS | 2022-08-31 | 2024-06-28 | 23 | 2022, 2023, 2024 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2015-10-30 | 22 | 2012, 2013, 2014, 2015 |
| 0027.HK | 2012-11-30 | 2014-07-31 | 21 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-08-31 | 21 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2024-08-30 | 19 | 2014, 2015, 2019, 2020, 2024 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| REA.AX | 2013-01-31 | 2014-08-29 | 18 | 2013, 2014 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| ANET | 2017-08-31 | 2024-06-28 | 18 | 2017, 2018, 2024 |
| TRENT.NS | 2023-06-30 | 2024-12-31 | 18 | 2023, 2024 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| 0175.HK | 2017-04-28 | 2018-07-31 | 16 | 2017, 2018 |
| 2313.HK | 2012-11-30 | 2016-09-30 | 16 | 2012, 2013, 2016 |
| REGN | 2012-12-31 | 2015-01-30 | 16 | 2012, 2013, 2014, 2015 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 16 | 2021, 2022, 2024, 2025 |
| SRF.NS | 2022-02-28 | 2023-04-28 | 15 | 2022, 2023 |
| SOLARINDS.NS | 2023-01-31 | 2024-04-30 | 15 | 2023, 2024 |
| TEAM | 2018-12-31 | 2020-03-31 | 15 | 2018, 2019, 2020 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| 2018.HK | 2013-02-28 | 2017-11-30 | 15 | 2013, 2017 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| AMZN | 2016-04-29 | 2018-08-31 | 14 | 2016, 2017, 2018 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 21, 2015: 22, 2016: 22, 2017: 20, 2018: 22, 2019: 20, 2020: 17, 2021: 17, 2022: 21, 2023: 21, 2024: 24, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-07-29 | 37 | 2013, 2014, 2015, 2020, 2021, 2022 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| SHOP.TO | 2018-10-31 | 2021-10-29 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-02-28 | 29 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-01-31 | 28 | 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2019-03-29 | 27 | 2014, 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 26 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 24 | 2018, 2023, 2024, 2025, 2026 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 24 | 2016, 2018, 2019 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| FIX | 2023-03-31 | 2026-09-30 | 24 | 2023, 2024, 2026 |
| VBL.NS | 2022-08-31 | 2024-06-28 | 23 | 2022, 2023, 2024 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| CSU.TO | 2012-11-30 | 2015-10-30 | 22 | 2012, 2013, 2014, 2015 |
| 0027.HK | 2012-11-30 | 2014-07-31 | 21 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-08-31 | 21 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2024-08-30 | 19 | 2014, 2015, 2019, 2020, 2024 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| REA.AX | 2013-01-31 | 2014-08-29 | 18 | 2013, 2014 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| ANET | 2017-08-31 | 2024-06-28 | 18 | 2017, 2018, 2024 |
| TRENT.NS | 2023-06-30 | 2024-12-31 | 18 | 2023, 2024 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| 0175.HK | 2017-04-28 | 2018-07-31 | 16 | 2017, 2018 |
| 2313.HK | 2012-11-30 | 2016-09-30 | 16 | 2012, 2013, 2016 |
| REGN | 2012-12-31 | 2015-01-30 | 16 | 2012, 2013, 2014, 2015 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 16 | 2021, 2022, 2024, 2025 |
| SRF.NS | 2022-02-28 | 2023-04-28 | 15 | 2022, 2023 |
| SOLARINDS.NS | 2023-01-31 | 2024-04-30 | 15 | 2023, 2024 |
| TEAM | 2018-12-31 | 2020-03-31 | 15 | 2018, 2019, 2020 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| 2018.HK | 2013-02-28 | 2017-11-30 | 15 | 2013, 2017 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| AMZN | 2016-04-29 | 2018-08-31 | 14 | 2016, 2017, 2018 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 18, 2014: 21, 2015: 22, 2016: 19, 2017: 20, 2018: 22, 2019: 20, 2020: 18, 2021: 18, 2022: 27, 2023: 24, 2024: 24, 2025: 18, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-07-31 | 2022-01-31 | 45 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2021-10-29 | 40 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2024-12-31 | 35 | 2017, 2018, 2021, 2022, 2023, 2024 |
| TSLA | 2013-11-29 | 2022-05-31 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 35 | 2014, 2015, 2016, 2017, 2018 |
| BAJFINANCE.NS | 2015-06-30 | 2018-12-31 | 32 | 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-03-31 | 29 | 2014, 2015, 2016, 2017 |
| SOLARINDS.NS | 2015-06-30 | 2023-12-29 | 25 | 2015, 2016, 2022, 2023 |
| SUZLON.NS | 2022-04-29 | 2025-03-31 | 24 | 2022, 2023, 2024, 2025 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| HTHT | 2016-11-30 | 2018-11-30 | 23 | 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-07-31 | 23 | 2014, 2015, 2016, 2019, 2020 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| VBL.NS | 2022-08-31 | 2024-04-30 | 21 | 2022, 2023, 2024 |
| CGPOWER.NS | 2022-07-29 | 2023-12-29 | 18 | 2022, 2023 |
| PLTR | 2024-10-31 | 2026-08-31 | 18 | 2024, 2025, 2026 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-02-28 | 17 | 2014, 2016, 2017, 2018, 2019 |
| 2331.HK | 2019-07-31 | 2022-06-30 | 16 | 2019, 2020, 2022 |
| 0175.HK | 2017-04-28 | 2018-07-31 | 16 | 2017, 2018 |
| TIINDIA.NS | 2022-02-28 | 2023-06-30 | 16 | 2022, 2023 |
| TWLO | 2019-04-30 | 2020-09-30 | 16 | 2019, 2020 |
| TEAM | 2018-09-28 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| RKLB | 2025-07-31 | 2026-09-30 | 15 | 2025, 2026 |
| GILD | 2013-03-29 | 2014-09-30 | 15 | 2013, 2014 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| AXON | 2013-09-30 | 2024-04-30 | 15 | 2013, 2014, 2015, 2019, 2020, 2024 |
| 0027.HK | 2012-11-30 | 2014-02-28 | 15 | 2012, 2013, 2014 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |
| ERF.PA | 2012-11-30 | 2013-12-31 | 14 | 2012, 2013 |
| REGN | 2012-11-30 | 2013-12-31 | 14 | 2012, 2013 |
| WTC.AX | 2018-11-30 | 2023-06-30 | 14 | 2018, 2019, 2023 |
| 003230.KS | 2018-07-31 | 2025-08-29 | 13 | 2018, 2024, 2025 |
| 1548.HK | 2018-08-31 | 2023-01-31 | 13 | 2018, 2019, 2023 |
| SE | 2020-12-31 | 2021-12-31 | 13 | 2020, 2021 |
| NEM.DE | 2015-12-31 | 2019-01-31 | 13 | 2015, 2016, 2019 |
| 3998.HK | 2019-04-30 | 2020-04-30 | 13 | 2019, 2020 |
| FTAI | 2024-01-31 | 2025-02-28 | 13 | 2024, 2025 |
| 9992.HK | 2025-03-31 | 2026-02-27 | 12 | 2025, 2026 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 41 | 30 / 11 | 39% | 5.8% | 54% | +12.3% | +9.7% | 19 | 20 | 15 | 8 | 52 |
| 2020-02-19 | 60 | 49 / 11 | 40% | 5.7% | 63% | +20.9% | +24.6% | 22 | 36 | 20 | 16 | 32 |
| 2025-02-19 | 55 | 40 / 15 | 38% | 4.8% | 49% | +16.9% | -1.4% | 28 | 26 | 20 | 10 | 35 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | SHREECEM.NS | 296.26 (2018-01-10) | 178.04 (2018-10-30) | 40% | third | 2019-01-04, 230.83 | 5.8% | 2019-01-14, 213.50 | stop | -7.5% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | ICICIBANK.NS | 5.41 (2018-01-26) | 3.96 (2018-10-05) | 27% | third | 2019-01-04, 4.97 | 10.6% | 2019-03-15, 5.45 | peak | +9.7% |  | 1x |
| 2018-08-29 | BAJFINANCE.NS | 4.10 (2018-08-29) | 2.60 (2018-10-08) | 37% | third | 2019-01-04, 3.55 | 12.8% | 2019-03-18, 4.12 | peak | +15.9% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | SHRIRAMFIN.NS | 4.21 (2018-04-13) | 2.19 (2018-10-08) | 48% | third | 2019-01-08, 2.95 | 2.8% | 2019-01-17, 2.78 | stop | -5.7% |  | 1x |
| 2018-08-29 | SOBI.ST | 29.85 (2018-08-29) | 18.60 (2018-11-13) | 38% | third | 2019-01-08, 23.40 | 4.5% | 2019-02-07, 21.45 | stop | -8.3% | yes | 2x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% | yes | 2x |
| 2018-08-29 | EVO.ST | 16.16 (2018-07-24) | 10.95 (2018-12-27) | 32% | db | 2019-01-09, 12.37 | 9.0% | 2019-04-11, 16.29 | peak | +31.7% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 6669.TW | 4.34 (2018-06-18) | 1.61 (2018-10-11) | 63% | third | 2019-01-11, 2.69 | 6.4% | 2019-10-14, 4.39 | peak | +63.3% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | 2020.HK | 5.31 (2018-06-13) | 3.33 (2018-10-16) | 37% | third | 2019-01-18, 4.07 | 1.9% | 2019-03-04, 5.37 | peak | +32.2% | yes | 2x |
| 2018-08-29 | 6920.T | 19.91 (2018-03-08) | 10.87 (2018-10-29) | 45% | db | 2019-01-18, 13.43 | 18.2% | 2019-03-22, 20.68 | peak | +54.0% |  | 1x |
| 2018-08-29 | SRF.NS | 6.96 (2018-05-01) | 4.38 (2018-10-08) | 37% | third | 2019-01-18, 5.67 | 7.5% | 2019-03-26, 6.97 | peak | +23.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | 1530.HK | 2.57 (2018-06-04) | 0.97 (2019-01-03) | 62% | third | 2019-02-01, 1.53 | 1.8% | 2019-02-11, 1.49 | stop | -2.4% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | 0966.HK | 3.46 (2018-01-23) | 1.87 (2019-01-10) | 46% | third | 2019-02-25, 2.57 | 6.5% | 2019-02-28, 2.38 | stop | -7.4% |  | 1x |
| 2018-08-29 | GRASIM.NS | 18.99 (2017-11-02) | 9.36 (2019-02-05) | 51% | db | 2019-04-01, 11.77 | 19.4% | 2019-08-21, 9.37 | stop | -20.4% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 0175.HK | 3.13 (2017-11-22) | 1.11 (2019-01-08) | 65% | third | 2019-04-05, 1.81 | 1.7% | 2019-04-25, 1.74 | stop | -4.1% |  | 1x |
| 2018-08-29 | 1548.HK | 4.14 (2018-01-29) | 1.21 (2018-12-27) | 71% | third | 2019-04-09, 2.45 | 10.7% | 2019-05-20, 2.15 | stop | -12.2% |  | 1x |
| 2018-08-29 | PAH3.DE | 66.42 (2018-01-16) | 40.16 (2019-01-03) | 40% | third | 2019-04-17, 50.58 | 3.3% | 2019-04-25, 48.82 | stop | -3.5% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2331.HK | 2.50 (2020-01-17) | 1.48 (2020-03-18) | 41% | db | 2020-03-25, 1.80 | 15.0% | 2020-06-02, 2.54 | peak | +41.1% | yes | 2x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | PAH3.DE | 56.95 (2020-01-10) | 24.34 (2020-03-19) | 57% | db | 2020-03-26, 32.59 | 21.8% | 2021-02-18, 58.57 | peak | +79.7% | yes | 2x |
| 2020-02-19 | LGEN.L | 4.22 (2019-12-16) | 1.60 (2020-03-23) | 62% | third | 2020-03-27, 2.54 | 2.6% | 2020-03-30, 2.38 | stop | -6.3% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | ASM.AS | 129.32 (2020-01-24) | 61.52 (2020-03-18) | 52% | third | 2020-03-30, 91.75 | 8.3% | 2020-04-03, 83.82 | stop | -8.6% | yes | 2x |
| 2020-02-19 | LSEG.L | 110.97 (2020-02-19) | 68.85 (2020-03-19) | 38% | third | 2020-03-30, 91.10 | 9.0% | 2020-07-31, 111.20 | peak | +22.1% |  | 1x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | DPLM.L | 27.72 (2020-02-19) | 15.19 (2020-03-19) | 45% | third | 2020-03-31, 19.95 | 2.9% | 2020-04-01, 18.58 | stop | -6.8% | yes | 2x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | EVO.ST | 42.10 (2020-02-19) | 27.03 (2020-03-19) | 36% | third | 2020-03-31, 33.36 | 3.9% | 2020-04-14, 45.45 | peak | +36.2% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 196170.KQ | 17.77 (2020-02-14) | 10.02 (2020-03-19) | 44% | third | 2020-03-31, 14.32 | 12.0% | 2020-05-04, 20.76 | peak | +45.0% |  | 1x |
| 2020-02-19 | 035420.KS | 160.88 (2020-01-16) | 110.82 (2020-03-23) | 31% | third | 2020-03-31, 135.12 | 5.6% | 2020-05-06, 168.70 | peak | +24.9% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | 035720.KS | 31.74 (2020-02-19) | 21.22 (2020-03-19) | 33% | third | 2020-04-03, 25.52 | 3.1% | 2020-05-06, 32.48 | peak | +27.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | 2020.HK | 8.74 (2020-01-16) | 5.13 (2020-03-19) | 41% | third | 2020-04-13, 6.63 | 4.4% | 2020-07-08, 8.84 | peak | +33.5% | yes | 2x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | 2313.HK | 12.32 (2020-01-17) | 7.69 (2020-03-23) | 38% | third | 2020-04-15, 9.63 | 4.1% | 2020-04-24, 9.16 | stop | -4.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | VBL.NS | 1.04 (2020-01-24) | 0.61 (2020-04-03) | 42% | db | 2020-04-20, 0.74 | 14.2% | 2020-12-08, 1.05 | peak | +41.2% |  | 1x |
| 2020-02-19 | 2588.HK | 7.54 (2019-12-16) | 3.32 (2020-03-19) | 56% | third | 2020-04-21, 4.80 | 1.4% | 2020-05-04, 4.48 | stop | -6.6% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | HCLTECH.NS | 6.77 (2020-02-14) | 4.08 (2020-04-03) | 40% | third | 2020-04-30, 5.60 | 11.2% | 2020-07-23, 6.79 | peak | +21.2% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | 1810.HK | 1.79 (2020-01-22) | 1.22 (2020-03-23) | 32% | third | 2020-05-11, 1.48 | 4.8% | 2020-06-24, 1.79 | peak | +20.7% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | 1530.HK | 1.84 (2019-04-09) | 0.79 (2020-03-23) | 57% | third | 2020-05-18, 1.15 | 0.5% | 2020-05-21, 1.12 | stop | -2.0% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2020-02-19 | TRENT.NS | 10.76 (2020-02-19) | 5.25 (2020-03-24) | 51% | db | 2020-06-01, 6.69 | 20.7% | 2021-02-19, 10.88 | peak | +62.8% |  | 1x |
| 2025-02-19 | 9995.HK | 4.18 (2024-05-16) | 2.01 (2025-02-24) | 52% | third | 2025-04-09, 3.31 | 17.3% | 2025-04-15, 4.31 | peak | +30.2% |  | 1x |
| 2025-02-19 | BSE.NS | 22.99 (2025-01-16) | 14.45 (2025-03-11) | 37% | third | 2025-04-09, 21.27 | 18.7% | 2025-04-21, 24.33 | peak | +14.4% |  | 1x |
| 2025-02-19 | VBL.NS | 7.99 (2024-07-29) | 4.96 (2025-02-28) | 38% | third | 2025-04-09, 6.21 | 3.9% | 2025-05-08, 5.73 | stop | -7.7% |  | 1x |
| 2025-02-19 | 1209.HK | 4.46 (2024-10-07) | 3.30 (2025-02-20) | 26% | third | 2025-04-09, 4.09 | 9.8% | 2025-06-10, 4.53 | peak | +10.7% | yes | 2x |
| 2025-02-19 | GMRAIRPORT.NS | 1.21 (2024-07-31) | 0.79 (2025-02-27) | 35% | third | 2025-04-09, 0.99 | 5.9% | 2026-03-23, 0.90 | stop | -9.1% |  | 1x |
| 2025-02-19 | 278470.KS | 55.97 (2024-06-26) | 36.27 (2025-02-20) | 35% | third | 2025-04-11, 45.16 | 5.1% | 2025-05-08, 68.11 | peak | +50.8% |  | 1x |
| 2025-02-19 | 196170.KQ | 245.06 (2024-11-11) | 176.79 (2025-04-07) | 28% | db | 2025-04-11, 198.23 | 9.3% | 2025-05-16, 174.67 | stop | -11.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% |  | 1x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | ADYEN.AS | 1935.60 (2025-02-18) | 1355.27 (2025-04-07) | 30% | third | 2025-04-15, 1641.30 | 5.6% | 2025-06-05, 1947.69 | peak | +18.7% |  | 1x |
| 2025-02-19 | POLICYBZR.NS | 25.82 (2025-01-03) | 15.25 (2025-03-13) | 41% | third | 2025-04-16, 19.24 | 2.4% | 2025-04-25, 18.70 | stop | -2.8% |  | 1x |
| 2025-02-19 | HDFCAMC.NS | 27.59 (2024-10-16) | 19.96 (2025-02-28) | 28% | third | 2025-04-16, 23.14 | 2.8% | 2025-06-06, 28.99 | peak | +25.3% |  | 1x |
| 2025-02-19 | 2020.HK | 12.87 (2024-10-07) | 9.14 (2025-04-07) | 29% | third | 2025-04-16, 10.60 | 2.0% | 2025-10-30, 10.16 | stop | -4.1% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | ETERNAL.NS | 3.58 (2024-12-06) | 2.31 (2025-03-13) | 36% | third | 2025-04-22, 2.79 | 2.1% | 2025-04-25, 2.68 | stop | -3.8% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | OBEROIRLTY.NS | 27.03 (2024-12-18) | 16.86 (2025-02-28) | 38% | db | 2025-04-22, 19.79 | 13.4% | 2026-01-20, 16.68 | stop | -15.7% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | SNOW | 234.03 (2024-02-27) | 130.53 (2025-04-04) | 44% | db | 2025-04-24, 158.66 | 13.7% | 2025-08-28, 241.00 | peak | +51.9% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | 402340.KS | 77.05 (2024-07-11) | 50.54 (2025-04-09) | 34% | third | 2025-04-28, 60.24 | 1.4% | 2025-05-28, 78.60 | peak | +30.5% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | 3998.HK | 0.56 (2024-10-23) | 0.42 (2025-04-07) | 26% | db | 2025-04-28, 0.47 | 6.6% | 2025-09-17, 0.56 | peak | +20.6% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | 9633.HK | 5.74 (2024-05-02) | 3.98 (2025-04-07) | 31% | third | 2025-05-07, 4.64 | 1.6% | 2025-05-22, 4.57 | stop | -1.6% | yes | 2x |
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |
| 2025-02-19 | TRENT.NS | 97.90 (2024-10-11) | 53.34 (2025-04-09) | 46% | third | 2025-06-24, 70.14 | 2.8% | 2025-07-07, 64.22 | stop | -8.4% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-11-28 | 2014-11-28 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2014-02-28 | +2004% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-04-29 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-29 | 2020-05-29 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2012-05-31 | 2025-05-30 | +9% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2026-02-27 | – |  |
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

- FMP symbols requested: 1669; with income statements: 1668; with ≥ 40 quarters (10y): 1444; median first quarter: 2007-03-31; median earnings rows: 68
- Tickers with usable quarters: 1668; median quarters per ticker: 71; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
