# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:54 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1544 tickers with prices · 1668 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18474 | +0.5% | +1.6% | +3.4% | +7.7% | 49% | +19.8% | +1.6% |
| 2 | 19122 | +0.3% | +0.9% | +1.7% | +4.0% | 49% | +16.2% | -2.1% |
| 3 | 19345 | +0.4% | +0.9% | +1.7% | +3.5% | 49% | +15.7% | -2.5% |
| 4 | 19584 | +0.2% | +0.8% | +1.5% | +3.2% | 49% | +15.4% | -2.9% |
| 5 | 19590 | +0.3% | +1.0% | +2.0% | +4.3% | 51% | +16.5% | -1.7% |
| 6 | 19416 | +0.5% | +1.5% | +3.0% | +6.2% | 53% | +18.4% | +0.1% |
| 7 | 19309 | +0.4% | +1.2% | +2.6% | +6.0% | 52% | +18.3% | -0.1% |
| 8 | 19236 | +0.6% | +1.8% | +3.8% | +7.2% | 52% | +19.5% | +1.1% |
| 9 | 19008 | +0.6% | +1.8% | +4.0% | +8.7% | 54% | +20.9% | +2.6% |
| 10 | 18523 | +0.8% | +2.5% | +5.2% | +10.2% | 54% | +22.4% | +4.2% |

Top decile minus bottom decile, 12M excess return: **+2.5 pp**; rank correlation of decile vs 12M excess: **0.60**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 179169 | 14.2% | 3.7% | 6.3% |
| Score decile 10 | 17356 | 20.0% | 5.7% | 8.7% |
| Score decile 1 | 17245 | 17.0% | 5.3% | 7.5% |
| Score top quintile ∩ buy state | 12212 | 19.8% | 5.9% | 7.7% |
| Score top decile ∩ buy state | 6359 | 21.4% | 6.7% | 8.5% |
| Financials lane top decile ∩ buy state | 1048 | 17.3% | 1.9% | 5.5% |
| Current gates proxy | 15274 | 17.3% | 5.5% | 8.9% |
| Inflection (buy state + accelerating growth) | 21327 | 17.0% | 4.8% | 6.8% |
| Score top quintile ∩ buy state OR Inflection | 27139 | 16.9% | 4.6% | 6.5% |
| Buy state, any score (all tickers) | 73287 | 14.2% | 3.7% | 6.6% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.7% / 58% (n=10539)
- 2020–22: +4.8% / 49% (n=3262)
- 2023–26: +10.9% / 49% (n=3555)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 110165 | +0.7% / +0.2% | 51% | +2.0% / +0.6% | 52% | +8.3% / +1.1% | 52% | +0.1% | +0.3% |
| Caution | 49894 | +0.2% / -0.0% | 50% | +0.6% / -0.2% | 49% | +3.0% / -1.3% | 48% | -0.1% | -1.7% |
| Ignition | 38 | +1.6% / +1.0% | 55% | +3.2% / -2.8% | 47% | +15.3% / -0.1% | 49% | +1.1% | +11.1% |
| Pullback-buy | 697 | +0.3% / -0.8% | 47% | +2.0% / +0.0% | 50% | +9.3% / -1.8% | 49% | +0.1% | +4.8% |
| Breakout | 9848 | +0.4% / -0.1% | 49% | +1.0% / -0.5% | 49% | +6.0% / -0.1% | 50% | +0.0% | +2.1% |
| Confirmed trend | 67552 | +0.4% / -0.0% | 50% | +1.3% / -0.0% | 50% | +6.0% / +0.2% | 50% | +0.1% | +2.0% |
| Base | 70753 | +0.1% / -0.1% | 49% | +0.4% / -0.3% | 49% | +2.5% / -0.8% | 49% | -0.2% | -1.5% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 11216 | +0.8% | +2.5% | +11.2% | 56% |
| Caution | 5925 | +0.4% | +1.8% | +7.7% | 52% |
| Pullback-buy | 138 | +1.7% | +3.7% | +17.8% | 54% |
| Breakout | 1590 | +0.4% | +1.4% | +9.4% | 54% |
| Confirmed trend | 11119 | +0.9% | +2.6% | +10.9% | 54% |
| Base | 7569 | +0.6% | +1.2% | +6.1% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +6.0% | +26.4% | 0.37 | -66.6% | 49% | 6 |
| Financials lane: top quintile ∩ Buy state | +8.1% | +21.3% | 0.49 | -62.1% | 55% | 11 |
| Score top decile | +19.2% | +19.9% | 0.99 | -48.7% | 64% | 81 |
| Score top quintile ∩ Buy state | +18.7% | +18.7% | 1.02 | -46.7% | 65% | 58 |
| Score top decile ∩ Buy state | +20.9% | +19.4% | 1.09 | -45.1% | 66% | 30 |
| Score top decile ∩ Confirmed trend | +21.3% | +19.6% | 1.09 | -49.4% | 66% | 26 |
| Buy state only (all tickers) | +13.2% | +15.9% | 0.86 | -47.6% | 66% | 341 |
| Inflection (buy state + accelerating growth) | +15.5% | +17.4% | 0.92 | -49.2% | 64% | 100 |
| Score top quintile ∩ Buy state OR Inflection | +15.4% | +17.0% | 0.93 | -49.5% | 64% | 126 |
| Current gates proxy (beat≥2Q, rev≥20%) | +19.6% | +20.7% | 0.97 | -55.6% | 64% | 75 |
| 12-1 momentum top decile (all) | +19.4% | +21.0% | 0.96 | -54.3% | 68% | 135 |
| Scored universe (equal weight) | +15.1% | +17.2% | 0.91 | -45.2% | 66% | 836 |
| All tickers (equal weight) | +13.7% | +17.7% | 0.82 | -48.5% | 64% | 1348 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.3% | +16.6% | 1.35 | -21.3% | 61% | 30 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.9% | +16.9% | 1.36 | -18.1% | 62% | 26 |
| Score top decile + NDX storm-warning regime | +20.8% | +15.5% | 1.31 | -21.1% | 58% | 81 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.6% | +14.9% | 1.23 | -19.8% | 58% | 100 |
| Scored universe (equal weight) + NDX storm-warning regime | +16.2% | +13.4% | 1.19 | -18.5% | 59% | 836 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.5% | +16.8% | 1.35 | -18.9% | 61% | 30 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.1% | +17.1% | 1.36 | -16.3% | 62% | 26 |
| Score top decile + NDX storm-warning, all-or-nothing | +21.0% | +15.6% | 1.31 | -21.1% | 58% | 81 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.6% | +15.1% | 1.22 | -19.8% | 58% | 100 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +16.2% | +13.7% | 1.17 | -21.6% | 60% | 836 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3239** across 1271 tickers (2358 episodes in names with fundamentals). Median gain 177%, median length 592 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3239 | 92% | **74%** | 43% | 45% |
| Technical buy state (any) | with fundamentals | 2358 | 94% | **76%** | 44% | 45% |
| Score top quintile | with fundamentals | 2358 | 50% | **41%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 2358 | 42% | **29%** | 16% | 33% |
| Current gates proxy | with fundamentals | 2358 | 28% | **19%** | 13% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 2358 | 71% | **50%** | 26% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 2358 | 77% | **56%** | 30% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3179): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 378 | 25% | 33% | 42% | 65% |
| 2009 | 124 | 18% | 35% | 44% | 57% |
| 2010 | 33 | 30% | 42% | 45% | 70% |
| 2011 | 51 | 31% | 53% | 57% | 71% |
| 2012 | 126 | 30% | 49% | 56% | 88% |
| 2013 | 69 | 39% | 35% | 51% | 87% |
| 2014 | 37 | 49% | 35% | 59% | 89% |
| 2015 | 37 | 51% | 78% | 84% | 95% |
| 2016 | 123 | 33% | 68% | 72% | 89% |
| 2017 | 52 | 48% | 65% | 71% | 87% |
| 2018 | 43 | 56% | 77% | 79% | 91% |
| 2019 | 94 | 51% | 63% | 71% | 86% |
| 2020 | 528 | 19% | 45% | 49% | 71% |
| 2021 | 12 | 17% | 50% | 50% | 58% |
| 2022 | 191 | 40% | 58% | 61% | 70% |
| 2023 | 140 | 36% | 69% | 72% | 91% |
| 2024 | 148 | 40% | 69% | 76% | 89% |
| 2025 | 151 | 15% | 50% | 52% | 82% |
| 2026 | 21 | 0% | 5% | 5% | 10% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-04-30 | 4% | 2022-07-29 | 37% | yes | -28% |
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-10-31 | 22% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| 0027.HK | 2008-09-29 | 2014-01-17 | +5528% | 2010-04-30 | 39% | 2010-08-31 | 23% | yes | -27% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2012-10-31 | 8% | 2009-07-31 | 66% | yes | -21% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| 2333.HK | 2008-08-07 | 2013-10-23 | +3233% | 2012-05-31 | 7% | 2012-11-30 | 3% | yes | -28% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2020-03-31 | 15% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| CSU.TO | 2008-10-27 | 2015-07-29 | +2944% | 2009-06-30 | 60% | 2010-05-31 | 42% | yes | -10% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +21.0% | -35.7% | 2026-11-23 | 1.22 | 2754 | 36% | +7.5% | -2.5% | 7% | 0% | 53 / 92 | 37.3 | 68 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +20.1% | -33.3% | 2026-11-23 | 1.22 | 2754 | 36% | +7.5% | -2.5% | 7% | 0% | 53 / 92 | 37.3 | 68 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -27.3% | 2026-11-23 | 1.27 | 2446 | 38% | +7.9% | -2.3% | 7% | 0% | 67 / 99 | 35.9 | 68 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.4% | -30.7% | 2026-11-20 | 1.29 | 1630 | 42% | +11.8% | -3.1% | 10% | 1% | 98 / 138 | 33.2 | 68 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +21.4% | -28.1% | 2026-11-20 | 1.29 | 1630 | 42% | +11.8% | -3.1% | 10% | 1% | 98 / 138 | 33.2 | 68 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -25.6% | 2023-03-13 | 1.27 | 1486 | 42% | +10.2% | -3.3% | 9% | 0% | 98 / 138 | 30.4 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.8% | -29.4% | 2026-11-20 | 1.32 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.7% | -27.2% | 2011-11-25 | 1.34 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.3% | -27.2% | 2023-03-13 | 1.31 | 1342 | 47% | +15.1% | -1.6% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -27.5% | 2011-11-25 | 1.27 | 1277 | 44% | +12.2% | -2.4% | 11% | 0% | 115 / 159 | 30.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +21.7% | -25.0% | 2023-03-13 | 1.36 | 1635 | 46% | +14.3% | -2.0% | 11% | 1% | 123 / 169 | 40.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +22.0% | -24.8% | 2018-12-24 | 1.38 | 1697 | 46% | +14.5% | -1.7% | 12% | 1% | 126 / 171 | 42.9 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.7% | -25.1% | 2011-10-03 | 1.37 | 1346 | 48% | +26.7% | -0.8% | 15% | 3% | 180 / 309 | 61.3 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.1% | -25.1% | 2026-11-20 | 1.36 | 1269 | 46% | +22.5% | -1.7% | 14% | 3% | 153 / 261 | 48.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +23.0% | -28.3% | 2011-11-25 | 1.33 | 1350 | 46% | +16.2% | -1.8% | 12% | 1% | 127 / 180 | 35.9 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +23.4% | -26.2% | 2018-12-24 | 1.37 | 1354 | 46% | +16.5% | -1.9% | 12% | 2% | 127 / 178 | 35.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.8% | -25.9% | 2026-11-20 | 1.38 | 1360 | 46% | +16.9% | -1.9% | 12% | 1% | 127 / 178 | 35.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.9% | -26.0% | 2023-02-24 | 1.38 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.9% | -27.4% | 2019-02-21 | 1.31 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.8% | -29.6% | 2009-03-20 | 1.24 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.2% | -51.5% | 2009-03-20 | 1.05 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +18.4% | -27.6% | 2011-11-25 | 1.20 | 1392 | 47% | +9.0% | -1.3% | 9% | 1% | 97 / 139 | 28.6 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +20.4% | -27.2% | 2011-11-25 | 1.27 | 1361 | 46% | +11.9% | -1.9% | 11% | 1% | 113 / 159 | 31.9 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +23.0% | -31.5% | 2011-11-25 | 1.36 | 1147 | 44% | +13.7% | -2.8% | 11% | 1% | 110 / 157 | 26.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +22.0% | -26.7% | 2011-11-25 | 1.33 | 1307 | 46% | +14.7% | -1.9% | 11% | 1% | 122 / 167 | 32.1 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +22.5% | -27.1% | 2011-11-25 | 1.36 | 1206 | 45% | +14.9% | -2.3% | 11% | 1% | 119 / 166 | 29.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +22.9% | -26.7% | 2023-02-24 | 1.38 | 1091 | 45% | +15.6% | -2.5% | 12% | 1% | 119 / 166 | 26.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +21.6% | -29.7% | 2011-11-25 | 1.29 | 852 | 46% | +15.0% | -1.7% | 11% | 0% | 119 / 165 | 20.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +24.9% | -27.5% | 2011-11-25 | 1.44 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +24.5% | -25.6% | 2011-11-21 | 1.41 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +17.6% | -27.7% | 2011-11-25 | 1.21 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +19.3% | -30.0% | 2011-11-25 | 1.26 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.2% | -27.7% | 2011-11-25 | 1.21 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.8% | -25.4% | 2019-01-14 | 1.34 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +29.8% | -30.0% | 2023-03-13 | 1.46 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.0% | -28.5% | 2023-02-24 | 1.37 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.2% | -27.8% | 2023-02-24 | 1.37 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +22.5% | -27.2% | 2011-11-25 | 1.35 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +23.4% | -27.2% | 2011-11-25 | 1.38 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +25.9% | -27.2% | 2011-11-25 | 1.45 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +24.4% | -27.2% | 2011-11-25 | 1.41 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +26.8% | -27.2% | 2011-11-25 | 1.47 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +26.8% | -27.2% | 2011-11-25 | 1.47 | 1504 | 45% | +15.3% | -2.2% | 11% | 1% | 113 / 158 | 34.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +23.4% | -27.2% | 2011-11-25 | 1.37 | 1532 | 45% | +14.9% | -1.9% | 11% | 1% | 105 / 151 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +26.0% | -27.2% | 2011-11-25 | 1.45 | 1532 | 45% | +14.9% | -1.9% | 11% | 1% | 105 / 151 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +26.8% | -27.8% | 2020-04-03 | 1.47 | 1532 | 45% | +14.9% | -1.9% | 11% | 1% | 105 / 151 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +27.0% | -27.8% | 2020-04-03 | 1.47 | 1532 | 45% | +14.9% | -1.9% | 11% | 1% | 105 / 151 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.9% | -29.4% | 2023-03-13 | 1.35 | 1401 | 44% | +14.7% | -2.4% | 11% | 1% | 122 / 167 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +28.7% | -29.4% | 2023-03-13 | 1.49 | 1401 | 44% | +14.7% | -2.4% | 11% | 1% | 122 / 167 | 33.7 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +27.4% | -27.2% | 2011-11-25 | 1.49 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +25.0% | -30.0% | 2023-03-13 | 1.32 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +27.2% | -30.0% | 2023-03-13 | 1.35 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +22.1% | -30.0% | 2023-03-13 | 1.30 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +24.0% | -30.0% | 2023-03-13 | 1.26 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +25.8% | -30.0% | 2023-03-13 | 1.32 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +25.0% | -27.2% | 2011-11-25 | 1.35 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +29.8% | -27.2% | 2011-11-25 | 1.49 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.1% | -28.2% | 2010-05-25 | 1.51 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +27.4% | -27.2% | 2011-11-25 | 1.48 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +28.8% | -27.2% | 2011-11-25 | 1.43 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.7% | -27.2% | 2011-11-25 | 1.48 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.8% | -27.2% | 2011-11-25 | 1.43 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.0% | -27.2% | 2011-11-25 | 1.47 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +30.5% | -27.2% | 2011-11-25 | 1.48 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +30.6% | -27.2% | 2011-11-25 | 1.48 | 1342 | 46% | +15.1% | -1.9% | 12% | 1% | 123 / 167 | 33.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +29.7% | -27.5% | 2011-11-25 | 1.57 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.0% | -27.9% | 2010-05-25 | 1.56 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +31.5% | -28.2% | 2010-06-08 | 1.49 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +30.0% | -28.2% | 2011-11-25 | 1.57 | 1587 | 47% | +17.0% | -1.6% | 12% | 1% | 122 / 165 | 38.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.4% | -28.2% | 2011-11-25 | 1.56 | 1587 | 47% | +17.0% | -1.6% | 12% | 1% | 122 / 165 | 38.5 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +29.8% | -28.6% | 2011-11-25 | 1.54 | 1550 | 46% | +17.2% | -1.7% | 12% | 1% | 127 / 170 | 39.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.1% | -28.6% | 2011-11-25 | 1.53 | 1550 | 46% | +17.2% | -1.7% | 12% | 1% | 127 / 170 | 39.0 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +29.5% | -28.8% | 2026-11-20 | 1.53 | 1586 | 46% | +17.0% | -1.8% | 12% | 1% | 126 / 169 | 39.6 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.9% | -28.8% | 2026-11-20 | 1.52 | 1586 | 46% | +17.0% | -1.8% | 12% | 1% | 126 / 169 | 39.6 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.4% | -27.9% | 2010-05-25 | 1.52 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +30.1% | -28.1% | 2010-06-08 | 1.46 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +32.4% | -27.9% | 2010-05-25 | 1.54 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +31.3% | -28.2% | 2010-06-08 | 1.49 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +32.8% | -27.9% | 2010-05-25 | 1.55 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +31.6% | -28.2% | 2010-06-08 | 1.49 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +32.9% | -27.9% | 2010-05-25 | 1.55 | 1598 | 46% | +16.1% | -1.9% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +31.6% | -28.2% | 2010-06-08 | 1.49 | 1598 | 47% | +15.8% | -1.6% | 12% | 1% | 116 / 160 | 37.8 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +23.8% | -32.2% | 2026-11-20 | 1.34 | 1558 | 46% | +15.1% | -1.6% | 12% | 1% | 126 / 170 | 39.2 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.9% | -27.0% | 2026-11-20 | 1.36 | 1558 | 46% | +15.1% | -1.6% | 12% | 1% | 126 / 170 | 39.2 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -26.8% | 2026-11-25 | 1.34 | 1565 | 45% | +12.9% | -2.1% | 11% | 0% | 119 / 161 | 37.1 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +20.7% | -45.7% | 2009-03-20 | 1.08 | 1558 | 46% | +15.1% | -1.6% | 12% | 1% | 126 / 170 | 39.2 | 68 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.2% | -27.3% | 2023-03-13 | 1.51 | 1558 | 46% | +15.1% | -1.6% | 12% | 1% | 126 / 170 | 39.2 | 68 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.7% | -33.1% | 2026-11-23 | 1.23 | 1248 | 43% | +12.9% | -3.0% | 11% | 1% | 115 / 155 | 28.4 | 68 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.8% | -30.2% | 2026-11-20 | 1.24 | 1248 | 43% | +12.9% | -3.0% | 11% | 1% | 115 / 155 | 28.4 | 68 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -29.1% | 2026-11-23 | 1.25 | 1156 | 46% | +12.2% | -2.6% | 11% | 1% | 116 / 156 | 26.7 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +23.4% | -30.2% | 2026-11-20 | 1.30 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.9% | -26.8% | 2026-11-20 | 1.33 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -28.3% | 2023-03-13 | 1.33 | 1383 | 48% | +14.7% | -0.7% | 11% | 1% | 124 / 178 | 36.5 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.8% | -25.8% | 2023-03-13 | 1.35 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.6% | -27.6% | 2019-02-13 | 1.28 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.9% | -30.7% | 2008-10-27 | 1.22 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +20.5% | -53.3% | 2008-10-27 | 1.03 | 1367 | 48% | +16.1% | -0.8% | 12% | 1% | 151 / 191 | 38.6 | 68 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.2% | -33.0% | 2026-11-20 | 1.35 | 1332 | 36% | +8.8% | -2.8% | 8% | 0% | 52 / 94 | 18.4 | 31 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.1% | -30.1% | 2026-11-20 | 1.35 | 1332 | 36% | +8.8% | -2.8% | 8% | 0% | 52 / 94 | 18.4 | 31 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.8% | 2023-03-13 | 1.36 | 1164 | 39% | +9.5% | -2.4% | 8% | 0% | 72 / 102 | 17.6 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.2% | -32.9% | 2023-02-22 | 1.33 | 764 | 45% | +14.3% | -2.2% | 11% | 0% | 99 / 141 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -33.1% | 2023-02-22 | 1.35 | 764 | 45% | +14.3% | -2.2% | 11% | 0% | 99 / 141 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -32.0% | 2023-02-24 | 1.26 | 685 | 44% | +11.3% | -2.9% | 10% | 0% | 99 / 140 | 14.3 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.5% | -30.2% | 2023-02-22 | 1.31 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -29.7% | 2023-02-22 | 1.35 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.3% | -29.8% | 2023-02-22 | 1.34 | 634 | 49% | +17.7% | -0.8% | 13% | 2% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -30.3% | 2023-02-24 | 1.22 | 593 | 47% | +12.8% | -1.9% | 11% | 1% | 119 / 159 | 14.0 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.6% | -29.7% | 2023-02-22 | 1.35 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -31.7% | 2019-02-21 | 1.24 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.9% | -37.9% | 2009-07-06 | 1.25 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.4% | -57.9% | 2009-07-06 | 1.11 | 634 | 48% | +17.7% | -0.8% | 13% | 1% | 128 / 170 | 15.9 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.1% | -26.9% | 2011-10-03 | 1.44 | 895 | 49% | +18.8% | -0.6% | 13% | 1% | 117 / 159 | 21.0 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.9% | -28.0% | 2025-04-07 | 1.43 | 895 | 49% | +18.4% | -0.5% | 13% | 1% | 117 / 159 | 21.0 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.1% | -29.8% | 2010-05-25 | 1.55 | 895 | 49% | +18.8% | -0.6% | 13% | 1% | 117 / 159 | 21.0 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.7% | -30.4% | 2010-07-02 | 1.50 | 895 | 49% | +18.4% | -0.5% | 13% | 1% | 117 / 159 | 21.0 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.4% | -30.5% | 2026-11-20 | 1.37 | 773 | 47% | +18.2% | -1.5% | 13% | 2% | 132 / 173 | 19.7 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -27.3% | 2023-03-13 | 1.40 | 773 | 47% | +18.2% | -1.5% | 13% | 2% | 132 / 173 | 19.7 | 31 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -28.0% | 2023-02-24 | 1.36 | 773 | 47% | +14.7% | -2.1% | 12% | 1% | 122 / 160 | 18.2 | 31 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -32.7% | 2023-02-24 | 1.19 | 604 | 47% | +15.2% | -1.5% | 11% | 0% | 118 / 158 | 14.2 | 31 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.2% | 2023-02-24 | 1.19 | 604 | 47% | +15.2% | -1.5% | 11% | 0% | 118 / 158 | 14.2 | 31 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -31.6% | 2016-04-05 | 1.17 | 559 | 49% | +14.5% | -0.7% | 12% | 1% | 119 / 158 | 13.2 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.3% | -29.9% | 2023-03-13 | 1.35 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -28.5% | 2023-03-13 | 1.37 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -31.4% | 2023-03-13 | 1.35 | 691 | 48% | +17.6% | -0.8% | 13% | 2% | 123 / 176 | 18.1 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.1% | -27.6% | 2023-03-20 | 1.36 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.9% | -30.8% | 2019-02-20 | 1.25 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -43.2% | 2009-06-23 | 1.23 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.7% | -63.2% | 2009-06-23 | 1.08 | 682 | 49% | +20.0% | -0.4% | 14% | 2% | 152 / 193 | 19.5 | 31 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.9% | -33.4% | 2026-11-20 | 1.28 | 1200 | 36% | +8.2% | -2.9% | 7% | 0% | 53 / 92 | 16.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.8% | -30.9% | 2023-03-13 | 1.28 | 1200 | 36% | +8.2% | -2.9% | 7% | 0% | 53 / 92 | 16.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -30.9% | 2023-03-13 | 1.26 | 1050 | 39% | +8.9% | -2.6% | 8% | 0% | 70 / 101 | 15.6 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -34.0% | 2023-02-22 | 1.29 | 676 | 44% | +13.9% | -2.4% | 12% | 0% | 98 / 139 | 13.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -33.8% | 2023-02-22 | 1.31 | 676 | 44% | +13.9% | -2.4% | 12% | 0% | 98 / 139 | 13.9 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -32.4% | 2023-02-24 | 1.24 | 605 | 44% | +11.3% | -2.5% | 11% | 0% | 100 / 139 | 12.5 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -31.9% | 2023-02-21 | 1.31 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -31.3% | 2023-02-21 | 1.34 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.6% | -31.8% | 2023-02-22 | 1.31 | 561 | 48% | +17.3% | -1.4% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -32.3% | 2023-02-24 | 1.23 | 523 | 46% | +12.6% | -2.1% | 12% | 1% | 121 / 158 | 12.2 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -31.3% | 2023-02-21 | 1.36 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.6% | -31.9% | 2019-02-26 | 1.27 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -40.0% | 2009-07-06 | 1.25 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.2% | -61.2% | 2009-07-06 | 1.09 | 561 | 48% | +17.4% | -1.3% | 13% | 2% | 128 / 168 | 14.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -27.4% | 2011-10-03 | 1.43 | 826 | 47% | +18.2% | -1.4% | 13% | 1% | 112 / 155 | 19.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.7% | -28.3% | 2009-07-06 | 1.39 | 826 | 47% | +17.8% | -1.5% | 13% | 1% | 112 / 155 | 19.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -29.5% | 2010-05-25 | 1.53 | 826 | 47% | +18.2% | -1.4% | 13% | 1% | 112 / 155 | 19.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.5% | -29.4% | 2010-07-02 | 1.47 | 826 | 47% | +17.8% | -1.5% | 13% | 1% | 112 / 155 | 19.0 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -29.7% | 2023-03-13 | 1.32 | 704 | 46% | +16.8% | -2.5% | 13% | 2% | 129 / 170 | 17.6 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.4% | -28.3% | 2023-02-22 | 1.35 | 704 | 46% | +16.8% | -2.5% | 13% | 2% | 129 / 170 | 17.6 | 27 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.0% | 2023-02-24 | 1.28 | 705 | 46% | +13.6% | -2.6% | 11% | 1% | 119 / 157 | 16.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -33.4% | 2023-02-24 | 1.12 | 536 | 46% | +14.7% | -1.8% | 12% | 1% | 118 / 156 | 12.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -32.9% | 2023-05-02 | 1.12 | 536 | 46% | +14.7% | -1.8% | 12% | 1% | 118 / 156 | 12.4 | 27 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -32.8% | 2016-04-05 | 1.11 | 502 | 49% | +14.0% | -0.5% | 12% | 1% | 121 / 156 | 11.7 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.5% | -31.3% | 2023-03-13 | 1.36 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.5% | -29.8% | 2023-03-13 | 1.39 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -32.7% | 2023-03-13 | 1.31 | 629 | 46% | +15.6% | -1.8% | 12% | 2% | 123 / 170 | 16.0 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.4% | -28.9% | 2023-03-20 | 1.38 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.1% | -31.3% | 2019-02-20 | 1.27 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.8% | -37.8% | 2008-10-27 | 1.24 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.9% | -62.3% | 2008-10-27 | 1.09 | 624 | 46% | +18.6% | -1.6% | 13% | 2% | 151 / 187 | 17.4 | 27 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.7% | -33.3% | 2026-11-20 | 1.30 | 1252 | 36% | +8.5% | -2.8% | 7% | 0% | 51 / 92 | 16.9 | 29 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.4% | -30.9% | 2023-03-13 | 1.30 | 1252 | 36% | +8.5% | -2.8% | 7% | 0% | 51 / 92 | 16.9 | 29 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -30.9% | 2023-03-13 | 1.28 | 1089 | 38% | +9.1% | -2.5% | 8% | 0% | 70 / 101 | 16.1 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -33.5% | 2023-02-22 | 1.33 | 711 | 44% | +14.1% | -2.7% | 12% | 0% | 99 / 139 | 14.6 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -33.4% | 2023-02-22 | 1.35 | 711 | 44% | +14.1% | -2.7% | 12% | 0% | 99 / 139 | 14.6 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -32.3% | 2023-02-24 | 1.24 | 636 | 44% | +11.0% | -2.9% | 10% | 0% | 99 / 138 | 13.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -31.6% | 2023-02-21 | 1.30 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -31.0% | 2023-02-21 | 1.33 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.2% | -31.2% | 2023-02-22 | 1.30 | 588 | 48% | +18.0% | -1.3% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -32.0% | 2023-02-24 | 1.21 | 550 | 47% | +12.7% | -2.1% | 12% | 1% | 121 / 159 | 13.0 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -31.0% | 2023-02-21 | 1.34 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.1% | -31.7% | 2019-02-21 | 1.24 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.0% | -40.0% | 2009-07-06 | 1.23 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.9% | -61.2% | 2009-07-06 | 1.08 | 588 | 48% | +17.9% | -1.1% | 13% | 2% | 128 / 170 | 14.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -28.0% | 2011-10-03 | 1.43 | 847 | 48% | +18.9% | -0.8% | 13% | 1% | 114 / 158 | 19.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.8% | -28.3% | 2009-07-06 | 1.39 | 847 | 48% | +18.5% | -1.1% | 14% | 1% | 114 / 158 | 19.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.3% | -30.1% | 2023-10-26 | 1.53 | 847 | 48% | +18.9% | -0.8% | 13% | 1% | 114 / 158 | 19.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.8% | -29.8% | 2023-10-26 | 1.47 | 847 | 48% | +18.5% | -1.1% | 14% | 1% | 114 / 158 | 19.8 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.9% | -30.4% | 2026-11-20 | 1.33 | 722 | 46% | +17.7% | -2.6% | 13% | 2% | 127 / 170 | 18.1 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.7% | -28.0% | 2023-02-22 | 1.36 | 722 | 46% | +17.7% | -2.6% | 13% | 2% | 127 / 170 | 18.1 | 29 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -28.8% | 2023-02-24 | 1.29 | 725 | 45% | +13.9% | -2.6% | 12% | 1% | 118 / 158 | 16.9 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -33.4% | 2023-02-24 | 1.16 | 564 | 46% | +14.7% | -2.3% | 11% | 1% | 117 / 155 | 12.9 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.9% | 2023-05-02 | 1.16 | 564 | 46% | +14.7% | -2.3% | 11% | 1% | 117 / 155 | 12.9 | 29 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -32.8% | 2016-04-05 | 1.15 | 523 | 48% | +14.0% | -1.5% | 11% | 1% | 118 / 155 | 12.1 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.4% | -30.7% | 2023-03-13 | 1.36 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.4% | -29.2% | 2023-03-13 | 1.38 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -32.3% | 2023-03-13 | 1.31 | 648 | 46% | +16.1% | -1.6% | 12% | 2% | 123 / 173 | 16.7 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.4% | -28.3% | 2023-03-20 | 1.38 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.2% | -31.4% | 2019-02-20 | 1.28 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.9% | -37.5% | 2008-10-27 | 1.24 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.8% | -61.9% | 2008-10-27 | 1.09 | 644 | 48% | +19.1% | -1.1% | 14% | 3% | 151 / 189 | 18.2 | 29 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | drift | storm | +27.8% | -33.2% | 2026-11-20 | 1.33 | 1253 | 37% | +8.9% | -2.7% | 8% | 0% | 53 / 95 | 17.6 | 28 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | monthly EW | storm | +26.9% | -29.7% | 2026-11-20 | 1.34 | 1253 | 37% | +8.9% | -2.7% | 8% | 0% | 53 / 95 | 17.6 | 28 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.4% | 2023-03-13 | 1.36 | 1095 | 39% | +9.5% | -2.3% | 8% | 0% | 73 / 104 | 16.8 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.9% | -31.5% | 2023-02-22 | 1.35 | 708 | 45% | +15.2% | -2.2% | 12% | 0% | 99 / 144 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -31.5% | 2023-02-22 | 1.38 | 708 | 45% | +15.2% | -2.2% | 12% | 0% | 99 / 144 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.8% | 2023-02-24 | 1.30 | 637 | 45% | +12.2% | -2.4% | 11% | 0% | 101 / 143 | 13.6 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.5% | -31.7% | 2023-02-24 | 1.31 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -31.3% | 2023-02-24 | 1.35 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.1% | -31.2% | 2023-02-24 | 1.36 | 588 | 49% | +18.8% | -0.7% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -33.8% | 2023-02-24 | 1.21 | 550 | 47% | +13.7% | -1.6% | 12% | 1% | 125 / 162 | 13.4 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.8% | -31.3% | 2023-02-24 | 1.35 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.6% | -31.9% | 2019-02-26 | 1.25 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -44.3% | 2009-07-06 | 1.22 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.7% | -65.6% | 2009-07-06 | 1.06 | 588 | 48% | +18.7% | -0.8% | 13% | 2% | 130 / 173 | 15.1 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.7% | -26.9% | 2011-10-03 | 1.43 | 853 | 49% | +19.4% | -0.7% | 13% | 1% | 118 / 160 | 20.3 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -28.1% | 2025-04-07 | 1.44 | 853 | 49% | +19.0% | -0.5% | 14% | 1% | 118 / 160 | 20.3 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.6% | -29.8% | 2010-05-25 | 1.53 | 853 | 49% | +19.4% | -0.7% | 13% | 1% | 118 / 160 | 20.3 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.9% | -30.4% | 2010-07-02 | 1.51 | 853 | 49% | +19.0% | -0.5% | 14% | 1% | 118 / 160 | 20.3 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.1% | -30.4% | 2023-03-13 | 1.33 | 730 | 47% | +17.7% | -1.9% | 14% | 2% | 132 / 174 | 18.8 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.2% | -29.1% | 2023-03-13 | 1.37 | 730 | 47% | +17.7% | -1.9% | 14% | 2% | 132 / 174 | 18.8 | 28 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -30.3% | 2023-03-13 | 1.30 | 730 | 46% | +14.4% | -2.4% | 12% | 1% | 124 / 162 | 17.5 | 28 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -33.5% | 2023-02-24 | 1.16 | 562 | 48% | +15.7% | -0.9% | 11% | 1% | 120 / 161 | 13.5 | 28 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.6% | -33.0% | 2023-03-20 | 1.17 | 562 | 48% | +15.7% | -0.9% | 11% | 1% | 120 / 161 | 13.5 | 28 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -31.7% | 2023-03-10 | 1.15 | 520 | 50% | +15.2% | +0.1% | 12% | 1% | 124 / 162 | 12.6 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | drift | storm | +28.6% | -30.6% | 2023-03-13 | 1.33 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm | +27.6% | -29.1% | 2023-03-13 | 1.35 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -32.5% | 2023-03-13 | 1.32 | 652 | 48% | +16.9% | -0.8% | 13% | 1% | 123 / 177 | 17.1 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.6% | -28.2% | 2023-03-20 | 1.34 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -30.8% | 2019-02-20 | 1.23 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -43.2% | 2009-06-23 | 1.21 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | none | +24.3% | -63.1% | 2009-06-23 | 1.07 | 643 | 49% | +19.7% | -0.5% | 14% | 2% | 152 / 194 | 18.5 | 28 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | drift | storm | +28.1% | -31.8% | 2023-03-13 | 1.33 | 1171 | 37% | +9.1% | -2.7% | 8% | 0% | 55 / 95 | 16.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | monthly EW | storm | +27.2% | -30.4% | 2023-03-13 | 1.34 | 1171 | 37% | +9.1% | -2.7% | 8% | 0% | 55 / 95 | 16.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.2% | 2023-03-13 | 1.35 | 1025 | 39% | +9.7% | -2.4% | 8% | 0% | 71 / 104 | 15.8 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -31.9% | 2023-03-20 | 1.35 | 661 | 45% | +15.6% | -2.6% | 12% | 0% | 100 / 143 | 14.0 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -31.9% | 2023-03-20 | 1.39 | 661 | 45% | +15.6% | -2.6% | 12% | 0% | 100 / 143 | 14.0 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -31.3% | 2023-03-20 | 1.32 | 594 | 45% | +12.4% | -2.8% | 11% | 0% | 102 / 143 | 12.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -31.6% | 2023-03-13 | 1.31 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -31.1% | 2023-03-13 | 1.36 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -31.7% | 2023-03-13 | 1.37 | 550 | 49% | +19.5% | -0.7% | 14% | 2% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -34.1% | 2023-02-27 | 1.24 | 515 | 48% | +14.0% | -1.2% | 12% | 1% | 126 / 163 | 12.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.4% | -30.9% | 2023-02-24 | 1.37 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -33.2% | 2019-02-26 | 1.27 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.0% | -43.7% | 2009-07-06 | 1.25 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -64.9% | 2009-07-06 | 1.08 | 550 | 49% | +19.3% | -0.7% | 14% | 1% | 130 / 173 | 14.2 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -26.9% | 2011-10-03 | 1.43 | 810 | 49% | +19.7% | -0.7% | 14% | 1% | 118 / 160 | 19.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.7% | -28.1% | 2025-04-07 | 1.44 | 810 | 49% | +19.5% | -0.6% | 14% | 1% | 118 / 160 | 19.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.7% | -29.8% | 2010-05-25 | 1.53 | 810 | 49% | +19.7% | -0.7% | 14% | 1% | 118 / 160 | 19.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.4% | -30.4% | 2010-07-02 | 1.52 | 810 | 49% | +19.5% | -0.6% | 14% | 1% | 118 / 160 | 19.3 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.2% | -32.2% | 2023-03-13 | 1.32 | 685 | 47% | +18.1% | -2.0% | 14% | 1% | 132 / 174 | 17.7 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.2% | -30.6% | 2023-03-13 | 1.36 | 685 | 47% | +18.1% | -2.0% | 14% | 1% | 132 / 174 | 17.7 | 26 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.7% | 2023-03-13 | 1.29 | 686 | 45% | +14.6% | -2.6% | 12% | 1% | 122 / 162 | 16.5 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -36.7% | 2023-03-13 | 1.13 | 524 | 47% | +16.1% | -1.3% | 12% | 1% | 118 / 161 | 12.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.6% | -36.1% | 2023-03-13 | 1.14 | 524 | 47% | +16.1% | -1.3% | 12% | 1% | 118 / 161 | 12.6 | 26 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -33.2% | 2023-03-13 | 1.18 | 486 | 50% | +15.6% | -0.3% | 12% | 1% | 122 / 161 | 11.8 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | drift | storm | +28.8% | -31.9% | 2023-03-13 | 1.32 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm | +27.9% | -30.2% | 2023-03-13 | 1.35 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -33.5% | 2023-03-13 | 1.31 | 610 | 47% | +17.2% | -1.2% | 13% | 1% | 123 / 178 | 16.1 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -29.3% | 2023-03-20 | 1.34 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -32.5% | 2019-02-20 | 1.23 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | trend half | +23.5% | -43.6% | 2009-06-23 | 1.22 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | none | +24.7% | -63.7% | 2009-06-23 | 1.08 | 599 | 48% | +20.4% | -0.6% | 15% | 2% | 152 / 196 | 17.4 | 26 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.1% | -33.1% | 2026-11-20 | 1.27 | 1262 | 37% | +8.2% | -2.8% | 7% | 0% | 50 / 92 | 17.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.3% | -30.2% | 2026-11-20 | 1.28 | 1262 | 37% | +8.2% | -2.8% | 7% | 0% | 50 / 92 | 17.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -30.0% | 2023-03-13 | 1.28 | 1094 | 39% | +8.9% | -2.5% | 8% | 0% | 70 / 101 | 16.2 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.8% | -33.4% | 2023-02-22 | 1.28 | 722 | 44% | +14.1% | -2.5% | 12% | 0% | 99 / 140 | 14.9 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -32.6% | 2023-02-22 | 1.31 | 722 | 44% | +14.1% | -2.5% | 12% | 0% | 99 / 140 | 14.9 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -31.4% | 2023-02-24 | 1.21 | 648 | 44% | +11.2% | -2.9% | 11% | 0% | 99 / 139 | 13.3 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -31.3% | 2023-02-22 | 1.25 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -30.1% | 2023-02-22 | 1.29 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.5% | -30.4% | 2023-02-22 | 1.26 | 603 | 47% | +17.0% | -1.2% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -30.1% | 2023-02-24 | 1.20 | 565 | 45% | +12.5% | -2.6% | 11% | 1% | 119 / 157 | 13.2 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -30.1% | 2023-02-22 | 1.29 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.3% | -31.5% | 2019-02-21 | 1.20 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.3% | -40.4% | 2009-07-06 | 1.19 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -60.7% | 2009-07-06 | 1.06 | 603 | 47% | +16.9% | -1.3% | 13% | 1% | 127 / 168 | 15.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.9% | -26.4% | 2023-02-24 | 1.41 | 856 | 48% | +18.5% | -0.8% | 13% | 1% | 117 / 158 | 20.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -28.7% | 2009-07-06 | 1.38 | 856 | 48% | +18.2% | -0.9% | 13% | 1% | 117 / 158 | 20.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.7% | -29.6% | 2023-10-26 | 1.51 | 856 | 48% | +18.5% | -0.8% | 13% | 1% | 117 / 158 | 20.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.2% | -29.8% | 2023-10-26 | 1.46 | 856 | 48% | +18.2% | -0.9% | 13% | 1% | 117 / 158 | 20.0 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.3% | -29.0% | 2023-03-13 | 1.31 | 728 | 46% | +17.0% | -2.6% | 13% | 2% | 127 / 169 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.4% | -27.6% | 2023-03-13 | 1.34 | 728 | 46% | +17.0% | -2.6% | 13% | 2% | 127 / 169 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -28.0% | 2023-02-24 | 1.31 | 730 | 45% | +13.8% | -2.6% | 12% | 1% | 118 / 157 | 16.9 | 29 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -32.4% | 2023-05-02 | 1.17 | 566 | 47% | +14.6% | -1.5% | 11% | 1% | 118 / 156 | 13.1 | 29 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -31.9% | 2023-05-02 | 1.17 | 566 | 47% | +14.6% | -1.5% | 11% | 1% | 118 / 156 | 13.1 | 29 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -31.6% | 2016-04-05 | 1.13 | 522 | 50% | +13.8% | -0.2% | 11% | 1% | 118 / 155 | 12.1 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +30.2% | -33.8% | 2016-02-09 | 1.36 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.1% | -33.3% | 2016-02-09 | 1.39 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -31.5% | 2023-03-13 | 1.35 | 644 | 48% | +17.3% | -0.7% | 13% | 2% | 123 / 174 | 16.8 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -27.7% | 2023-03-20 | 1.39 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.9% | -30.2% | 2019-02-20 | 1.28 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.6% | -36.5% | 2008-10-27 | 1.26 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.7% | -60.7% | 2008-10-27 | 1.11 | 637 | 49% | +19.6% | -0.5% | 14% | 2% | 151 / 191 | 18.2 | 29 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +27.1% | -32.0% | 2026-11-20 | 1.31 | 1221 | 36% | +8.1% | -2.8% | 7% | 0% | 55 / 95 | 17.0 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.2% | -28.3% | 2026-11-20 | 1.32 | 1221 | 36% | +8.1% | -2.8% | 7% | 0% | 55 / 95 | 17.0 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -27.7% | 2023-03-13 | 1.33 | 1075 | 39% | +8.6% | -2.4% | 7% | 0% | 71 / 102 | 16.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.6% | -28.2% | 2023-02-22 | 1.31 | 702 | 43% | +13.2% | -2.8% | 11% | 0% | 98 / 141 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -27.4% | 2023-02-22 | 1.35 | 702 | 43% | +13.2% | -2.8% | 11% | 0% | 98 / 141 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -26.5% | 2023-02-24 | 1.25 | 629 | 42% | +10.5% | -3.1% | 10% | 0% | 99 / 140 | 13.1 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.4% | -27.7% | 2026-11-20 | 1.35 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -26.6% | 2023-02-21 | 1.40 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -26.2% | 2025-04-07 | 1.40 | 581 | 50% | +17.8% | -0.2% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -27.0% | 2023-02-24 | 1.25 | 543 | 47% | +12.3% | -1.9% | 11% | 0% | 119 / 159 | 13.0 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.7% | -27.0% | 2018-12-24 | 1.41 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.0% | 2019-02-13 | 1.30 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.4% | -48.8% | 2009-06-23 | 1.23 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -71.9% | 2009-06-23 | 1.04 | 581 | 50% | +17.8% | -0.4% | 13% | 1% | 130 / 171 | 14.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -26.9% | 2011-11-25 | 1.47 | 843 | 49% | +18.7% | -0.6% | 13% | 1% | 112 / 157 | 19.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.8% | -26.8% | 2025-04-07 | 1.47 | 843 | 49% | +18.3% | -0.5% | 13% | 1% | 112 / 157 | 19.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.8% | -29.4% | 2010-05-25 | 1.57 | 843 | 49% | +18.7% | -0.6% | 13% | 1% | 112 / 157 | 19.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.5% | -30.4% | 2010-07-02 | 1.53 | 843 | 49% | +18.3% | -0.5% | 13% | 1% | 112 / 157 | 19.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.4% | -28.0% | 2026-11-20 | 1.38 | 712 | 49% | +17.8% | -1.0% | 13% | 1% | 133 / 174 | 18.4 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.3% | -25.2% | 2023-03-13 | 1.42 | 712 | 49% | +17.8% | -1.0% | 13% | 1% | 133 / 174 | 18.4 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -26.7% | 2023-03-13 | 1.35 | 721 | 47% | +13.6% | -1.9% | 12% | 0% | 123 / 160 | 17.1 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -28.4% | 2023-10-26 | 1.16 | 541 | 48% | +14.0% | -0.7% | 10% | 1% | 122 / 159 | 12.7 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -27.8% | 2023-10-26 | 1.17 | 541 | 48% | +14.0% | -0.7% | 10% | 1% | 122 / 159 | 12.7 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -33.6% | 2018-12-24 | 1.10 | 500 | 49% | +13.2% | -0.4% | 10% | 1% | 126 / 158 | 11.8 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +29.2% | -27.9% | 2023-03-13 | 1.36 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.4% | -26.7% | 2023-03-13 | 1.39 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -29.8% | 2023-03-13 | 1.35 | 631 | 49% | +16.5% | -0.3% | 13% | 1% | 125 / 178 | 16.7 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -25.5% | 2023-02-24 | 1.39 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -30.9% | 2019-02-13 | 1.27 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -42.5% | 2009-06-23 | 1.24 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.8% | -66.2% | 2008-10-23 | 1.06 | 621 | 50% | +19.8% | -0.0% | 14% | 2% | 153 / 197 | 18.2 | 28 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +26.0% | -32.0% | 2026-11-20 | 1.26 | 1282 | 36% | +7.9% | -2.7% | 7% | 0% | 55 / 95 | 17.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.2% | -28.3% | 2026-11-20 | 1.27 | 1282 | 36% | +7.9% | -2.7% | 7% | 0% | 55 / 95 | 17.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -27.4% | 2023-03-13 | 1.28 | 1132 | 39% | +8.4% | -2.3% | 7% | 0% | 71 / 102 | 17.2 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.9% | -28.2% | 2023-02-22 | 1.25 | 743 | 43% | +12.5% | -2.6% | 11% | 0% | 99 / 141 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.5% | -27.4% | 2023-02-22 | 1.28 | 743 | 43% | +12.5% | -2.6% | 11% | 0% | 99 / 141 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -26.5% | 2023-02-24 | 1.20 | 670 | 42% | +10.3% | -3.1% | 10% | 0% | 99 / 139 | 13.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.7% | -29.3% | 2011-11-25 | 1.28 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -29.0% | 2011-11-25 | 1.33 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -26.0% | 2011-11-25 | 1.32 | 620 | 50% | +16.3% | -0.3% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -27.0% | 2023-02-24 | 1.18 | 581 | 46% | +11.4% | -1.9% | 10% | 0% | 117 / 156 | 13.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -27.0% | 2018-12-24 | 1.34 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.1% | 2019-02-21 | 1.25 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.0% | -48.8% | 2009-06-23 | 1.17 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.7% | -71.9% | 2009-06-23 | 0.97 | 620 | 49% | +16.4% | -0.6% | 12% | 1% | 126 / 169 | 15.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.4% | -29.4% | 2011-11-25 | 1.41 | 879 | 49% | +17.9% | -0.7% | 13% | 1% | 112 / 157 | 20.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.4% | -26.5% | 2025-04-07 | 1.41 | 879 | 49% | +17.4% | -0.6% | 13% | 1% | 112 / 157 | 20.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.1% | -30.9% | 2023-10-26 | 1.51 | 879 | 49% | +17.9% | -0.7% | 13% | 1% | 112 / 157 | 20.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -31.3% | 2023-10-26 | 1.46 | 879 | 49% | +17.4% | -0.6% | 13% | 1% | 112 / 157 | 20.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -28.1% | 2026-11-20 | 1.34 | 746 | 49% | +17.0% | -0.8% | 13% | 1% | 133 / 174 | 19.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.2% | -25.0% | 2023-03-13 | 1.37 | 746 | 49% | +17.0% | -0.8% | 13% | 1% | 133 / 174 | 19.3 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -26.0% | 2023-03-13 | 1.30 | 754 | 47% | +13.0% | -1.6% | 12% | 0% | 122 / 160 | 17.9 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -30.5% | 2016-05-05 | 1.10 | 575 | 48% | +13.4% | -0.9% | 10% | 1% | 124 / 159 | 13.5 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.9% | -31.1% | 2016-05-05 | 1.09 | 575 | 48% | +13.4% | -0.9% | 10% | 1% | 124 / 159 | 13.5 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -37.3% | 2016-05-05 | 1.02 | 533 | 50% | +12.6% | -0.3% | 10% | 1% | 126 / 158 | 12.6 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +28.5% | -27.7% | 2023-03-13 | 1.34 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -26.4% | 2023-03-13 | 1.37 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -29.1% | 2023-03-13 | 1.29 | 660 | 49% | +15.9% | -0.5% | 13% | 1% | 124 / 178 | 17.5 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -26.4% | 2018-12-24 | 1.37 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -30.9% | 2019-02-13 | 1.26 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -42.2% | 2009-06-23 | 1.22 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.4% | -65.9% | 2008-10-23 | 1.05 | 652 | 50% | +19.5% | -0.0% | 14% | 2% | 153 / 197 | 19.1 | 30 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +35.9% | +24.2% | +31.2% | +31.4% | +23.0% | +23.0% | +30.4% | +27.4% | +27.6% | +23.5% |
| 2010 | +24.8% | +34.0% | +34.5% | +37.1% | +34.0% | +34.0% | +35.7% | +35.3% | +37.7% | +12.8% |
| 2011 | -13.3% | -9.7% | -10.4% | -11.1% | -10.8% | -10.8% | -7.1% | -12.5% | -12.9% | -0.0% |
| 2012 | +29.1% | +34.0% | +30.6% | +28.2% | +34.0% | +34.8% | +29.4% | +32.4% | +25.1% | +13.4% |
| 2013 | +47.3% | +62.0% | +63.2% | +64.8% | +62.0% | +62.0% | +70.3% | +57.2% | +58.1% | +29.6% |
| 2014 | +21.3% | +32.9% | +32.5% | +32.6% | +35.3% | +35.1% | +31.9% | +34.0% | +30.1% | +11.4% |
| 2015 | +17.0% | +15.8% | +17.2% | +15.3% | +13.3% | +13.5% | +14.6% | +16.8% | +14.4% | -0.7% |
| 2016 | +4.4% | +10.5% | +11.8% | +11.4% | +10.1% | +10.5% | +6.9% | +8.3% | +6.2% | +9.5% |
| 2017 | +69.4% | +79.8% | +81.5% | +83.8% | +80.7% | +81.6% | +80.6% | +67.1% | +67.4% | +19.4% |
| 2018 | +0.1% | +5.8% | +5.5% | +7.6% | +4.6% | +1.5% | +7.5% | +13.9% | +13.2% | -6.2% |
| 2019 | +43.4% | +46.8% | +48.6% | +45.4% | +46.0% | +47.4% | +44.2% | +39.2% | +36.8% | +28.9% |
| 2020 | +83.4% | +122.8% | +120.4% | +120.2% | +135.7% | +152.4% | +118.6% | +120.8% | +89.6% | +16.3% |
| 2021 | +33.3% | +34.8% | +37.9% | +32.4% | +34.7% | +34.3% | +32.2% | +59.1% | +59.1% | +26.9% |
| 2022 | -16.2% | -19.5% | -20.7% | -20.4% | -21.6% | -21.5% | -18.4% | -17.4% | -17.4% | -19.4% |
| 2023 | +22.2% | +30.1% | +30.4% | +30.4% | +31.3% | +29.1% | +28.2% | +35.0% | +33.4% | +24.2% |
| 2024 | +40.5% | +43.5% | +45.8% | +44.9% | +45.7% | +48.9% | +42.6% | +50.2% | +50.5% | +23.3% |
| 2025 | +35.6% | +25.5% | +24.7% | +25.0% | +23.7% | +24.8% | +19.2% | +22.1% | +26.0% | +16.4% |
| 2026 | +6.4% | +21.9% | +22.8% | +22.8% | +24.1% | +26.8% | +16.5% | +26.5% | +25.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.0% | -3.3% | -3.3% | -3.3% | -3.0% | -2.9% | -3.3% | -4.5% | -4.5% | -38.5% |
| 2009 | +31.9% | +27.1% | +44.9% | +45.0% | +27.1% | +27.1% | +56.7% | +27.7% | +30.3% | +23.5% |
| 2010 | +28.1% | +38.3% | +38.9% | +40.5% | +38.3% | +38.3% | +41.5% | +38.1% | +40.0% | +12.8% |
| 2011 | -8.6% | +8.5% | +6.9% | +6.1% | +8.6% | +7.5% | +13.9% | +8.5% | +2.5% | -0.0% |
| 2012 | +30.2% | +21.0% | +17.1% | +18.3% | +21.0% | +22.9% | +21.1% | +15.9% | +15.6% | +13.4% |
| 2013 | +47.7% | +56.3% | +63.3% | +63.1% | +56.3% | +57.6% | +65.0% | +54.6% | +54.9% | +29.6% |
| 2014 | +22.8% | +20.3% | +18.4% | +16.5% | +19.7% | +21.7% | +22.4% | +16.9% | +17.8% | +11.4% |
| 2015 | +18.5% | +18.3% | +13.9% | +14.5% | +17.4% | +13.8% | +14.8% | +19.1% | +18.6% | -0.7% |
| 2016 | +0.9% | +7.7% | +11.6% | +10.2% | +8.7% | +8.6% | +4.2% | +2.9% | +2.6% | +9.5% |
| 2017 | +63.9% | +80.9% | +82.4% | +82.4% | +81.2% | +83.3% | +83.3% | +70.7% | +69.2% | +19.4% |
| 2018 | +0.2% | +8.9% | +7.6% | +9.0% | +9.3% | +8.1% | +6.4% | +16.3% | +15.3% | -6.2% |
| 2019 | +47.4% | +50.9% | +48.2% | +48.1% | +52.7% | +53.5% | +46.0% | +48.1% | +45.0% | +28.9% |
| 2020 | +83.0% | +117.7% | +127.3% | +113.2% | +115.2% | +121.2% | +101.5% | +115.0% | +103.4% | +16.3% |
| 2021 | +30.1% | +30.6% | +32.4% | +30.7% | +30.6% | +26.9% | +27.8% | +38.1% | +41.2% | +26.9% |
| 2022 | -16.0% | -17.4% | -18.3% | -17.7% | -18.3% | -19.1% | -17.2% | -17.2% | -17.2% | -19.4% |
| 2023 | +20.9% | +32.3% | +30.4% | +31.0% | +28.9% | +31.7% | +31.6% | +40.7% | +43.7% | +24.2% |
| 2024 | +44.6% | +58.1% | +58.4% | +59.1% | +54.3% | +53.2% | +59.0% | +61.4% | +59.1% | +23.3% |
| 2025 | +36.7% | +30.1% | +23.2% | +27.3% | +23.7% | +27.6% | +29.5% | +29.3% | +29.7% | +16.4% |
| 2026 | +3.1% | +8.9% | +7.5% | +8.9% | +12.3% | +12.0% | +8.5% | +15.5% | +15.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +37.3% | +24.0% | +31.9% | +32.1% | +22.9% | +22.9% | +29.9% | +27.4% | +27.6% | +23.5% |
| 2010 | +23.9% | +33.4% | +33.9% | +36.4% | +33.4% | +33.4% | +35.1% | +34.7% | +37.4% | +12.8% |
| 2011 | -13.3% | -9.4% | -9.6% | -10.4% | -10.5% | -10.5% | -6.6% | -12.2% | -13.0% | -0.0% |
| 2012 | +28.5% | +33.8% | +30.7% | +28.3% | +33.9% | +34.7% | +29.7% | +32.1% | +24.8% | +13.4% |
| 2013 | +52.0% | +70.4% | +72.4% | +74.1% | +70.4% | +70.4% | +79.7% | +63.4% | +63.9% | +29.6% |
| 2014 | +24.6% | +40.0% | +41.1% | +40.2% | +42.7% | +42.7% | +37.8% | +41.5% | +36.9% | +11.4% |
| 2015 | +17.1% | +17.2% | +19.2% | +17.5% | +15.1% | +15.7% | +16.4% | +17.8% | +15.0% | -0.7% |
| 2016 | +3.3% | +8.6% | +9.1% | +8.8% | +8.2% | +8.0% | +3.9% | +6.2% | +4.0% | +9.5% |
| 2017 | +73.0% | +81.5% | +82.9% | +84.7% | +82.4% | +83.3% | +82.6% | +68.6% | +69.0% | +19.4% |
| 2018 | -0.5% | +6.7% | +5.4% | +8.3% | +5.8% | +2.9% | +8.6% | +14.5% | +13.8% | -6.2% |
| 2019 | +42.9% | +44.8% | +46.3% | +43.2% | +43.8% | +45.2% | +42.0% | +37.9% | +35.5% | +28.9% |
| 2020 | +86.6% | +126.1% | +126.8% | +125.3% | +138.1% | +154.1% | +125.7% | +124.2% | +94.8% | +16.3% |
| 2021 | +33.5% | +33.2% | +35.6% | +30.2% | +32.2% | +31.1% | +29.9% | +54.6% | +55.0% | +26.9% |
| 2022 | -16.4% | -19.9% | -21.1% | -20.9% | -22.0% | -22.0% | -19.0% | -17.7% | -17.7% | -19.4% |
| 2023 | +21.5% | +28.8% | +29.3% | +28.7% | +30.6% | +28.1% | +26.8% | +34.4% | +32.9% | +24.2% |
| 2024 | +43.1% | +42.8% | +44.9% | +44.2% | +44.7% | +47.7% | +42.1% | +46.8% | +46.8% | +23.3% |
| 2025 | +39.6% | +23.8% | +22.9% | +23.0% | +21.7% | +23.0% | +16.6% | +20.7% | +24.4% | +16.4% |
| 2026 | +11.6% | +30.5% | +31.3% | +31.3% | +32.5% | +36.7% | +16.0% | +35.2% | +34.7% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +31.3% | +46.0% | +116.8% | +20.8% | +63.8% |  | +55.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +30.0% | +45.4% | +114.7% | +21.3% | +60.9% |  | +54.5% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +28.0% | +45.2% | +130.2% | +18.2% | +60.7% |  | +56.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +26.7% | +46.0% | +126.3% | +18.2% | +55.3% |  | +54.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +31.4% | +50.0% | +124.8% | +21.7% | +66.1% |  | +58.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +30.3% | +50.4% | +121.9% | +22.4% | +60.9% |  | +57.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +26.3% | +48.7% | +120.4% | +22.5% | +60.0% |  | +55.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +30.6% | +51.3% | +110.4% | +23.0% | +54.4% |  | +54.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +30.6% | +52.8% | +115.5% | +23.5% | +53.7% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +29.2% | +55.0% | +104.9% | +31.0% | +47.2% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +30.2% | +52.5% | +110.7% | +30.6% | +54.2% |  | +55.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +31.7% | +52.8% | +127.3% | +27.6% | +63.5% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +31.7% | +51.2% | +127.7% | +27.6% | +60.8% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +32.1% | +55.8% | +127.7% | +24.6% | +61.1% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.9% | +36.1% | +93.8% | +21.2% | +48.5% |  | +45.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.6% | +23.0% | +68.8% | +20.0% | +36.5% |  | +35.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +39.4% | +39.1% | +106.1% | +25.3% | +53.6% |  | +52.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +51.7% | +56.9% | +150.4% | +32.9% | +72.1% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +22.7% | +28.7% | +81.4% | +16.5% | +40.4% |  | +37.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +24.1% | +32.6% | +95.4% | +25.4% | +38.3% |  | +43.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +35.8% | +28.7% | +79.3% | +18.6% | +40.4% |  | +40.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +30.3% | +33.0% | +103.5% | +24.2% | +50.9% |  | +48.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +67.3% | +86.4% | +201.7% | +23.3% | +95.8% |  | +94.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +42.3% | +64.1% | +135.1% | +21.3% | +72.7% |  | +67.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +37.6% | +63.2% | +133.7% | +18.4% | +66.6% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +30.3% | +52.9% | +106.8% | +22.4% | +61.0% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +30.3% | +58.1% | +124.1% | +22.4% | +64.8% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +30.3% | +77.4% | +157.7% | +22.4% | +82.9% |  | +74.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +30.3% | +63.3% | +142.2% | +22.4% | +69.0% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +30.3% | +83.1% | +177.8% | +22.4% | +87.4% |  | +80.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +30.3% | +83.3% | +175.1% | +22.4% | +88.5% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +30.3% | +57.8% | +128.6% | +22.4% | +65.8% |  | +61.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +30.3% | +78.5% | +165.9% | +22.4% | +86.0% |  | +76.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.3% | +83.2% | +186.7% | +22.4% | +92.3% |  | +83.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +30.3% | +85.7% | +186.2% | +22.4% | +94.8% |  | +83.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +50.7% | +50.4% | +121.9% | +17.5% | +60.9% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +50.7% | +86.4% | +201.7% | +17.5% | +95.8% |  | +90.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +30.3% | +86.4% | +201.7% | +22.4% | +95.8% |  | +87.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +67.3% | +50.4% | +121.9% | +23.3% | +60.9% |  | +64.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +67.3% | +50.4% | +121.9% | +45.5% | +60.9% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.3% | +50.4% | +121.9% | +15.8% | +60.9% |  | +54.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +67.3% | +50.4% | +121.9% | +23.3% | +60.9% |  | +64.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +67.3% | +50.4% | +121.9% | +43.7% | +60.9% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +61.9% | +50.4% | +121.9% | +27.5% | +60.9% |  | +64.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +61.9% | +86.4% | +201.7% | +27.5% | +95.8% |  | +94.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +61.9% | +86.4% | +201.7% | +49.8% | +95.8% |  | +99.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.6% | +86.4% | +201.7% | +21.8% | +95.8% |  | +87.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +61.9% | +86.4% | +201.7% | +27.5% | +95.8% |  | +94.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +61.9% | +86.4% | +201.7% | +48.1% | +95.8% |  | +98.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +56.8% | +61.2% | +173.8% | +47.5% | +95.8% |  | +87.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +60.2% | +73.1% | +197.3% | +48.1% | +95.8% |  | +94.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +60.3% | +82.6% | +201.2% | +48.1% | +95.8% |  | +97.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +60.7% | +85.3% | +201.7% | +48.1% | +95.8% |  | +98.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +31.6% | +47.2% | +127.4% | +22.3% | +70.2% |  | +59.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +30.9% | +47.0% | +124.6% | +23.4% | +65.7% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +52.4% | +52.6% | +152.6% | +32.4% | +77.0% |  | +73.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +64.9% | +80.4% | +211.8% | +43.7% | +103.1% |  | +100.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.9% | +41.2% | +126.1% | +15.0% | +69.4% |  | +57.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.2% | +40.7% | +124.4% | +15.0% | +64.4% |  | +55.5% |
| G15.Q75.G67 | month-end | drift | storm | +26.1% | +54.4% | +121.3% | +20.2% | +66.0% |  | +57.6% |
| G15.Q75.G67 | month-end | monthly EW | storm | +26.3% | +54.3% | +117.4% | +20.7% | +62.9% |  | +56.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +25.3% | +38.5% | +87.0% | +19.3% | +49.4% |  | +43.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +24.3% | +24.2% | +60.5% | +17.9% | +36.6% |  | +32.7% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +34.3% | +41.4% | +100.7% | +25.1% | +54.9% |  | +51.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +44.4% | +60.5% | +149.6% | +30.0% | +74.9% |  | +71.9% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +27.4% | +52.0% | +170.3% | +29.8% | +67.0% |  | +69.3% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +28.6% | +54.0% | +169.3% | +30.7% | +59.1% |  | +68.3% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +15.5% | +57.6% | +184.2% | +27.9% | +53.3% |  | +67.7% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +16.0% | +59.7% | +180.3% | +27.0% | +48.1% |  | +66.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +17.1% | +53.8% | +169.1% | +29.7% | +65.9% |  | +67.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +17.1% | +55.8% | +166.8% | +31.0% | +61.3% |  | +66.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +11.4% | +53.0% | +163.6% | +31.5% | +59.5% |  | +63.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +17.1% | +39.7% | +123.4% | +28.2% | +46.8% |  | +51.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.1% | +24.9% | +86.3% | +25.4% | +33.0% |  | +37.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +22.8% | +43.3% | +135.0% | +34.7% | +50.7% |  | +57.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +27.7% | +63.8% | +194.6% | +44.8% | +69.9% |  | +80.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +23.6% | +52.0% | +170.1% | +32.0% | +80.5% |  | +71.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +23.7% | +53.5% | +165.3% | +33.9% | +72.3% |  | +69.7% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.2% | +55.5% | +177.9% | +16.6% | +32.7% |  | +62.0% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.7% | +57.8% | +176.1% | +16.5% | +29.1% |  | +61.7% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +19.7% | +58.7% | +165.7% | +31.9% | +81.2% |  | +71.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +19.9% | +60.6% | +155.9% | +33.0% | +72.3% |  | +68.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +21.4% | +42.9% | +114.9% | +29.9% | +56.5% |  | +53.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +22.8% | +27.0% | +79.7% | +26.8% | +41.8% |  | +39.6% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +22.5% | +46.5% | +130.3% | +36.0% | +61.9% |  | +59.4% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +22.1% | +68.5% | +193.0% | +42.7% | +84.0% |  | +82.1% |
| Db6x3.Q75x50.Dn30 | daily | drift | storm | +28.1% | +50.0% | +157.4% | +27.8% | +53.3% |  | +63.3% |
| Db6x3.Q75x50.Dn30 | daily | monthly EW | storm | +29.6% | +52.6% | +154.7% | +28.5% | +47.4% |  | +62.6% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +9.7% | +58.9% | +181.7% | +27.2% | +54.2% |  | +66.3% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +10.4% | +61.7% | +176.6% | +26.4% | +48.7% |  | +64.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +24.2% | +55.9% | +167.0% | +30.3% | +64.2% |  | +68.3% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +23.9% | +58.2% | +160.8% | +31.4% | +59.2% |  | +66.7% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.8% | +55.7% | +157.5% | +32.1% | +58.0% |  | +62.2% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.4% | +41.5% | +123.2% | +29.3% | +45.0% |  | +52.7% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.9% | +26.2% | +90.3% | +27.1% | +31.5% |  | +40.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +25.3% | +45.2% | +136.1% | +34.2% | +48.9% |  | +57.9% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +24.5% | +66.3% | +191.0% | +42.2% | +67.7% |  | +78.3% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.0% | +50.4% | +150.3% | +31.6% | +65.5% |  | +65.8% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +31.0% | +52.3% | +144.5% | +33.2% | +60.7% |  | +64.3% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +33.9% | +55.5% | +159.3% | +13.1% | +29.7% |  | +58.3% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.1% | +58.1% | +157.8% | +12.9% | +26.8% |  | +58.5% |
| Db6x3.Q75x50.Dn30 | month-end | drift | storm | +36.0% | +55.5% | +171.1% | +30.5% | +69.1% |  | +72.4% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm | +36.1% | +57.6% | +163.4% | +31.3% | +61.7% |  | +70.0% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +37.3% | +39.9% | +118.9% | +28.7% | +47.7% |  | +54.5% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +38.5% | +24.0% | +81.2% | +26.0% | +34.5% |  | +40.8% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +37.3% | +43.4% | +132.8% | +34.7% | +52.5% |  | +60.1% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | none | +36.1% | +65.4% | +197.1% | +40.9% | +72.4% |  | +82.4% |
| Db7x3.Q75x50.Dn30 | daily | drift | storm | +26.9% | +49.5% | +154.6% | +28.4% | +64.1% |  | +64.7% |
| Db7x3.Q75x50.Dn30 | daily | monthly EW | storm | +28.1% | +51.7% | +151.6% | +29.4% | +56.3% |  | +63.4% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +14.6% | +57.3% | +175.6% | +27.5% | +52.7% |  | +65.5% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +15.6% | +59.6% | +171.5% | +27.1% | +47.5% |  | +64.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +24.4% | +52.3% | +162.4% | +29.7% | +64.3% |  | +66.6% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +24.2% | +54.5% | +157.6% | +31.4% | +59.6% |  | +65.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +52.2% | +153.3% | +32.0% | +58.2% |  | +60.7% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.6% | +38.5% | +118.7% | +28.7% | +45.4% |  | +51.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.1% | +23.9% | +85.0% | +25.9% | +31.8% |  | +38.4% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +25.5% | +42.2% | +129.5% | +33.6% | +49.3% |  | +56.0% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +24.7% | +62.4% | +183.1% | +42.2% | +68.2% |  | +76.1% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.0% | +48.8% | +149.7% | +30.6% | +76.2% |  | +67.3% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +31.1% | +50.5% | +144.6% | +32.6% | +68.4% |  | +65.4% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.7% | +52.7% | +153.9% | +16.0% | +28.3% |  | +56.3% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +33.1% | +55.0% | +152.3% | +15.7% | +25.6% |  | +56.3% |
| Db7x3.Q75x50.Dn30 | month-end | drift | storm | +36.4% | +55.7% | +157.5% | +30.6% | +79.1% |  | +71.9% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm | +36.6% | +57.9% | +149.6% | +31.8% | +70.1% |  | +69.2% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +37.7% | +40.5% | +109.1% | +28.8% | +55.0% |  | +54.2% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +38.9% | +24.7% | +74.4% | +25.9% | +40.8% |  | +40.9% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +37.7% | +44.0% | +123.5% | +34.9% | +60.2% |  | +60.1% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | none | +36.6% | +65.7% | +184.3% | +41.5% | +81.6% |  | +81.9% |
| Db8x4.Q75x50.Dn25 | daily | drift | storm | +27.4% | +49.9% | +176.1% | +26.2% | +56.2% |  | +67.1% |
| Db8x4.Q75x50.Dn25 | daily | monthly EW | storm | +28.6% | +52.0% | +175.0% | +26.8% | +50.2% |  | +66.5% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | drift | storm | +14.8% | +53.1% | +197.2% | +28.2% | +59.4% |  | +70.5% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | monthly EW | storm | +15.3% | +55.6% | +194.5% | +27.0% | +53.7% |  | +69.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | drift | storm | +16.1% | +52.6% | +183.0% | +31.4% | +66.7% |  | +70.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +54.9% | +181.6% | +32.2% | +61.9% |  | +69.3% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.4% | +52.7% | +177.8% | +32.9% | +61.7% |  | +68.3% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.9% | +38.5% | +131.4% | +30.5% | +48.4% |  | +52.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.9% | +23.5% | +89.3% | +28.7% | +35.4% |  | +38.6% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | trend half | +13.5% | +42.1% | +142.8% | +37.2% | +52.1% |  | +57.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | none | +10.9% | +62.8% | +209.4% | +44.7% | +70.0% |  | +79.6% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | drift | storm | +22.4% | +52.1% | +170.2% | +29.2% | +66.5% |  | +68.1% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | monthly EW | storm | +22.5% | +53.5% | +168.0% | +30.4% | +61.3% |  | +67.1% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.6% | +51.7% | +175.7% | +14.0% | +32.3% |  | +60.1% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.3% | +53.9% | +174.7% | +14.1% | +28.5% |  | +59.9% |
| Db8x4.Q75x50.Dn25 | month-end | drift | storm | +19.7% | +60.5% | +161.4% | +28.7% | +68.7% |  | +67.8% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm | +19.9% | +62.6% | +153.8% | +29.5% | +60.8% |  | +65.3% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend half | +21.4% | +44.4% | +111.1% | +27.1% | +47.4% |  | +50.3% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend out | +22.8% | +28.0% | +74.8% | +24.8% | +34.8% |  | +37.0% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | trend half | +22.5% | +48.1% | +125.3% | +34.5% | +52.3% |  | +56.5% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | none | +22.1% | +70.6% | +188.2% | +41.2% | +71.4% |  | +78.7% |
| Db8x4.Q75x50.Dn22 | daily | drift | storm | +27.6% | +50.9% | +187.5% | +25.9% | +56.3% |  | +69.6% |
| Db8x4.Q75x50.Dn22 | daily | monthly EW | storm | +28.6% | +53.2% | +187.6% | +26.8% | +50.1% |  | +69.3% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | drift | storm | +14.8% | +58.5% | +223.2% | +24.3% | +59.9% |  | +76.1% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | monthly EW | storm | +15.3% | +61.2% | +222.2% | +23.5% | +54.2% |  | +75.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | drift | storm | +16.1% | +53.2% | +206.7% | +28.9% | +67.4% |  | +74.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +55.3% | +206.4% | +29.9% | +62.4% |  | +74.0% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.4% | +52.4% | +202.6% | +31.3% | +61.4% |  | +72.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.9% | +40.5% | +149.0% | +27.8% | +49.1% |  | +56.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.9% | +26.9% | +101.5% | +25.7% | +36.3% |  | +41.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | trend half | +13.5% | +43.7% | +163.4% | +34.4% | +52.8% |  | +61.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | none | +10.9% | +62.1% | +241.8% | +42.2% | +70.6% |  | +85.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | drift | storm | +22.4% | +52.0% | +177.5% | +29.3% | +66.9% |  | +69.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | monthly EW | storm | +22.5% | +53.5% | +175.6% | +30.6% | +61.3% |  | +68.7% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.0% | +55.3% | +196.3% | +13.0% | +32.3% |  | +64.6% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +27.4% | +57.2% | +196.9% | +13.6% | +28.5% |  | +64.7% |
| Db8x4.Q75x50.Dn22 | month-end | drift | storm | +19.7% | +61.4% | +169.0% | +31.4% | +71.8% |  | +70.7% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm | +19.9% | +63.7% | +160.8% | +32.2% | +64.6% |  | +68.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend half | +21.4% | +45.3% | +115.4% | +29.8% | +51.1% |  | +52.6% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend out | +22.8% | +28.8% | +77.1% | +27.3% | +38.2% |  | +38.8% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | trend half | +22.5% | +49.1% | +130.6% | +36.7% | +56.1% |  | +59.0% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | none | +22.1% | +71.9% | +198.1% | +42.1% | +75.7% |  | +82.0% |
| Db8x2.Q75x50.Dn30 | daily | drift | storm | +22.2% | +49.8% | +152.6% | +27.3% | +55.6% |  | +61.5% |
| Db8x2.Q75x50.Dn30 | daily | monthly EW | storm | +23.3% | +51.9% | +150.8% | +28.4% | +53.8% |  | +61.6% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +14.8% | +56.5% | +178.0% | +27.8% | +37.6% |  | +62.9% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +15.6% | +58.7% | +173.2% | +27.2% | +36.7% |  | +62.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +22.3% | +51.1% | +166.1% | +27.8% | +52.7% |  | +64.0% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +22.6% | +53.3% | +159.9% | +29.2% | +51.5% |  | +63.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.3% | +51.5% | +155.7% | +29.0% | +50.1% |  | +58.9% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.4% | +37.9% | +123.8% | +26.4% | +37.9% |  | +49.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.2% | +23.7% | +91.9% | +23.6% | +25.0% |  | +36.9% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +22.3% | +41.5% | +135.4% | +31.9% | +41.6% |  | +54.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +23.1% | +61.2% | +186.9% | +40.9% | +59.6% |  | +74.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +30.8% | +48.3% | +151.5% | +30.4% | +72.3% |  | +66.7% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +31.4% | +50.0% | +145.7% | +32.3% | +68.0% |  | +65.5% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.9% | +52.8% | +161.4% | +17.2% | +35.4% |  | +56.9% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.2% | +55.0% | +159.6% | +17.0% | +34.0% |  | +57.0% |
| Db8x2.Q75x50.Dn30 | month-end | drift | storm | +46.6% | +54.0% | +148.9% | +31.4% | +74.0% |  | +71.0% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm | +47.1% | +55.8% | +138.2% | +32.6% | +68.9% |  | +68.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +47.4% | +38.7% | +105.5% | +29.0% | +52.9% |  | +54.7% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +47.7% | +23.2% | +76.7% | +25.3% | +38.0% |  | +42.2% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | trend half | +47.4% | +42.2% | +119.1% | +35.0% | +58.1% |  | +60.4% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | none | +47.1% | +63.5% | +169.8% | +42.4% | +80.5% |  | +80.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +32.0% | +49.3% | +165.5% | +31.7% | +64.6% |  | +68.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +33.2% | +50.3% | +162.4% | +31.3% | +56.9% |  | +66.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +18.1% | +44.9% | +179.1% | +30.7% | +50.8% |  | +64.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +18.7% | +46.0% | +173.5% | +28.1% | +45.7% |  | +62.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +20.2% | +46.7% | +174.1% | +35.6% | +63.8% |  | +68.1% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +20.0% | +47.9% | +174.1% | +36.1% | +58.7% |  | +67.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +19.5% | +46.3% | +169.6% | +38.3% | +57.8% |  | +66.3% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.5% | +32.7% | +129.3% | +32.2% | +44.5% |  | +51.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.0% | +18.7% | +91.1% | +28.2% | +31.1% |  | +38.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +18.0% | +36.3% | +142.4% | +39.7% | +48.1% |  | +56.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +14.8% | +55.7% | +205.3% | +50.5% | +66.6% |  | +78.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +27.2% | +51.4% | +154.4% | +35.3% | +79.6% |  | +69.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +27.1% | +52.1% | +151.1% | +36.3% | +70.7% |  | +67.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.2% | +49.2% | +173.7% | +14.7% | +32.8% |  | +59.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.7% | +49.9% | +168.9% | +14.8% | +28.6% |  | +58.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +20.3% | +56.5% | +152.5% | +41.1% | +80.4% |  | +70.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +20.5% | +57.2% | +148.1% | +41.6% | +70.3% |  | +67.5% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +22.0% | +40.4% | +108.0% | +37.4% | +54.9% |  | +52.5% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +23.4% | +25.0% | +73.8% | +33.3% | +40.5% |  | +39.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +23.1% | +43.9% | +125.2% | +44.4% | +60.2% |  | +59.4% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +22.7% | +64.9% | +189.6% | +52.5% | +82.1% |  | +82.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +30.3% | +46.7% | +144.1% | +33.4% | +68.9% |  | +64.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +30.8% | +47.7% | +140.8% | +32.9% | +61.1% |  | +62.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +18.4% | +43.8% | +150.5% | +29.9% | +54.4% |  | +59.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +19.0% | +44.8% | +145.5% | +27.4% | +49.1% |  | +57.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +20.5% | +44.6% | +147.3% | +34.1% | +67.9% |  | +62.9% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +20.3% | +45.6% | +144.5% | +34.5% | +62.7% |  | +61.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +19.7% | +44.1% | +139.9% | +36.9% | +61.6% |  | +60.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.8% | +30.4% | +113.3% | +30.6% | +48.1% |  | +48.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.3% | +16.5% | +85.4% | +26.7% | +34.4% |  | +36.8% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +18.3% | +33.9% | +125.5% | +38.0% | +51.8% |  | +53.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.1% | +53.3% | +172.3% | +48.7% | +70.7% |  | +72.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +30.1% | +46.7% | +133.5% | +36.6% | +83.8% |  | +66.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.5% | +47.2% | +128.4% | +37.5% | +74.5% |  | +63.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.9% | +49.7% | +146.8% | +14.9% | +38.6% |  | +55.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.1% | +50.4% | +143.6% | +15.0% | +34.0% |  | +54.4% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +23.2% | +53.1% | +145.8% | +44.2% | +81.4% |  | +69.5% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +22.9% | +54.1% | +141.0% | +44.6% | +71.0% |  | +66.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +24.4% | +37.6% | +104.3% | +39.6% | +55.5% |  | +52.3% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +25.8% | +22.6% | +72.6% | +34.7% | +41.0% |  | +39.4% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +25.5% | +41.1% | +120.5% | +46.7% | +60.8% |  | +58.9% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +25.1% | +61.7% | +179.7% | +55.8% | +82.8% |  | +81.0% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -25.0% | -19.2% | -23.6% | -20.8% | -21.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -24.9% | -19.6% | -20.9% | -17.0% | -22.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -24.8% | -19.3% | -20.3% | -16.9% | -20.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -22.6% | -19.5% | -20.0% | -15.4% | -23.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -23.0% | -19.3% | -20.9% | -17.7% | -24.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -25.4% | -20.3% | -22.8% | -17.3% | -26.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -26.2% | -20.3% | -22.3% | -17.3% | -22.7% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -25.5% | -20.1% | -22.3% | -17.0% | -22.7% |
| G15.Q75.G67 | storm + trend half | -2.2% | -25.6% | -15.2% | -21.9% | -14.7% | -20.0% |
| G15.Q75.G67 | storm + trend out | 0.0% | -27.1% | -10.4% | -21.9% | -13.0% | -18.1% |
| G15.Q75.G67 | trend half | -28.7% | -27.0% | -22.3% | -28.4% | -16.6% | -20.0% |
| G15.Q75.G67 | none | -50.2% | -27.5% | -33.1% | -33.1% | -20.8% | -22.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.8% | -12.3% | -20.7% | -12.1% | -15.9% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.2% | -14.7% | -21.9% | -12.6% | -20.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -12.0% | -19.8% | -12.3% | -26.2% | -12.1% | -15.9% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -25.1% | -17.6% | -18.7% | -17.0% | -15.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.6% | -19.6% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.6% | -19.6% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.6% | -19.6% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -24.6% | -19.9% | -21.9% | -17.0% | -22.3% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.2% | -21.9% | -25.6% | -23.3% | -20.9% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -20.2% | -26.6% | -25.0% | -19.9% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -17.7% | -25.6% | -19.7% | -18.3% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.7% | -13.4% | -25.6% | -16.0% | -16.3% |
| Db8x4.Q75x50.Dn30 | trend half | -33.2% | -28.7% | -23.4% | -30.0% | -20.4% | -18.3% |
| Db8x4.Q75x50.Dn30 | none | -56.3% | -27.4% | -32.9% | -33.1% | -24.7% | -20.9% |
| Db6x3.Q75x50.Dn30 | storm | -4.4% | -25.2% | -21.6% | -26.9% | -23.0% | -20.9% |
| Db6x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -20.1% | -28.2% | -24.8% | -19.9% |
| Db6x3.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -17.4% | -26.9% | -19.4% | -18.3% |
| Db6x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.7% | -13.2% | -26.9% | -15.8% | -16.3% |
| Db6x3.Q75x50.Dn30 | trend half | -33.2% | -28.7% | -23.8% | -31.4% | -20.1% | -18.3% |
| Db6x3.Q75x50.Dn30 | none | -56.3% | -27.4% | -33.8% | -34.5% | -24.5% | -20.9% |
| Db7x3.Q75x50.Dn30 | storm | -4.4% | -25.2% | -21.7% | -26.6% | -23.0% | -20.9% |
| Db7x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -20.1% | -27.7% | -24.8% | -19.9% |
| Db7x3.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -17.7% | -26.6% | -19.4% | -18.3% |
| Db7x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.7% | -13.7% | -26.6% | -15.8% | -16.3% |
| Db7x3.Q75x50.Dn30 | trend half | -33.2% | -28.7% | -23.4% | -31.1% | -20.1% | -18.3% |
| Db7x3.Q75x50.Dn30 | none | -56.3% | -27.4% | -32.7% | -34.3% | -24.5% | -20.9% |
| Db8x4.Q75x50.Dn25 | storm | -4.4% | -25.5% | -21.9% | -27.5% | -23.2% | -21.7% |
| Db8x4.Q75x50.Dn25 | storm [executed one close later] | -7.2% | -27.3% | -20.2% | -28.3% | -24.8% | -20.1% |
| Db8x4.Q75x50.Dn25 | storm + trend half | -2.2% | -27.7% | -17.7% | -27.5% | -19.2% | -19.1% |
| Db8x4.Q75x50.Dn25 | storm + trend out | 0.0% | -30.7% | -13.4% | -27.5% | -15.1% | -18.1% |
| Db8x4.Q75x50.Dn25 | trend half | -35.2% | -28.8% | -23.4% | -32.0% | -20.1% | -19.1% |
| Db8x4.Q75x50.Dn25 | none | -58.9% | -27.6% | -32.9% | -35.1% | -25.0% | -21.7% |
| Db8x4.Q75x50.Dn22 | storm | -4.4% | -26.1% | -21.9% | -27.2% | -23.2% | -21.9% |
| Db8x4.Q75x50.Dn22 | storm [executed one close later] | -7.2% | -27.9% | -20.3% | -28.3% | -24.8% | -20.3% |
| Db8x4.Q75x50.Dn22 | storm + trend half | -2.2% | -28.4% | -17.6% | -27.2% | -19.2% | -19.3% |
| Db8x4.Q75x50.Dn22 | storm + trend out | 0.0% | -31.5% | -13.3% | -27.2% | -15.1% | -18.6% |
| Db8x4.Q75x50.Dn22 | trend half | -34.6% | -29.4% | -24.0% | -31.2% | -20.1% | -19.3% |
| Db8x4.Q75x50.Dn22 | none | -58.1% | -28.2% | -34.0% | -34.3% | -25.0% | -21.9% |
| Db8x2.Q75x50.Dn30 | storm | -4.4% | -25.1% | -22.1% | -25.7% | -23.7% | -22.9% |
| Db8x2.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -26.9% | -20.5% | -26.6% | -25.4% | -21.8% |
| Db8x2.Q75x50.Dn30 | storm + trend half | -2.2% | -27.6% | -18.2% | -25.7% | -20.2% | -20.4% |
| Db8x2.Q75x50.Dn30 | storm + trend out | 0.0% | -30.7% | -14.2% | -25.7% | -16.6% | -18.1% |
| Db8x2.Q75x50.Dn30 | trend half | -31.9% | -28.6% | -23.8% | -30.3% | -20.9% | -20.4% |
| Db8x2.Q75x50.Dn30 | none | -54.5% | -27.3% | -33.0% | -33.5% | -25.2% | -22.9% |
| Db8x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -23.5% | -19.4% | -23.4% | -23.0% | -20.9% |
| Db8x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.0% | -17.5% | -23.5% | -25.0% | -19.7% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.0% | -16.0% | -23.4% | -19.3% | -18.4% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.1% | -12.5% | -23.4% | -15.6% | -16.7% |
| Db8x4.Q100x50.U75x100.Dn30 | trend half | -41.4% | -28.1% | -22.5% | -29.1% | -20.2% | -18.4% |
| Db8x4.Q100x50.U75x100.Dn30 | none | -66.8% | -25.8% | -31.9% | -32.8% | -24.8% | -20.9% |
| Db9x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -23.5% | -21.5% | -23.4% | -22.5% | -20.9% |
| Db9x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.0% | -19.9% | -23.5% | -24.7% | -19.7% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.0% | -17.6% | -23.4% | -19.0% | -18.4% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.1% | -13.8% | -23.4% | -15.6% | -16.7% |
| Db9x4.Q100x50.U75x100.Dn30 | trend half | -41.4% | -28.1% | -23.9% | -29.1% | -20.0% | -18.4% |
| Db9x4.Q100x50.U75x100.Dn30 | none | -66.8% | -25.8% | -33.4% | -32.8% | -24.3% | -20.9% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 80; median capture 30%, median share of time held 36%, median round trips 5, median re-buy price vs the previous exit +26.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 17% | +14479% | +246% | 25% | -76% | +1% | +118% | +2926% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 22% | +6968% | +66% | 12% | -63% | -10% | +106% | +185% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +583% | 49% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 37% | +4761% | -1% | -0% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 13 | 46% | +4031% | +310% | 38% | -53% | -11% | +82% | +20% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 34% | +3634% | +178% | 28% | -66% | -15% | +120% | +87% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 36% | +3268% | +83% | 17% | -64% | -17% | +97% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 24% | +3131% | +15% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 36% | +2783% | +66% | 15% | -59% | -18% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 29% | +2740% | -34% | -12% | -54% | -18% | +42% | +23% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 54% | +2474% | +165% | 30% | -38% | -26% | +71% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 19% | +2436% | -9% | -3% | -66% | -22% | +45% | +22% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 13% | +2193% | +395% | 51% | -77% | -27% | +275% | -1% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 40% | +1904% | -8% | -3% | -48% | -19% | +25% | +18% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 34% | +1869% | +163% | 32% | -82% | -19% | +136% | +44% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 6% | +1624% | +8% | 3% | -71% | -12% | +11% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 88; median capture 33%, median share of time held 38%, median round trips 7, median re-buy price vs the previous exit +21.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 19% | +14479% | +274% | 26% | -76% | +1% | +118% | +50% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 9 | 35% | +7782% | +83% | 14% | -63% | -13% | +106% | +30% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +583% | 49% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 37% | +5064% | +266% | 33% | -38% | -11% | +75% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 43% | +4761% | -2% | -0% | -69% | -28% | +37% | +17% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 16 | 54% | +4031% | +367% | 41% | -53% | -11% | +82% | +18% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 37% | +3634% | +153% | 26% | -66% | -15% | +120% | +36% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 36% | +3268% | +83% | 17% | -64% | -17% | +97% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 30% | +3131% | +57% | 13% | -48% | -16% | +67% | +39% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 39% | +2783% | +55% | 13% | -59% | -18% | +45% | +16% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 15 | 58% | +2474% | +210% | 35% | -38% | -26% | +71% | +12% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 5 | 13% | +2193% | +343% | 48% | -77% | -27% | +275% | +6% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 18 | 53% | +1904% | +30% | 9% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| SIKA.SW | 2009-07-31 → 2024-10-21 | 15.2 | 5 | 17% | +1758% | +51% | 14% | -52% | -13% | +95% | +15% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 99; median capture 36%, median share of time held 47%, median round trips 3, median re-buy price vs the previous exit +68.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 39% | +14479% | +2001% | 61% | -76% | +1% | +446% | +44% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 77% | +10608% | +3419% | 76% | -34% | +1% | +819% | +23% |
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 3 | 24% | +9748% | +246% | 27% | -70% | -30% | +166% | +610% |
| 2382.HK | 2012-03-02 → 2022-01-31 | 9.9 | 3 | 77% | +8405% | +2474% | 73% | -64% | -11% | +773% | +90% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +414% | 37% | -63% | -11% | +157% | +75% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +125% | 20% | -59% | -16% | +81% | +383% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 68% | +5097% | +1086% | 63% | -85% | +3% | +234% | +19% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 43% | +5064% | +402% | 41% | -38% | +27% | +53% | +81% |
| MELI | 2010-04-19 → 2025-10-31 | 15.5 | 11 | 72% | +4777% | +529% | 47% | -69% | -13% | +325% | +19% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 47% | +4630% | +318% | 37% | -54% | -18% | +610% | +30% |
| NVDA | 2017-05-16 → 2026-11-30 | 9.5 | 3 | 72% | +4433% | +292% | 36% | -66% | -2% | +252% | +243% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 8 | 65% | +4028% | +132% | 23% | -60% | -44% | +114% | +34% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 4 | 47% | +3729% | +904% | 63% | -66% | -22% | +875% | +22% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 35% | +2576% | +216% | 35% | -56% | -8% | +118% | +255% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 6 | 84% | +2474% | +1049% | 75% | -38% | -12% | +624% | +22% |
| LRCX | 2016-04-07 → 2026-12-31 | 10.7 | 3 | 35% | +2327% | -32% | -12% | -60% | -48% | +75% | +504% |
| CPRT | 2009-08-18 → 2024-10-31 | 15.2 | 3 | 36% | +2246% | +294% | 43% | -44% | -5% | +334% | +169% |
| KLAC | 2012-08-30 → 2024-09-18 | 12.1 | 3 | 39% | +2231% | +189% | 34% | -40% | -7% | +230% | +186% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 20% | +2193% | +256% | 41% | -77% | -27% | +275% | +36% |
| SOLARINDS.NS | 2015-05-15 → 2026-12-31 | 11.6 | 2 | 52% | +2019% | +543% | 61% | -41% | -7% | +592% | +229% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| SMCI | 2012-01-19 → 2025-11-28 | 13.9 | 4 | 30% | +1921% | +93% | 22% | -85% | -29% | +158% | +132% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 2 | 38% | +1906% | +158% | 32% | -38% | +23% | +111% | +676% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 13 | 52% | +1904% | +121% | 26% | -48% | -19% | +67% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 83; median capture 32%, median share of time held 45%, median round trips 4, median re-buy price vs the previous exit +38.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 25% | +14479% | +380% | 31% | -76% | +1% | +203% | +1437% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 77% | +10608% | +3419% | 76% | -34% | +1% | +819% | +23% |
| 2382.HK | 2012-03-02 → 2022-01-31 | 9.9 | 3 | 77% | +8405% | +2474% | 73% | -64% | -11% | +773% | +90% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 29% | +8125% | +82% | 14% | -63% | -10% | +157% | +166% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 64% | +5097% | +803% | 56% | -85% | +3% | +191% | +25% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 34% | +5064% | +215% | 29% | -38% | -11% | +53% | +92% |
| MELI | 2010-04-19 → 2025-10-31 | 15.5 | 11 | 72% | +4777% | +529% | 47% | -69% | -13% | +325% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 3 | 38% | +3341% | +161% | 27% | -48% | +5% | +63% | +432% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 4 | 45% | +3256% | +780% | 62% | -66% | -22% | +875% | +22% |
| NVDA | 2017-12-27 → 2026-11-30 | 8.9 | 3 | 63% | +3037% | +168% | 29% | -66% | -21% | +216% | +247% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 42% | +2740% | +39% | 10% | -54% | -18% | +155% | +30% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 35% | +2576% | +216% | 35% | -56% | -8% | +118% | +255% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 6 | 84% | +2474% | +865% | 70% | -38% | -26% | +624% | +25% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 20% | +2193% | +256% | 41% | -77% | -27% | +275% | +36% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| SMCI | 2012-01-19 → 2025-11-28 | 13.9 | 4 | 30% | +1921% | +93% | 22% | -85% | -29% | +158% | +132% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 13 | 52% | +1904% | +121% | 26% | -48% | -19% | +67% | +17% |
| BEAN.SW | 2010-08-09 → 2026-10-30 | 16.2 | 3 | 18% | +1897% | +90% | 21% | -48% | -11% | +47% | +250% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 61% | +1668% | +430% | 58% | -70% | -9% | +142% | +15% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 8 | 60% | +1647% | -2% | -1% | -60% | -44% | +114% | +34% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 54% | +1626% | +151% | 32% | -77% | -20% | +153% | +17% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 18% | +1624% | -16% | -6% | -71% | -22% | +11% | +82% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 3 | 26% | +1609% | +103% | 25% | -52% | +2% | +95% | +380% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 81; median capture 30%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +27.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +500% | 36% | -76% | +1% | +278% | +1427% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 53% | +14338% | +1642% | 57% | -30% | +1% | +429% | +17% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 52% | +5612% | +164% | 24% | -82% | -28% | +130% | +48% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 55% | +5097% | +2346% | 81% | -85% | -23% | +532% | +19% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 17 | 39% | +4761% | -13% | -4% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 51% | +4031% | +680% | 55% | -53% | -16% | +153% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 43% | +3634% | +105% | 20% | -66% | -15% | +124% | +106% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 43% | +3268% | +100% | 20% | -64% | -17% | +139% | +27% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 41% | +2783% | +32% | 8% | -59% | -22% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 37% | +2740% | +29% | 8% | -54% | -18% | +97% | +18% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 54% | +2474% | +165% | 30% | -38% | -26% | +71% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 16% | +2193% | +277% | 42% | -77% | -27% | +275% | +28% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -44% | -19% | -73% | -37% | +34% | +1111% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 32% | +1971% | +26% | 8% | -61% | -5% | +18% | +507% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 40% | +1904% | -8% | -3% | -48% | -19% | +25% | +18% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 13% | +1624% | +7% | 2% | -71% | -12% | +11% | +73% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 81; median capture 30%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +27.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +494% | 36% | -76% | +1% | +274% | +1428% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 53% | +14338% | +1642% | 57% | -30% | +1% | +429% | +17% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 50% | +5612% | +445% | 42% | -82% | -28% | +173% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 7 | 55% | +5097% | +2346% | 81% | -85% | -23% | +532% | +19% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 17 | 39% | +4761% | -13% | -4% | -69% | -28% | +37% | +23% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 51% | +4031% | +680% | 55% | -53% | -16% | +153% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 43% | +3634% | +116% | 21% | -66% | -15% | +124% | +99% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 43% | +3268% | +100% | 20% | -64% | -17% | +139% | +27% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 13 | 40% | +2783% | -7% | -2% | -59% | -28% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 37% | +2740% | +29% | 8% | -54% | -18% | +97% | +18% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 54% | +2474% | +165% | 30% | -38% | -26% | +71% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 16% | +2193% | +290% | 43% | -77% | -27% | +275% | +24% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 12% | +1965% | +92% | 22% | -62% | +2% | +88% | +975% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 40% | +1904% | -8% | -3% | -48% | -19% | +25% | +18% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 2 | 5% | +1665% | -8% | -3% | -57% | -12% | +4% | +1817% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 82; median capture 30%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +27.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 25% | +14479% | +584% | 39% | -76% | -4% | +143% | +167% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 53% | +14338% | +1642% | 57% | -30% | +1% | +429% | +17% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 22% | +6968% | +66% | 12% | -63% | -10% | +106% | +185% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 49% | +5612% | +613% | 49% | -82% | -28% | +200% | +16% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 44% | +5296% | +349% | 38% | -66% | -15% | +158% | +64% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 60% | +5097% | +3114% | 88% | -85% | -23% | +884% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 38% | +4761% | -0% | -0% | -69% | -28% | +37% | +23% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +322% | 39% | -52% | -27% | +191% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 12 | 49% | +4031% | +545% | 50% | -53% | -11% | +175% | +13% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | -5% | -2% | -59% | -27% | +45% | +18% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 38% | +3268% | +85% | 18% | -64% | -24% | +139% | +37% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -25% | -8% | -65% | -19% | -8% | +4320% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 3 | 50% | +2985% | +655% | 59% | -46% | -9% | +240% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 40% | +2740% | +38% | 10% | -54% | -18% | +109% | +18% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 4 | 22% | +2576% | +91% | 20% | -56% | -10% | +58% | +66% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 54% | +2474% | +165% | 30% | -38% | -26% | +71% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 31% | +2436% | +339% | 46% | -66% | -22% | +312% | +21% |
| 0175.HK | 2009-04-16 → 2025-11-13 | 16.6 | 4 | 16% | +2193% | +290% | 43% | -77% | -27% | +275% | +24% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SOLARINDS.NS | 2015-05-15 → 2026-12-31 | 11.6 | 3 | 22% | +2019% | +48% | 13% | -41% | -3% | +48% | +284% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 7% | +1965% | +16% | 5% | -62% | +2% | +14% | +1681% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 40% | +1904% | -8% | -3% | -48% | -19% | +25% | +18% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| SMCI | 2015-04-20 → 2024-07-24 | 9.3 | 3 | 15% | +1820% | +368% | 52% | -69% | -22% | +158% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 38, 2010: 48, 2011: 53, 2012: 74, 2013: 60, 2014: 63, 2015: 86, 2016: 85, 2017: 86, 2018: 92, 2019: 92, 2020: 92, 2021: 110, 2022: 124, 2023: 79, 2024: 96, 2025: 117, 2026: 109. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 103 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| TDG | 2009-01-30 | 2025-10-31 | 99 | 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| BKNG | 2008-11-28 | 2025-09-30 | 98 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AXON | 2013-07-31 | 2026-04-30 | 92 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2025-01-31 | 92 | 2009, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2010-12-31 | 2025-09-30 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2008-11-28 | 2025-03-31 | 90 | 2008, 2009, 2010, 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| 2313.HK | 2011-01-31 | 2020-04-30 | 89 | 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| NVDA | 2017-04-28 | 2026-10-30 | 84 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 82 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| 2020.HK | 2010-11-30 | 2022-01-31 | 81 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| 2018.HK | 2010-06-30 | 2018-07-31 | 78 | 2010, 2011, 2012, 2013, 2014, 2016, 2017, 2018 |
| 2382.HK | 2014-04-30 | 2021-12-31 | 73 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| SHOP.TO | 2017-12-29 | 2026-09-30 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| URI | 2012-09-28 | 2025-04-30 | 70 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| CPRT | 2008-11-28 | 2024-09-30 | 69 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| FTNT | 2012-06-29 | 2023-10-31 | 65 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NOW | 2015-04-30 | 2025-09-30 | 64 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ADBE | 2016-08-31 | 2021-11-30 | 64 | 2016, 2017, 2018, 2019, 2020, 2021 |
| SOLARINDS.NS | 2015-04-30 | 2026-04-30 | 64 | 2015, 2016, 2022, 2023, 2024, 2025, 2026 |
| ASM.AS | 2011-05-31 | 2025-04-30 | 63 | 2011, 2020, 2021, 2022, 2023, 2024, 2025 |
| PANW | 2015-06-30 | 2025-07-31 | 63 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2019-03-29 | 63 | 2014, 2015, 2016, 2017, 2018, 2019 |
| REA.AX | 2010-02-26 | 2015-03-31 | 62 | 2010, 2011, 2012, 2013, 2014, 2015 |
| REGN | 2011-10-31 | 2023-12-29 | 61 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| NVMI.TA | 2017-12-29 | 2026-12-31 | 61 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-02-28 | 2022-02-28 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| 0027.HK | 2011-02-28 | 2019-01-31 | 60 | 2011, 2012, 2013, 2014, 2015, 2018, 2019 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| 6920.T | 2017-06-30 | 2022-08-31 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AAPL | 2008-11-28 | 2016-01-29 | 58 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| DOL.TO | 2013-02-28 | 2026-04-30 | 58 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2017-10-31 | 57 | 2010, 2011, 2012, 2013, 2016, 2017 |
| META | 2014-12-31 | 2026-02-27 | 56 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 56 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 25, 2010: 29, 2011: 30, 2012: 39, 2013: 35, 2014: 42, 2015: 61, 2016: 61, 2017: 57, 2018: 61, 2019: 66, 2020: 63, 2021: 75, 2022: 74, 2023: 43, 2024: 55, 2025: 74, 2026: 75. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 103 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-09-30 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-28 | 2024-11-29 | 84 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024 |
| 2313.HK | 2012-11-30 | 2020-04-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2026-04-30 | 76 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-12-31 | 73 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| NVDA | 2017-07-31 | 2026-10-30 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| LOTB.BR | 2015-12-31 | 2025-03-31 | 65 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MPWR | 2015-08-31 | 2022-11-30 | 63 | 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-09-30 | 63 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| REA.AX | 2010-02-26 | 2015-03-31 | 62 | 2010, 2011, 2012, 2013, 2014, 2015 |
| NOW | 2015-07-31 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| AAPL | 2008-11-28 | 2016-01-29 | 58 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| VEEV | 2017-06-30 | 2022-02-28 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| 2018.HK | 2012-04-30 | 2018-07-31 | 56 | 2012, 2013, 2014, 2016, 2017, 2018 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 56 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| 2020.HK | 2016-11-30 | 2022-01-31 | 50 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| 068270.KS | 2012-01-31 | 2019-04-30 | 48 | 2012, 2013, 2015, 2016, 2017, 2018, 2019 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2017-10-31 | 46 | 2010, 2011, 2012, 2013, 2016, 2017 |
| 0175.HK | 2010-11-30 | 2026-11-30 | 46 | 2010, 2011, 2017, 2018, 2019, 2025, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| DPLM.L | 2011-04-29 | 2026-12-31 | 45 | 2011, 2012, 2013, 2014, 2020, 2021, 2026 |
| 003230.KS | 2018-07-31 | 2026-12-31 | 45 | 2018, 2019, 2023, 2024, 2025, 2026 |
| XYZ | 2018-10-31 | 2022-05-31 | 44 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-12-29 | 2021-07-30 | 44 | 2017, 2018, 2019, 2020, 2021 |
| INCY | 2011-10-31 | 2017-03-31 | 43 | 2011, 2012, 2014, 2015, 2016, 2017 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-07-31 | 42 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 18, 2011: 19, 2012: 20, 2013: 16, 2014: 21, 2015: 22, 2016: 22, 2017: 20, 2018: 21, 2019: 20, 2020: 16, 2021: 16, 2022: 22, 2023: 19, 2024: 24, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-03-29 | 48 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-08-31 | 45 | 2008, 2009, 2010, 2011, 2012 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-07-29 | 37 | 2013, 2014, 2015, 2020, 2021, 2022 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| REA.AX | 2010-02-26 | 2014-08-29 | 34 | 2010, 2011, 2013, 2014 |
| CSU.TO | 2011-09-30 | 2015-10-30 | 34 | 2011, 2012, 2013, 2014, 2015 |
| AMZN | 2008-12-31 | 2018-08-31 | 32 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-10-29 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-02-28 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 068270.KS | 2012-05-31 | 2019-02-28 | 29 | 2012, 2016, 2018, 2019 |
| 6920.T | 2019-10-31 | 2022-01-31 | 28 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| VBL.NS | 2022-08-31 | 2024-07-31 | 24 | 2022, 2023, 2024 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 24 | 2018, 2023, 2024, 2025, 2026 |
| FIX | 2023-03-31 | 2026-09-30 | 24 | 2023, 2024, 2026 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| ILMN | 2008-12-31 | 2015-03-31 | 23 | 2008, 2009, 2014, 2015 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| 0027.HK | 2012-10-31 | 2014-07-31 | 22 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-08-31 | 21 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2024-08-30 | 21 | 2017, 2018, 2024 |
| AXON | 2014-12-31 | 2024-08-30 | 21 | 2014, 2015, 2019, 2020, 2024 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 20 | 2010, 2011, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-01-31 | 20 | 2010, 2011, 2012, 2013, 2016, 2017 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| AAPL | 2008-11-28 | 2012-10-31 | 18 | 2008, 2009, 2010, 2011, 2012 |
| 0168.HK | 2008-11-28 | 2010-09-30 | 18 | 2008, 2009, 2010 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| 003670.KS | 2011-11-30 | 2024-02-29 | 17 | 2011, 2012, 2022, 2023, 2024 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| MELI | 2010-12-31 | 2020-11-30 | 16 | 2010, 2011, 2017, 2018, 2019, 2020 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 16 | 2021, 2022, 2024, 2025 |
| REGN | 2012-12-31 | 2015-01-30 | 16 | 2012, 2013, 2014, 2015 |
| 2313.HK | 2012-11-30 | 2016-09-30 | 16 | 2012, 2013, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 2018.HK | 2013-02-28 | 2017-11-30 | 15 | 2013, 2017 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 18, 2011: 19, 2012: 20, 2013: 16, 2014: 21, 2015: 22, 2016: 22, 2017: 20, 2018: 21, 2019: 20, 2020: 16, 2021: 16, 2022: 22, 2023: 19, 2024: 24, 2025: 20, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-03-29 | 48 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-08-31 | 45 | 2008, 2009, 2010, 2011, 2012 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-07-29 | 37 | 2013, 2014, 2015, 2020, 2021, 2022 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| REA.AX | 2010-02-26 | 2014-08-29 | 34 | 2010, 2011, 2013, 2014 |
| CSU.TO | 2011-09-30 | 2015-10-30 | 34 | 2011, 2012, 2013, 2014, 2015 |
| AMZN | 2008-12-31 | 2018-08-31 | 32 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-10-29 | 32 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-02-28 | 30 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 068270.KS | 2012-05-31 | 2019-02-28 | 29 | 2012, 2016, 2018, 2019 |
| 6920.T | 2019-10-31 | 2022-01-31 | 28 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| VBL.NS | 2022-08-31 | 2024-07-31 | 24 | 2022, 2023, 2024 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 24 | 2018, 2023, 2024, 2025, 2026 |
| FIX | 2023-03-31 | 2026-09-30 | 24 | 2023, 2024, 2026 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| ILMN | 2008-12-31 | 2015-03-31 | 23 | 2008, 2009, 2014, 2015 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| 0027.HK | 2012-10-31 | 2014-07-31 | 22 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-08-31 | 21 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2024-08-30 | 21 | 2017, 2018, 2024 |
| AXON | 2014-12-31 | 2024-08-30 | 21 | 2014, 2015, 2019, 2020, 2024 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 20 | 2010, 2011, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-01-31 | 20 | 2010, 2011, 2012, 2013, 2016, 2017 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| AAPL | 2008-11-28 | 2012-10-31 | 18 | 2008, 2009, 2010, 2011, 2012 |
| 0168.HK | 2008-11-28 | 2010-09-30 | 18 | 2008, 2009, 2010 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| 003670.KS | 2011-11-30 | 2024-02-29 | 17 | 2011, 2012, 2022, 2023, 2024 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| MELI | 2010-12-31 | 2020-11-30 | 16 | 2010, 2011, 2017, 2018, 2019, 2020 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 16 | 2021, 2022, 2024, 2025 |
| REGN | 2012-12-31 | 2015-01-30 | 16 | 2012, 2013, 2014, 2015 |
| 2313.HK | 2012-11-30 | 2016-09-30 | 16 | 2012, 2013, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 2018.HK | 2013-02-28 | 2017-11-30 | 15 | 2013, 2017 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 23, 2010: 20, 2011: 24, 2012: 21, 2013: 18, 2014: 20, 2015: 21, 2016: 21, 2017: 21, 2018: 22, 2019: 20, 2020: 18, 2021: 17, 2022: 28, 2023: 23, 2024: 25, 2025: 18, 2026: 22. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2022-01-31 | 46 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2021-10-29 | 40 | 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2008-11-28 | 2012-06-29 | 39 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-04-28 | 2025-01-31 | 38 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| TSLA | 2013-11-29 | 2022-07-29 | 37 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2010-01-29 | 2019-02-28 | 37 | 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| 0027.HK | 2011-02-28 | 2014-02-28 | 36 | 2011, 2012, 2013, 2014 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 35 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-03-31 | 29 | 2014, 2015, 2016, 2017 |
| SOLARINDS.NS | 2015-04-30 | 2024-04-30 | 29 | 2015, 2016, 2022, 2023, 2024 |
| ULTA | 2010-10-29 | 2017-01-31 | 29 | 2010, 2011, 2012, 2013, 2016, 2017 |
| REGN | 2011-10-31 | 2013-12-31 | 26 | 2011, 2012, 2013 |
| AMZN | 2008-12-31 | 2017-03-31 | 26 | 2008, 2009, 2010, 2016, 2017 |
| SUZLON.NS | 2022-04-29 | 2025-04-30 | 25 | 2022, 2023, 2024, 2025 |
| DXCM | 2014-02-28 | 2020-07-31 | 24 | 2014, 2015, 2016, 2019, 2020 |
| 196170.KQ | 2020-01-31 | 2025-01-31 | 24 | 2020, 2021, 2024, 2025 |
| REA.AX | 2010-02-26 | 2014-04-30 | 24 | 2010, 2011, 2013, 2014 |
| HTHT | 2016-11-30 | 2018-11-30 | 23 | 2016, 2017, 2018 |
| GILD | 2008-11-28 | 2014-09-30 | 22 | 2008, 2009, 2013, 2014 |
| EVO.ST | 2018-10-31 | 2021-10-29 | 22 | 2018, 2020, 2021 |
| VBL.NS | 2022-08-31 | 2024-04-30 | 21 | 2022, 2023, 2024 |
| ILMN | 2008-12-31 | 2015-02-27 | 21 | 2008, 2009, 2014, 2015 |
| ERF.PA | 2012-05-31 | 2013-12-31 | 20 | 2012, 2013 |
| 2018.HK | 2010-07-30 | 2017-11-30 | 19 | 2010, 2011, 2013, 2017 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 19 | 2010, 2011, 2017, 2018 |
| AVGO | 2014-12-31 | 2016-09-30 | 18 | 2014, 2015, 2016 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-08-31 | 18 | 2024, 2025, 2026 |
| TIINDIA.NS | 2022-02-28 | 2023-09-29 | 18 | 2022, 2023 |
| TEAM | 2018-09-28 | 2020-03-31 | 16 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 16 | 2025, 2026 |
| NEM.DE | 2015-11-30 | 2019-01-31 | 16 | 2015, 2016, 2017, 2019 |
| TWLO | 2019-04-30 | 2020-09-30 | 16 | 2019, 2020 |
| WTC.AX | 2018-11-30 | 2023-06-30 | 16 | 2018, 2019, 2023 |
| 0168.HK | 2008-11-28 | 2010-08-31 | 16 | 2008, 2009, 2010 |
| 2331.HK | 2019-07-31 | 2022-06-30 | 16 | 2019, 2020, 2022 |
| ANET | 2017-09-29 | 2023-03-31 | 15 | 2017, 2018, 2022, 2023 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| AXON | 2013-09-30 | 2024-04-30 | 15 | 2013, 2014, 2015, 2019, 2020, 2024 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 39 | 28 / 11 | 40% | 4.9% | 54% | +13.6% | +9.7% | 18 | 18 | 13 | 8 | 50 |
| 2020-02-19 | 59 | 49 / 10 | 40% | 5.7% | 63% | +20.2% | +24.4% | 22 | 35 | 19 | 15 | 31 |
| 2025-02-19 | 54 | 39 / 15 | 38% | 5.0% | 50% | +17.4% | +4.7% | 27 | 26 | 20 | 10 | 38 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | SHREECEM.NS | 296.26 (2018-01-10) | 178.04 (2018-10-30) | 40% | third | 2019-01-04, 230.83 | 5.8% | 2019-01-14, 213.50 | stop | -7.5% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | ICICIBANK.NS | 5.41 (2018-01-26) | 3.96 (2018-10-05) | 27% | third | 2019-01-04, 4.97 | 10.6% | 2019-03-15, 5.45 | peak | +9.7% |  | 1x |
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
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 0175.HK | 3.13 (2017-11-22) | 1.11 (2019-01-08) | 65% | third | 2019-04-05, 1.81 | 1.7% | 2019-04-25, 1.74 | stop | -4.1% |  | 1x |
| 2018-08-29 | 1548.HK | 4.14 (2018-01-29) | 1.21 (2018-12-27) | 71% | third | 2019-04-09, 2.45 | 10.7% | 2019-05-20, 2.15 | stop | -12.2% |  | 1x |
| 2018-08-29 | 7974.T | 36.46 (2018-03-22) | 20.36 (2018-12-26) | 44% | db | 2019-04-12, 24.60 | 14.0% | 2020-04-14, 35.43 | time | +44.0% |  | 1x |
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
| 2020-02-19 | DPLM.L | 27.72 (2020-02-19) | 15.19 (2020-03-19) | 45% | third | 2020-03-31, 19.95 | 2.9% | 2020-04-01, 18.58 | stop | -6.8% |  | 1x |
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

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2014-11-28 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-29 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-07-31 | 2008-08-29 | +16242% |
| PWR | 2022 | 2008-08-29 | 2008-08-29 | +2407% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-04-29 | 2017-01-31 | +3461% |
| MELI | 2017 | 2008-10-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-10-30 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2010-11-30 | 2010-12-31 | +3933% |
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
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 1669; with income statements: 1668; with ≥ 40 quarters (10y): 1444; median first quarter: 2007-03-31; median earnings rows: 68
- Tickers with usable quarters: 1668; median quarters per ticker: 71; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
