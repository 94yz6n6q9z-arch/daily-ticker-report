# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:28 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 768 tickers with prices · 794 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9447 | +0.7% | +2.3% | +4.9% | +10.2% | 53% | +22.2% | +2.1% |
| 2 | 9747 | +0.5% | +1.4% | +2.7% | +5.7% | 53% | +17.6% | -2.4% |
| 3 | 9790 | +0.4% | +1.1% | +2.4% | +5.0% | 53% | +16.9% | -3.0% |
| 4 | 9845 | +0.4% | +1.3% | +2.5% | +5.6% | 55% | +17.5% | -2.5% |
| 5 | 9820 | +0.7% | +2.1% | +3.6% | +6.6% | 55% | +18.5% | -1.5% |
| 6 | 9653 | +0.6% | +1.6% | +3.5% | +7.9% | 57% | +19.9% | -0.3% |
| 7 | 9618 | +0.5% | +1.6% | +3.4% | +7.7% | 55% | +19.7% | -0.4% |
| 8 | 9497 | +0.7% | +2.3% | +4.6% | +8.4% | 54% | +20.4% | +0.3% |
| 9 | 9363 | +0.6% | +2.0% | +5.0% | +11.3% | 56% | +23.3% | +3.2% |
| 10 | 8968 | +1.0% | +3.2% | +6.6% | +13.3% | 55% | +25.2% | +5.3% |

Top decile minus bottom decile, 12M excess return: **+3.1 pp**; rank correlation of decile vs 12M excess: **0.61**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 89535 | 15.0% | 4.0% | 6.2% |
| Score decile 10 | 8346 | 22.8% | 7.4% | 10.2% |
| Score decile 1 | 8839 | 16.9% | 5.6% | 6.7% |
| Score top quintile ∩ buy state | 6257 | 21.8% | 6.7% | 8.4% |
| Score top decile ∩ buy state | 3230 | 23.3% | 7.7% | 9.6% |
| Financials lane top decile ∩ buy state | 480 | 14.6% | 0.8% | 5.8% |
| Current gates proxy | 10342 | 17.1% | 5.1% | 9.8% |
| Inflection (buy state + accelerating growth) | 12430 | 17.1% | 4.9% | 6.4% |
| Score top quintile ∩ buy state OR Inflection | 14848 | 17.4% | 4.7% | 6.4% |
| Buy state, any score (all tickers) | 36939 | 13.7% | 3.6% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.4% / 59% (n=4978)
- 2020–22: +2.2% / 45% (n=1553)
- 2023–26: +16.9% / 53% (n=1815)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 50566 | +0.8% / +0.3% | 52% | +2.3% / +0.9% | 53% | +9.1% / +2.4% | 53% | +0.1% | +0.8% |
| Caution | 24276 | +0.3% / +0.1% | 50% | +0.9% / +0.2% | 51% | +4.3% / +0.3% | 51% | -0.1% | -1.6% |
| Ignition | 17 | +2.8% / -2.4% | 47% | +13.0% / +2.7% | 53% | +20.3% / +4.6% | 53% | +2.5% | +14.6% |
| Pullback-buy | 280 | +0.6% / -1.8% | 44% | +1.3% / -0.1% | 50% | +11.1% / +0.3% | 50% | +0.3% | +5.4% |
| Breakout | 4705 | +0.5% / -0.0% | 50% | +1.1% / -0.1% | 50% | +6.7% / +1.4% | 52% | +0.0% | +1.3% |
| Confirmed trend | 34326 | +0.5% / +0.1% | 51% | +1.5% / +0.4% | 51% | +7.1% / +2.1% | 53% | +0.1% | +1.6% |
| Base | 35527 | +0.2% / +0.0% | 50% | +0.8% / +0.3% | 51% | +3.6% / +0.9% | 52% | -0.2% | -1.8% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5662 | +1.0% | +3.1% | +14.3% | 57% |
| Caution | 2860 | +0.5% | +1.9% | +9.9% | 54% |
| Pullback-buy | 62 | +1.1% | +4.2% | +17.9% | 56% |
| Breakout | 805 | +0.6% | +0.9% | +10.1% | 52% |
| Confirmed trend | 5707 | +1.0% | +3.2% | +13.4% | 56% |
| Base | 3270 | +0.7% | +1.8% | +9.3% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +16.5% | +36.3% | 0.55 | -41.6% | 42% | 3 |
| Financials lane: top quintile ∩ Buy state | +15.6% | +19.7% | 0.84 | -22.9% | 53% | 5 |
| Score top decile | +22.2% | +21.5% | 1.05 | -45.5% | 63% | 39 |
| Score top quintile ∩ Buy state | +21.6% | +21.2% | 1.04 | -43.4% | 64% | 29 |
| Score top decile ∩ Buy state | +25.2% | +23.3% | 1.09 | -49.1% | 64% | 15 |
| Score top decile ∩ Confirmed trend | +24.7% | +23.0% | 1.09 | -53.4% | 64% | 13 |
| Buy state only (all tickers) | +14.9% | +16.0% | 0.95 | -44.9% | 61% | 172 |
| Inflection (buy state + accelerating growth) | +16.8% | +18.1% | 0.95 | -45.3% | 61% | 58 |
| Score top quintile ∩ Buy state OR Inflection | +17.5% | +17.9% | 1.00 | -44.5% | 61% | 69 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.5% | +21.8% | 1.01 | -57.1% | 64% | 50 |
| 12-1 momentum top decile (all) | +21.1% | +22.1% | 0.98 | -52.2% | 68% | 66 |
| Scored universe (equal weight) | +17.1% | +17.5% | 0.99 | -44.2% | 66% | 418 |
| All tickers (equal weight) | +15.3% | +17.1% | 0.92 | -45.0% | 66% | 653 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +26.6% | +20.2% | 1.28 | -27.2% | 60% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +27.4% | +20.8% | 1.28 | -27.1% | 60% | 13 |
| Score top decile + NDX storm-warning regime | +22.2% | +17.7% | 1.23 | -22.8% | 58% | 39 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.4% | +15.9% | 1.20 | -22.2% | 57% | 58 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.7% | +14.0% | 1.24 | -20.0% | 59% | 418 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.8% | +20.2% | 1.29 | -27.2% | 60% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +27.7% | +20.7% | 1.29 | -27.1% | 60% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.5% | +17.7% | 1.25 | -22.8% | 58% | 39 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.3% | +16.0% | 1.19 | -22.2% | 57% | 58 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.7% | +14.2% | 1.23 | -21.3% | 60% | 418 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1562** across 623 tickers (1193 episodes in names with fundamentals). Median gain 180%, median length 601 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1562 | 90% | **73%** | 42% | 45% |
| Technical buy state (any) | with fundamentals | 1193 | 91% | **74%** | 42% | 45% |
| Score top quintile | with fundamentals | 1193 | 51% | **41%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 1193 | 43% | **30%** | 17% | 34% |
| Current gates proxy | with fundamentals | 1193 | 39% | **26%** | 17% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1193 | 77% | **56%** | 29% | 37% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1193 | 81% | **60%** | 32% | 39% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1528): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 200 | 25% | 40% | 46% | 59% |
| 2009 | 69 | 12% | 48% | 49% | 57% |
| 2010 | 19 | 37% | 53% | 53% | 63% |
| 2011 | 29 | 24% | 62% | 62% | 72% |
| 2012 | 54 | 39% | 72% | 76% | 91% |
| 2013 | 18 | 72% | 72% | 83% | 94% |
| 2014 | 24 | 50% | 46% | 62% | 92% |
| 2015 | 19 | 74% | 100% | 100% | 100% |
| 2016 | 61 | 44% | 80% | 84% | 93% |
| 2017 | 29 | 52% | 72% | 76% | 90% |
| 2018 | 29 | 52% | 86% | 86% | 90% |
| 2019 | 45 | 56% | 71% | 80% | 89% |
| 2020 | 237 | 15% | 52% | 55% | 76% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 107 | 36% | 47% | 52% | 58% |
| 2023 | 76 | 32% | 71% | 72% | 87% |
| 2024 | 82 | 43% | 63% | 72% | 84% |
| 2025 | 78 | 15% | 47% | 50% | 74% |
| 2026 | 12 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| 0027.HK | 2008-09-29 | 2014-01-17 | +5528% | 2010-04-30 | 39% | 2010-08-31 | 23% | yes | -27% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2010-01-29 | 52% | 2009-07-31 | 66% | yes | -21% |
| 6869.HK | 2024-01-17 | 2026-06-25 | +4020% | – |  | 2025-06-30 | 32% | yes | -66% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| 2333.HK | 2008-08-07 | 2013-10-23 | +3233% | 2012-05-31 | 7% | 2012-11-30 | 3% | yes | -28% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| 1548.HK | 2015-12-30 | 2018-01-29 | +2338% | 2016-10-31 | 39% | 2016-10-31 | 39% | yes | -33% |
| 1888.HK | 2024-03-07 | 2026-06-25 | +2335% | – |  | 2025-05-30 | 50% | yes | -72% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2013-02-28 | 5% | 2011-11-30 | 14% | yes | -14% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +25.1% | -40.2% | 2026-11-23 | 1.13 | 1428 | 34% | +7.9% | -3.2% | 7% | 0% | 42 / 86 | 18.1 | 34 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -38.4% | 2026-11-20 | 1.10 | 1428 | 34% | +7.9% | -3.2% | 7% | 0% | 42 / 86 | 18.1 | 34 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -35.9% | 2026-11-23 | 1.15 | 1244 | 36% | +8.5% | -2.8% | 7% | 0% | 57 / 93 | 17.3 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -39.5% | 2023-05-02 | 1.23 | 813 | 42% | +13.7% | -4.0% | 12% | 1% | 92 / 132 | 16.3 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -39.2% | 2023-05-02 | 1.23 | 813 | 42% | +13.7% | -4.0% | 12% | 1% | 92 / 132 | 16.3 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -37.5% | 2023-05-02 | 1.16 | 731 | 41% | +11.4% | -4.1% | 11% | 0% | 92 / 131 | 14.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -33.4% | 2026-11-20 | 1.22 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -31.9% | 2023-05-02 | 1.24 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.1% | -33.1% | 2023-05-02 | 1.23 | 659 | 46% | +17.2% | -1.8% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.3% | 2023-05-03 | 1.10 | 619 | 45% | +13.5% | -2.5% | 12% | 1% | 110 / 152 | 14.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.8% | -31.7% | 2023-05-02 | 1.25 | 804 | 46% | +16.2% | -2.4% | 13% | 1% | 118 / 162 | 19.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.7% | -31.7% | 2023-05-02 | 1.26 | 816 | 46% | +16.4% | -2.3% | 13% | 1% | 119 / 163 | 19.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +25.1% | -30.4% | 2023-05-02 | 1.24 | 666 | 49% | +30.4% | -0.8% | 18% | 4% | 183 / 314 | 30.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.4% | -33.3% | 2023-05-02 | 1.20 | 627 | 47% | +24.6% | -2.1% | 16% | 4% | 153 / 263 | 24.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.6% | -35.2% | 2026-11-20 | 1.18 | 667 | 48% | +18.5% | -1.7% | 14% | 2% | 130 / 192 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.4% | -34.5% | 2026-11-20 | 1.19 | 673 | 47% | +18.9% | -1.9% | 15% | 3% | 129 / 186 | 18.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.6% | -33.8% | 2026-11-20 | 1.23 | 689 | 46% | +20.3% | -2.5% | 15% | 2% | 123 / 183 | 19.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.0% | -31.5% | 2023-05-02 | 1.22 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -32.1% | 2019-03-06 | 1.12 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.8% | -36.8% | 2023-05-02 | 1.13 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.4% | -50.1% | 2009-03-20 | 1.03 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.5% | -41.7% | 2026-11-20 | 1.06 | 684 | 47% | +9.1% | -1.7% | 10% | 1% | 83 / 126 | 13.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.4% | -30.7% | 2023-05-02 | 1.17 | 672 | 46% | +12.9% | -2.3% | 13% | 2% | 102 / 152 | 15.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.3% | -35.1% | 2023-05-24 | 1.13 | 565 | 43% | +13.5% | -2.8% | 12% | 1% | 100 / 150 | 12.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +25.3% | -31.9% | 2023-05-02 | 1.16 | 631 | 45% | +15.2% | -2.5% | 13% | 1% | 112 / 161 | 15.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.7% | -30.3% | 2026-11-20 | 1.28 | 610 | 46% | +17.2% | -2.4% | 14% | 1% | 118 / 162 | 15.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +27.7% | -29.4% | 2023-02-22 | 1.25 | 567 | 46% | +16.5% | -2.5% | 13% | 1% | 116 / 162 | 13.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +28.7% | -31.9% | 2026-11-25 | 1.25 | 543 | 46% | +17.4% | -1.9% | 13% | 1% | 119 / 159 | 13.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.4% | -29.3% | 2011-10-03 | 1.39 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.4% | -29.5% | 2023-04-27 | 1.38 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.1% | -32.3% | 2023-05-02 | 1.08 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.5% | -33.3% | 2011-11-25 | 1.14 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.7% | -34.0% | 2023-05-02 | 1.08 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.6% | -28.2% | 2026-12-14 | 1.19 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.4% | -39.1% | 2023-05-02 | 1.31 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.7% | -35.9% | 2023-05-02 | 1.25 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.7% | -35.8% | 2023-05-02 | 1.25 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +27.5% | -31.9% | 2023-05-02 | 1.23 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +28.8% | -31.9% | 2023-05-02 | 1.26 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +31.2% | -31.9% | 2023-05-02 | 1.32 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.9% | -31.9% | 2023-05-02 | 1.29 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +32.4% | -31.9% | 2023-05-02 | 1.34 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.1% | -31.9% | 2023-05-02 | 1.33 | 739 | 46% | +16.5% | -2.0% | 13% | 1% | 110 / 154 | 17.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +29.3% | -31.9% | 2023-05-02 | 1.28 | 746 | 46% | +16.9% | -1.8% | 13% | 1% | 100 / 149 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +32.0% | -31.9% | 2023-05-02 | 1.34 | 746 | 46% | +16.9% | -1.8% | 13% | 1% | 100 / 149 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.9% | -31.9% | 2023-05-02 | 1.36 | 746 | 46% | +16.9% | -1.8% | 13% | 1% | 100 / 149 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +33.0% | -31.9% | 2023-05-02 | 1.36 | 746 | 46% | +16.9% | -1.8% | 13% | 1% | 100 / 149 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.7% | -33.3% | 2023-03-10 | 1.23 | 683 | 46% | +16.7% | -2.3% | 14% | 2% | 123 / 166 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.0% | -33.3% | 2023-03-10 | 1.33 | 683 | 46% | +16.7% | -2.3% | 14% | 2% | 123 / 166 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.4% | -31.9% | 2023-05-02 | 1.34 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.9% | -39.1% | 2023-05-02 | 1.21 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +34.3% | -39.1% | 2023-05-02 | 1.26 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.2% | -36.8% | 2023-02-22 | 1.19 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.9% | -39.1% | 2023-05-02 | 1.17 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.4% | -39.1% | 2023-05-02 | 1.22 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.5% | -31.8% | 2023-05-02 | 1.25 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +37.0% | -31.8% | 2023-05-02 | 1.35 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.5% | -31.8% | 2023-05-02 | 1.39 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.6% | -31.6% | 2026-11-20 | 1.34 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.0% | -31.8% | 2023-05-02 | 1.31 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.5% | -31.8% | 2023-05-02 | 1.36 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.6% | -31.9% | 2023-05-02 | 1.23 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.7% | -31.6% | 2026-11-20 | 1.29 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.7% | -31.6% | 2026-11-20 | 1.32 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.8% | -31.6% | 2026-11-20 | 1.33 | 659 | 46% | +16.9% | -2.2% | 14% | 2% | 118 / 163 | 16.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +37.0% | -29.3% | 2011-10-03 | 1.48 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.1% | -29.5% | 2023-10-26 | 1.50 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +41.1% | -31.6% | 2010-07-06 | 1.46 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +36.3% | -29.8% | 2011-10-03 | 1.46 | 889 | 48% | +20.3% | -0.9% | 15% | 1% | 123 / 166 | 22.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.4% | -31.3% | 2010-07-06 | 1.47 | 889 | 48% | +20.3% | -0.9% | 15% | 1% | 123 / 166 | 22.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.4% | -31.4% | 2026-11-20 | 1.45 | 860 | 48% | +20.5% | -0.7% | 15% | 1% | 130 / 173 | 22.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.5% | -31.6% | 2010-07-06 | 1.47 | 860 | 48% | +20.5% | -0.7% | 15% | 1% | 130 / 173 | 22.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +35.4% | -34.3% | 2026-11-20 | 1.42 | 901 | 47% | +20.0% | -1.7% | 15% | 1% | 125 / 169 | 22.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.4% | -34.3% | 2026-11-20 | 1.44 | 901 | 47% | +20.0% | -1.7% | 15% | 1% | 125 / 169 | 22.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.5% | -29.3% | 2011-10-03 | 1.39 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +34.4% | -29.0% | 2023-05-02 | 1.38 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.5% | -29.5% | 2023-10-26 | 1.43 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +36.8% | -30.5% | 2010-07-06 | 1.40 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +39.4% | -29.5% | 2023-10-26 | 1.46 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +38.6% | -31.6% | 2010-07-06 | 1.43 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.6% | -29.5% | 2023-10-26 | 1.48 | 908 | 48% | +17.9% | -1.2% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.7% | -31.6% | 2010-07-06 | 1.45 | 908 | 48% | +17.8% | -1.0% | 13% | 1% | 110 / 155 | 21.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.9% | -34.5% | 2026-11-20 | 1.28 | 768 | 46% | +17.1% | -2.1% | 14% | 2% | 125 / 167 | 19.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.8% | -32.3% | 2026-11-20 | 1.29 | 768 | 46% | +17.1% | -2.1% | 14% | 2% | 125 / 167 | 19.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -35.1% | 2011-10-03 | 1.26 | 772 | 45% | +14.6% | -2.5% | 12% | 1% | 112 / 154 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +27.5% | -43.6% | 2009-03-20 | 1.11 | 768 | 46% | +17.1% | -2.1% | 14% | 2% | 125 / 167 | 19.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.6% | -32.3% | 2026-11-20 | 1.41 | 768 | 46% | +17.1% | -2.1% | 14% | 2% | 125 / 167 | 19.1 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.4% | -38.6% | 2011-12-19 | 1.12 | 655 | 44% | +15.2% | -3.3% | 12% | 1% | 110 / 151 | 15.1 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.0% | -38.1% | 2011-12-19 | 1.11 | 655 | 44% | +15.2% | -3.3% | 12% | 1% | 110 / 151 | 15.1 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -39.6% | 2011-11-25 | 1.11 | 605 | 46% | +14.3% | -2.5% | 12% | 1% | 111 / 150 | 14.0 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +30.7% | -34.0% | 2023-05-02 | 1.29 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.1% | -32.9% | 2023-05-02 | 1.28 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.5% | -35.6% | 2023-05-02 | 1.28 | 690 | 47% | +17.6% | -1.0% | 14% | 1% | 122 / 170 | 17.5 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -32.4% | 2023-05-02 | 1.27 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.1% | -32.0% | 2023-05-02 | 1.18 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.5% | -37.4% | 2023-05-02 | 1.18 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.3% | -52.0% | 2008-10-27 | 1.06 | 669 | 48% | +19.9% | -0.9% | 15% | 2% | 151 / 188 | 18.6 | 34 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +24.2% | -39.3% | 2026-11-25 | 1.07 | 1302 | 34% | +6.8% | -3.4% | 6% | 0% | 45 / 87 | 16.7 | 32 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -37.5% | 2026-11-25 | 1.06 | 1302 | 34% | +6.8% | -3.4% | 6% | 0% | 45 / 87 | 16.7 | 32 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -36.1% | 2026-11-25 | 1.09 | 1130 | 36% | +7.3% | -3.1% | 7% | 0% | 62 / 95 | 15.9 | 32 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -35.1% | 2023-02-23 | 1.15 | 761 | 42% | +11.6% | -3.7% | 12% | 1% | 91 / 133 | 15.3 | 32 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -34.6% | 2023-05-02 | 1.16 | 761 | 42% | +11.6% | -3.7% | 12% | 1% | 91 / 133 | 15.3 | 32 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -34.7% | 2023-02-24 | 1.09 | 674 | 41% | +10.3% | -4.2% | 11% | 0% | 92 / 132 | 13.5 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -30.0% | 2026-11-20 | 1.18 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -29.3% | 2026-11-20 | 1.19 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -30.2% | 2023-02-22 | 1.13 | 609 | 48% | +15.7% | -1.3% | 13% | 2% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -32.9% | 2026-11-25 | 1.07 | 571 | 44% | +11.8% | -2.9% | 12% | 0% | 106 / 152 | 13.1 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.1% | -28.4% | 2023-02-21 | 1.16 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.4% | -32.8% | 2019-03-06 | 1.04 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.3% | -36.9% | 2023-02-21 | 1.05 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -48.8% | 2009-07-08 | 0.96 | 609 | 48% | +15.5% | -1.7% | 14% | 1% | 119 / 165 | 15.2 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.2% | -26.9% | 2011-11-25 | 1.34 | 849 | 49% | +17.0% | -0.7% | 13% | 1% | 110 / 155 | 19.8 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.0% | -26.9% | 2023-02-24 | 1.28 | 849 | 48% | +16.7% | -0.9% | 13% | 1% | 110 / 155 | 19.8 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -29.0% | 2010-07-02 | 1.43 | 849 | 49% | +17.0% | -0.7% | 13% | 1% | 110 / 155 | 19.8 | 32 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.7% | -30.0% | 2010-07-02 | 1.35 | 849 | 48% | +16.7% | -0.9% | 13% | 1% | 110 / 155 | 19.8 | 32 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.8% | -31.7% | 2026-11-20 | 1.18 | 714 | 46% | +14.9% | -2.7% | 13% | 1% | 120 / 167 | 17.7 | 32 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -29.0% | 2026-11-20 | 1.19 | 714 | 46% | +14.9% | -2.7% | 13% | 1% | 120 / 167 | 17.7 | 32 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -31.0% | 2026-12-16 | 1.15 | 726 | 44% | +12.3% | -3.4% | 12% | 0% | 105 / 151 | 16.3 | 32 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -36.2% | 2011-12-19 | 1.06 | 594 | 45% | +12.4% | -2.4% | 11% | 1% | 112 / 150 | 13.4 | 32 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.8% | -35.9% | 2011-12-19 | 1.06 | 594 | 45% | +12.4% | -2.4% | 11% | 1% | 112 / 150 | 13.4 | 32 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -39.0% | 2011-11-25 | 1.04 | 544 | 46% | +12.1% | -2.4% | 11% | 1% | 112 / 149 | 12.3 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +27.3% | -30.3% | 2026-11-20 | 1.16 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.0% | -28.0% | 2026-11-20 | 1.15 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -28.2% | 2023-02-24 | 1.19 | 653 | 45% | +15.1% | -2.1% | 13% | 1% | 122 / 168 | 16.4 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.0% | -27.3% | 2018-12-24 | 1.14 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -31.9% | 2019-03-06 | 1.03 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.2% | -35.6% | 2023-02-22 | 1.01 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +22.5% | -52.4% | 2008-10-27 | 0.90 | 640 | 45% | +17.4% | -2.3% | 14% | 2% | 124 / 185 | 17.6 | 32 |
| G14.Q75.G67 | daily | Caution/Exit | drift | storm | +24.8% | -42.4% | 2026-11-20 | 1.11 | 1356 | 35% | +8.1% | -3.2% | 7% | 0% | 44 / 86 | 17.3 | 32 |
| G14.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -40.7% | 2026-11-20 | 1.09 | 1356 | 35% | +8.1% | -3.2% | 7% | 0% | 44 / 86 | 17.3 | 32 |
| G14.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -38.1% | 2026-11-20 | 1.11 | 1179 | 36% | +8.7% | -2.8% | 7% | 0% | 58 / 93 | 16.5 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.2% | -40.0% | 2023-05-02 | 1.21 | 773 | 42% | +13.3% | -4.1% | 12% | 1% | 92 / 130 | 15.2 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -39.5% | 2023-05-02 | 1.22 | 773 | 42% | +13.3% | -4.1% | 12% | 1% | 92 / 130 | 15.2 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -37.8% | 2023-05-02 | 1.10 | 691 | 41% | +10.6% | -4.2% | 11% | 0% | 93 / 128 | 13.4 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.9% | -34.7% | 2026-11-20 | 1.19 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -32.5% | 2026-11-20 | 1.20 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.2% | -33.9% | 2023-05-02 | 1.19 | 621 | 47% | +16.7% | -1.5% | 13% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -46.5% | 2026-11-20 | 1.03 | 579 | 45% | +12.7% | -2.5% | 12% | 1% | 110 / 149 | 13.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -32.1% | 2023-05-02 | 1.19 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.3% | -32.2% | 2019-03-06 | 1.10 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.4% | -37.3% | 2023-05-02 | 1.11 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.0% | -46.4% | 2009-03-20 | 1.02 | 621 | 46% | +16.4% | -2.3% | 14% | 2% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -30.6% | 2026-11-20 | 1.36 | 865 | 48% | +17.7% | -1.3% | 13% | 1% | 110 / 153 | 20.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.9% | -30.0% | 2026-11-20 | 1.35 | 865 | 48% | +17.6% | -0.9% | 13% | 1% | 110 / 153 | 20.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -35.4% | 2010-07-06 | 1.43 | 865 | 48% | +17.7% | -1.3% | 13% | 1% | 110 / 153 | 20.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.4% | -37.0% | 2010-07-06 | 1.40 | 865 | 48% | +17.6% | -0.9% | 13% | 1% | 110 / 153 | 20.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.8% | -36.6% | 2026-11-20 | 1.27 | 731 | 46% | +17.2% | -2.6% | 14% | 2% | 123 / 165 | 18.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.5% | -34.6% | 2026-11-20 | 1.27 | 731 | 46% | +17.2% | -2.6% | 14% | 2% | 123 / 165 | 18.0 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -38.1% | 2026-11-20 | 1.22 | 735 | 45% | +14.5% | -2.6% | 12% | 1% | 111 / 151 | 16.6 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -38.0% | 2011-12-19 | 1.10 | 629 | 43% | +15.1% | -3.8% | 12% | 1% | 110 / 149 | 14.3 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.5% | -37.6% | 2011-12-19 | 1.08 | 629 | 43% | +15.1% | -3.8% | 12% | 1% | 110 / 149 | 14.3 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -39.2% | 2011-11-25 | 1.08 | 582 | 46% | +13.8% | -2.6% | 12% | 1% | 111 / 147 | 13.2 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | drift | storm | +30.9% | -36.3% | 2026-11-20 | 1.28 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -34.8% | 2026-11-20 | 1.27 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -37.9% | 2023-05-02 | 1.25 | 652 | 47% | +17.8% | -1.1% | 14% | 1% | 122 / 168 | 16.4 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.4% | -34.3% | 2023-05-02 | 1.26 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.3% | -34.1% | 2023-05-02 | 1.17 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.8% | -39.0% | 2023-05-02 | 1.17 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.8% | -50.8% | 2008-10-27 | 1.07 | 635 | 48% | +20.2% | -1.1% | 15% | 2% | 151 / 186 | 17.5 | 32 |
| G14.U100.G67 | daily | Caution/Exit | drift | storm | +23.9% | -41.5% | 2026-11-20 | 1.05 | 1235 | 33% | +6.6% | -3.4% | 6% | 0% | 44 / 85 | 15.6 | 30 |
| G14.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.0% | -39.7% | 2026-11-20 | 1.04 | 1235 | 33% | +6.6% | -3.4% | 6% | 0% | 44 / 85 | 15.6 | 30 |
| G14.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -39.0% | 2026-11-20 | 1.07 | 1066 | 35% | +7.3% | -3.2% | 7% | 0% | 60 / 93 | 14.8 | 30 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -35.1% | 2023-02-23 | 1.14 | 712 | 42% | +11.1% | -3.5% | 11% | 1% | 92 / 132 | 14.2 | 30 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -34.4% | 2023-02-23 | 1.16 | 712 | 42% | +11.1% | -3.5% | 11% | 1% | 92 / 132 | 14.2 | 30 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -39.1% | 2026-11-20 | 1.05 | 628 | 40% | +9.4% | -4.2% | 10% | 0% | 92 / 130 | 12.5 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -30.4% | 2026-11-20 | 1.18 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -28.3% | 2023-02-21 | 1.20 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.3% | -30.3% | 2023-02-22 | 1.13 | 571 | 48% | +15.2% | -1.2% | 13% | 2% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -42.9% | 2026-11-20 | 1.05 | 534 | 44% | +11.1% | -3.1% | 11% | 0% | 106 / 150 | 12.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -28.3% | 2023-02-21 | 1.17 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -32.9% | 2019-03-06 | 1.06 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -38.3% | 2023-02-21 | 1.05 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.7% | -48.8% | 2009-07-08 | 0.96 | 571 | 48% | +15.1% | -1.7% | 13% | 1% | 119 / 164 | 14.2 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.1% | -26.2% | 2011-11-25 | 1.33 | 815 | 49% | +16.8% | -0.7% | 13% | 1% | 110 / 154 | 19.0 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.7% | -26.9% | 2023-02-24 | 1.27 | 815 | 48% | +16.4% | -0.7% | 13% | 1% | 110 / 154 | 19.0 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.5% | -28.9% | 2010-07-02 | 1.43 | 815 | 49% | +16.8% | -0.7% | 13% | 1% | 110 / 154 | 19.0 | 30 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.6% | -30.2% | 2010-07-02 | 1.34 | 815 | 48% | +16.4% | -0.7% | 13% | 1% | 110 / 154 | 19.0 | 30 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.3% | -33.6% | 2026-11-20 | 1.19 | 675 | 46% | +14.8% | -2.6% | 12% | 2% | 119 / 165 | 16.7 | 30 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.4% | -31.1% | 2026-11-20 | 1.20 | 675 | 46% | +14.8% | -2.6% | 12% | 2% | 119 / 165 | 16.7 | 30 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -35.1% | 2026-11-20 | 1.13 | 683 | 43% | +12.1% | -3.5% | 11% | 1% | 104 / 150 | 15.3 | 30 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -35.2% | 2026-11-20 | 1.04 | 561 | 46% | +12.1% | -2.3% | 11% | 1% | 112 / 149 | 12.6 | 30 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.6% | -33.3% | 2011-12-19 | 1.04 | 561 | 46% | +12.1% | -2.3% | 11% | 1% | 112 / 149 | 12.6 | 30 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.8% | 2011-11-25 | 0.98 | 512 | 47% | +11.7% | -2.3% | 10% | 1% | 112 / 149 | 11.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | drift | storm | +27.6% | -33.7% | 2026-11-20 | 1.17 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.2% | -31.9% | 2026-11-20 | 1.15 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -30.4% | 2026-11-20 | 1.15 | 617 | 45% | +14.4% | -2.1% | 12% | 1% | 121 / 164 | 15.3 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.2% | -28.9% | 2026-11-20 | 1.14 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -32.3% | 2019-03-06 | 1.04 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.5% | -34.9% | 2023-02-22 | 1.02 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | none | +22.6% | -52.4% | 2008-10-27 | 0.92 | 603 | 46% | +16.9% | -2.3% | 13% | 2% | 124 / 182 | 16.6 | 30 |
| G13.Q75.G67 | daily | Caution/Exit | drift | storm | +24.7% | -43.3% | 2026-11-20 | 1.10 | 1291 | 35% | +8.1% | -3.2% | 7% | 0% | 44 / 86 | 16.5 | 30 |
| G13.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.4% | -41.7% | 2026-11-20 | 1.08 | 1291 | 35% | +8.1% | -3.2% | 7% | 0% | 44 / 86 | 16.5 | 30 |
| G13.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -38.9% | 2026-11-20 | 1.13 | 1118 | 37% | +8.8% | -2.8% | 8% | 0% | 59 / 94 | 15.8 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.2% | -36.0% | 2023-05-02 | 1.20 | 737 | 41% | +13.2% | -4.2% | 12% | 1% | 91 / 130 | 14.5 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -35.5% | 2023-05-02 | 1.20 | 737 | 41% | +13.2% | -4.2% | 12% | 1% | 91 / 130 | 14.5 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -35.3% | 2026-11-20 | 1.10 | 657 | 41% | +10.8% | -4.2% | 11% | 0% | 93 / 129 | 12.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.8% | -33.3% | 2026-11-20 | 1.18 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -31.0% | 2026-11-20 | 1.20 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.0% | -31.6% | 2023-02-22 | 1.19 | 595 | 46% | +16.5% | -1.7% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -42.7% | 2026-11-20 | 1.06 | 553 | 44% | +13.1% | -2.6% | 12% | 1% | 112 / 151 | 12.6 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -29.5% | 2023-02-21 | 1.19 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.5% | 2019-03-06 | 1.10 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.5% | -35.1% | 2023-02-21 | 1.11 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.1% | -46.4% | 2009-03-20 | 1.02 | 595 | 46% | +16.2% | -2.5% | 13% | 2% | 118 / 160 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.5% | -28.2% | 2011-10-03 | 1.35 | 838 | 48% | +17.7% | -1.2% | 13% | 1% | 110 / 153 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.5% | -27.9% | 2026-11-20 | 1.34 | 838 | 48% | +17.5% | -0.9% | 13% | 1% | 110 / 153 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.1% | -32.0% | 2010-07-06 | 1.41 | 838 | 48% | +17.7% | -1.2% | 13% | 1% | 110 / 153 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.4% | -34.5% | 2010-07-06 | 1.38 | 838 | 48% | +17.5% | -0.9% | 13% | 1% | 110 / 153 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.5% | -36.2% | 2026-11-20 | 1.25 | 702 | 45% | +17.0% | -2.7% | 14% | 2% | 124 / 166 | 17.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -34.1% | 2026-11-20 | 1.25 | 702 | 45% | +17.0% | -2.7% | 14% | 2% | 124 / 166 | 17.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -37.3% | 2026-11-20 | 1.20 | 704 | 44% | +14.2% | -2.7% | 12% | 1% | 112 / 152 | 16.0 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.2% | -37.1% | 2011-11-25 | 1.12 | 592 | 44% | +15.3% | -3.8% | 12% | 1% | 111 / 149 | 13.5 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -36.8% | 2011-11-25 | 1.11 | 592 | 44% | +15.3% | -3.8% | 12% | 1% | 111 / 149 | 13.5 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -39.2% | 2011-11-25 | 1.10 | 547 | 46% | +14.4% | -2.5% | 12% | 1% | 112 / 148 | 12.5 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | drift | storm | +30.3% | -36.3% | 2026-11-20 | 1.25 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -34.8% | 2026-11-20 | 1.24 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -39.2% | 2023-05-04 | 1.20 | 623 | 46% | +17.1% | -1.8% | 13% | 1% | 122 / 167 | 15.6 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -34.3% | 2023-05-02 | 1.23 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -34.1% | 2023-05-02 | 1.14 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -38.5% | 2023-05-02 | 1.15 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.4% | -50.8% | 2008-10-27 | 1.06 | 609 | 47% | +20.0% | -1.6% | 15% | 2% | 151 / 185 | 16.7 | 30 |
| G13.U100.G67 | daily | Caution/Exit | drift | storm | +24.0% | -42.1% | 2026-11-20 | 1.04 | 1159 | 34% | +6.8% | -3.4% | 6% | 0% | 43 / 86 | 14.7 | 28 |
| G13.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -40.3% | 2026-11-20 | 1.04 | 1159 | 34% | +6.8% | -3.4% | 6% | 0% | 43 / 86 | 14.7 | 28 |
| G13.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -41.1% | 2026-11-20 | 1.05 | 992 | 36% | +7.5% | -3.1% | 7% | 0% | 61 / 94 | 13.9 | 28 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -35.3% | 2023-02-23 | 1.14 | 651 | 42% | +11.0% | -3.4% | 12% | 1% | 95 / 133 | 13.0 | 28 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -34.4% | 2023-02-23 | 1.16 | 651 | 42% | +11.0% | -3.4% | 12% | 1% | 95 / 133 | 13.0 | 28 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -38.0% | 2026-11-20 | 1.04 | 571 | 41% | +9.3% | -4.2% | 11% | 0% | 94 / 132 | 11.5 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -31.7% | 2026-11-20 | 1.18 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -29.8% | 2026-03-30 | 1.20 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.8% | -30.3% | 2026-03-30 | 1.13 | 528 | 48% | +15.2% | -1.1% | 13% | 2% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -41.1% | 2026-11-20 | 1.04 | 491 | 44% | +10.9% | -2.7% | 11% | 0% | 109 / 151 | 11.3 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.9% | -27.9% | 2023-02-21 | 1.17 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.2% | -32.8% | 2019-03-06 | 1.06 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.9% | -37.9% | 2023-02-21 | 1.06 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -48.5% | 2009-07-07 | 0.97 | 528 | 48% | +15.1% | -1.4% | 13% | 1% | 122 / 164 | 13.1 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.2% | -26.4% | 2011-11-25 | 1.33 | 767 | 49% | +16.9% | -0.4% | 13% | 1% | 112 / 155 | 17.9 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.9% | -26.5% | 2023-02-24 | 1.27 | 767 | 49% | +16.5% | -0.5% | 13% | 1% | 112 / 155 | 17.9 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -29.4% | 2010-07-02 | 1.40 | 767 | 49% | +16.9% | -0.4% | 13% | 1% | 112 / 155 | 17.9 | 28 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.0% | -30.7% | 2010-07-02 | 1.32 | 767 | 49% | +16.5% | -0.5% | 13% | 1% | 112 / 155 | 17.9 | 28 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.7% | -32.0% | 2026-11-20 | 1.19 | 629 | 46% | +15.0% | -2.7% | 13% | 2% | 122 / 165 | 15.5 | 28 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.7% | -29.5% | 2026-11-20 | 1.19 | 629 | 46% | +15.0% | -2.7% | 13% | 2% | 122 / 165 | 15.5 | 28 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -33.6% | 2026-11-20 | 1.14 | 634 | 44% | +12.3% | -3.3% | 12% | 1% | 106 / 150 | 14.2 | 28 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.2% | -35.9% | 2026-11-20 | 1.00 | 525 | 44% | +11.7% | -2.9% | 10% | 1% | 110 / 147 | 11.7 | 28 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -33.3% | 2011-12-19 | 1.01 | 525 | 44% | +11.7% | -2.9% | 10% | 1% | 110 / 147 | 11.7 | 28 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -35.8% | 2011-11-25 | 0.95 | 477 | 45% | +11.2% | -2.7% | 10% | 1% | 111 / 147 | 10.7 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -32.4% | 2026-11-20 | 1.18 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -30.6% | 2026-11-20 | 1.16 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G13.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -30.6% | 2023-02-24 | 1.16 | 574 | 45% | +14.7% | -2.3% | 12% | 1% | 122 / 164 | 14.2 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.3% | 2018-12-24 | 1.15 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.6% | -33.4% | 2019-03-06 | 1.05 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.0% | -36.7% | 2023-02-22 | 1.03 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.2% | -52.4% | 2008-10-27 | 0.93 | 562 | 45% | +17.1% | -2.5% | 13% | 2% | 124 / 182 | 15.4 | 28 |
| G12.Q75.G67 | daily | Caution/Exit | drift | storm | +25.2% | -43.3% | 2026-11-20 | 1.11 | 1227 | 34% | +8.2% | -3.4% | 7% | 0% | 44 / 86 | 15.8 | 28 |
| G12.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.7% | -41.6% | 2026-11-20 | 1.09 | 1227 | 34% | +8.2% | -3.4% | 7% | 0% | 44 / 86 | 15.8 | 28 |
| G12.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -38.8% | 2026-11-20 | 1.13 | 1059 | 37% | +9.0% | -2.8% | 7% | 0% | 59 / 94 | 15.0 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.5% | -39.0% | 2023-05-02 | 1.23 | 693 | 41% | +13.2% | -4.2% | 13% | 1% | 90 / 130 | 13.6 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -38.5% | 2023-05-02 | 1.22 | 693 | 41% | +13.2% | -4.2% | 13% | 1% | 90 / 130 | 13.6 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -35.8% | 2023-05-02 | 1.12 | 615 | 41% | +11.1% | -4.2% | 11% | 0% | 92 / 129 | 12.0 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -34.7% | 2026-11-20 | 1.18 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -32.5% | 2026-11-20 | 1.18 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -33.2% | 2023-05-02 | 1.18 | 562 | 45% | +16.2% | -2.3% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -41.7% | 2026-11-20 | 1.03 | 520 | 43% | +12.9% | -2.7% | 12% | 1% | 109 / 149 | 11.7 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -31.7% | 2023-05-02 | 1.17 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.4% | 2019-03-06 | 1.08 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.9% | -40.8% | 2023-05-02 | 1.07 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -50.1% | 2009-03-20 | 0.98 | 562 | 45% | +15.9% | -2.5% | 13% | 2% | 115 / 158 | 13.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.6% | -29.3% | 2026-11-20 | 1.34 | 805 | 47% | +17.4% | -1.3% | 13% | 1% | 108 / 151 | 18.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.8% | -30.1% | 2023-04-27 | 1.34 | 805 | 47% | +17.2% | -1.1% | 13% | 1% | 108 / 151 | 18.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -33.3% | 2010-07-06 | 1.38 | 805 | 47% | +17.4% | -1.3% | 13% | 1% | 108 / 151 | 18.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.5% | -35.3% | 2010-07-06 | 1.37 | 805 | 47% | +17.2% | -1.1% | 13% | 1% | 108 / 151 | 18.4 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.7% | -36.4% | 2026-11-20 | 1.25 | 673 | 44% | +16.4% | -2.9% | 14% | 2% | 119 / 162 | 16.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.4% | -34.4% | 2026-11-20 | 1.25 | 673 | 44% | +16.4% | -2.9% | 14% | 2% | 119 / 162 | 16.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -37.2% | 2026-11-20 | 1.19 | 673 | 43% | +13.8% | -2.9% | 11% | 1% | 105 / 149 | 15.0 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.4% | -37.2% | 2011-11-25 | 1.12 | 569 | 44% | +15.6% | -3.7% | 13% | 1% | 111 / 150 | 13.1 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.0% | -36.6% | 2011-11-25 | 1.11 | 569 | 44% | +15.6% | -3.7% | 13% | 1% | 111 / 150 | 13.1 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -38.7% | 2011-11-25 | 1.12 | 523 | 46% | +15.1% | -2.6% | 12% | 1% | 112 / 150 | 12.2 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | drift | storm | +30.2% | -37.3% | 2026-11-20 | 1.25 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.5% | -36.1% | 2026-11-20 | 1.23 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -35.6% | 2026-11-20 | 1.19 | 592 | 45% | +16.9% | -2.2% | 13% | 1% | 122 / 165 | 14.6 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.6% | -33.2% | 2026-11-20 | 1.22 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.5% | 2026-11-05 | 1.12 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.9% | -35.9% | 2022-06-14 | 1.13 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.9% | -52.0% | 2008-10-27 | 1.04 | 583 | 46% | +19.3% | -2.1% | 14% | 2% | 149 / 182 | 15.8 | 28 |
| G12.U100.G67 | daily | Caution/Exit | drift | storm | +26.4% | -42.3% | 2026-11-20 | 1.12 | 1087 | 34% | +7.0% | -3.4% | 6% | 0% | 43 / 86 | 13.8 | 25 |
| G12.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.8% | -40.7% | 2026-11-20 | 1.12 | 1087 | 34% | +7.0% | -3.4% | 6% | 0% | 43 / 86 | 13.8 | 25 |
| G12.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -41.0% | 2026-11-20 | 1.14 | 933 | 36% | +7.7% | -2.9% | 7% | 0% | 62 / 94 | 13.1 | 25 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.0% | -35.2% | 2023-02-23 | 1.13 | 621 | 42% | +10.9% | -3.7% | 12% | 1% | 92 / 132 | 12.4 | 25 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -34.4% | 2023-02-23 | 1.16 | 621 | 42% | +10.9% | -3.7% | 12% | 1% | 92 / 132 | 12.4 | 25 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -36.7% | 2026-11-20 | 1.05 | 546 | 41% | +9.5% | -4.2% | 11% | 0% | 94 / 132 | 11.0 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -32.2% | 2026-11-20 | 1.16 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -29.7% | 2026-11-20 | 1.18 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -30.2% | 2026-03-30 | 1.12 | 508 | 48% | +15.0% | -1.3% | 12% | 2% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -39.9% | 2026-11-20 | 1.03 | 468 | 44% | +11.0% | -2.9% | 12% | 0% | 108 / 151 | 10.7 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -27.9% | 2023-02-21 | 1.15 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.7% | -32.8% | 2019-03-06 | 1.03 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.5% | -37.9% | 2023-02-21 | 1.04 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -48.5% | 2009-07-07 | 0.96 | 508 | 48% | +14.8% | -1.7% | 13% | 1% | 119 / 162 | 12.5 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -26.2% | 2011-11-25 | 1.31 | 748 | 49% | +16.7% | -0.6% | 13% | 1% | 108 / 153 | 17.3 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -26.5% | 2023-02-24 | 1.25 | 748 | 49% | +16.3% | -0.6% | 12% | 1% | 108 / 153 | 17.3 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.7% | -28.5% | 2010-07-02 | 1.38 | 748 | 49% | +16.7% | -0.6% | 13% | 1% | 108 / 153 | 17.3 | 25 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.2% | -30.3% | 2010-07-02 | 1.30 | 748 | 49% | +16.3% | -0.6% | 12% | 1% | 108 / 153 | 17.3 | 25 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.8% | -31.9% | 2026-11-20 | 1.19 | 596 | 46% | +15.0% | -2.6% | 13% | 2% | 122 / 165 | 14.7 | 25 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -29.5% | 2026-11-20 | 1.20 | 596 | 46% | +15.0% | -2.6% | 13% | 2% | 122 / 165 | 14.7 | 25 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -33.5% | 2026-11-20 | 1.12 | 602 | 43% | +12.0% | -3.3% | 11% | 1% | 105 / 149 | 13.4 | 25 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.4% | -35.8% | 2026-11-20 | 1.04 | 491 | 45% | +12.3% | -2.4% | 11% | 1% | 112 / 149 | 11.1 | 25 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.0% | -32.8% | 2026-11-20 | 1.05 | 491 | 45% | +12.3% | -2.4% | 11% | 1% | 112 / 149 | 11.1 | 25 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -35.8% | 2011-11-25 | 1.01 | 447 | 46% | +12.1% | -2.3% | 11% | 1% | 112 / 149 | 10.3 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | drift | storm | +28.5% | -32.9% | 2026-11-20 | 1.17 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -31.1% | 2026-11-20 | 1.15 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G12.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -30.9% | 2023-02-24 | 1.11 | 537 | 43% | +13.7% | -2.4% | 12% | 1% | 121 / 161 | 13.0 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.6% | -28.3% | 2026-11-20 | 1.13 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -33.5% | 2019-03-06 | 1.02 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.7% | -37.4% | 2023-02-21 | 1.01 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.3% | -52.5% | 2008-10-27 | 0.92 | 527 | 44% | +16.6% | -2.6% | 13% | 2% | 123 / 179 | 14.2 | 25 |
| G11.Q75.G67 | daily | Caution/Exit | drift | storm | +26.5% | -44.2% | 2026-11-20 | 1.14 | 1141 | 35% | +8.7% | -3.3% | 7% | 0% | 47 / 87 | 15.0 | 26 |
| G11.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.9% | -42.8% | 2026-11-20 | 1.12 | 1141 | 35% | +8.7% | -3.3% | 7% | 0% | 47 / 87 | 15.0 | 26 |
| G11.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -40.3% | 2026-11-20 | 1.14 | 991 | 38% | +9.5% | -2.8% | 8% | 0% | 62 / 96 | 14.2 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.2% | -42.8% | 2023-05-02 | 1.22 | 636 | 41% | +13.4% | -4.2% | 13% | 1% | 90 / 129 | 12.4 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -41.9% | 2023-05-02 | 1.23 | 636 | 41% | +13.4% | -4.2% | 13% | 1% | 90 / 129 | 12.4 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -39.9% | 2023-05-02 | 1.12 | 563 | 42% | +11.0% | -4.2% | 11% | 0% | 93 / 128 | 11.0 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -36.3% | 2023-05-02 | 1.17 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -35.4% | 2023-05-02 | 1.18 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.0% | -35.9% | 2023-05-02 | 1.18 | 522 | 45% | +16.1% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -40.5% | 2023-05-03 | 1.02 | 487 | 44% | +12.3% | -2.7% | 12% | 1% | 112 / 148 | 10.9 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.7% | -34.6% | 2023-05-02 | 1.16 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -33.9% | 2023-05-02 | 1.07 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.8% | -38.8% | 2023-05-02 | 1.09 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.5% | -46.4% | 2009-03-20 | 1.01 | 522 | 45% | +15.7% | -2.6% | 13% | 2% | 118 / 157 | 12.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.3% | -30.3% | 2023-05-02 | 1.35 | 762 | 47% | +17.4% | -1.5% | 13% | 1% | 109 / 151 | 17.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.5% | -31.6% | 2023-04-27 | 1.35 | 762 | 47% | +17.2% | -1.2% | 13% | 1% | 109 / 151 | 17.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.7% | -31.4% | 2023-05-02 | 1.40 | 762 | 47% | +17.4% | -1.5% | 13% | 1% | 109 / 151 | 17.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.3% | -33.0% | 2023-05-02 | 1.38 | 762 | 47% | +17.2% | -1.2% | 13% | 1% | 109 / 151 | 17.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.0% | -38.2% | 2026-11-20 | 1.25 | 632 | 44% | +16.8% | -2.7% | 14% | 2% | 122 / 164 | 15.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -36.3% | 2026-11-20 | 1.25 | 632 | 44% | +16.8% | -2.7% | 14% | 2% | 122 / 164 | 15.4 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -38.0% | 2026-11-20 | 1.18 | 638 | 44% | +14.1% | -2.6% | 11% | 1% | 112 / 151 | 14.4 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.5% | -35.7% | 2023-05-02 | 1.14 | 524 | 44% | +16.1% | -3.8% | 13% | 1% | 110 / 151 | 12.2 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.2% | -35.2% | 2023-05-02 | 1.13 | 524 | 44% | +16.1% | -3.8% | 13% | 1% | 110 / 151 | 12.2 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -34.1% | 2023-05-02 | 1.14 | 485 | 48% | +15.3% | -1.8% | 12% | 1% | 112 / 150 | 11.2 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.3% | -37.1% | 2026-11-20 | 1.27 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.6% | -36.1% | 2026-11-20 | 1.26 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -35.7% | 2026-11-20 | 1.22 | 564 | 46% | +17.2% | -2.3% | 13% | 1% | 122 / 166 | 14.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.4% | -33.5% | 2026-11-20 | 1.24 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.0% | -33.3% | 2026-11-05 | 1.14 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.8% | -36.4% | 2022-06-14 | 1.16 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +28.2% | -50.8% | 2008-10-27 | 1.07 | 554 | 46% | +19.3% | -2.3% | 14% | 2% | 136 / 182 | 15.0 | 26 |
| G11.U100.G67 | daily | Caution/Exit | drift | storm | +25.6% | -45.1% | 2026-11-25 | 1.08 | 1032 | 34% | +6.8% | -3.4% | 6% | 0% | 42 / 84 | 12.9 | 23 |
| G11.U100.G67 | daily | Caution/Exit | monthly EW | storm | +24.9% | -43.3% | 2026-11-25 | 1.08 | 1032 | 34% | +6.8% | -3.4% | 6% | 0% | 42 / 84 | 12.9 | 23 |
| G11.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -49.8% | 2026-11-20 | 1.05 | 881 | 36% | +7.7% | -3.1% | 7% | 0% | 60 / 93 | 12.3 | 23 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.2% | -35.2% | 2026-11-20 | 1.13 | 582 | 42% | +10.5% | -3.9% | 12% | 1% | 92 / 130 | 11.4 | 23 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -34.1% | 2023-02-23 | 1.15 | 582 | 42% | +10.5% | -3.9% | 12% | 1% | 92 / 130 | 11.4 | 23 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -36.1% | 2026-12-21 | 1.03 | 505 | 41% | +9.3% | -4.3% | 10% | 0% | 93 / 130 | 10.1 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.9% | -35.4% | 2026-11-20 | 1.13 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -32.8% | 2026-11-20 | 1.15 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -32.6% | 2026-11-20 | 1.10 | 476 | 48% | +14.6% | -1.2% | 12% | 2% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -38.8% | 2026-12-21 | 1.00 | 436 | 44% | +10.9% | -3.2% | 11% | 0% | 110 / 150 | 9.9 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -30.3% | 2026-11-05 | 1.13 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.6% | -32.3% | 2019-03-06 | 1.02 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.5% | -35.6% | 2023-02-21 | 1.02 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.8% | -48.5% | 2009-07-07 | 0.94 | 476 | 48% | +14.4% | -1.6% | 13% | 1% | 122 / 161 | 11.6 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.4% | -28.2% | 2026-11-20 | 1.28 | 714 | 49% | +16.6% | -0.4% | 12% | 1% | 110 / 152 | 16.4 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.5% | -27.7% | 2026-11-20 | 1.24 | 714 | 49% | +16.2% | -0.4% | 13% | 1% | 110 / 152 | 16.4 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -30.0% | 2010-07-02 | 1.35 | 714 | 49% | +16.6% | -0.4% | 12% | 1% | 110 / 152 | 16.4 | 23 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.1% | -31.0% | 2010-07-02 | 1.28 | 714 | 49% | +16.2% | -0.4% | 13% | 1% | 110 / 152 | 16.4 | 23 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -32.7% | 2026-11-20 | 1.17 | 563 | 46% | +14.9% | -2.7% | 13% | 2% | 119 / 163 | 13.7 | 23 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -29.7% | 2026-11-20 | 1.17 | 563 | 46% | +14.9% | -2.7% | 13% | 2% | 119 / 163 | 13.7 | 23 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -33.3% | 2026-12-31 | 1.10 | 568 | 43% | +12.0% | -3.6% | 11% | 1% | 105 / 148 | 12.6 | 23 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -37.1% | 2026-11-20 | 1.04 | 459 | 45% | +12.3% | -2.4% | 11% | 1% | 110 / 147 | 10.3 | 23 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -34.1% | 2026-11-20 | 1.06 | 459 | 45% | +12.3% | -2.4% | 11% | 1% | 110 / 147 | 10.3 | 23 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -35.0% | 2026-12-21 | 1.05 | 415 | 47% | +12.6% | -2.3% | 11% | 1% | 112 / 148 | 9.5 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | drift | storm | +29.9% | -32.1% | 2026-11-20 | 1.20 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -30.4% | 2026-11-20 | 1.19 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| G11.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -30.5% | 2023-02-24 | 1.16 | 509 | 44% | +14.4% | -2.3% | 12% | 1% | 120 / 161 | 12.3 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.0% | -27.7% | 2026-11-20 | 1.17 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.2% | -33.6% | 2019-03-06 | 1.05 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.0% | -36.7% | 2023-02-21 | 1.05 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | none | +24.7% | -52.5% | 2008-10-27 | 0.96 | 502 | 44% | +17.1% | -2.7% | 13% | 2% | 123 / 178 | 13.4 | 23 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +45.1% | +41.5% | +43.1% | +44.6% | +38.2% | +36.9% | +36.1% | +32.2% | +40.9% | +36.9% | +23.5% |
| 2010 | +42.3% | +48.1% | +25.6% | +53.5% | +29.8% | +41.0% | +31.2% | +44.5% | +35.5% | +44.5% | +12.8% |
| 2011 | -7.6% | -1.2% | -4.9% | +0.7% | -7.1% | +0.3% | -8.7% | -2.5% | -10.2% | +1.2% | -0.0% |
| 2012 | +31.0% | +11.5% | +33.9% | +12.1% | +28.3% | +13.6% | +32.0% | +13.4% | +32.0% | +17.8% | +13.4% |
| 2013 | +70.4% | +54.7% | +71.2% | +54.6% | +68.3% | +52.2% | +68.6% | +52.1% | +64.8% | +52.1% | +29.6% |
| 2014 | +20.8% | +19.3% | +21.9% | +22.0% | +21.4% | +22.0% | +24.3% | +21.8% | +27.0% | +24.8% | +11.4% |
| 2015 | +17.4% | +22.0% | +18.7% | +23.2% | +17.2% | +23.2% | +17.4% | +19.7% | +15.4% | +20.2% | -0.7% |
| 2016 | +8.7% | +12.0% | +5.3% | +11.7% | +3.5% | +12.0% | +4.5% | +12.4% | +1.6% | +3.1% | +9.5% |
| 2017 | +93.8% | +68.0% | +95.3% | +67.3% | +99.7% | +69.7% | +103.0% | +71.1% | +99.2% | +71.0% | +19.4% |
| 2018 | +11.1% | +18.3% | +12.7% | +20.0% | +12.0% | +21.5% | +10.2% | +22.2% | +10.2% | +19.0% | -6.2% |
| 2019 | +53.1% | +40.2% | +54.9% | +44.4% | +55.7% | +44.8% | +51.9% | +41.6% | +56.7% | +41.7% | +28.9% |
| 2020 | +116.4% | +101.0% | +119.8% | +98.4% | +107.8% | +107.6% | +103.2% | +110.9% | +110.3% | +108.6% | +16.3% |
| 2021 | +23.8% | +25.2% | +22.5% | +24.8% | +25.3% | +28.9% | +27.7% | +29.0% | +26.3% | +28.1% | +26.9% |
| 2022 | -15.6% | -15.7% | -16.3% | -15.0% | -16.2% | -14.9% | -16.4% | -14.9% | -15.8% | -14.9% | -19.4% |
| 2023 | +30.1% | +42.3% | +29.0% | +41.7% | +35.4% | +45.3% | +32.1% | +42.8% | +32.8% | +43.1% | +24.2% |
| 2024 | +26.9% | +39.3% | +30.1% | +36.3% | +33.2% | +40.5% | +29.3% | +40.6% | +28.5% | +36.3% | +23.3% |
| 2025 | +36.5% | +41.3% | +35.5% | +37.2% | +33.3% | +35.7% | +36.2% | +34.7% | +36.7% | +34.1% | +16.4% |
| 2026 | +4.3% | +11.2% | -3.0% | +5.8% | +1.8% | +12.3% | +6.6% | +15.8% | +8.2% | +12.3% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.5% | -6.5% | -5.2% | -6.5% | -5.2% | -6.5% | -4.5% | -6.7% | -5.2% | -6.7% | -38.5% |
| 2009 | +47.7% | +30.7% | +47.4% | +44.2% | +47.3% | +45.7% | +44.2% | +46.7% | +48.7% | +46.7% | +23.5% |
| 2010 | +36.7% | +45.6% | +42.5% | +44.0% | +40.1% | +50.5% | +40.4% | +43.2% | +45.3% | +42.2% | +12.8% |
| 2011 | -1.7% | -4.3% | -1.3% | -5.0% | +3.6% | -5.3% | +1.6% | +2.5% | +0.5% | +9.2% | -0.0% |
| 2012 | +31.9% | +20.9% | +32.3% | +18.6% | +28.2% | +16.3% | +30.8% | +17.2% | +31.7% | +19.7% | +13.4% |
| 2013 | +70.6% | +66.3% | +73.7% | +62.8% | +75.3% | +52.4% | +76.9% | +52.9% | +73.5% | +53.6% | +29.6% |
| 2014 | +20.7% | +20.8% | +19.5% | +21.6% | +17.1% | +19.9% | +15.8% | +18.8% | +18.8% | +18.8% | +11.4% |
| 2015 | +14.8% | +16.1% | +16.4% | +17.4% | +17.9% | +18.7% | +16.9% | +17.4% | +16.4% | +16.6% | -0.7% |
| 2016 | +7.7% | +4.8% | +8.6% | +6.8% | +8.6% | +8.0% | +7.8% | +11.5% | +8.0% | +11.2% | +9.5% |
| 2017 | +84.2% | +59.9% | +93.4% | +62.1% | +94.6% | +66.3% | +95.2% | +66.5% | +96.4% | +64.8% | +19.4% |
| 2018 | +11.5% | +17.5% | +12.8% | +18.0% | +13.0% | +19.1% | +11.5% | +21.2% | +12.2% | +21.1% | -6.2% |
| 2019 | +56.9% | +39.9% | +57.4% | +46.0% | +56.5% | +47.7% | +58.8% | +43.1% | +58.1% | +43.1% | +28.9% |
| 2020 | +94.7% | +93.6% | +100.5% | +93.4% | +94.4% | +95.9% | +90.8% | +101.5% | +102.8% | +105.1% | +16.3% |
| 2021 | +25.7% | +22.5% | +24.6% | +21.9% | +27.5% | +23.6% | +26.9% | +25.7% | +25.4% | +28.5% | +26.9% |
| 2022 | -16.9% | -15.3% | -17.4% | -15.4% | -17.4% | -16.0% | -17.1% | -15.7% | -17.1% | -15.3% | -19.4% |
| 2023 | +37.0% | +47.3% | +37.3% | +51.1% | +33.9% | +48.1% | +34.7% | +45.6% | +36.4% | +46.2% | +24.2% |
| 2024 | +43.3% | +45.7% | +43.7% | +44.7% | +41.3% | +43.7% | +39.8% | +38.6% | +40.9% | +40.8% | +23.3% |
| 2025 | +41.2% | +33.3% | +40.7% | +35.0% | +36.7% | +31.0% | +38.6% | +29.1% | +37.9% | +26.9% | +16.4% |
| 2026 | +10.4% | +6.0% | -3.3% | -7.2% | -4.3% | +2.8% | -2.6% | +3.9% | +0.1% | +18.2% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +45.9% | +40.4% | +44.8% | +43.4% | +40.7% | +35.7% | +38.0% | +31.1% | +42.9% | +35.7% | +23.5% |
| 2010 | +41.7% | +48.4% | +24.4% | +53.4% | +28.7% | +40.3% | +30.1% | +44.3% | +33.9% | +44.9% | +12.8% |
| 2011 | -7.5% | -0.8% | -5.7% | +1.0% | -8.1% | -0.6% | -9.6% | -3.2% | -11.1% | +0.3% | -0.0% |
| 2012 | +31.1% | +11.8% | +34.1% | +12.4% | +28.7% | +13.8% | +32.3% | +13.4% | +32.4% | +17.7% | +13.4% |
| 2013 | +77.3% | +54.5% | +78.4% | +54.6% | +76.6% | +52.3% | +77.1% | +52.3% | +73.0% | +52.4% | +29.6% |
| 2014 | +27.0% | +27.9% | +28.3% | +31.2% | +28.2% | +31.5% | +31.6% | +31.5% | +35.4% | +35.5% | +11.4% |
| 2015 | +18.1% | +22.8% | +19.6% | +24.2% | +18.4% | +24.4% | +18.6% | +21.4% | +17.3% | +22.1% | -0.7% |
| 2016 | +6.3% | +9.7% | +2.6% | +9.1% | +0.9% | +9.1% | +1.9% | +9.5% | -1.7% | -0.3% | +9.5% |
| 2017 | +99.3% | +70.3% | +101.1% | +69.1% | +105.5% | +70.9% | +109.8% | +72.7% | +107.0% | +72.1% | +19.4% |
| 2018 | +10.7% | +19.1% | +12.8% | +21.0% | +11.9% | +22.4% | +11.1% | +23.3% | +11.0% | +18.6% | -6.2% |
| 2019 | +51.9% | +39.5% | +54.0% | +43.6% | +54.4% | +43.9% | +51.0% | +40.1% | +55.5% | +40.2% | +28.9% |
| 2020 | +122.4% | +105.9% | +125.1% | +103.8% | +114.6% | +112.9% | +107.3% | +116.5% | +114.9% | +114.1% | +16.3% |
| 2021 | +22.5% | +25.2% | +19.9% | +25.1% | +22.7% | +27.2% | +26.1% | +27.2% | +24.2% | +26.6% | +26.9% |
| 2022 | -16.0% | -16.1% | -16.6% | -15.3% | -16.5% | -15.1% | -16.7% | -15.1% | -16.1% | -15.0% | -19.4% |
| 2023 | +29.8% | +42.4% | +29.2% | +42.7% | +34.8% | +46.6% | +33.1% | +42.4% | +34.4% | +42.8% | +24.2% |
| 2024 | +25.6% | +36.8% | +28.7% | +33.5% | +31.5% | +37.1% | +28.0% | +39.1% | +27.0% | +33.3% | +23.3% |
| 2025 | +38.5% | +44.8% | +37.4% | +38.5% | +35.1% | +37.1% | +38.2% | +35.7% | +38.2% | +34.9% | +16.4% |
| 2026 | +5.2% | +11.4% | -1.8% | +6.0% | +2.8% | +13.2% | +8.3% | +16.9% | +9.5% | +13.0% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +23.9% | +53.7% | +135.2% | +28.3% | +76.1% |  | +63.5% |
| G15.Q75.G67 | daily | monthly EW | storm | +22.5% | +53.8% | +134.6% | +27.6% | +73.5% |  | +62.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +35.9% | +57.2% | +154.9% | +21.5% | +62.8% |  | +66.4% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +34.3% | +58.4% | +150.4% | +19.7% | +57.5% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +34.6% | +64.7% | +157.2% | +31.0% | +55.6% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +34.2% | +65.7% | +152.3% | +31.4% | +52.7% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +31.3% | +61.4% | +152.9% | +34.1% | +54.3% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +33.5% | +61.9% | +129.9% | +31.1% | +47.9% |  | +60.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +33.4% | +64.1% | +129.8% | +31.1% | +49.3% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +27.2% | +64.6% | +117.1% | +27.3% | +51.1% |  | +57.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +29.3% | +59.3% | +134.9% | +31.6% | +53.8% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +33.7% | +67.3% | +151.9% | +30.6% | +60.7% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +33.7% | +66.0% | +144.1% | +29.9% | +58.0% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +34.6% | +66.6% | +151.4% | +25.3% | +51.1% |  | +65.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.4% | +44.5% | +117.3% | +28.5% | +41.2% |  | +53.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +32.5% | +25.5% | +86.4% | +25.4% | +29.8% |  | +39.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +54.1% | +49.4% | +127.3% | +22.9% | +46.2% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +77.7% | +76.7% | +175.3% | +31.1% | +63.4% |  | +84.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +28.6% | +32.8% | +95.7% | +24.5% | +30.7% |  | +42.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +28.4% | +39.7% | +116.5% | +35.6% | +27.8% |  | +49.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +57.8% | +32.8% | +88.6% | +21.3% | +30.7% |  | +46.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +34.2% | +45.6% | +117.8% | +28.0% | +22.7% |  | +49.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +76.5% | +108.3% | +246.7% | +33.4% | +92.0% |  | +111.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +53.3% | +82.0% | +167.5% | +20.5% | +64.3% |  | +77.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +47.0% | +83.9% | +159.2% | +23.1% | +58.6% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +34.2% | +65.2% | +132.2% | +31.4% | +53.5% |  | +63.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +34.2% | +72.8% | +158.7% | +31.4% | +57.3% |  | +70.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +34.2% | +93.7% | +188.9% | +31.4% | +79.1% |  | +85.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +34.2% | +80.4% | +187.3% | +31.4% | +60.7% |  | +78.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +34.2% | +102.0% | +220.3% | +31.4% | +82.9% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +34.2% | +103.4% | +205.3% | +31.4% | +84.3% |  | +91.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +34.2% | +87.0% | +166.3% | +31.4% | +53.3% |  | +74.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +34.2% | +118.9% | +198.9% | +31.4% | +74.5% |  | +91.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +34.2% | +126.6% | +228.7% | +31.4% | +75.1% |  | +99.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +34.2% | +131.7% | +215.9% | +31.4% | +80.1% |  | +98.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +53.3% | +65.7% | +152.3% | +16.0% | +52.7% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +53.3% | +108.3% | +246.7% | +16.0% | +92.0% |  | +103.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +34.2% | +108.3% | +246.7% | +31.4% | +92.0% |  | +102.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +76.5% | +65.7% | +152.3% | +33.4% | +52.7% |  | +76.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +76.5% | +65.7% | +152.3% | +62.9% | +52.7% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.7% | +65.7% | +152.3% | +24.1% | +52.7% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +76.5% | +65.7% | +152.3% | +33.4% | +52.7% |  | +76.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +76.5% | +65.7% | +152.3% | +59.8% | +52.7% |  | +81.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +71.2% | +65.7% | +152.3% | +50.4% | +52.7% |  | +78.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +71.2% | +108.3% | +246.7% | +50.4% | +92.0% |  | +113.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +71.2% | +108.3% | +246.7% | +83.6% | +92.0% |  | +120.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.7% | +108.3% | +246.7% | +35.3% | +92.0% |  | +103.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +71.2% | +108.3% | +246.7% | +50.4% | +92.0% |  | +113.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +71.2% | +108.3% | +246.7% | +80.1% | +92.0% |  | +119.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +51.5% | +65.5% | +160.0% | +30.2% | +86.8% |  | +78.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +63.1% | +67.1% | +184.1% | +53.8% | +92.2% |  | +92.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +69.0% | +75.9% | +214.8% | +62.9% | +92.0% |  | +102.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +69.7% | +87.4% | +231.3% | +66.0% | +92.0% |  | +109.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +34.8% | +58.4% | +143.7% | +39.9% | +71.1% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +34.6% | +59.2% | +140.4% | +40.0% | +66.9% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +78.1% | +67.6% | +165.9% | +39.5% | +79.6% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +72.5% | +100.9% | +225.6% | +71.0% | +109.4% |  | +115.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.4% | +45.2% | +128.1% | +12.3% | +80.9% |  | +59.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.1% | +45.7% | +126.8% | +11.3% | +74.8% |  | +57.5% |
| G15.Q75.G67 | month-end | drift | storm | +36.7% | +65.0% | +140.2% | +39.7% | +67.9% |  | +69.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +36.5% | +66.2% | +131.2% | +37.8% | +60.9% |  | +66.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +35.8% | +45.1% | +102.2% | +35.4% | +47.4% |  | +53.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +35.0% | +26.3% | +76.3% | +33.0% | +34.5% |  | +41.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +54.6% | +48.6% | +115.1% | +35.1% | +52.9% |  | +61.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +75.2% | +74.1% | +160.7% | +39.2% | +72.8% |  | +84.4% |
| G15.U100.G67 | daily | drift | storm | +9.1% | +63.9% | +119.7% | +37.5% | +53.9% |  | +56.9% |
| G15.U100.G67 | daily | monthly EW | storm | +9.3% | +64.1% | +114.2% | +35.7% | +50.7% |  | +54.8% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +31.7% | +51.3% | +135.8% | +31.3% | +54.4% |  | +60.9% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +32.2% | +51.5% | +132.4% | +28.8% | +49.4% |  | +58.9% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +30.3% | +51.6% | +135.2% | +44.2% | +51.6% |  | +62.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +31.1% | +52.1% | +132.4% | +44.0% | +48.3% |  | +61.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.7% | +48.2% | +133.0% | +43.9% | +46.2% |  | +57.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.4% | +33.2% | +100.7% | +39.9% | +35.8% |  | +47.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.7% | +16.1% | +72.6% | +35.8% | +23.6% |  | +34.8% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +29.3% | +37.6% | +109.1% | +27.7% | +41.7% |  | +49.1% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +31.7% | +61.7% | +151.6% | +32.6% | +61.2% |  | +67.8% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +28.6% | +53.1% | +125.8% | +49.4% | +60.5% |  | +63.5% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +29.5% | +52.4% | +123.2% | +48.8% | +56.4% |  | +62.1% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.0% | +64.1% | +130.0% | +19.0% | +62.8% |  | +59.6% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.2% | +63.1% | +127.5% | +18.6% | +56.2% |  | +57.5% |
| G15.U100.G67 | month-end | drift | storm | +21.9% | +51.1% | +132.5% | +50.1% | +54.1% |  | +61.9% |
| G15.U100.G67 | month-end | monthly EW | storm | +22.2% | +49.4% | +123.2% | +48.3% | +45.8% |  | +57.8% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +20.4% | +30.8% | +94.2% | +44.5% | +35.5% |  | +45.1% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +18.6% | +14.1% | +68.3% | +40.6% | +25.4% |  | +33.4% |
| G15.U100.G67 | month-end | monthly EW | trend half | +22.2% | +34.5% | +104.8% | +37.9% | +40.6% |  | +48.0% |
| G15.U100.G67 | month-end | monthly EW | none | +25.6% | +57.4% | +147.2% | +41.6% | +56.8% |  | +65.7% |
| G14.Q75.G67 | daily | drift | storm | +25.5% | +57.7% | +137.1% | +29.3% | +62.4% |  | +62.4% |
| G14.Q75.G67 | daily | monthly EW | storm | +24.1% | +57.8% | +136.6% | +28.7% | +60.3% |  | +61.5% |
| G14.Q75.G67 | daily, 3-day confirmation | drift | storm | +34.4% | +62.5% | +160.8% | +20.9% | +52.1% |  | +66.1% |
| G14.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +32.3% | +63.3% | +157.5% | +18.9% | +46.6% |  | +63.7% |
| G14.Q75.G67 | daily, 5-day confirmation | drift | storm | +33.4% | +67.4% | +157.7% | +30.3% | +46.1% |  | +67.0% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +32.3% | +68.1% | +154.1% | +30.2% | +42.1% |  | +65.4% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +27.5% | +64.3% | +153.9% | +33.3% | +44.4% |  | +64.7% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.2% | +46.6% | +119.4% | +28.1% | +31.5% |  | +51.3% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +30.0% | +27.3% | +88.8% | +25.8% | +20.9% |  | +38.6% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +50.2% | +51.6% | +129.8% | +22.5% | +36.0% |  | +58.0% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +72.0% | +79.3% | +178.0% | +29.9% | +51.9% |  | +82.2% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +34.8% | +61.6% | +142.1% | +39.9% | +60.9% |  | +67.9% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +34.2% | +62.0% | +139.6% | +40.1% | +55.3% |  | +66.2% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.5% | +45.3% | +130.0% | +14.3% | +69.4% |  | +58.1% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.4% | +45.6% | +129.0% | +13.6% | +64.3% |  | +56.4% |
| G14.Q75.G67 | month-end | drift | storm | +36.5% | +67.2% | +143.5% | +41.1% | +58.5% |  | +69.3% |
| G14.Q75.G67 | month-end | monthly EW | storm | +36.3% | +67.8% | +134.7% | +38.1% | +51.9% |  | +65.7% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend half | +35.6% | +46.5% | +104.8% | +35.1% | +41.6% |  | +52.7% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend out | +34.8% | +27.5% | +78.2% | +32.1% | +31.4% |  | +40.8% |
| G14.Q75.G67 | month-end | monthly EW | trend half | +54.4% | +50.1% | +118.1% | +34.7% | +46.8% |  | +60.8% |
| G14.Q75.G67 | month-end | monthly EW | none | +75.0% | +75.8% | +165.4% | +39.5% | +63.2% |  | +83.8% |
| G14.U100.G67 | daily | drift | storm | +7.5% | +67.7% | +116.6% | +40.5% | +47.0% |  | +55.8% |
| G14.U100.G67 | daily | monthly EW | storm | +8.4% | +67.9% | +110.5% | +38.5% | +43.3% |  | +53.7% |
| G14.U100.G67 | daily, 3-day confirmation | drift | storm | +34.7% | +56.9% | +138.8% | +32.9% | +44.0% |  | +61.5% |
| G14.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +35.6% | +57.0% | +135.6% | +30.4% | +39.6% |  | +59.6% |
| G14.U100.G67 | daily, 5-day confirmation | drift | storm | +33.1% | +55.4% | +135.0% | +44.5% | +42.5% |  | +62.1% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +34.0% | +56.2% | +131.0% | +43.4% | +39.3% |  | +60.8% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +18.2% | +51.4% | +130.0% | +41.6% | +38.1% |  | +55.9% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.2% | +36.8% | +99.6% | +40.3% | +27.7% |  | +47.1% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.4% | +19.2% | +71.8% | +37.2% | +16.4% |  | +34.6% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +32.2% | +41.2% | +108.0% | +28.1% | +32.8% |  | +48.4% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | none | +34.6% | +66.0% | +150.0% | +32.1% | +50.3% |  | +66.6% |
| G14.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +31.1% | +56.3% | +120.3% | +50.5% | +54.2% |  | +62.5% |
| G14.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +32.1% | +55.8% | +116.5% | +50.0% | +49.7% |  | +60.8% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.6% | +64.7% | +129.8% | +19.0% | +55.9% |  | +57.4% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.1% | +63.9% | +126.8% | +18.4% | +49.2% |  | +55.5% |
| G14.U100.G67 | month-end | drift | storm | +34.9% | +57.1% | +129.0% | +53.8% | +46.9% |  | +64.3% |
| G14.U100.G67 | month-end | monthly EW | storm | +35.4% | +55.8% | +119.5% | +52.1% | +38.4% |  | +60.2% |
| G14.U100.G67 | month-end | monthly EW | storm + trend half | +32.8% | +36.2% | +91.2% | +48.6% | +29.0% |  | +47.5% |
| G14.U100.G67 | month-end | monthly EW | storm + trend out | +30.2% | +18.6% | +65.9% | +45.0% | +19.7% |  | +35.9% |
| G14.U100.G67 | month-end | monthly EW | trend half | +32.8% | +40.0% | +101.8% | +41.8% | +33.8% |  | +50.0% |
| G14.U100.G67 | month-end | monthly EW | none | +35.4% | +64.1% | +143.6% | +45.2% | +48.7% |  | +67.4% |
| G13.Q75.G67 | daily | drift | storm | +24.4% | +59.1% | +135.0% | +31.8% | +59.0% |  | +61.8% |
| G13.Q75.G67 | daily | monthly EW | storm | +22.6% | +60.8% | +134.9% | +31.6% | +56.7% |  | +61.3% |
| G13.Q75.G67 | daily, 3-day confirmation | drift | storm | +30.9% | +66.3% | +153.4% | +25.9% | +54.0% |  | +66.1% |
| G13.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.8% | +68.6% | +148.9% | +25.1% | +49.0% |  | +63.9% |
| G13.Q75.G67 | daily, 5-day confirmation | drift | storm | +30.3% | +67.8% | +149.4% | +36.0% | +47.2% |  | +66.1% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.6% | +69.0% | +143.7% | +36.7% | +43.6% |  | +64.3% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +23.5% | +64.7% | +144.4% | +39.8% | +45.7% |  | +63.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.5% | +47.4% | +117.0% | +34.1% | +32.0% |  | +51.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.4% | +28.0% | +92.5% | +31.5% | +20.6% |  | +39.8% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +46.0% | +52.4% | +130.4% | +28.0% | +36.5% |  | +58.7% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +67.2% | +80.2% | +174.1% | +35.4% | +53.4% |  | +82.1% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +33.4% | +60.3% | +136.0% | +42.3% | +60.3% |  | +66.5% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +32.5% | +61.1% | +132.1% | +43.0% | +55.1% |  | +64.7% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.0% | +55.0% | +124.5% | +16.5% | +69.3% |  | +59.4% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +29.9% | +56.8% | +123.3% | +16.3% | +66.3% |  | +58.5% |
| G13.Q75.G67 | month-end | drift | storm | +36.3% | +65.8% | +140.2% | +37.7% | +54.1% |  | +66.8% |
| G13.Q75.G67 | month-end | monthly EW | storm | +35.9% | +66.8% | +130.4% | +34.7% | +47.1% |  | +63.0% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend half | +35.1% | +45.7% | +101.5% | +32.3% | +37.1% |  | +50.3% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend out | +34.3% | +26.8% | +75.8% | +29.7% | +27.2% |  | +38.8% |
| G13.Q75.G67 | month-end | monthly EW | trend half | +53.9% | +49.3% | +114.7% | +33.2% | +42.2% |  | +58.7% |
| G13.Q75.G67 | month-end | monthly EW | none | +74.4% | +74.8% | +160.6% | +38.3% | +58.1% |  | +81.2% |
| G13.U100.G67 | daily | drift | storm | +3.2% | +71.1% | +130.1% | +44.4% | +47.2% |  | +59.2% |
| G13.U100.G67 | daily | monthly EW | storm | +4.2% | +71.1% | +125.4% | +42.6% | +44.2% |  | +57.5% |
| G13.U100.G67 | daily, 3-day confirmation | drift | storm | +26.1% | +58.4% | +146.1% | +36.4% | +42.4% |  | +61.9% |
| G13.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +27.2% | +58.5% | +143.4% | +33.7% | +37.5% |  | +60.1% |
| G13.U100.G67 | daily, 5-day confirmation | drift | storm | +25.9% | +55.8% | +142.1% | +48.4% | +40.8% |  | +62.6% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +26.7% | +56.5% | +138.4% | +47.0% | +37.0% |  | +61.1% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.5% | +51.7% | +137.4% | +45.2% | +35.4% |  | +56.5% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.2% | +37.1% | +106.2% | +44.5% | +26.0% |  | +47.8% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.7% | +19.5% | +77.5% | +41.9% | +15.2% |  | +35.6% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +26.1% | +41.5% | +114.8% | +31.9% | +31.0% |  | +49.1% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | none | +27.3% | +66.4% | +158.0% | +35.4% | +47.8% |  | +67.0% |
| G13.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +27.9% | +58.7% | +128.1% | +53.7% | +52.5% |  | +64.2% |
| G13.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.8% | +58.2% | +124.1% | +52.6% | +47.4% |  | +62.2% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +13.4% | +64.7% | +130.8% | +22.5% | +58.6% |  | +58.0% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +15.0% | +63.9% | +127.3% | +22.4% | +52.6% |  | +56.2% |
| G13.U100.G67 | month-end | drift | storm | +36.4% | +59.0% | +137.6% | +50.1% | +42.6% |  | +65.1% |
| G13.U100.G67 | month-end | monthly EW | storm | +36.8% | +57.7% | +126.4% | +49.1% | +34.3% |  | +60.9% |
| G13.U100.G67 | month-end | monthly EW | storm + trend half | +34.2% | +37.8% | +97.2% | +46.7% | +25.2% |  | +48.2% |
| G13.U100.G67 | month-end | monthly EW | storm + trend out | +31.6% | +20.0% | +71.1% | +44.1% | +16.2% |  | +36.6% |
| G13.U100.G67 | month-end | monthly EW | trend half | +34.2% | +41.6% | +108.2% | +39.9% | +29.8% |  | +50.8% |
| G13.U100.G67 | month-end | monthly EW | none | +36.8% | +66.0% | +151.3% | +42.3% | +44.3% |  | +68.2% |
| G12.Q75.G67 | daily | drift | storm | +32.6% | +55.5% | +137.4% | +32.4% | +56.7% |  | +62.9% |
| G12.Q75.G67 | daily | monthly EW | storm | +30.9% | +57.1% | +135.8% | +31.7% | +54.7% |  | +62.0% |
| G12.Q75.G67 | daily, 3-day confirmation | drift | storm | +31.0% | +65.4% | +148.8% | +24.4% | +55.3% |  | +65.0% |
| G12.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +28.3% | +67.2% | +145.5% | +22.5% | +48.7% |  | +62.5% |
| G12.Q75.G67 | daily, 5-day confirmation | drift | storm | +28.1% | +63.6% | +138.7% | +34.4% | +47.8% |  | +62.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +26.8% | +64.4% | +134.9% | +33.4% | +43.2% |  | +60.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +23.1% | +60.7% | +136.3% | +37.3% | +45.1% |  | +60.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.6% | +43.3% | +106.5% | +31.8% | +31.9% |  | +47.8% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.4% | +24.4% | +80.9% | +30.2% | +20.7% |  | +36.1% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +43.8% | +48.2% | +119.7% | +21.9% | +36.4% |  | +54.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +64.9% | +75.2% | +165.2% | +25.8% | +53.0% |  | +76.8% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +29.5% | +57.7% | +136.7% | +43.4% | +62.5% |  | +66.0% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.9% | +58.6% | +133.5% | +43.8% | +56.6% |  | +64.3% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.4% | +46.7% | +119.9% | +18.9% | +73.7% |  | +58.7% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.6% | +48.0% | +119.2% | +18.9% | +70.1% |  | +57.8% |
| G12.Q75.G67 | month-end | drift | storm | +34.4% | +67.5% | +132.8% | +36.7% | +55.6% |  | +65.4% |
| G12.Q75.G67 | month-end | monthly EW | storm | +34.2% | +68.9% | +124.1% | +35.4% | +47.1% |  | +61.9% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend half | +33.0% | +47.5% | +95.2% | +33.3% | +36.9% |  | +49.2% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend out | +31.7% | +28.3% | +69.5% | +31.1% | +26.8% |  | +37.5% |
| G12.Q75.G67 | month-end | monthly EW | trend half | +51.0% | +51.1% | +107.9% | +34.4% | +41.9% |  | +57.3% |
| G12.Q75.G67 | month-end | monthly EW | none | +71.4% | +77.0% | +153.4% | +39.2% | +57.9% |  | +79.8% |
| G12.U100.G67 | daily | drift | storm | +27.7% | +72.2% | +141.6% | +42.1% | +42.5% |  | +65.2% |
| G12.U100.G67 | daily | monthly EW | storm | +28.5% | +72.5% | +137.3% | +41.9% | +39.9% |  | +64.0% |
| G12.U100.G67 | daily, 3-day confirmation | drift | storm | +21.8% | +60.9% | +158.6% | +31.6% | +42.4% |  | +63.1% |
| G12.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +22.7% | +61.0% | +155.4% | +30.9% | +37.5% |  | +61.5% |
| G12.U100.G67 | daily, 5-day confirmation | drift | storm | +22.7% | +51.7% | +148.5% | +43.6% | +41.2% |  | +61.6% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +23.5% | +53.2% | +144.2% | +44.1% | +37.6% |  | +60.5% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +9.4% | +48.5% | +142.7% | +43.9% | +35.5% |  | +56.0% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.0% | +34.1% | +110.7% | +41.7% | +26.6% |  | +47.0% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.5% | +16.9% | +81.0% | +39.3% | +15.9% |  | +34.7% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +22.9% | +38.5% | +119.5% | +29.3% | +31.5% |  | +48.4% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | none | +24.1% | +62.9% | +164.4% | +32.7% | +48.3% |  | +66.5% |
| G12.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +28.3% | +55.1% | +131.1% | +51.5% | +55.1% |  | +64.2% |
| G12.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +29.2% | +55.6% | +127.1% | +51.9% | +49.7% |  | +62.7% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +14.9% | +65.4% | +140.1% | +23.9% | +59.2% |  | +60.7% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +15.7% | +64.9% | +137.0% | +24.5% | +54.1% |  | +59.2% |
| G12.U100.G67 | month-end | drift | storm | +36.4% | +54.6% | +140.4% | +47.8% | +44.2% |  | +64.7% |
| G12.U100.G67 | month-end | monthly EW | storm | +36.8% | +53.3% | +129.6% | +46.5% | +35.2% |  | +60.3% |
| G12.U100.G67 | month-end | monthly EW | storm + trend half | +34.2% | +34.0% | +98.1% | +44.5% | +26.5% |  | +47.5% |
| G12.U100.G67 | month-end | monthly EW | storm + trend out | +31.6% | +16.7% | +70.1% | +42.3% | +17.9% |  | +35.7% |
| G12.U100.G67 | month-end | monthly EW | trend half | +34.2% | +37.7% | +108.0% | +38.2% | +31.0% |  | +49.8% |
| G12.U100.G67 | month-end | monthly EW | none | +36.8% | +61.5% | +152.2% | +40.7% | +44.9% |  | +67.2% |
| G11.Q75.G67 | daily | drift | storm | +37.8% | +62.1% | +132.9% | +32.6% | +57.6% |  | +64.6% |
| G11.Q75.G67 | daily | monthly EW | storm | +36.8% | +63.9% | +131.6% | +32.1% | +55.6% |  | +64.0% |
| G11.Q75.G67 | daily, 3-day confirmation | drift | storm | +32.6% | +68.7% | +157.5% | +25.7% | +53.8% |  | +67.7% |
| G11.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +30.4% | +71.3% | +153.9% | +23.2% | +47.3% |  | +65.2% |
| G11.Q75.G67 | daily, 5-day confirmation | drift | storm | +32.7% | +69.6% | +150.1% | +35.6% | +47.2% |  | +67.0% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +31.4% | +70.7% | +146.5% | +34.1% | +42.8% |  | +65.1% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +25.6% | +66.0% | +144.9% | +39.7% | +45.2% |  | +64.3% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.1% | +48.5% | +111.3% | +32.6% | +31.9% |  | +50.9% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +28.8% | +28.7% | +80.3% | +31.0% | +21.1% |  | +38.0% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +48.9% | +53.6% | +122.8% | +29.6% | +36.5% |  | +58.3% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +70.8% | +82.0% | +173.6% | +34.9% | +52.7% |  | +82.8% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +35.2% | +63.4% | +136.9% | +42.4% | +63.7% |  | +68.3% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +34.7% | +64.1% | +134.5% | +42.4% | +57.9% |  | +66.7% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.9% | +58.2% | +118.6% | +16.4% | +75.0% |  | +61.0% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.3% | +60.2% | +117.6% | +16.1% | +71.3% |  | +60.1% |
| G11.Q75.G67 | month-end | drift | storm | +38.7% | +68.3% | +149.1% | +39.6% | +53.4% |  | +69.8% |
| G11.Q75.G67 | month-end | monthly EW | storm | +38.4% | +69.6% | +140.2% | +37.2% | +44.4% |  | +65.9% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend half | +36.6% | +47.7% | +104.7% | +34.4% | +35.0% |  | +51.7% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend out | +34.7% | +28.3% | +73.9% | +31.6% | +25.7% |  | +38.8% |
| G11.Q75.G67 | month-end | monthly EW | trend half | +58.1% | +51.3% | +117.5% | +35.5% | +39.9% |  | +60.5% |
| G11.Q75.G67 | month-end | monthly EW | none | +82.9% | +77.7% | +170.2% | +41.0% | +55.0% |  | +85.4% |
| G11.U100.G67 | daily | drift | storm | +27.1% | +73.7% | +148.5% | +43.0% | +41.3% |  | +66.7% |
| G11.U100.G67 | daily | monthly EW | storm | +28.4% | +73.9% | +144.1% | +42.5% | +38.4% |  | +65.5% |
| G11.U100.G67 | daily, 3-day confirmation | drift | storm | +24.8% | +60.9% | +158.0% | +33.5% | +39.8% |  | +63.4% |
| G11.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +25.8% | +60.8% | +154.0% | +32.6% | +35.0% |  | +61.6% |
| G11.U100.G67 | daily, 5-day confirmation | drift | storm | +26.9% | +51.7% | +145.8% | +44.0% | +41.1% |  | +61.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +27.9% | +53.3% | +141.2% | +44.4% | +37.5% |  | +60.8% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.5% | +48.6% | +139.9% | +44.6% | +35.0% |  | +56.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.3% | +34.2% | +108.0% | +42.1% | +27.0% |  | +47.5% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.8% | +17.0% | +78.7% | +39.6% | +16.6% |  | +35.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +27.2% | +38.6% | +115.9% | +32.6% | +32.0% |  | +49.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | none | +28.4% | +63.0% | +159.0% | +36.0% | +48.4% |  | +66.9% |
| G11.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +29.4% | +55.2% | +131.3% | +52.7% | +54.3% |  | +64.6% |
| G11.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +30.7% | +55.7% | +126.9% | +53.4% | +49.1% |  | +63.2% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +13.4% | +64.5% | +141.0% | +23.9% | +58.1% |  | +60.2% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.7% | +64.6% | +136.8% | +24.2% | +52.2% |  | +58.5% |
| G11.U100.G67 | month-end | drift | storm | +36.0% | +54.6% | +145.4% | +48.4% | +42.7% |  | +65.4% |
| G11.U100.G67 | month-end | monthly EW | storm | +36.8% | +53.3% | +134.2% | +47.1% | +34.2% |  | +61.1% |
| G11.U100.G67 | month-end | monthly EW | storm + trend half | +33.5% | +34.0% | +100.6% | +45.0% | +25.0% |  | +47.6% |
| G11.U100.G67 | month-end | monthly EW | storm + trend out | +30.2% | +16.7% | +71.1% | +42.8% | +15.8% |  | +35.3% |
| G11.U100.G67 | month-end | monthly EW | trend half | +33.5% | +37.7% | +110.6% | +38.7% | +29.4% |  | +50.0% |
| G11.U100.G67 | month-end | monthly EW | none | +36.8% | +61.5% | +157.0% | +41.3% | +43.7% |  | +68.0% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -26.8% | -19.3% | -26.5% | -22.6% | -29.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.7% | -20.7% | -23.4% | -17.4% | -28.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.7% | -20.3% | -23.4% | -17.4% | -28.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -21.9% | -20.5% | -25.5% | -21.4% | -26.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -23.2% | -20.2% | -28.1% | -19.9% | -28.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -28.9% | -21.3% | -27.0% | -20.1% | -34.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -27.9% | -21.3% | -26.0% | -19.8% | -31.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -26.2% | -21.1% | -26.0% | -20.5% | -30.4% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.3% | -16.5% | -24.8% | -17.8% | -26.9% |
| G15.Q75.G67 | storm + trend out | 0.0% | -30.3% | -12.0% | -24.8% | -17.5% | -24.5% |
| G15.Q75.G67 | trend half | -27.4% | -28.6% | -23.1% | -33.8% | -19.8% | -26.9% |
| G15.Q75.G67 | none | -48.7% | -27.6% | -33.4% | -42.2% | -23.1% | -29.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.5% | -13.0% | -23.9% | -16.1% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.4% | -15.0% | -24.8% | -16.1% | -27.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -20.5% | -13.0% | -31.3% | -16.1% | -21.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -23.2% | -19.1% | -17.5% | -17.5% | -18.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -25.0% | -20.6% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -25.0% | -20.9% | -24.8% | -18.9% | -29.8% |
| G15.U100.G67 | storm | -4.4% | -24.0% | -20.6% | -25.2% | -16.2% | -29.3% |
| G15.U100.G67 | storm [executed one close later] | -7.2% | -25.3% | -19.3% | -26.6% | -21.2% | -28.6% |
| G15.U100.G67 | storm + trend half | -2.2% | -27.2% | -16.9% | -25.2% | -15.0% | -26.6% |
| G15.U100.G67 | storm + trend out | 0.0% | -31.1% | -13.3% | -25.2% | -15.3% | -24.0% |
| G15.U100.G67 | trend half | -24.1% | -28.4% | -20.7% | -32.5% | -17.7% | -26.6% |
| G15.U100.G67 | none | -43.7% | -26.7% | -28.2% | -38.0% | -21.7% | -29.3% |
| G14.Q75.G67 | storm | -4.4% | -25.0% | -21.3% | -25.5% | -18.2% | -28.4% |
| G14.Q75.G67 | storm [executed one close later] | -7.2% | -26.9% | -19.6% | -27.3% | -21.9% | -27.4% |
| G14.Q75.G67 | storm + trend half | -2.2% | -27.4% | -17.0% | -25.5% | -17.4% | -25.1% |
| G14.Q75.G67 | storm + trend out | 0.0% | -30.4% | -12.6% | -25.5% | -17.2% | -23.9% |
| G14.Q75.G67 | trend half | -25.3% | -28.6% | -22.9% | -34.3% | -19.5% | -25.1% |
| G14.Q75.G67 | none | -44.9% | -27.6% | -32.5% | -42.6% | -22.4% | -28.4% |
| G14.U100.G67 | storm | -4.4% | -24.0% | -20.4% | -24.6% | -17.3% | -28.1% |
| G14.U100.G67 | storm [executed one close later] | -7.2% | -25.4% | -19.1% | -26.2% | -22.1% | -27.1% |
| G14.U100.G67 | storm + trend half | -2.2% | -27.2% | -16.8% | -24.6% | -15.8% | -25.0% |
| G14.U100.G67 | storm + trend out | 0.0% | -31.2% | -13.2% | -24.6% | -15.3% | -23.4% |
| G14.U100.G67 | trend half | -24.1% | -28.5% | -20.8% | -33.5% | -18.5% | -25.0% |
| G14.U100.G67 | none | -43.7% | -26.7% | -28.3% | -42.0% | -22.6% | -28.1% |
| G13.Q75.G67 | storm | -4.4% | -25.8% | -21.1% | -25.1% | -19.0% | -27.9% |
| G13.Q75.G67 | storm [executed one close later] | -7.2% | -27.5% | -19.3% | -27.0% | -22.1% | -27.1% |
| G13.Q75.G67 | storm + trend half | -2.2% | -27.8% | -16.9% | -25.1% | -18.2% | -24.7% |
| G13.Q75.G67 | storm + trend out | 0.0% | -30.6% | -12.8% | -25.1% | -18.3% | -23.9% |
| G13.Q75.G67 | trend half | -25.3% | -29.1% | -22.7% | -34.0% | -20.1% | -24.7% |
| G13.Q75.G67 | none | -44.9% | -28.3% | -32.1% | -42.3% | -22.8% | -27.9% |
| G13.U100.G67 | storm | -4.4% | -23.9% | -19.7% | -24.1% | -17.3% | -28.2% |
| G13.U100.G67 | storm [executed one close later] | -7.2% | -25.2% | -18.2% | -25.9% | -22.1% | -27.6% |
| G13.U100.G67 | storm + trend half | -2.2% | -27.1% | -16.3% | -24.1% | -15.8% | -25.1% |
| G13.U100.G67 | storm + trend out | 0.0% | -31.1% | -13.0% | -24.1% | -15.3% | -22.9% |
| G13.U100.G67 | trend half | -24.1% | -28.4% | -20.4% | -33.1% | -18.5% | -25.1% |
| G13.U100.G67 | none | -43.7% | -26.5% | -27.8% | -41.6% | -22.6% | -28.2% |
| G12.Q75.G67 | storm | -4.4% | -26.0% | -21.2% | -25.4% | -18.1% | -27.9% |
| G12.Q75.G67 | storm [executed one close later] | -7.2% | -27.6% | -19.4% | -26.8% | -21.4% | -27.1% |
| G12.Q75.G67 | storm + trend half | -2.2% | -27.9% | -17.0% | -25.4% | -17.4% | -24.7% |
| G12.Q75.G67 | storm + trend out | 0.0% | -30.5% | -12.9% | -25.4% | -17.5% | -23.9% |
| G12.Q75.G67 | trend half | -27.4% | -29.1% | -23.2% | -34.2% | -19.2% | -24.7% |
| G12.Q75.G67 | none | -48.7% | -28.5% | -32.9% | -42.6% | -21.9% | -27.9% |
| G12.U100.G67 | storm | -4.4% | -23.9% | -20.6% | -24.1% | -17.3% | -28.2% |
| G12.U100.G67 | storm [executed one close later] | -7.2% | -25.2% | -19.1% | -25.9% | -21.6% | -27.6% |
| G12.U100.G67 | storm + trend half | -2.2% | -27.1% | -17.4% | -24.1% | -16.0% | -25.1% |
| G12.U100.G67 | storm + trend out | 0.0% | -31.1% | -14.3% | -24.1% | -15.6% | -22.9% |
| G12.U100.G67 | trend half | -24.1% | -28.4% | -21.2% | -33.1% | -18.3% | -25.1% |
| G12.U100.G67 | none | -43.7% | -26.5% | -28.0% | -41.6% | -21.9% | -28.2% |
| G11.Q75.G67 | storm | -4.4% | -26.0% | -22.3% | -25.5% | -17.3% | -29.0% |
| G11.Q75.G67 | storm [executed one close later] | -7.2% | -27.7% | -20.7% | -27.3% | -20.8% | -27.7% |
| G11.Q75.G67 | storm + trend half | -2.2% | -27.9% | -18.0% | -25.5% | -16.7% | -26.3% |
| G11.Q75.G67 | storm + trend out | 0.0% | -30.5% | -13.8% | -25.5% | -17.3% | -26.3% |
| G11.Q75.G67 | trend half | -25.3% | -29.1% | -24.3% | -33.5% | -18.8% | -26.3% |
| G11.Q75.G67 | none | -44.9% | -28.5% | -34.3% | -42.1% | -21.5% | -29.0% |
| G11.U100.G67 | storm | -4.4% | -24.4% | -19.9% | -24.0% | -16.5% | -29.0% |
| G11.U100.G67 | storm [executed one close later] | -7.2% | -25.8% | -18.3% | -25.5% | -21.0% | -27.9% |
| G11.U100.G67 | storm + trend half | -2.2% | -27.1% | -16.5% | -24.0% | -15.3% | -26.4% |
| G11.U100.G67 | storm + trend out | 0.0% | -30.6% | -13.2% | -24.0% | -15.2% | -26.4% |
| G11.U100.G67 | trend half | -24.1% | -28.4% | -20.5% | -33.0% | -17.8% | -26.4% |
| G11.U100.G67 | none | -43.7% | -27.0% | -27.7% | -41.5% | -21.6% | -29.0% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 38%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +27.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -59% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 43% | +9097% | +534% | 41% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 16 | 35% | +7747% | +17% | 4% | -69% | -28% | +37% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 5 | 39% | +5612% | +840% | 55% | -82% | -10% | +231% | +30% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 27% | +3268% | +64% | 14% | -64% | -17% | +97% | +30% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 24% | +2783% | +35% | 9% | -59% | -13% | +45% | +17% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 3 | 19% | +2777% | -8% | -3% | -66% | -15% | +13% | +1296% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 24% | +2740% | -39% | -15% | -54% | -18% | +42% | +23% |
| 0669.HK | 2009-08-12 → 2021-12-29 | 12.4 | 4 | 10% | +2671% | -33% | -12% | -57% | -20% | +4% | +215% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 47% | +2474% | +72% | 17% | -38% | -26% | +69% | +20% |
| 0175.HK | 2009-04-16 → 2018-02-12 | 8.8 | 3 | 22% | +2344% | +414% | 51% | -71% | -27% | +275% | +190% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| BKNG | 2008-05-30 → 2023-10-25 | 15.4 | 8 | 25% | +1991% | +144% | 29% | -66% | -22% | +67% | +20% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 43% | +1826% | +114% | 26% | -51% | -27% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 53% | +1578% | +198% | 39% | -51% | -14% | +104% | +16% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 9 | 18% | +1563% | +84% | 22% | -76% | -16% | +78% | +9% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 6 | 43% | +1447% | +306% | 51% | -56% | -16% | +88% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 43% | +1331% | +75% | 21% | -48% | +5% | +46% | +303% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 39%, median share of time held 44%, median round trips 6, median re-buy price vs the previous exit +22.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -59% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 43% | +9097% | +534% | 41% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 6 | 39% | +6313% | +736% | 51% | -82% | -11% | +231% | +26% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 38% | +3268% | +121% | 23% | -64% | -17% | +97% | +19% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 25% | +2783% | +62% | 14% | -59% | -13% | +45% | +15% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 3 | 19% | +2777% | -8% | -3% | -66% | -15% | +13% | +1296% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 33% | +2740% | -21% | -7% | -54% | -18% | +42% | +21% |
| 0669.HK | 2009-08-12 → 2021-12-29 | 12.4 | 7 | 24% | +2671% | +4% | 1% | -57% | -23% | +107% | +22% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 15 | 58% | +2474% | +210% | 35% | -38% | -26% | +71% | +12% |
| 0175.HK | 2009-04-16 → 2018-03-29 | 9.0 | 4 | 22% | +2390% | +360% | 47% | -71% | -27% | +275% | +14% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 6 | 44% | +2223% | +126% | 26% | -47% | -10% | +106% | +18% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 13 | 36% | +1563% | +390% | 57% | -76% | -16% | +78% | +25% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 6 | 43% | +1447% | +306% | 51% | -56% | -16% | +88% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 6 | 21% | +1177% | +58% | 18% | -64% | -16% | +55% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 59; median capture 43%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +44.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 48% | +8125% | +449% | 39% | -63% | -18% | +197% | +75% |
| MELI | 2009-07-24 → 2025-09-30 | 16.2 | 12 | 69% | +7805% | +547% | 43% | -69% | -13% | +233% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 5 | 66% | +5612% | +520% | 45% | -82% | -17% | +294% | +43% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 17% | +5138% | +137% | 22% | -59% | -16% | +81% | +370% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 69% | +5097% | +1067% | 62% | -85% | +1% | +234% | +21% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 8 | 45% | +4630% | +334% | 38% | -54% | -18% | +610% | +40% |
| NVDA | 2017-05-16 → 2026-11-30 | 9.5 | 3 | 67% | +4433% | +244% | 32% | -66% | -14% | +252% | +266% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 56% | +4028% | +28% | 7% | -60% | -44% | +42% | +83% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 40% | +3729% | +795% | 60% | -66% | -22% | +886% | +23% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 5 | 21% | +3046% | +301% | 40% | -85% | -29% | +159% | +80% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 6 | 84% | +2474% | +1028% | 75% | -38% | -3% | +548% | +29% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 37% | +2380% | +317% | 44% | -44% | -5% | +334% | +169% |
| ODFL | 2012-05-25 → 2024-01-05 | 11.6 | 2 | 37% | +1914% | +179% | 34% | -38% | +23% | +126% | +623% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 5 | 54% | +1591% | +232% | 42% | -48% | -14% | +96% | +31% |
| 0175.HK | 2009-04-16 → 2019-03-29 | 9.9 | 3 | 31% | +1572% | +252% | 45% | -71% | -27% | +275% | +190% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 60% | +1572% | +294% | 49% | -51% | -14% | +77% | +10% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 9 | 39% | +1563% | +170% | 35% | -76% | -16% | +171% | +11% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 69% | +1495% | +505% | 65% | -51% | -14% | +574% | +11% |
| URI | 2013-02-07 → 2025-12-31 | 12.9 | 2 | 42% | +1493% | +172% | 36% | -64% | +28% | +113% | +485% |
| 0669.HK | 2009-08-12 → 2022-07-29 | 13.0 | 4 | 17% | +1490% | -50% | -25% | -57% | -23% | -3% | +144% |
| ULTA | 2010-09-10 → 2023-05-31 | 12.7 | 5 | 53% | +1481% | +287% | 49% | -65% | -12% | +252% | +30% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 10 | 70% | +1479% | +490% | 64% | -70% | -8% | +175% | +15% |
| META | 2013-08-15 → 2026-03-31 | 12.6 | 8 | 61% | +1477% | +190% | 39% | -77% | -15% | +134% | +25% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 53% | +1471% | +156% | 34% | -61% | -35% | +177% | +65% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 43%, median share of time held 53%, median round trips 5, median re-buy price vs the previous exit +37.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -59% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 4 | 28% | +8125% | +124% | 18% | -63% | -10% | +197% | +304% |
| MELI | 2009-07-24 → 2025-09-30 | 16.2 | 12 | 69% | +7805% | +547% | 43% | -69% | -13% | +233% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 5 | 66% | +5612% | +520% | 45% | -82% | -17% | +294% | +43% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 6% | +5138% | -10% | -3% | -59% | -16% | +7% | +5736% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 65% | +5097% | +788% | 55% | -85% | +1% | +191% | +26% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 5 | 35% | +3256% | +615% | 56% | -66% | -22% | +886% | +29% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 5 | 21% | +3046% | +301% | 40% | -85% | -29% | +159% | +80% |
| NVDA | 2017-12-27 → 2026-11-30 | 8.9 | 3 | 51% | +3037% | -34% | -12% | -66% | -35% | +30% | +608% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 36% | +2740% | -2% | -1% | -54% | -18% | +74% | +40% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 6 | 82% | +2474% | +763% | 66% | -38% | -26% | +548% | +29% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 7 | 51% | +1647% | -46% | -21% | -60% | -44% | +42% | +83% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| 0175.HK | 2009-04-16 → 2019-03-29 | 9.9 | 3 | 31% | +1572% | +252% | 45% | -71% | -27% | +275% | +190% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 53% | +1572% | +124% | 29% | -51% | -27% | +77% | +17% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 9 | 26% | +1563% | +63% | 17% | -76% | -16% | +171% | +11% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 69% | +1495% | +505% | 65% | -51% | -14% | +574% | +11% |
| 0669.HK | 2009-08-12 → 2022-07-29 | 13.0 | 4 | 17% | +1490% | -50% | -25% | -57% | -23% | -3% | +144% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 63% | +1479% | +415% | 59% | -70% | -8% | +142% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 53% | +1471% | +156% | 34% | -61% | -35% | +177% | +65% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 6 | 30% | +1443% | +121% | 29% | -48% | -16% | +105% | +37% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 2 | 64% | +1331% | +108% | 28% | -48% | +15% | +81% | +588% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 23% | +1205% | +43% | 14% | -38% | -3% | +47% | +812% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 14% | +1156% | +36% | 12% | -44% | -5% | +23% | +348% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 37%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +31.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 55% | +9097% | +667% | 45% | -64% | -11% | +230% | +53% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 43% | +7747% | +42% | 8% | -69% | -28% | +74% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 51% | +5612% | +184% | 26% | -82% | -17% | +115% | +58% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 4% | +5138% | -26% | -8% | -59% | -16% | -11% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 39% | +3634% | -34% | -12% | -66% | -17% | +13% | +230% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 32% | +3268% | +52% | 12% | -64% | -17% | +139% | +24% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 7 | 32% | +2783% | +126% | 24% | -59% | -13% | +69% | +22% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 31% | +2740% | -22% | -7% | -54% | -28% | +42% | +23% |
| 0669.HK | 2009-08-12 → 2021-12-29 | 12.4 | 4 | 10% | +2671% | -33% | -12% | -57% | -20% | +4% | +215% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 15 | 50% | +2474% | +77% | 18% | -38% | -26% | +80% | +17% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| BKNG | 2008-05-30 → 2023-10-25 | 15.4 | 5 | 31% | +1991% | +362% | 50% | -66% | -22% | +386% | +26% |
| 0175.HK | 2009-04-16 → 2018-09-28 | 9.5 | 3 | 27% | +1646% | +268% | 46% | -71% | -27% | +275% | +190% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 54% | +1578% | +259% | 45% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 53% | +1572% | +124% | 29% | -51% | -27% | +77% | +17% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 9 | 18% | +1563% | +84% | 22% | -76% | -16% | +78% | +9% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 58% | +1447% | +271% | 48% | -56% | -16% | +108% | +32% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 67% | +1381% | +72% | 20% | -62% | -45% | +340% | +32% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 43% | +1363% | +286% | 50% | -61% | -5% | +261% | +100% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 55% | +1331% | +22% | 8% | -48% | +2% | +15% | +329% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 19% | +1205% | +54% | 17% | -38% | -3% | +59% | +746% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 16% | +1177% | +18% | 7% | -64% | -16% | +55% | +48% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 41%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +31.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 43% | +7747% | +42% | 8% | -69% | -28% | +74% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 49% | +5612% | +440% | 42% | -82% | -17% | +173% | +69% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 2 | 4% | +4658% | -33% | -10% | -59% | -19% | -16% | +6967% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 32% | +3268% | +52% | 12% | -64% | -17% | +139% | +24% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 31% | +2783% | +62% | 14% | -59% | -20% | +69% | +30% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 31% | +2740% | -22% | -7% | -54% | -28% | +42% | +23% |
| 0669.HK | 2009-08-12 → 2021-12-29 | 12.4 | 4 | 10% | +2671% | -33% | -12% | -57% | -20% | +4% | +215% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 15 | 50% | +2474% | +77% | 18% | -38% | -26% | +80% | +17% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| BKNG | 2008-05-30 → 2023-10-25 | 15.4 | 5 | 31% | +1991% | +362% | 50% | -66% | -22% | +386% | +26% |
| 0175.HK | 2009-04-16 → 2018-08-02 | 9.3 | 3 | 26% | +1824% | +305% | 47% | -71% | -27% | +275% | +190% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 54% | +1578% | +259% | 45% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 53% | +1572% | +124% | 29% | -51% | -27% | +77% | +17% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 9 | 18% | +1563% | +84% | 22% | -76% | -16% | +78% | +9% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 57% | +1447% | +206% | 41% | -56% | -16% | +108% | +32% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 61% | +1381% | +35% | 11% | -62% | -45% | +317% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 54% | +1331% | +25% | 8% | -48% | +4% | +15% | +327% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 19% | +1205% | +54% | 17% | -38% | -3% | +59% | +746% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 33% | +1178% | +162% | 38% | -48% | -14% | +105% | +31% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 5 | 16% | +1177% | +18% | 7% | -64% | -16% | +55% | +48% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 39%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +32.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -59% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 42% | +7747% | +29% | 6% | -69% | -28% | +75% | +23% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 49% | +5612% | +527% | 45% | -82% | -17% | +173% | +48% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 61% | +5097% | +3848% | 93% | -85% | -23% | +1115% | +11% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 6% | +4658% | -30% | -9% | -59% | -19% | +5% | +726% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 28% | +3999% | -35% | -11% | -59% | -27% | +45% | +27% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 8 | 30% | +3268% | +66% | 14% | -64% | -17% | +139% | +41% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 42% | +2740% | +261% | 38% | -54% | -18% | +449% | +18% |
| 0669.HK | 2009-08-12 → 2021-12-29 | 12.4 | 4 | 10% | +2671% | -33% | -12% | -57% | -20% | +4% | +215% |
| 2313.HK | 2009-12-03 → 2021-07-28 | 11.6 | 14 | 47% | +2474% | +78% | 18% | -38% | -26% | +69% | +20% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +417% | 54% | -69% | -22% | +159% | +125% |
| BKNG | 2008-05-30 → 2023-10-25 | 15.4 | 5 | 30% | +1991% | +387% | 52% | -66% | -22% | +412% | +22% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 44% | +1826% | +81% | 20% | -51% | -27% | +83% | +17% |
| 0175.HK | 2009-04-16 → 2018-08-02 | 9.3 | 3 | 26% | +1824% | +305% | 47% | -71% | -27% | +275% | +190% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 53% | +1578% | +198% | 39% | -51% | -14% | +104% | +16% |
| 2020.HK | 2009-06-04 → 2026-12-31 | 17.6 | 11 | 20% | +1563% | +64% | 18% | -76% | -16% | +78% | +25% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +223% | 43% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| DXCM | 2013-11-13 → 2022-01-03 | 8.1 | 7 | 55% | +1447% | +267% | 47% | -56% | -16% | +96% | +33% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 57% | +1381% | +43% | 13% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 54% | +1331% | +25% | 8% | -48% | +4% | +15% | +327% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 2 | 9% | +1244% | +16% | 6% | -58% | -6% | +23% | +1054% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 5 | 36% | +1178% | +97% | 27% | -48% | -14% | +54% | +36% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 18, 2009: 32, 2010: 36, 2011: 31, 2012: 42, 2013: 34, 2014: 38, 2015: 46, 2016: 43, 2017: 41, 2018: 48, 2019: 50, 2020: 43, 2021: 53, 2022: 58, 2023: 36, 2024: 50, 2025: 57, 2026: 55. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-04-30 | 100 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| TDG | 2008-11-28 | 2025-10-31 | 100 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| MELI | 2010-12-31 | 2025-08-29 | 88 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2013-07-31 | 2026-04-30 | 85 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2020.HK | 2010-11-30 | 2022-01-31 | 78 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2025-01-31 | 78 | 2009, 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-10-30 | 78 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| 2018.HK | 2010-06-30 | 2018-07-31 | 77 | 2010, 2011, 2012, 2013, 2014, 2016, 2017, 2018 |
| NFLX | 2009-10-30 | 2019-12-31 | 77 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2025-09-30 | 74 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| 2313.HK | 2011-01-31 | 2020-02-28 | 74 | 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| SHOP.TO | 2017-12-29 | 2026-06-30 | 71 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| CPRT | 2008-11-28 | 2024-11-29 | 71 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| URI | 2012-12-31 | 2025-11-28 | 71 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| REGN | 2011-10-31 | 2023-12-29 | 61 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2023-04-28 | 59 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| PANW | 2015-07-31 | 2025-08-29 | 59 | 2015, 2016, 2022, 2023, 2024, 2025 |
| 0027.HK | 2011-02-28 | 2018-11-30 | 56 | 2011, 2012, 2013, 2014, 2018 |
| META | 2015-01-30 | 2026-02-27 | 54 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NVMI.TA | 2017-12-29 | 2026-07-31 | 54 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2017-02-28 | 2021-04-30 | 51 | 2017, 2018, 2019, 2020, 2021 |
| GILD | 2008-11-28 | 2015-12-31 | 51 | 2008, 2009, 2010, 2013, 2014, 2015 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| FTNT | 2012-06-29 | 2023-10-31 | 50 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| 2331.HK | 2010-08-31 | 2023-03-31 | 50 | 2010, 2019, 2020, 2021, 2022, 2023 |
| KLAC | 2012-08-31 | 2023-09-29 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| ISRG | 2008-11-28 | 2025-08-29 | 49 | 2008, 2009, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| ODFL | 2012-04-30 | 2023-11-30 | 47 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| HEI | 2011-10-31 | 2023-12-29 | 45 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 15, 2009: 23, 2010: 24, 2011: 18, 2012: 24, 2013: 21, 2014: 25, 2015: 39, 2016: 35, 2017: 27, 2018: 31, 2019: 33, 2020: 27, 2021: 40, 2022: 39, 2023: 14, 2024: 24, 2025: 39, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-04-30 | 93 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2010-12-31 | 2025-08-29 | 88 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NFLX | 2009-10-30 | 2019-12-31 | 77 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| 2313.HK | 2013-01-31 | 2020-02-28 | 64 | 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-10-31 | 62 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| NVDA | 2017-07-31 | 2026-10-30 | 62 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| SHOP.TO | 2018-10-31 | 2026-06-30 | 61 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2024-12-31 | 61 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| 2018.HK | 2012-05-31 | 2018-07-31 | 54 | 2012, 2013, 2014, 2016, 2017, 2018 |
| ULTA | 2010-08-31 | 2017-09-29 | 53 | 2010, 2011, 2012, 2013, 2016, 2017 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| 2020.HK | 2016-12-30 | 2022-01-31 | 47 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| MPWR | 2015-10-30 | 2022-11-30 | 45 | 2015, 2016, 2017, 2021, 2022 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| 0175.HK | 2010-11-30 | 2026-11-30 | 44 | 2010, 2011, 2017, 2018, 2019, 2025, 2026 |
| INCY | 2011-10-31 | 2017-03-31 | 42 | 2011, 2012, 2014, 2015, 2016, 2017 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| ILMN | 2008-11-28 | 2019-06-28 | 40 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| PWR | 2008-11-28 | 2026-12-31 | 38 | 2008, 2009, 2024, 2025, 2026 |
| UTHR | 2008-11-28 | 2015-10-30 | 38 | 2008, 2009, 2010, 2014, 2015 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| SMCI | 2011-09-30 | 2025-08-29 | 37 | 2011, 2012, 2015, 2016, 2024, 2025 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 36 | 2020, 2021, 2022, 2023 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| CNC | 2012-04-30 | 2016-12-30 | 35 | 2012, 2013, 2015, 2016 |
| GMAB.CO | 2015-04-30 | 2021-10-29 | 30 | 2015, 2016, 2017, 2018, 2021 |
| FTNT | 2015-11-30 | 2023-10-31 | 29 | 2015, 2016, 2021, 2022, 2023 |
| 0914.HK | 2008-11-28 | 2019-12-31 | 29 | 2008, 2009, 2012, 2019 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 16, 2011: 14, 2012: 18, 2013: 17, 2014: 20, 2015: 21, 2016: 22, 2017: 18, 2018: 23, 2019: 16, 2020: 17, 2021: 17, 2022: 17, 2023: 14, 2024: 19, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-03-29 | 47 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-09-28 | 46 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-03-31 | 2020-09-30 | 43 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 42 | 2014, 2016, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-02-28 | 42 | 2010, 2011, 2012, 2013, 2016, 2017 |
| TSLA | 2013-12-31 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 36 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| AMZN | 2008-12-31 | 2018-09-28 | 34 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| VEEV | 2017-05-31 | 2020-10-30 | 33 | 2017, 2018, 2019, 2020 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 33 | 2020, 2021, 2022, 2023 |
| MELI | 2010-12-31 | 2021-02-26 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-11-28 | 2025-06-30 | 30 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| 2018.HK | 2012-05-31 | 2018-03-30 | 28 | 2012, 2013, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| ILMN | 2008-12-31 | 2015-09-30 | 27 | 2008, 2009, 2014, 2015 |
| AAPL | 2009-03-31 | 2012-12-31 | 26 | 2009, 2010, 2011, 2012 |
| TDG | 2012-02-29 | 2016-06-30 | 25 | 2012, 2013, 2014, 2016 |
| 2313.HK | 2013-01-31 | 2018-09-28 | 24 | 2013, 2014, 2016, 2018 |
| 0168.HK | 2008-11-28 | 2010-11-30 | 23 | 2008, 2009, 2010 |
| 0027.HK | 2012-10-31 | 2014-08-29 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2015-12-31 | 23 | 2012, 2013, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| CMG | 2010-12-31 | 2012-09-28 | 22 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| 0175.HK | 2010-11-30 | 2018-08-31 | 21 | 2010, 2011, 2017, 2018 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| INCY | 2011-10-31 | 2016-07-29 | 19 | 2011, 2014, 2015, 2016 |
| TFII.TO | 2012-10-31 | 2023-04-28 | 18 | 2012, 2013, 2022, 2023 |
| CNC | 2012-07-31 | 2016-07-29 | 18 | 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| MNST | 2012-01-31 | 2016-04-29 | 18 | 2012, 2013, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 16 | 2018, 2019, 2020 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 19, 2010: 16, 2011: 14, 2012: 18, 2013: 17, 2014: 20, 2015: 21, 2016: 22, 2017: 18, 2018: 23, 2019: 16, 2020: 17, 2021: 17, 2022: 17, 2023: 14, 2024: 19, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-03-29 | 47 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-09-28 | 46 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-03-31 | 2020-09-30 | 43 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 42 | 2014, 2016, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-02-28 | 42 | 2010, 2011, 2012, 2013, 2016, 2017 |
| TSLA | 2013-12-31 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 36 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| AMZN | 2008-12-31 | 2018-09-28 | 34 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| VEEV | 2017-05-31 | 2020-10-30 | 33 | 2017, 2018, 2019, 2020 |
| 2331.HK | 2020-04-30 | 2023-03-31 | 33 | 2020, 2021, 2022, 2023 |
| MELI | 2010-12-31 | 2021-02-26 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-11-28 | 2025-06-30 | 30 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| 2018.HK | 2012-05-31 | 2018-03-30 | 28 | 2012, 2013, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| ILMN | 2008-12-31 | 2015-09-30 | 27 | 2008, 2009, 2014, 2015 |
| AAPL | 2009-03-31 | 2012-12-31 | 26 | 2009, 2010, 2011, 2012 |
| TDG | 2012-02-29 | 2016-06-30 | 25 | 2012, 2013, 2014, 2016 |
| 2313.HK | 2013-01-31 | 2018-09-28 | 24 | 2013, 2014, 2016, 2018 |
| 0168.HK | 2008-11-28 | 2010-11-30 | 23 | 2008, 2009, 2010 |
| 0027.HK | 2012-10-31 | 2014-08-29 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2015-12-31 | 23 | 2012, 2013, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| CMG | 2010-12-31 | 2012-09-28 | 22 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| 0175.HK | 2010-11-30 | 2018-08-31 | 21 | 2010, 2011, 2017, 2018 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| INCY | 2011-10-31 | 2016-07-29 | 19 | 2011, 2014, 2015, 2016 |
| TFII.TO | 2012-10-31 | 2023-04-28 | 18 | 2012, 2013, 2022, 2023 |
| CNC | 2012-07-31 | 2016-07-29 | 18 | 2012, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| MNST | 2012-01-31 | 2016-04-29 | 18 | 2012, 2013, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 16 | 2018, 2019, 2020 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 23, 2010: 20, 2011: 18, 2012: 16, 2013: 17, 2014: 16, 2015: 18, 2016: 21, 2017: 21, 2018: 22, 2019: 18, 2020: 17, 2021: 18, 2022: 23, 2023: 24, 2024: 22, 2025: 17, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 46 | 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2008-11-28 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| NFLX | 2009-10-30 | 2019-03-29 | 43 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 42 | 2014, 2015, 2016, 2017 |
| 0027.HK | 2011-02-28 | 2018-05-31 | 42 | 2011, 2012, 2013, 2014, 2018 |
| ULTA | 2010-12-31 | 2023-04-28 | 40 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| DXCM | 2014-03-31 | 2020-09-30 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2331.HK | 2019-07-31 | 2023-01-31 | 38 | 2019, 2020, 2021, 2022, 2023 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 36 | 2014, 2016, 2017, 2018 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2011, 2016, 2017 |
| REGN | 2011-10-31 | 2023-09-29 | 28 | 2011, 2012, 2013, 2023 |
| 2018.HK | 2010-06-30 | 2018-02-28 | 27 | 2010, 2011, 2013, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-11-30 | 27 | 2023, 2024, 2025, 2026 |
| PANW | 2015-07-31 | 2023-11-30 | 26 | 2015, 2016, 2022, 2023 |
| AVGO | 2014-11-28 | 2017-01-31 | 25 | 2014, 2015, 2016, 2017 |
| GILD | 2008-11-28 | 2014-10-31 | 25 | 2008, 2009, 2013, 2014 |
| ILMN | 2008-12-31 | 2015-08-31 | 24 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| MNST | 2012-01-31 | 2016-06-30 | 21 | 2012, 2015, 2016 |
| URI | 2012-12-31 | 2024-05-31 | 21 | 2012, 2013, 2014, 2022, 2023, 2024 |
| TEAM | 2018-09-28 | 2021-10-29 | 21 | 2018, 2019, 2020, 2021 |
| AXON | 2013-08-30 | 2024-08-30 | 21 | 2013, 2014, 2015, 2019, 2020, 2024 |
| APP | 2024-11-29 | 2026-06-30 | 20 | 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2021-01-29 | 20 | 2010, 2011, 2017, 2018, 2020, 2021 |
| 0175.HK | 2010-11-30 | 2018-07-31 | 20 | 2010, 2011, 2017, 2018 |
| VEEV | 2017-03-31 | 2020-09-30 | 20 | 2017, 2018, 2019, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| 2313.HK | 2011-01-31 | 2016-11-30 | 19 | 2011, 2013, 2016 |
| TWLO | 2019-04-30 | 2020-11-30 | 19 | 2019, 2020 |
| 0168.HK | 2008-11-28 | 2010-08-31 | 18 | 2008, 2009, 2010 |
| FTAI | 2023-12-29 | 2025-05-30 | 18 | 2023, 2024, 2025 |
| FTNT | 2012-06-29 | 2023-05-31 | 18 | 2012, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| CMG | 2011-04-29 | 2012-06-29 | 15 | 2011, 2012 |
| CLS.TO | 2025-08-29 | 2026-10-30 | 15 | 2025, 2026 |
| INCY | 2014-09-30 | 2015-11-30 | 15 | 2014, 2015 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 18 | 12 / 6 | 41% | 6.3% | 61% | +16.2% | +20.0% | 7 | 10 | 7 | 3 | 51 |
| 2020-02-19 | 29 | 24 / 5 | 38% | 5.7% | 66% | +21.3% | +20.7% | 10 | 19 | 10 | 7 | 22 |
| 2025-02-19 | 31 | 23 / 8 | 40% | 4.2% | 48% | +17.6% | -1.4% | 16 | 15 | 12 | 6 | 33 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 2020.HK | 5.31 (2018-06-13) | 3.33 (2018-10-16) | 37% | third | 2019-01-18, 4.07 | 1.9% | 2019-03-04, 5.37 | peak | +32.2% | yes | 2x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | 2269.HK | 4.07 (2018-06-08) | 1.95 (2019-01-03) | 52% | third | 2019-01-25, 2.72 | 2.4% | 2019-01-28, 2.64 | stop | -3.0% |  | 1x |
| 2018-08-29 | 0914.HK | 4.16 (2018-07-30) | 2.94 (2019-01-03) | 29% | third | 2019-01-29, 3.40 | 1.5% | 2019-04-08, 4.28 | peak | +25.9% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 0966.HK | 3.46 (2018-01-23) | 1.87 (2019-01-10) | 46% | third | 2019-02-25, 2.57 | 6.5% | 2019-02-28, 2.38 | stop | -7.4% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2331.HK | 2.50 (2020-01-17) | 1.48 (2020-03-18) | 41% | db | 2020-03-25, 1.80 | 15.0% | 2020-06-02, 2.54 | peak | +41.1% | yes | 2x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | 1801.HK | 4.51 (2020-02-19) | 3.34 (2020-03-16) | 26% | third | 2020-03-26, 4.10 | 8.9% | 2020-04-20, 4.55 | peak | +11.2% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | 1888.HK | 0.71 (2020-01-17) | 0.44 (2020-03-19) | 38% | third | 2020-04-09, 0.54 | 1.3% | 2020-04-15, 0.52 | stop | -3.4% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | 2020.HK | 8.74 (2020-01-16) | 5.13 (2020-03-19) | 41% | third | 2020-04-13, 6.63 | 4.4% | 2020-07-08, 8.84 | peak | +33.5% | yes | 2x |
| 2020-02-19 | 2313.HK | 12.32 (2020-01-17) | 7.69 (2020-03-23) | 38% | third | 2020-04-15, 9.63 | 4.1% | 2020-04-24, 9.16 | stop | -4.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | 1810.HK | 1.79 (2020-01-22) | 1.22 (2020-03-23) | 32% | third | 2020-05-11, 1.48 | 4.8% | 2020-06-24, 1.79 | peak | +20.7% |  | 1x |
| 2020-02-19 | 1530.HK | 1.84 (2019-04-09) | 0.79 (2020-03-23) | 57% | third | 2020-05-18, 1.15 | 0.5% | 2020-05-21, 1.12 | stop | -2.0% |  | 1x |
| 2025-02-19 | 9995.HK | 4.18 (2024-05-16) | 2.01 (2025-02-24) | 52% | third | 2025-04-09, 3.31 | 17.3% | 2025-04-15, 4.31 | peak | +30.2% |  | 1x |
| 2025-02-19 | 1209.HK | 4.46 (2024-10-07) | 3.30 (2025-02-20) | 26% | third | 2025-04-09, 4.09 | 9.8% | 2025-06-10, 4.53 | peak | +10.7% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | 2020.HK | 12.87 (2024-10-07) | 9.14 (2025-04-07) | 29% | third | 2025-04-16, 10.60 | 2.0% | 2025-10-30, 10.16 | stop | -4.1% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | 3998.HK | 0.56 (2024-10-23) | 0.42 (2025-04-07) | 26% | db | 2025-04-28, 0.47 | 6.6% | 2025-09-17, 0.56 | peak | +20.6% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2016-11-30 | +10461% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-29 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-29 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-29 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-29 | +16242% |
| PWR | 2022 | 2008-08-29 | 2008-08-29 | +2407% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2008-08-29 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-29 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | not in universe/prices | | |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2026-02-27 | – |  |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2009-08-31 | 2010-05-31 | +3070% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2015-09-30 | +737% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 795; with income statements: 794; with ≥ 40 quarters (10y): 678; median first quarter: 1999-03-31; median earnings rows: 104
- Tickers with usable quarters: 794; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
