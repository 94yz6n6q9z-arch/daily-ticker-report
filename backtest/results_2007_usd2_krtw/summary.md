# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:27 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 691 tickers with prices · 779 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8281 | +0.9% | +2.4% | +5.4% | +11.0% | 51% | +22.8% | +2.1% |
| 2 | 8877 | +0.4% | +1.4% | +2.6% | +5.6% | 52% | +17.6% | -3.3% |
| 3 | 9173 | +0.4% | +1.2% | +2.5% | +5.5% | 53% | +17.5% | -3.5% |
| 4 | 9461 | +0.4% | +1.3% | +2.6% | +5.6% | 54% | +17.6% | -3.3% |
| 5 | 9477 | +0.7% | +2.0% | +3.5% | +7.3% | 56% | +19.2% | -1.6% |
| 6 | 9484 | +0.7% | +2.0% | +4.0% | +8.4% | 56% | +20.4% | -0.5% |
| 7 | 9466 | +0.7% | +2.1% | +4.6% | +10.0% | 58% | +22.0% | +1.0% |
| 8 | 9408 | +0.8% | +2.4% | +4.8% | +9.7% | 55% | +21.7% | +0.8% |
| 9 | 9301 | +0.8% | +2.5% | +5.6% | +11.2% | 58% | +23.3% | +2.3% |
| 10 | 8932 | +1.0% | +3.4% | +7.4% | +15.1% | 58% | +27.1% | +6.2% |

Top decile minus bottom decile, 12M excess return: **+4.2 pp**; rank correlation of decile vs 12M excess: **0.61**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 86125 | 15.4% | 4.2% | 5.8% |
| Score decile 10 | 8412 | 23.6% | 7.1% | 7.9% |
| Score decile 1 | 7747 | 19.4% | 7.1% | 8.7% |
| Score top quintile ∩ buy state | 6713 | 21.4% | 6.3% | 6.7% |
| Score top decile ∩ buy state | 3515 | 23.5% | 7.6% | 8.1% |
| Financials lane top decile ∩ buy state | 490 | 12.2% | 1.2% | 7.1% |
| Current gates proxy | 10320 | 17.5% | 5.5% | 9.5% |
| Inflection (buy state + accelerating growth) | 11890 | 17.4% | 5.0% | 5.8% |
| Score top quintile ∩ buy state OR Inflection | 14720 | 17.6% | 4.9% | 5.6% |
| Buy state, any score (all tickers) | 34679 | 14.1% | 3.8% | 5.4% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.6% / 61% (n=5227)
- 2020–22: +2.5% / 46% (n=1508)
- 2023–26: +21.8% / 57% (n=1677)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 45768 | +0.9% / +0.3% | 52% | +2.4% / +1.1% | 53% | +9.5% / +2.6% | 54% | +0.1% | +0.8% |
| Caution | 22432 | +0.4% / +0.1% | 51% | +1.1% / +0.3% | 51% | +5.0% / +0.6% | 51% | -0.0% | -1.7% |
| Ignition | 11 | +1.1% / -2.4% | 45% | +4.7% / -7.7% | 27% | +20.9% / +0.6% | 50% | -0.2% | +14.5% |
| Pullback-buy | 253 | +0.8% / -0.3% | 49% | +1.0% / -0.5% | 49% | +9.3% / +1.1% | 52% | +0.4% | +2.9% |
| Breakout | 4312 | +0.4% / +0.0% | 50% | +1.6% / +0.4% | 51% | +8.1% / +1.9% | 53% | -0.0% | +2.0% |
| Confirmed trend | 32387 | +0.6% / +0.1% | 51% | +1.7% / +0.5% | 52% | +8.1% / +2.7% | 54% | +0.1% | +2.0% |
| Base | 33189 | +0.2% / +0.1% | 50% | +0.9% / +0.3% | 51% | +3.9% / +1.0% | 52% | -0.3% | -2.1% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5030 | +1.2% | +3.6% | +15.1% | 59% |
| Caution | 2836 | +0.6% | +2.4% | +11.2% | 55% |
| Pullback-buy | 52 | +3.0% | +2.7% | +8.0% | 65% |
| Breakout | 846 | +0.8% | +1.7% | +10.9% | 55% |
| Confirmed trend | 6117 | +1.1% | +3.4% | +14.4% | 58% |
| Base | 3405 | +0.7% | +2.0% | +10.1% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +9.3% | +22.0% | 0.51 | -40.2% | 45% | 3 |
| Financials lane: top quintile ∩ Buy state | +12.1% | +19.3% | 0.69 | -42.2% | 54% | 5 |
| Score top decile | +21.8% | +21.4% | 1.04 | -46.6% | 64% | 39 |
| Score top quintile ∩ Buy state | +21.8% | +21.1% | 1.05 | -40.2% | 64% | 31 |
| Score top decile ∩ Buy state | +22.3% | +22.4% | 1.02 | -49.3% | 62% | 17 |
| Score top decile ∩ Confirmed trend | +23.7% | +23.1% | 1.05 | -49.4% | 62% | 15 |
| Buy state only (all tickers) | +15.2% | +16.6% | 0.94 | -45.4% | 64% | 161 |
| Inflection (buy state + accelerating growth) | +17.7% | +19.0% | 0.96 | -45.8% | 63% | 55 |
| Score top quintile ∩ Buy state OR Inflection | +18.1% | +18.7% | 0.99 | -44.2% | 63% | 68 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.8% | +22.5% | 0.99 | -57.1% | 64% | 50 |
| 12-1 momentum top decile (all) | +23.3% | +24.0% | 1.00 | -51.4% | 68% | 61 |
| Scored universe (equal weight) | +17.7% | +18.1% | 0.99 | -44.4% | 65% | 401 |
| All tickers (equal weight) | +15.8% | +17.7% | 0.92 | -46.3% | 66% | 604 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +25.2% | +20.1% | 1.23 | -31.8% | 57% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.7% | +20.8% | 1.25 | -30.8% | 58% | 15 |
| Score top decile + NDX storm-warning regime | +23.0% | +18.2% | 1.24 | -23.4% | 57% | 39 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +20.1% | +16.9% | 1.18 | -20.3% | 58% | 55 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.3% | +14.6% | 1.23 | -19.4% | 59% | 401 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +25.7% | +20.2% | 1.24 | -30.0% | 57% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +27.1% | +20.9% | 1.26 | -29.0% | 58% | 15 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.4% | +18.2% | 1.26 | -20.3% | 57% | 39 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +20.2% | +17.0% | 1.17 | -19.3% | 58% | 55 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.4% | +14.8% | 1.23 | -22.1% | 59% | 401 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1426** across 558 tickers (1135 episodes in names with fundamentals). Median gain 184%, median length 614 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1426 | 91% | **74%** | 43% | 45% |
| Technical buy state (any) | with fundamentals | 1135 | 93% | **76%** | 45% | 46% |
| Score top quintile | with fundamentals | 1135 | 52% | **43%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1135 | 44% | **31%** | 19% | 34% |
| Current gates proxy | with fundamentals | 1135 | 41% | **27%** | 18% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1135 | 78% | **57%** | 31% | 38% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1135 | 81% | **61%** | 34% | 40% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1395): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 188 | 26% | 42% | 47% | 60% |
| 2009 | 72 | 18% | 47% | 49% | 57% |
| 2010 | 23 | 35% | 43% | 48% | 65% |
| 2011 | 23 | 30% | 74% | 74% | 83% |
| 2012 | 47 | 36% | 72% | 72% | 91% |
| 2013 | 22 | 64% | 59% | 73% | 95% |
| 2014 | 13 | 38% | 54% | 69% | 100% |
| 2015 | 13 | 62% | 100% | 100% | 100% |
| 2016 | 65 | 40% | 74% | 77% | 91% |
| 2017 | 27 | 48% | 70% | 74% | 81% |
| 2018 | 22 | 73% | 100% | 100% | 100% |
| 2019 | 46 | 57% | 70% | 78% | 91% |
| 2020 | 255 | 16% | 54% | 56% | 75% |
| 2021 | 6 | 0% | 17% | 17% | 17% |
| 2022 | 90 | 52% | 64% | 70% | 76% |
| 2023 | 62 | 42% | 71% | 74% | 89% |
| 2024 | 59 | 41% | 68% | 76% | 86% |
| 2025 | 90 | 13% | 44% | 47% | 80% |
| 2026 | 12 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-01-31 | 9% | 2022-07-29 | 37% | yes | -28% |
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2015-04-30 | 11% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2010-01-29 | 52% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2017-10-31 | 78% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 000150.KS | 2022-09-28 | 2026-06-01 | +2799% | – |  | 2025-07-31 | 9% | yes | -34% |
| 010120.KS | 2022-08-05 | 2026-05-07 | +2716% | 2023-07-31 | 48% | 2023-04-28 | 88% | yes | -41% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2012-12-31 | 7% | 2011-11-30 | 14% | yes | -14% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.4% | -41.7% | 2026-11-23 | 1.06 | 1433 | 36% | +7.3% | -2.8% | 7% | 0% | 48 / 89 | 18.6 | 32 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.6% | -40.4% | 2026-11-23 | 1.06 | 1433 | 36% | +7.3% | -2.8% | 7% | 0% | 48 / 89 | 18.6 | 32 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -37.7% | 2026-11-23 | 1.06 | 1256 | 38% | +7.7% | -2.6% | 7% | 0% | 62 / 96 | 17.8 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.3% | -32.6% | 2026-11-20 | 1.19 | 820 | 43% | +12.6% | -2.5% | 11% | 0% | 97 / 137 | 16.6 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -29.8% | 2026-11-20 | 1.20 | 820 | 43% | +12.6% | -2.5% | 11% | 0% | 97 / 137 | 16.6 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -30.1% | 2026-11-23 | 1.10 | 732 | 43% | +9.9% | -2.9% | 10% | 0% | 98 / 136 | 14.9 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -34.2% | 2026-11-20 | 1.22 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -30.4% | 2026-11-20 | 1.24 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.1% | -29.5% | 2026-11-20 | 1.20 | 660 | 47% | +17.0% | -1.2% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -35.0% | 2026-11-23 | 1.13 | 624 | 45% | +12.1% | -2.5% | 11% | 1% | 115 / 158 | 14.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.3% | -27.7% | 2025-04-07 | 1.29 | 799 | 46% | +16.4% | -2.0% | 13% | 1% | 127 / 173 | 20.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.9% | -27.7% | 2025-04-07 | 1.29 | 824 | 47% | +16.3% | -1.9% | 13% | 1% | 126 / 173 | 21.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.2% | -30.0% | 2026-11-20 | 1.19 | 654 | 49% | +30.6% | -0.7% | 17% | 4% | 190 / 325 | 31.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.0% | -31.2% | 2026-11-20 | 1.19 | 612 | 47% | +26.0% | -1.8% | 17% | 4% | 163 / 281 | 25.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.9% | -33.6% | 2026-11-20 | 1.20 | 663 | 48% | +18.9% | -0.9% | 13% | 2% | 135 / 199 | 19.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +27.1% | -32.7% | 2026-11-20 | 1.22 | 671 | 48% | +19.0% | -1.3% | 14% | 3% | 133 / 192 | 19.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.3% | -32.9% | 2026-11-20 | 1.23 | 686 | 48% | +20.0% | -0.9% | 14% | 3% | 134 / 193 | 19.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.9% | 2026-11-20 | 1.23 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.5% | -30.5% | 2019-03-06 | 1.13 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -36.4% | 2009-07-13 | 1.11 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -56.4% | 2009-07-13 | 1.00 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.0% | -31.5% | 2026-11-20 | 1.09 | 687 | 49% | +9.6% | -0.7% | 9% | 1% | 89 / 137 | 13.9 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.6% | -26.6% | 2026-11-20 | 1.20 | 675 | 47% | +12.9% | -1.7% | 13% | 2% | 108 / 159 | 15.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.9% | -30.8% | 2026-11-20 | 1.16 | 568 | 43% | +14.8% | -3.1% | 11% | 1% | 104 / 157 | 13.1 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +26.8% | -26.3% | 2026-11-20 | 1.23 | 635 | 47% | +16.1% | -1.8% | 12% | 1% | 121 / 169 | 15.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +28.7% | -28.2% | 2026-11-20 | 1.28 | 606 | 47% | +17.6% | -1.9% | 13% | 1% | 121 / 169 | 15.1 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.7% | -27.2% | 2018-12-24 | 1.22 | 553 | 46% | +16.3% | -2.3% | 12% | 1% | 117 / 168 | 13.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +27.8% | -28.2% | 2026-11-25 | 1.24 | 525 | 47% | +17.9% | -2.0% | 12% | 1% | 119 / 166 | 12.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -28.7% | 2026-11-20 | 1.37 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -29.8% | 2025-04-07 | 1.34 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +21.6% | -27.3% | 2011-11-25 | 1.12 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.9% | -28.3% | 2026-11-20 | 1.18 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.5% | -27.3% | 2011-11-25 | 1.08 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.3% | -23.2% | 2019-01-14 | 1.17 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.5% | -30.4% | 2026-11-20 | 1.34 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.3% | -30.4% | 2026-11-20 | 1.26 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.3% | -30.4% | 2026-11-20 | 1.25 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.8% | -30.4% | 2026-11-20 | 1.22 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.6% | -30.4% | 2026-11-20 | 1.24 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.3% | -30.4% | 2026-11-20 | 1.29 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.4% | -30.4% | 2026-11-20 | 1.25 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.1% | -30.4% | 2026-11-20 | 1.30 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +31.1% | -30.8% | 2020-04-01 | 1.30 | 748 | 47% | +16.5% | -1.6% | 13% | 1% | 113 / 161 | 17.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.8% | -30.4% | 2026-11-20 | 1.24 | 752 | 47% | +16.5% | -1.5% | 12% | 1% | 103 / 155 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.8% | -30.7% | 2020-04-01 | 1.31 | 752 | 47% | +16.5% | -1.5% | 12% | 1% | 103 / 155 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.2% | -30.7% | 2020-04-01 | 1.31 | 752 | 47% | +16.5% | -1.5% | 12% | 1% | 103 / 155 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.6% | -31.9% | 2020-04-01 | 1.31 | 752 | 47% | +16.5% | -1.5% | 12% | 1% | 103 / 155 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.5% | -30.4% | 2026-11-20 | 1.26 | 688 | 45% | +17.0% | -2.4% | 13% | 2% | 119 / 170 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.5% | -30.4% | 2026-11-20 | 1.38 | 688 | 45% | +17.0% | -2.4% | 13% | 2% | 119 / 170 | 17.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.8% | -30.4% | 2026-11-20 | 1.37 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +30.4% | -30.4% | 2026-11-20 | 1.22 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.7% | -30.9% | 2023-10-27 | 1.27 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +27.1% | -30.4% | 2026-11-20 | 1.19 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.8% | -30.4% | 2026-11-20 | 1.19 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.2% | -30.4% | 2026-11-20 | 1.24 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.8% | -30.4% | 2026-11-20 | 1.24 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -30.4% | 2026-11-20 | 1.36 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +40.3% | -30.9% | 2023-10-27 | 1.41 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.1% | -30.4% | 2026-11-20 | 1.33 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.3% | -30.4% | 2026-11-20 | 1.33 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.8% | -30.4% | 2026-11-20 | 1.38 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.7% | -30.4% | 2026-11-20 | 1.27 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +35.7% | -30.4% | 2026-11-20 | 1.35 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +37.5% | -30.4% | 2026-11-20 | 1.38 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.6% | -30.4% | 2026-11-20 | 1.40 | 660 | 47% | +17.0% | -1.7% | 13% | 2% | 124 / 170 | 16.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +36.6% | -28.7% | 2026-11-20 | 1.48 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.7% | -29.3% | 2023-10-26 | 1.49 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +40.1% | -33.0% | 2009-07-13 | 1.43 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +36.0% | -29.6% | 2025-04-07 | 1.46 | 889 | 49% | +20.5% | -0.7% | 14% | 1% | 125 / 168 | 22.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.0% | -29.6% | 2025-04-07 | 1.46 | 889 | 49% | +20.5% | -0.7% | 14% | 1% | 125 / 168 | 22.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.3% | -31.2% | 2026-11-20 | 1.45 | 855 | 49% | +20.7% | -0.7% | 14% | 1% | 133 / 177 | 22.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.2% | -31.2% | 2026-11-20 | 1.46 | 855 | 49% | +20.7% | -0.7% | 14% | 1% | 133 / 177 | 22.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +35.2% | -32.1% | 2026-11-20 | 1.42 | 887 | 48% | +20.3% | -1.4% | 14% | 1% | 129 / 175 | 22.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -32.1% | 2026-11-20 | 1.43 | 887 | 48% | +20.3% | -1.4% | 14% | 1% | 129 / 175 | 22.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +35.7% | -29.2% | 2023-10-26 | 1.41 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +34.6% | -29.9% | 2023-10-27 | 1.37 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +39.5% | -29.3% | 2023-10-26 | 1.48 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +37.8% | -30.0% | 2023-10-27 | 1.42 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +40.8% | -29.3% | 2023-10-26 | 1.50 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +39.1% | -30.0% | 2023-10-27 | 1.44 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.7% | -29.3% | 2023-10-26 | 1.51 | 899 | 48% | +20.1% | -1.3% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.1% | -30.0% | 2023-10-27 | 1.46 | 899 | 47% | +19.7% | -1.1% | 14% | 1% | 117 / 162 | 21.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.7% | -34.5% | 2026-11-20 | 1.20 | 784 | 47% | +16.4% | -2.0% | 12% | 2% | 126 / 170 | 19.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.5% | -30.5% | 2026-11-20 | 1.21 | 784 | 47% | +16.4% | -2.0% | 12% | 2% | 126 / 170 | 19.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -33.1% | 2026-11-23 | 1.15 | 795 | 46% | +13.0% | -2.6% | 10% | 1% | 114 / 156 | 18.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +23.7% | -50.9% | 2009-07-13 | 0.99 | 784 | 47% | +16.4% | -2.0% | 12% | 2% | 126 / 170 | 19.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.6% | -30.5% | 2026-11-20 | 1.35 | 784 | 47% | +16.4% | -2.0% | 12% | 2% | 126 / 170 | 19.7 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -39.3% | 2026-11-23 | 1.10 | 642 | 44% | +13.1% | -2.4% | 11% | 1% | 117 / 155 | 14.6 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -36.7% | 2026-11-23 | 1.09 | 642 | 44% | +13.1% | -2.4% | 11% | 1% | 117 / 155 | 14.6 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -34.6% | 2026-11-23 | 1.09 | 597 | 46% | +12.6% | -1.5% | 11% | 1% | 114 / 153 | 13.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.9% | -33.7% | 2026-11-20 | 1.20 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -31.7% | 2026-11-20 | 1.20 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.9% | 2026-11-20 | 1.20 | 710 | 47% | +16.1% | -1.1% | 13% | 1% | 122 / 173 | 18.4 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.1% | -29.2% | 2026-11-20 | 1.19 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.9% | -31.5% | 2019-03-06 | 1.09 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -31.4% | 2008-10-27 | 1.10 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.8% | -54.6% | 2008-10-27 | 1.00 | 698 | 47% | +18.0% | -1.5% | 13% | 1% | 151 / 190 | 19.6 | 32 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +25.9% | -41.3% | 2026-11-25 | 1.09 | 1038 | 35% | +7.0% | -2.9% | 7% | 0% | 52 / 91 | 13.8 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.3% | -39.7% | 2026-11-25 | 1.09 | 1038 | 35% | +7.0% | -2.9% | 7% | 0% | 52 / 91 | 13.8 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -36.8% | 2026-11-25 | 1.06 | 910 | 37% | +7.3% | -2.6% | 7% | 0% | 70 / 97 | 13.0 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -32.3% | 2026-11-20 | 1.10 | 593 | 41% | +11.3% | -3.1% | 11% | 0% | 99 / 137 | 12.0 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -31.4% | 2020-03-12 | 1.13 | 593 | 41% | +11.3% | -3.1% | 11% | 0% | 99 / 137 | 12.0 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -32.3% | 2020-04-09 | 1.02 | 525 | 40% | +9.0% | -3.9% | 10% | 0% | 96 / 134 | 10.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.1% | -33.7% | 2020-03-12 | 1.11 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -33.1% | 2020-03-12 | 1.14 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -31.1% | 2020-03-12 | 1.13 | 487 | 47% | +14.6% | -1.8% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -31.2% | 2020-04-09 | 1.04 | 451 | 44% | +10.6% | -2.9% | 11% | 0% | 109 / 152 | 10.3 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -30.0% | 2020-03-12 | 1.11 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -37.8% | 2020-03-05 | 0.99 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.2% | -34.9% | 2020-03-19 | 1.02 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.3% | -50.3% | 2008-10-09 | 0.96 | 487 | 47% | +14.6% | -1.3% | 12% | 1% | 118 / 166 | 12.1 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -27.9% | 2025-04-07 | 1.29 | 711 | 48% | +19.4% | -1.1% | 14% | 1% | 113 / 159 | 17.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.7% | -29.5% | 2025-04-07 | 1.29 | 711 | 48% | +18.9% | -1.3% | 14% | 1% | 113 / 159 | 17.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.0% | -32.5% | 2023-10-27 | 1.37 | 711 | 48% | +19.4% | -1.1% | 14% | 1% | 113 / 159 | 17.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.8% | -33.6% | 2023-10-27 | 1.34 | 711 | 48% | +18.9% | -1.3% | 14% | 1% | 113 / 159 | 17.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -30.2% | 2025-04-07 | 1.15 | 587 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 170 | 15.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.9% | -28.3% | 2025-04-07 | 1.17 | 587 | 47% | +14.1% | -1.5% | 12% | 1% | 126 / 170 | 15.0 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -30.5% | 2025-04-08 | 1.12 | 595 | 46% | +11.1% | -2.3% | 10% | 0% | 113 / 154 | 13.7 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -35.5% | 2026-11-23 | 1.04 | 471 | 45% | +11.5% | -2.9% | 10% | 1% | 114 / 152 | 10.6 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -32.6% | 2011-12-19 | 1.04 | 471 | 45% | +11.5% | -2.9% | 10% | 1% | 114 / 152 | 10.6 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -35.7% | 2011-12-19 | 0.93 | 440 | 46% | +10.5% | -3.3% | 10% | 1% | 112 / 148 | 9.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +28.9% | -30.8% | 2025-04-07 | 1.18 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -28.7% | 2025-04-07 | 1.19 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -30.4% | 2025-04-07 | 1.15 | 526 | 47% | +14.3% | -0.7% | 12% | 1% | 123 / 174 | 13.7 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.8% | 2018-12-24 | 1.17 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -33.0% | 2019-03-06 | 1.06 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.0% | -29.7% | 2008-10-27 | 1.10 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.2% | -52.4% | 2008-10-27 | 1.01 | 517 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 192 | 14.9 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +26.3% | -43.2% | 2026-11-20 | 1.12 | 1052 | 36% | +6.9% | -2.8% | 7% | 0% | 51 / 90 | 13.9 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +25.7% | -41.6% | 2026-11-20 | 1.12 | 1052 | 36% | +6.9% | -2.8% | 7% | 0% | 51 / 90 | 13.9 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -44.1% | 2026-11-20 | 1.10 | 922 | 38% | +7.2% | -2.5% | 7% | 0% | 70 / 96 | 13.1 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -32.4% | 2020-03-12 | 1.12 | 602 | 41% | +11.0% | -3.0% | 11% | 0% | 97 / 135 | 12.0 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -31.7% | 2020-03-12 | 1.15 | 602 | 41% | +11.0% | -3.0% | 11% | 0% | 97 / 135 | 12.0 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -33.2% | 2020-04-09 | 1.03 | 531 | 39% | +8.7% | -3.9% | 10% | 0% | 96 / 132 | 10.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.5% | -32.9% | 2020-03-12 | 1.13 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -32.2% | 2020-03-12 | 1.17 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -30.4% | 2020-04-09 | 1.15 | 495 | 47% | +14.7% | -1.8% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -32.5% | 2026-11-20 | 1.05 | 458 | 43% | +10.5% | -3.1% | 10% | 0% | 106 / 150 | 10.3 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -29.2% | 2020-03-12 | 1.14 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.2% | -35.9% | 2020-03-05 | 1.02 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -34.4% | 2020-03-19 | 1.05 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.6% | -50.4% | 2008-10-09 | 0.98 | 495 | 47% | +14.7% | -1.3% | 12% | 1% | 117 / 163 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -29.0% | 2025-04-07 | 1.29 | 722 | 48% | +19.1% | -1.2% | 14% | 1% | 112 / 157 | 17.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -30.3% | 2025-04-07 | 1.28 | 722 | 47% | +18.6% | -1.4% | 14% | 1% | 112 / 157 | 17.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.5% | -31.2% | 2023-10-27 | 1.37 | 722 | 48% | +19.1% | -1.2% | 14% | 1% | 112 / 157 | 17.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.3% | -32.5% | 2023-10-27 | 1.33 | 722 | 47% | +18.6% | -1.4% | 14% | 1% | 112 / 157 | 17.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.3% | -29.7% | 2025-04-07 | 1.19 | 594 | 48% | +14.2% | -0.9% | 12% | 1% | 126 / 169 | 15.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -27.9% | 2025-04-07 | 1.22 | 594 | 48% | +14.2% | -0.9% | 12% | 1% | 126 / 169 | 15.1 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -32.7% | 2026-11-20 | 1.17 | 602 | 47% | +11.5% | -1.9% | 10% | 0% | 116 / 153 | 13.8 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.8% | -34.7% | 2026-12-14 | 1.01 | 476 | 44% | +10.6% | -3.8% | 10% | 1% | 114 / 151 | 10.6 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.7% | -32.6% | 2011-12-19 | 1.02 | 476 | 44% | +10.6% | -3.8% | 10% | 1% | 114 / 151 | 10.6 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -35.7% | 2011-12-19 | 0.95 | 444 | 45% | +10.1% | -2.9% | 10% | 1% | 111 / 148 | 9.8 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +29.1% | -33.4% | 2026-11-20 | 1.20 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +28.4% | -31.5% | 2026-11-20 | 1.21 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -32.0% | 2026-11-20 | 1.18 | 532 | 48% | +14.4% | -0.7% | 12% | 1% | 123 / 172 | 13.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.1% | -29.2% | 2026-11-05 | 1.20 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.6% | 2019-03-06 | 1.09 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -29.7% | 2008-10-27 | 1.12 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +26.6% | -52.4% | 2008-10-27 | 1.03 | 524 | 48% | +17.2% | -0.5% | 13% | 2% | 151 / 190 | 14.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +25.6% | -41.8% | 2026-11-25 | 1.07 | 1017 | 35% | +6.5% | -3.0% | 6% | 0% | 51 / 90 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.0% | -40.4% | 2026-11-25 | 1.07 | 1017 | 35% | +6.5% | -3.0% | 6% | 0% | 51 / 90 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -37.4% | 2026-11-25 | 1.04 | 889 | 37% | +6.7% | -2.7% | 6% | 0% | 69 / 96 | 12.7 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.0% | -34.1% | 2026-11-20 | 1.07 | 582 | 42% | +10.4% | -3.1% | 11% | 0% | 98 / 136 | 11.7 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -32.5% | 2020-03-12 | 1.10 | 582 | 42% | +10.4% | -3.1% | 11% | 0% | 98 / 136 | 11.7 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -33.7% | 2020-04-09 | 0.99 | 511 | 41% | +8.5% | -4.1% | 10% | 0% | 96 / 133 | 10.2 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.7% | -34.6% | 2020-03-12 | 1.09 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.5% | -34.1% | 2020-03-12 | 1.12 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.2% | -31.8% | 2020-03-12 | 1.11 | 477 | 47% | +14.0% | -1.5% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -32.5% | 2020-04-09 | 1.02 | 440 | 44% | +10.5% | -3.0% | 10% | 0% | 110 / 153 | 10.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -30.8% | 2020-03-12 | 1.09 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -37.3% | 2020-05-28 | 0.98 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.0% | -35.3% | 2020-03-20 | 1.00 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.7% | -50.3% | 2008-10-09 | 0.94 | 477 | 47% | +14.0% | -1.3% | 12% | 1% | 118 / 166 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.1% | -29.5% | 2025-04-07 | 1.27 | 695 | 49% | +19.1% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -30.9% | 2025-04-07 | 1.26 | 695 | 48% | +18.7% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -30.3% | 2023-10-27 | 1.34 | 695 | 49% | +19.1% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.0% | -31.3% | 2023-10-27 | 1.31 | 695 | 48% | +18.7% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.4% | -31.3% | 2026-11-20 | 1.14 | 571 | 48% | +13.8% | -1.7% | 12% | 1% | 126 / 170 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.8% | -29.1% | 2025-04-07 | 1.16 | 571 | 48% | +13.8% | -1.7% | 12% | 1% | 126 / 170 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -31.2% | 2025-04-08 | 1.10 | 580 | 45% | +10.7% | -2.8% | 10% | 0% | 115 / 153 | 13.3 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -35.5% | 2026-11-23 | 1.01 | 457 | 46% | +10.9% | -2.3% | 10% | 1% | 117 / 153 | 10.3 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.6% | 2011-12-19 | 1.02 | 457 | 46% | +10.9% | -2.3% | 10% | 1% | 117 / 153 | 10.3 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -35.7% | 2011-12-19 | 0.90 | 427 | 47% | +9.7% | -2.6% | 10% | 1% | 115 / 149 | 9.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +28.9% | -30.8% | 2025-04-07 | 1.16 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -28.7% | 2025-04-07 | 1.17 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -30.4% | 2025-04-07 | 1.14 | 511 | 47% | +14.4% | -0.7% | 12% | 1% | 123 / 174 | 13.3 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -27.3% | 2018-12-24 | 1.15 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -32.6% | 2019-03-06 | 1.05 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.9% | -29.7% | 2008-10-27 | 1.08 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.9% | -52.4% | 2008-10-27 | 1.00 | 500 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +25.6% | -44.2% | 2026-11-20 | 1.07 | 1027 | 35% | +6.7% | -3.0% | 6% | 0% | 50 / 89 | 13.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.0% | -42.7% | 2026-11-20 | 1.07 | 1027 | 35% | +6.7% | -3.0% | 6% | 0% | 50 / 89 | 13.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -44.1% | 2026-11-20 | 1.04 | 896 | 37% | +6.9% | -2.7% | 6% | 0% | 68 / 96 | 12.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.2% | -34.5% | 2026-11-20 | 1.08 | 587 | 41% | +10.8% | -3.1% | 11% | 0% | 98 / 135 | 11.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -32.5% | 2020-03-12 | 1.11 | 587 | 41% | +10.8% | -3.1% | 11% | 0% | 98 / 135 | 11.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -33.7% | 2020-04-09 | 0.98 | 516 | 40% | +8.3% | -4.1% | 10% | 0% | 96 / 132 | 10.3 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.0% | -34.6% | 2020-03-12 | 1.10 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -34.1% | 2020-03-12 | 1.14 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.7% | -31.8% | 2020-03-12 | 1.12 | 481 | 47% | +14.5% | -1.5% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -32.5% | 2020-04-09 | 1.02 | 443 | 44% | +10.3% | -3.0% | 10% | 0% | 107 / 152 | 10.1 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -30.8% | 2020-03-12 | 1.10 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -37.2% | 2020-03-05 | 0.98 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.1% | -35.3% | 2020-03-20 | 1.01 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -50.3% | 2008-10-09 | 0.95 | 481 | 47% | +14.5% | -1.3% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.5% | -29.5% | 2025-04-07 | 1.28 | 698 | 49% | +19.4% | -0.9% | 14% | 1% | 114 / 159 | 16.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.5% | -30.9% | 2025-04-07 | 1.28 | 698 | 48% | +19.0% | -0.8% | 14% | 1% | 114 / 159 | 16.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.1% | -30.3% | 2023-10-27 | 1.37 | 698 | 49% | +19.4% | -0.9% | 14% | 1% | 114 / 159 | 16.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.1% | -31.3% | 2023-10-27 | 1.34 | 698 | 48% | +19.0% | -0.8% | 14% | 1% | 114 / 159 | 16.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -32.4% | 2026-11-20 | 1.15 | 578 | 48% | +14.0% | -1.6% | 12% | 2% | 126 / 169 | 14.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.1% | -29.1% | 2025-04-07 | 1.17 | 578 | 48% | +14.0% | -1.6% | 12% | 2% | 126 / 169 | 14.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.1% | 2026-11-20 | 1.12 | 586 | 45% | +10.9% | -2.7% | 10% | 0% | 114 / 152 | 13.4 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -39.6% | 2026-12-14 | 1.00 | 458 | 46% | +11.3% | -2.3% | 10% | 1% | 118 / 153 | 10.3 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -36.3% | 2026-12-14 | 1.01 | 458 | 46% | +11.3% | -2.3% | 10% | 1% | 118 / 153 | 10.3 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -35.7% | 2011-12-19 | 0.90 | 428 | 47% | +10.1% | -2.4% | 10% | 1% | 116 / 149 | 9.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +28.9% | -30.9% | 2026-11-20 | 1.17 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -28.8% | 2026-11-20 | 1.18 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -30.4% | 2025-04-07 | 1.16 | 517 | 47% | +14.6% | -1.1% | 12% | 1% | 123 / 173 | 13.4 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.6% | -27.3% | 2018-12-24 | 1.16 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.8% | -32.6% | 2019-03-06 | 1.04 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.9% | -29.7% | 2008-10-27 | 1.08 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.2% | -52.4% | 2008-10-27 | 1.01 | 505 | 48% | +17.6% | -0.7% | 14% | 2% | 151 / 193 | 14.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +25.7% | -41.8% | 2026-11-25 | 1.07 | 1019 | 34% | +6.5% | -3.0% | 6% | 0% | 50 / 90 | 13.4 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.0% | -40.4% | 2026-11-25 | 1.07 | 1019 | 34% | +6.5% | -3.0% | 6% | 0% | 50 / 90 | 13.4 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -37.4% | 2026-11-25 | 1.04 | 890 | 37% | +6.7% | -2.8% | 7% | 0% | 69 / 96 | 12.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.1% | -34.1% | 2026-11-20 | 1.07 | 583 | 42% | +10.4% | -3.1% | 11% | 0% | 98 / 135 | 11.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -32.5% | 2020-03-12 | 1.10 | 583 | 42% | +10.4% | -3.1% | 11% | 0% | 98 / 135 | 11.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -33.7% | 2020-04-09 | 1.00 | 512 | 40% | +8.5% | -4.1% | 10% | 0% | 96 / 133 | 10.2 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.7% | -34.6% | 2020-03-12 | 1.09 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.5% | -34.1% | 2020-03-12 | 1.12 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.2% | -31.8% | 2020-03-12 | 1.11 | 478 | 47% | +13.9% | -1.5% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -32.5% | 2020-04-09 | 1.02 | 441 | 44% | +10.3% | -3.0% | 10% | 0% | 109 / 152 | 10.1 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -30.8% | 2020-03-12 | 1.09 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -37.3% | 2020-05-28 | 0.98 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.0% | -35.3% | 2020-03-20 | 1.00 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.8% | -50.3% | 2008-10-09 | 0.94 | 478 | 47% | +13.9% | -1.4% | 12% | 1% | 118 / 165 | 11.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.1% | -29.5% | 2025-04-07 | 1.27 | 696 | 49% | +19.0% | -1.0% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -30.9% | 2025-04-07 | 1.26 | 696 | 48% | +18.6% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -30.3% | 2023-10-27 | 1.34 | 696 | 49% | +19.0% | -1.0% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.0% | -31.3% | 2023-10-27 | 1.31 | 696 | 48% | +18.6% | -0.9% | 14% | 1% | 114 / 159 | 16.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -31.3% | 2026-11-20 | 1.14 | 571 | 48% | +13.8% | -1.7% | 12% | 1% | 126 / 170 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.9% | -28.5% | 2025-04-07 | 1.16 | 571 | 48% | +13.8% | -1.7% | 12% | 1% | 126 / 170 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -30.7% | 2025-04-08 | 1.11 | 580 | 45% | +10.6% | -2.8% | 10% | 0% | 115 / 153 | 13.3 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -35.5% | 2026-11-23 | 1.01 | 457 | 46% | +10.9% | -2.3% | 9% | 1% | 117 / 152 | 10.3 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -32.6% | 2011-12-19 | 1.02 | 457 | 46% | +10.9% | -2.3% | 9% | 1% | 117 / 152 | 10.3 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -35.7% | 2011-12-19 | 0.90 | 427 | 47% | +9.7% | -2.6% | 10% | 1% | 115 / 148 | 9.4 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +28.9% | -30.5% | 2025-04-07 | 1.16 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.9% | -28.3% | 2025-04-07 | 1.17 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -30.1% | 2025-04-07 | 1.14 | 512 | 47% | +14.3% | -0.9% | 12% | 1% | 123 / 173 | 13.3 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.6% | -27.3% | 2018-12-24 | 1.15 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -32.6% | 2019-03-06 | 1.04 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.9% | -29.7% | 2008-10-27 | 1.08 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.9% | -52.4% | 2008-10-27 | 0.99 | 501 | 48% | +17.4% | -0.7% | 14% | 2% | 151 / 193 | 14.5 | 23 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +28.0% | -43.0% | 2026-11-25 | 1.15 | 1047 | 34% | +7.6% | -3.3% | 7% | 0% | 47 / 87 | 13.3 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.6% | -41.8% | 2026-11-25 | 1.14 | 1047 | 34% | +7.6% | -3.3% | 7% | 0% | 47 / 87 | 13.3 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -40.0% | 2026-11-25 | 1.17 | 897 | 37% | +8.2% | -2.8% | 8% | 0% | 66 / 95 | 12.6 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.7% | -34.8% | 2026-11-20 | 1.23 | 594 | 43% | +13.2% | -2.9% | 12% | 1% | 96 / 133 | 11.7 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.3% | -32.2% | 2026-11-20 | 1.23 | 594 | 43% | +13.2% | -2.9% | 12% | 1% | 96 / 133 | 11.7 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.6% | 2025-04-07 | 1.12 | 518 | 42% | +9.8% | -3.3% | 10% | 0% | 97 / 133 | 10.3 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.6% | -33.7% | 2026-11-20 | 1.25 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.3% | -29.7% | 2026-11-20 | 1.26 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.4% | -29.1% | 2025-04-07 | 1.22 | 492 | 45% | +17.0% | -2.5% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -29.6% | 2025-04-08 | 1.16 | 454 | 43% | +11.9% | -3.1% | 11% | 1% | 112 / 151 | 10.1 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.8% | -27.7% | 2018-12-24 | 1.24 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.0% | -32.4% | 2019-03-06 | 1.13 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.0% | -35.6% | 2009-07-06 | 1.16 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.2% | -54.9% | 2009-07-06 | 1.07 | 492 | 46% | +17.0% | -2.7% | 13% | 2% | 119 / 162 | 11.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -29.7% | 2026-11-20 | 1.35 | 720 | 48% | +21.1% | -1.6% | 15% | 1% | 117 / 159 | 16.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.6% | -29.8% | 2025-04-07 | 1.33 | 720 | 47% | +20.7% | -1.4% | 14% | 1% | 117 / 159 | 16.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.1% | -29.7% | 2026-11-20 | 1.43 | 720 | 48% | +21.1% | -1.6% | 15% | 1% | 117 / 159 | 16.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.3% | -29.8% | 2025-04-07 | 1.40 | 720 | 47% | +20.7% | -1.4% | 14% | 1% | 117 / 159 | 16.9 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.9% | -34.8% | 2026-11-20 | 1.24 | 596 | 44% | +15.7% | -3.9% | 13% | 3% | 120 / 163 | 14.3 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.3% | -30.9% | 2026-11-20 | 1.24 | 596 | 44% | +15.7% | -3.9% | 13% | 3% | 120 / 163 | 14.3 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -31.2% | 2026-12-31 | 1.19 | 598 | 43% | +12.3% | -3.8% | 11% | 1% | 109 / 149 | 13.1 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -36.8% | 2026-11-23 | 1.09 | 462 | 44% | +13.4% | -3.3% | 11% | 1% | 110 / 149 | 10.2 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.8% | -34.1% | 2026-11-23 | 1.08 | 462 | 44% | +13.4% | -3.3% | 11% | 1% | 110 / 149 | 10.2 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -33.2% | 2011-11-25 | 1.08 | 427 | 46% | +12.9% | -2.6% | 11% | 1% | 110 / 148 | 9.6 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +31.7% | -30.7% | 2016-02-09 | 1.27 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.1% | -29.9% | 2016-02-09 | 1.27 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -29.7% | 2023-05-02 | 1.25 | 525 | 47% | +16.6% | -1.1% | 13% | 2% | 122 / 168 | 13.2 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.9% | -28.2% | 2018-12-24 | 1.25 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.4% | -31.5% | 2019-03-06 | 1.15 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -29.9% | 2008-10-27 | 1.18 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +28.1% | -52.4% | 2008-10-27 | 1.08 | 512 | 47% | +19.1% | -1.0% | 14% | 2% | 151 / 186 | 14.3 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.0% | -42.8% | 2026-11-25 | 1.14 | 1001 | 34% | +7.3% | -3.3% | 7% | 0% | 46 / 87 | 12.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.7% | -41.5% | 2026-11-25 | 1.13 | 1001 | 34% | +7.3% | -3.3% | 7% | 0% | 46 / 87 | 12.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -39.8% | 2026-11-25 | 1.16 | 855 | 37% | +7.9% | -2.8% | 7% | 0% | 64 / 95 | 12.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.4% | -34.9% | 2026-11-20 | 1.21 | 574 | 43% | +12.7% | -2.9% | 12% | 1% | 94 / 132 | 11.2 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.3% | -32.4% | 2026-11-20 | 1.21 | 574 | 43% | +12.7% | -2.9% | 12% | 1% | 94 / 132 | 11.2 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.0% | 2025-04-07 | 1.12 | 498 | 42% | +9.8% | -3.7% | 11% | 0% | 97 / 132 | 9.9 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.5% | -31.6% | 2026-11-20 | 1.21 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -28.6% | 2026-11-20 | 1.23 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -29.2% | 2025-04-07 | 1.19 | 471 | 45% | +15.7% | -2.4% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -29.8% | 2025-04-08 | 1.15 | 433 | 43% | +11.8% | -3.3% | 12% | 1% | 112 / 151 | 9.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.9% | -27.7% | 2018-12-24 | 1.19 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -32.3% | 2019-03-06 | 1.07 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.0% | -35.6% | 2009-07-06 | 1.12 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.6% | -54.9% | 2009-07-06 | 1.04 | 471 | 45% | +15.6% | -2.6% | 13% | 2% | 119 / 162 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -29.0% | 2025-04-07 | 1.33 | 697 | 47% | +20.3% | -1.6% | 15% | 1% | 118 / 160 | 16.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.7% | -30.0% | 2025-04-07 | 1.31 | 697 | 47% | +20.0% | -1.2% | 14% | 1% | 118 / 160 | 16.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.3% | -29.1% | 2023-10-26 | 1.41 | 697 | 47% | +20.3% | -1.6% | 15% | 1% | 118 / 160 | 16.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.5% | -30.0% | 2025-04-07 | 1.38 | 697 | 47% | +20.0% | -1.2% | 14% | 1% | 118 / 160 | 16.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -33.5% | 2026-11-20 | 1.20 | 565 | 44% | +14.7% | -3.8% | 12% | 3% | 123 / 164 | 13.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.6% | -30.0% | 2026-11-20 | 1.20 | 565 | 44% | +14.7% | -3.8% | 12% | 3% | 123 / 164 | 13.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -30.7% | 2026-11-23 | 1.17 | 567 | 43% | +12.0% | -3.6% | 11% | 1% | 111 / 149 | 12.5 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.1% | -36.9% | 2026-11-23 | 1.11 | 440 | 45% | +13.4% | -3.0% | 11% | 1% | 110 / 150 | 9.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.8% | -34.0% | 2026-11-23 | 1.10 | 440 | 45% | +13.4% | -3.0% | 11% | 1% | 110 / 150 | 9.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -32.4% | 2026-12-21 | 1.10 | 406 | 47% | +12.7% | -2.6% | 12% | 1% | 110 / 149 | 9.2 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.5% | -30.9% | 2025-04-07 | 1.24 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -29.9% | 2016-02-09 | 1.23 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -29.6% | 2023-04-26 | 1.23 | 500 | 46% | +16.5% | -1.6% | 13% | 1% | 122 / 167 | 12.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -27.6% | 2018-12-24 | 1.21 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -31.0% | 2019-03-06 | 1.10 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.6% | -29.9% | 2008-10-27 | 1.14 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.8% | -52.4% | 2008-10-27 | 1.06 | 487 | 47% | +18.5% | -1.2% | 14% | 2% | 151 / 185 | 13.5 | 23 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +32.4% | +21.7% | +19.4% | +21.7% | +21.7% | +21.7% | +25.3% | +25.3% | +23.5% |
| 2010 | +40.4% | +50.5% | +50.5% | +50.5% | +50.5% | +50.5% | +42.0% | +42.0% | +12.8% |
| 2011 | -0.5% | +0.1% | +0.1% | +0.1% | +0.1% | +0.1% | +3.7% | +3.7% | -0.0% |
| 2012 | +17.5% | +11.7% | +11.7% | +11.7% | +11.3% | +11.7% | +21.4% | +24.5% | +13.4% |
| 2013 | +56.5% | +52.5% | +52.5% | +52.5% | +52.5% | +52.5% | +62.1% | +65.3% | +29.6% |
| 2014 | +17.0% | +19.5% | +19.4% | +19.5% | +19.5% | +19.5% | +22.0% | +21.9% | +11.4% |
| 2015 | +20.6% | +22.7% | +22.2% | +22.7% | +22.7% | +22.7% | +25.2% | +25.3% | -0.7% |
| 2016 | +12.6% | +4.4% | +11.6% | +2.1% | +2.1% | +2.1% | +10.5% | +9.5% | +9.5% |
| 2017 | +73.3% | +62.8% | +66.7% | +60.3% | +60.3% | +60.3% | +83.4% | +84.5% | +19.4% |
| 2018 | +16.3% | +24.5% | +23.7% | +28.1% | +26.7% | +28.1% | +22.7% | +22.7% | -6.2% |
| 2019 | +46.3% | +16.0% | +16.0% | +16.0% | +16.0% | +16.0% | +46.9% | +45.1% | +28.9% |
| 2020 | +109.3% | +79.1% | +81.8% | +76.3% | +90.5% | +76.3% | +138.2% | +134.3% | +16.3% |
| 2021 | +33.7% | +55.9% | +55.9% | +57.4% | +57.4% | +57.6% | +33.2% | +33.8% | +26.9% |
| 2022 | -14.4% | -13.7% | -13.7% | -15.0% | -15.0% | -15.0% | -15.2% | -15.2% | -19.4% |
| 2023 | +36.7% | +55.7% | +55.1% | +49.3% | +49.3% | +49.3% | +39.8% | +43.3% | +24.2% |
| 2024 | +33.4% | +44.9% | +43.1% | +48.7% | +48.7% | +48.7% | +28.9% | +32.3% | +23.3% |
| 2025 | +34.9% | +23.8% | +25.7% | +25.7% | +25.7% | +25.6% | +25.5% | +19.0% | +16.4% |
| 2026 | +18.4% | +27.5% | +25.6% | +24.3% | +24.1% | +24.3% | +29.6% | +16.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -5.6% | -5.6% | -5.6% | -5.6% | -5.6% | -4.5% | -4.5% | -38.5% |
| 2009 | +36.3% | +28.3% | +28.3% | +28.3% | +28.3% | +28.3% | +30.2% | +30.2% | +23.5% |
| 2010 | +40.0% | +48.5% | +48.5% | +48.5% | +48.5% | +48.5% | +48.9% | +45.5% | +12.8% |
| 2011 | +0.3% | +0.8% | +0.8% | +0.8% | +0.8% | +0.8% | +16.0% | +16.7% | -0.0% |
| 2012 | +18.6% | +17.7% | +19.2% | +17.7% | +17.7% | +17.7% | +24.0% | +28.5% | +13.4% |
| 2013 | +53.8% | +62.6% | +62.6% | +62.6% | +62.1% | +62.6% | +55.2% | +55.0% | +29.6% |
| 2014 | +20.7% | +20.1% | +20.1% | +20.1% | +20.1% | +20.1% | +19.8% | +21.5% | +11.4% |
| 2015 | +17.4% | +18.5% | +18.6% | +19.0% | +19.0% | +19.0% | +19.0% | +19.2% | -0.7% |
| 2016 | +13.2% | +11.4% | +15.8% | +11.4% | +11.4% | +11.4% | +15.0% | +13.6% | +9.5% |
| 2017 | +66.4% | +58.8% | +59.8% | +58.8% | +58.9% | +58.8% | +80.7% | +80.7% | +19.4% |
| 2018 | +9.5% | +20.7% | +23.0% | +24.8% | +23.8% | +24.8% | +12.1% | +16.7% | -6.2% |
| 2019 | +46.5% | +34.8% | +34.8% | +34.3% | +34.3% | +34.3% | +54.2% | +50.6% | +28.9% |
| 2020 | +106.6% | +90.1% | +90.3% | +81.0% | +99.1% | +82.4% | +118.4% | +113.9% | +16.3% |
| 2021 | +29.0% | +40.7% | +39.8% | +40.8% | +38.8% | +38.2% | +27.3% | +27.1% | +26.9% |
| 2022 | -15.1% | -14.4% | -14.4% | -15.2% | -15.2% | -15.2% | -16.1% | -16.1% | -19.4% |
| 2023 | +38.4% | +56.7% | +63.8% | +50.5% | +50.5% | +50.5% | +36.4% | +41.3% | +24.2% |
| 2024 | +48.6% | +45.5% | +45.9% | +48.4% | +48.4% | +48.4% | +50.3% | +53.3% | +23.3% |
| 2025 | +37.7% | +28.2% | +31.6% | +29.0% | +26.6% | +29.3% | +31.1% | +24.9% | +16.4% |
| 2026 | +2.8% | +15.6% | +5.4% | +18.6% | +15.3% | +18.6% | +12.5% | +5.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +32.1% | +21.8% | +19.7% | +21.8% | +21.8% | +21.8% | +25.6% | +25.6% | +23.5% |
| 2010 | +40.8% | +49.8% | +49.8% | +49.8% | +49.8% | +49.8% | +41.8% | +41.8% | +12.8% |
| 2011 | -1.0% | -1.0% | -1.0% | -1.0% | -1.0% | -1.0% | +3.1% | +3.6% | -0.0% |
| 2012 | +19.4% | +11.8% | +11.8% | +11.8% | +11.3% | +11.8% | +22.5% | +25.7% | +13.4% |
| 2013 | +60.1% | +53.2% | +53.2% | +53.2% | +53.2% | +53.2% | +68.2% | +71.2% | +29.6% |
| 2014 | +22.7% | +27.7% | +27.5% | +27.7% | +27.7% | +27.7% | +32.5% | +32.0% | +11.4% |
| 2015 | +22.1% | +24.2% | +23.9% | +24.2% | +24.2% | +24.2% | +28.6% | +28.8% | -0.7% |
| 2016 | +10.1% | +1.8% | +9.0% | -0.0% | +0.0% | -0.0% | +7.2% | +6.4% | +9.5% |
| 2017 | +75.2% | +63.5% | +69.7% | +61.4% | +61.4% | +61.4% | +83.7% | +84.6% | +19.4% |
| 2018 | +16.5% | +25.6% | +24.0% | +29.4% | +27.9% | +29.4% | +24.0% | +23.7% | -6.2% |
| 2019 | +45.5% | +15.3% | +15.3% | +15.3% | +15.3% | +15.3% | +45.9% | +43.9% | +28.9% |
| 2020 | +114.6% | +84.7% | +87.1% | +82.2% | +95.6% | +82.3% | +144.8% | +141.1% | +16.3% |
| 2021 | +33.7% | +56.2% | +56.2% | +56.5% | +56.2% | +57.3% | +33.2% | +34.7% | +26.9% |
| 2022 | -14.7% | -13.8% | -13.8% | -15.2% | -15.2% | -15.2% | -15.5% | -15.5% | -19.4% |
| 2023 | +35.3% | +55.1% | +54.2% | +48.5% | +48.5% | +48.5% | +38.5% | +41.7% | +24.2% |
| 2024 | +31.9% | +40.9% | +39.3% | +44.6% | +44.6% | +44.6% | +28.3% | +31.7% | +23.3% |
| 2025 | +33.8% | +21.3% | +23.1% | +23.4% | +23.4% | +23.4% | +24.2% | +15.9% | +16.4% |
| 2026 | +27.9% | +26.8% | +24.2% | +23.0% | +22.8% | +23.0% | +38.0% | +17.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +3.2% | +51.8% | +139.9% | +35.5% | +68.8% |  | +59.8% |
| G15.Q75.G67 | daily | monthly EW | storm | +3.2% | +53.3% | +137.6% | +37.6% | +63.7% |  | +59.1% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +22.9% | +52.7% | +156.0% | +36.8% | +72.8% |  | +68.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +22.9% | +54.4% | +150.1% | +36.5% | +67.5% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +22.8% | +56.4% | +154.0% | +36.4% | +90.5% |  | +72.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +22.8% | +57.2% | +149.5% | +37.9% | +84.8% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +9.5% | +53.5% | +149.2% | +38.5% | +80.9% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +22.0% | +65.2% | +146.0% | +35.9% | +75.2% |  | +68.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +21.8% | +64.5% | +149.0% | +35.9% | +74.5% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.0% | +59.4% | +115.9% | +40.5% | +77.0% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +19.1% | +59.6% | +131.8% | +41.6% | +82.1% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +19.3% | +59.5% | +147.2% | +42.5% | +92.1% |  | +72.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +19.3% | +58.4% | +139.9% | +41.9% | +85.1% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +18.8% | +58.2% | +144.2% | +38.5% | +89.5% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.4% | +38.1% | +106.8% | +33.7% | +68.3% |  | +53.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.0% | +20.9% | +70.7% | +29.6% | +52.1% |  | +39.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +23.3% | +42.5% | +116.6% | +34.2% | +74.1% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +23.4% | +66.9% | +172.8% | +45.5% | +97.6% |  | +81.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +26.9% | +27.0% | +90.0% | +28.7% | +56.8% |  | +45.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +30.1% | +34.1% | +108.5% | +37.4% | +53.2% |  | +52.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +30.1% | +27.0% | +82.1% | +28.3% | +56.8% |  | +44.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +22.8% | +27.9% | +115.2% | +28.2% | +49.6% |  | +48.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +47.4% | +94.6% | +269.3% | +47.2% | +138.6% |  | +119.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +40.5% | +67.9% | +160.8% | +29.0% | +98.8% |  | +79.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +37.5% | +69.7% | +154.5% | +30.5% | +85.2% |  | +75.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +22.8% | +56.8% | +123.5% | +37.9% | +74.3% |  | +63.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +22.8% | +59.4% | +139.8% | +37.9% | +78.6% |  | +67.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +22.8% | +80.5% | +174.3% | +37.9% | +102.3% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +22.8% | +61.8% | +156.8% | +37.9% | +82.8% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +22.8% | +83.1% | +193.1% | +37.9% | +106.9% |  | +88.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +22.8% | +83.7% | +187.0% | +37.9% | +110.9% |  | +88.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +22.8% | +69.3% | +147.3% | +37.9% | +72.0% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +22.8% | +97.2% | +202.1% | +37.9% | +89.6% |  | +89.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +22.8% | +98.1% | +219.1% | +37.9% | +89.4% |  | +93.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +22.8% | +100.0% | +219.0% | +37.9% | +97.1% |  | +95.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +44.1% | +57.2% | +149.5% | +33.8% | +84.8% |  | +73.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +44.1% | +94.6% | +269.3% | +33.8% | +138.6% |  | +116.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +22.8% | +94.6% | +269.3% | +37.9% | +138.6% |  | +112.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +47.4% | +57.2% | +149.5% | +47.2% | +84.8% |  | +77.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +47.4% | +57.2% | +149.5% | +80.6% | +84.8% |  | +83.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +10.0% | +57.2% | +149.5% | +37.3% | +84.8% |  | +67.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +47.4% | +57.2% | +149.5% | +47.2% | +84.8% |  | +77.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +47.4% | +57.2% | +149.5% | +76.0% | +84.8% |  | +83.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +45.7% | +57.2% | +149.5% | +57.5% | +84.8% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +45.7% | +94.6% | +269.3% | +57.5% | +138.6% |  | +121.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +45.7% | +94.6% | +269.3% | +93.3% | +138.6% |  | +128.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +8.7% | +94.6% | +269.3% | +41.1% | +138.6% |  | +110.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +45.7% | +94.6% | +269.3% | +57.5% | +138.6% |  | +121.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +45.7% | +94.6% | +269.3% | +88.4% | +138.6% |  | +127.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.7% | +56.9% | +174.1% | +53.4% | +108.5% |  | +85.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +47.5% | +59.7% | +217.6% | +75.2% | +136.1% |  | +107.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +51.6% | +71.0% | +247.8% | +82.3% | +138.6% |  | +118.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +55.5% | +82.4% | +264.0% | +86.1% | +138.6% |  | +125.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +20.7% | +51.0% | +151.6% | +37.9% | +97.1% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +20.6% | +51.3% | +148.3% | +40.2% | +89.7% |  | +70.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +21.1% | +60.7% | +172.4% | +47.5% | +102.4% |  | +80.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.5% | +84.5% | +264.3% | +74.4% | +149.5% |  | +122.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.1% | +43.5% | +142.7% | +28.6% | +73.0% |  | +62.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.8% | +44.6% | +137.5% | +28.9% | +66.8% |  | +60.3% |
| G15.Q75.G67 | month-end | drift | storm | +29.5% | +55.4% | +155.9% | +37.7% | +94.0% |  | +74.5% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.0% | +55.5% | +146.9% | +39.4% | +86.2% |  | +71.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +29.9% | +34.8% | +106.5% | +35.2% | +69.6% |  | +55.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +30.8% | +16.4% | +71.9% | +31.0% | +53.8% |  | +40.8% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +33.8% | +38.4% | +120.3% | +40.0% | +75.3% |  | +61.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +36.5% | +63.6% | +179.9% | +48.6% | +98.6% |  | +85.5% |
| Db10.U75.Dn30 | daily | drift | storm | +30.1% | +45.2% | +122.7% | +47.4% | +73.8% |  | +63.9% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +29.7% | +46.1% | +116.6% | +47.3% | +69.2% |  | +61.8% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +26.8% | +24.1% | +125.6% | +56.7% | +56.7% |  | +58.0% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +26.7% | +25.2% | +117.7% | +55.2% | +53.8% |  | +55.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +12.0% | +24.2% | +130.6% | +56.7% | +74.0% |  | +59.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.9% | +24.9% | +124.6% | +57.3% | +71.3% |  | +58.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.9% | +21.8% | +126.3% | +58.8% | +70.7% |  | +57.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.9% | +9.1% | +91.4% | +50.0% | +54.3% |  | +43.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | -5.1% | +62.4% | +42.8% | +38.2% |  | +30.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.9% | +12.5% | +107.1% | +51.8% | +58.6% |  | +48.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.9% | +32.4% | +161.4% | +66.9% | +80.8% |  | +70.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +37.9% | +123.3% | +53.9% | +91.1% |  | +65.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +37.2% | +116.5% | +54.6% | +85.6% |  | +62.8% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +37.1% | +124.2% | +41.2% | +67.7% |  | +58.8% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +36.3% | +116.6% | +42.2% | +60.4% |  | +55.8% |
| Db10.U75.Dn30 | month-end | drift | storm | +18.3% | +42.9% | +135.0% | +58.0% | +89.1% |  | +68.7% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +18.4% | +42.2% | +123.4% | +58.2% | +80.5% |  | +64.5% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +24.2% | +91.1% | +50.7% | +63.0% |  | +49.5% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +8.1% | +62.6% | +43.4% | +46.4% |  | +35.8% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +18.4% | +27.5% | +103.3% | +59.4% | +68.3% |  | +55.4% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +18.4% | +49.4% | +151.8% | +70.3% | +92.2% |  | +76.4% |
| Ab10.U75.An30 | daily | drift | storm | +28.5% | +45.6% | +122.1% | +50.1% | +73.5% |  | +63.9% |
| Ab10.U75.An30 | daily | monthly EW | storm | +27.9% | +46.4% | +115.3% | +49.8% | +71.1% |  | +62.1% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +26.4% | +21.6% | +123.7% | +55.7% | +65.0% |  | +58.5% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +26.2% | +22.6% | +115.9% | +53.9% | +62.1% |  | +56.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +10.0% | +24.3% | +128.0% | +55.8% | +77.6% |  | +59.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +9.8% | +24.9% | +122.2% | +56.7% | +75.2% |  | +57.8% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +6.5% | +21.8% | +123.7% | +57.4% | +74.1% |  | +56.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.8% | +9.1% | +89.4% | +49.3% | +57.6% |  | +43.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.8% | -5.1% | +60.7% | +42.1% | +40.9% |  | +29.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +9.8% | +12.5% | +104.9% | +54.0% | +61.9% |  | +48.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +9.8% | +32.4% | +158.6% | +69.1% | +84.9% |  | +71.0% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +18.1% | +37.9% | +120.6% | +58.6% | +87.3% |  | +64.5% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +18.1% | +37.2% | +113.5% | +60.5% | +85.1% |  | +62.9% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.6% | +35.6% | +123.3% | +38.8% | +66.4% |  | +57.1% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +21.1% | +34.8% | +115.5% | +39.3% | +63.5% |  | +54.9% |
| Ab10.U75.An30 | month-end | drift | storm | +18.3% | +43.0% | +131.7% | +64.2% | +85.2% |  | +68.5% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +18.4% | +42.2% | +120.4% | +65.3% | +79.2% |  | +65.1% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +18.4% | +24.2% | +88.5% | +57.4% | +62.8% |  | +50.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +18.4% | +8.1% | +60.4% | +49.8% | +47.2% |  | +36.8% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +18.4% | +27.5% | +100.6% | +68.3% | +68.3% |  | +56.6% |
| Ab10.U75.An30 | month-end | monthly EW | none | +18.4% | +49.4% | +148.5% | +80.4% | +91.3% |  | +77.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +30.1% | +47.9% | +127.2% | +42.5% | +75.9% |  | +64.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +29.7% | +48.8% | +122.2% | +42.5% | +70.9% |  | +62.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +26.8% | +24.2% | +130.7% | +47.2% | +64.2% |  | +58.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +26.7% | +25.2% | +124.1% | +45.4% | +61.4% |  | +56.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +12.0% | +24.3% | +131.2% | +50.1% | +79.5% |  | +59.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.9% | +24.9% | +126.2% | +50.8% | +76.9% |  | +58.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.9% | +21.8% | +124.4% | +51.2% | +75.7% |  | +56.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.9% | +9.1% | +94.5% | +44.2% | +58.5% |  | +43.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | -5.1% | +66.2% | +37.6% | +41.1% |  | +30.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.9% | +12.5% | +110.4% | +40.7% | +62.9% |  | +47.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.9% | +32.4% | +163.3% | +54.7% | +86.6% |  | +69.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +38.5% | +123.3% | +49.8% | +94.6% |  | +65.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +37.9% | +117.3% | +50.6% | +89.0% |  | +63.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +40.0% | +129.1% | +34.0% | +71.8% |  | +59.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +39.4% | +123.3% | +34.3% | +64.7% |  | +57.1% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +18.3% | +43.5% | +132.8% | +51.9% | +93.8% |  | +68.1% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +18.4% | +42.7% | +120.9% | +51.9% | +84.2% |  | +63.6% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +24.7% | +91.5% | +44.8% | +64.8% |  | +48.8% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +8.5% | +65.3% | +37.8% | +46.7% |  | +35.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +18.4% | +28.0% | +103.4% | +49.0% | +70.2% |  | +53.8% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +18.4% | +50.0% | +147.9% | +59.1% | +96.2% |  | +74.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | drift | storm | +30.1% | +47.9% | +139.7% | +42.5% | +71.9% |  | +66.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +29.7% | +48.8% | +135.4% | +42.5% | +67.1% |  | +64.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +26.8% | +24.2% | +148.1% | +47.2% | +63.1% |  | +61.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +26.7% | +25.2% | +140.0% | +45.4% | +60.4% |  | +59.5% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +12.0% | +24.3% | +147.5% | +50.1% | +79.5% |  | +62.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.9% | +24.9% | +144.5% | +50.8% | +76.9% |  | +61.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.9% | +21.8% | +142.3% | +51.2% | +75.7% |  | +60.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.9% | +9.1% | +103.5% | +44.2% | +58.5% |  | +45.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | -5.1% | +68.5% | +37.6% | +41.1% |  | +30.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.9% | +12.5% | +120.1% | +40.7% | +62.9% |  | +49.6% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.9% | +32.4% | +184.6% | +54.7% | +86.6% |  | +74.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +38.5% | +139.4% | +49.8% | +91.8% |  | +67.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +37.9% | +134.4% | +50.6% | +86.3% |  | +65.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +40.0% | +150.1% | +34.0% | +62.6% |  | +62.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +39.4% | +142.5% | +34.3% | +56.4% |  | +59.3% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | drift | storm | +18.3% | +43.5% | +145.4% | +51.9% | +89.9% |  | +69.8% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +18.4% | +42.7% | +136.2% | +51.9% | +80.9% |  | +66.0% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +24.7% | +98.2% | +44.8% | +61.9% |  | +49.6% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +8.5% | +65.7% | +37.8% | +44.1% |  | +34.9% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +18.4% | +28.0% | +113.0% | +49.0% | +67.1% |  | +55.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +18.4% | +50.0% | +171.5% | +59.1% | +92.6% |  | +78.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | drift | storm | +30.1% | +47.9% | +130.5% | +42.5% | +73.7% |  | +64.9% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | monthly EW | storm | +29.7% | +48.8% | +125.4% | +42.5% | +68.7% |  | +63.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +26.8% | +24.2% | +134.3% | +47.2% | +64.2% |  | +59.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +26.7% | +25.2% | +127.1% | +45.4% | +61.4% |  | +57.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +12.0% | +24.3% | +131.8% | +50.1% | +79.5% |  | +59.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.9% | +24.9% | +126.6% | +50.8% | +76.9% |  | +58.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +8.9% | +21.8% | +123.6% | +51.2% | +75.7% |  | +56.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.9% | +9.1% | +94.8% | +44.2% | +58.5% |  | +43.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | -5.1% | +66.5% | +37.6% | +41.1% |  | +30.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.9% | +12.5% | +110.7% | +40.7% | +62.9% |  | +47.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.9% | +32.4% | +163.7% | +54.7% | +86.6% |  | +69.9% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +38.5% | +125.5% | +49.8% | +93.7% |  | +65.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +37.9% | +118.9% | +50.6% | +88.1% |  | +63.1% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +40.0% | +129.8% | +34.0% | +71.8% |  | +59.9% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +39.4% | +123.7% | +34.3% | +64.7% |  | +57.2% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | drift | storm | +18.3% | +43.5% | +131.0% | +51.9% | +92.9% |  | +67.5% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm | +18.4% | +42.7% | +118.5% | +51.9% | +83.3% |  | +63.0% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +24.7% | +89.4% | +44.8% | +64.0% |  | +48.3% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +8.5% | +63.5% | +37.8% | +46.0% |  | +34.8% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | trend half | +18.4% | +28.0% | +101.2% | +49.0% | +69.3% |  | +53.2% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | none | +18.4% | +50.0% | +145.2% | +59.1% | +95.2% |  | +73.6% |
| Db8.Q75.Dn30 | daily | drift | storm | +22.4% | +54.3% | +166.8% | +33.6% | +68.8% |  | +69.2% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +22.7% | +55.9% | +166.2% | +34.8% | +59.4% |  | +67.8% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +11.0% | +56.7% | +198.3% | +39.3% | +62.4% |  | +73.5% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +10.9% | +58.6% | +194.1% | +38.6% | +55.8% |  | +71.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +15.5% | +57.5% | +188.6% | +39.7% | +79.2% |  | +76.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +15.2% | +58.5% | +182.5% | +41.1% | +73.5% |  | +74.2% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +1.3% | +54.6% | +180.4% | +42.5% | +70.2% |  | +69.8% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.8% | +38.9% | +132.4% | +36.8% | +56.2% |  | +55.4% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.3% | +21.3% | +90.3% | +32.5% | +39.7% |  | +38.8% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.6% | +43.7% | +143.4% | +34.7% | +60.9% |  | +59.3% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.7% | +69.0% | +208.9% | +46.2% | +83.8% |  | +84.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.7% | +57.0% | +171.2% | +36.7% | +90.4% |  | +75.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.7% | +57.8% | +166.6% | +37.9% | +82.4% |  | +73.5% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +13.9% | +45.3% | +168.6% | +28.8% | +51.5% |  | +61.6% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.4% | +47.1% | +164.4% | +28.3% | +45.6% |  | +60.0% |
| Db8.Q75.Dn30 | month-end | drift | storm | +20.7% | +64.0% | +169.4% | +37.0% | +92.1% |  | +76.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +20.6% | +64.3% | +157.9% | +37.5% | +81.5% |  | +72.4% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +20.6% | +42.1% | +114.3% | +32.7% | +64.5% |  | +54.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +20.6% | +22.5% | +77.3% | +27.9% | +48.2% |  | +39.3% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +20.6% | +46.1% | +128.8% | +35.6% | +69.8% |  | +60.2% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +20.6% | +73.2% | +192.7% | +44.4% | +93.2% |  | +84.8% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +22.4% | +53.8% | +164.8% | +37.5% | +50.5% |  | +65.8% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +22.7% | +55.6% | +164.1% | +39.1% | +45.6% |  | +65.4% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +11.0% | +55.3% | +199.0% | +43.5% | +41.1% |  | +70.0% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +10.9% | +57.2% | +194.2% | +43.2% | +40.0% |  | +69.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +15.5% | +55.9% | +188.2% | +43.1% | +62.0% |  | +73.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +15.2% | +57.3% | +181.4% | +44.8% | +59.4% |  | +71.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +1.3% | +53.3% | +178.1% | +46.7% | +57.6% |  | +67.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.8% | +37.9% | +132.4% | +40.4% | +42.1% |  | +53.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.3% | +20.4% | +91.0% | +36.1% | +25.8% |  | +36.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.6% | +42.6% | +143.4% | +38.5% | +46.3% |  | +56.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.7% | +67.7% | +207.6% | +50.2% | +68.9% |  | +82.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.7% | +55.0% | +169.0% | +41.2% | +79.3% |  | +73.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.7% | +55.9% | +164.0% | +42.9% | +73.3% |  | +71.8% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +13.9% | +50.2% | +166.5% | +34.4% | +46.9% |  | +62.4% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.4% | +51.9% | +162.2% | +34.3% | +41.0% |  | +60.7% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +20.7% | +60.9% | +167.4% | +41.7% | +80.7% |  | +74.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +20.6% | +61.4% | +155.3% | +42.6% | +71.7% |  | +70.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +20.6% | +39.6% | +113.1% | +37.6% | +53.9% |  | +52.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +20.6% | +20.3% | +77.1% | +32.5% | +37.2% |  | +37.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +20.6% | +43.5% | +127.8% | +40.6% | +58.8% |  | +58.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +20.6% | +70.1% | +190.6% | +49.7% | +82.7% |  | +82.8% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -25.8% | -21.7% | -22.0% | -28.2% | -26.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.5% | -22.6% | -20.5% | -26.4% | -24.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.0% | -22.6% | -20.6% | -26.4% | -24.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.3% | -22.5% | -24.2% | -27.0% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.8% | -22.8% | -25.2% | -26.3% | -31.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -26.4% | -23.0% | -24.8% | -27.1% | -31.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -27.5% | -23.0% | -24.0% | -27.0% | -27.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -25.8% | -22.9% | -23.0% | -27.2% | -27.5% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.4% | -18.8% | -21.3% | -23.4% | -24.2% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.6% | -14.5% | -21.3% | -20.0% | -22.6% |
| G15.Q75.G67 | trend half | -29.6% | -28.3% | -24.6% | -29.3% | -23.8% | -24.2% |
| G15.Q75.G67 | none | -51.8% | -28.9% | -34.1% | -32.3% | -27.6% | -26.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.4% | -14.8% | -20.2% | -19.7% | -19.2% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.2% | -17.0% | -21.3% | -22.4% | -24.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -19.4% | -14.8% | -25.6% | -19.7% | -19.2% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.6% | -20.9% | -18.6% | -20.4% | -13.9% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.9% | -22.4% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| Db10.U75.Dn30 | storm | -4.4% | -23.2% | -22.8% | -19.8% | -24.8% | -26.2% |
| Db10.U75.Dn30 | storm [executed one close later] | -7.2% | -24.2% | -21.3% | -20.0% | -26.7% | -24.9% |
| Db10.U75.Dn30 | storm + trend half | -2.2% | -26.1% | -19.2% | -19.8% | -22.2% | -23.8% |
| Db10.U75.Dn30 | storm + trend out | 0.0% | -29.7% | -15.7% | -19.8% | -19.8% | -23.2% |
| Db10.U75.Dn30 | trend half | -28.6% | -27.9% | -24.9% | -27.8% | -22.7% | -23.8% |
| Db10.U75.Dn30 | none | -50.3% | -26.9% | -33.7% | -31.0% | -25.7% | -26.2% |
| Ab10.U75.An30 | storm | -4.4% | -24.0% | -21.8% | -19.8% | -26.5% | -25.2% |
| Ab10.U75.An30 | storm [executed one close later] | -7.2% | -25.1% | -20.5% | -20.0% | -28.0% | -23.7% |
| Ab10.U75.An30 | storm + trend half | -2.2% | -25.8% | -18.3% | -19.8% | -24.0% | -22.5% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -28.3% | -14.8% | -19.8% | -21.5% | -21.9% |
| Ab10.U75.An30 | trend half | -28.6% | -27.6% | -24.3% | -27.8% | -24.4% | -22.5% |
| Ab10.U75.An30 | none | -50.4% | -27.6% | -33.3% | -31.0% | -27.4% | -25.2% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.8% | -26.3% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.9% | -28.0% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.8% | -23.8% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.8% | -21.3% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.0% | -24.2% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -50.3% | -27.6% | -33.7% | -34.6% | -27.2% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.8% | -26.3% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.9% | -28.0% | -25.5% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.8% | -23.8% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.8% | -21.3% | -23.4% |
| Db10x5.Q100x50.U75x100.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.0% | -24.2% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | none | -50.3% | -27.6% | -33.7% | -34.6% | -27.2% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.8% | -26.5% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.9% | -28.2% | -25.5% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.8% | -24.0% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.8% | -21.5% | -23.4% |
| Db10x3.Q100x33.U75x100.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.0% | -24.4% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | none | -50.3% | -27.6% | -33.7% | -34.6% | -27.4% | -27.0% |
| Db8.Q75.Dn30 | storm | -4.4% | -25.7% | -23.0% | -22.9% | -26.6% | -28.5% |
| Db8.Q75.Dn30 | storm [executed one close later] | -7.2% | -27.3% | -21.3% | -23.9% | -27.8% | -27.4% |
| Db8.Q75.Dn30 | storm + trend half | -2.2% | -27.7% | -18.7% | -22.9% | -24.0% | -26.1% |
| Db8.Q75.Dn30 | storm + trend out | 0.0% | -30.5% | -14.4% | -22.9% | -21.4% | -24.6% |
| Db8.Q75.Dn30 | trend half | -29.0% | -29.0% | -24.4% | -28.0% | -24.3% | -26.1% |
| Db8.Q75.Dn30 | none | -50.9% | -28.2% | -34.0% | -31.6% | -27.2% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.6% | -23.6% | -22.9% | -26.7% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.2% | -21.8% | -23.9% | -27.9% | -27.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -19.2% | -22.9% | -24.3% | -26.1% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.5% | -14.8% | -22.9% | -22.0% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -29.0% | -28.9% | -25.1% | -28.0% | -24.6% | -26.1% |
| Db8x4.Q75x50.Dn30 | none | -50.9% | -28.2% | -35.0% | -31.6% | -27.3% | -28.5% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 34%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +26.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 7 | 43% | +10682% | +643% | 43% | -64% | -24% | +287% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 39% | +7747% | +18% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 41% | +5612% | +572% | 47% | -82% | -19% | +231% | +37% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| SMCI | 2012-01-19 → 2024-04-25 | 12.3 | 4 | 19% | +4601% | +762% | 56% | -72% | -5% | +159% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 39% | +3268% | +219% | 33% | -64% | -17% | +97% | +19% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 29% | +1982% | +40% | 11% | -59% | -18% | +45% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 46% | +1826% | +96% | 23% | -51% | -19% | +83% | +17% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 4 | 30% | +1750% | +253% | 43% | -61% | -7% | +177% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 5 | 6% | +1624% | +9% | 3% | -71% | -12% | +11% | +72% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 16% | +1431% | +233% | 44% | -81% | -10% | +284% | +133% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 5 | 17% | +962% | +60% | 20% | -60% | -14% | +80% | +65% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 42%, median share of time held 44%, median round trips 7, median re-buy price vs the previous exit +20.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 7 | 43% | +10682% | +643% | 43% | -64% | -24% | +287% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 8 | 43% | +6313% | +485% | 42% | -82% | -21% | +231% | +34% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| SMCI | 2012-01-19 → 2024-04-25 | 12.3 | 4 | 19% | +4601% | +762% | 56% | -72% | -5% | +159% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 41% | +3268% | +191% | 30% | -64% | -17% | +97% | +18% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| TDG | 2008-01-03 → 2021-08-18 | 13.6 | 8 | 67% | +2931% | +861% | 66% | -63% | -10% | +255% | +12% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 30% | +1982% | +72% | 18% | -59% | -18% | +45% | +11% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 4 | 30% | +1750% | +253% | 43% | -61% | -7% | +177% | +26% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 8% | +1624% | +1% | 0% | -71% | -12% | +11% | +27% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +154% | 33% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| 196170.KQ | 2020-04-08 → 2025-12-11 | 5.7 | 4 | 18% | +1397% | +182% | 38% | -81% | -15% | +284% | +42% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 18% | +1367% | +37% | 12% | -46% | -4% | +21% | +353% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 64; median capture 39%, median share of time held 50%, median round trips 4, median re-buy price vs the previous exit +71.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 4 | 77% | +10682% | +2841% | 72% | -64% | -9% | +766% | +35% |
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 2 | 17% | +9748% | +30% | 6% | -70% | -30% | +86% | +7457% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 48% | +8125% | +449% | 39% | -63% | -18% | +197% | +75% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 5 | 75% | +5612% | +445% | 42% | -82% | -27% | +424% | +63% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 3 | 67% | +5296% | +309% | 35% | -66% | -14% | +319% | +266% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +125% | 20% | -59% | -16% | +81% | +383% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 68% | +5097% | +1086% | 63% | -85% | +3% | +234% | +19% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 42% | +3729% | +883% | 63% | -66% | -22% | +886% | +17% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 50% | +3341% | +636% | 56% | -48% | +63% | +352% | +367% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 64% | +3268% | +964% | 67% | -64% | -17% | +365% | +31% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 7 | 58% | +2383% | +7% | 2% | -60% | -44% | +42% | +70% |
| CPRT | 2009-08-18 → 2024-10-31 | 15.2 | 3 | 37% | +2246% | +285% | 43% | -44% | -8% | +334% | +174% |
| CDNS | 2012-08-21 → 2024-10-31 | 12.2 | 2 | 15% | +2050% | -0% | -0% | -32% | -7% | +7% | +2060% |
| ODFL | 2012-10-19 → 2024-01-31 | 11.3 | 2 | 35% | +1884% | +174% | 34% | -38% | +25% | +119% | +623% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 6 | 58% | +1772% | +451% | 58% | -65% | -6% | +272% | +25% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 6 | 50% | +1750% | +142% | 30% | -61% | -34% | +177% | +59% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 66% | +1668% | +439% | 59% | -70% | -9% | +175% | +16% |
| FTAI | 2019-11-05 → 2026-10-30 | 7.0 | 2 | 31% | +1665% | -22% | -8% | -73% | -34% | +19% | +2151% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 28% | +1624% | +43% | 12% | -71% | -33% | +109% | +106% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 67% | +1572% | +366% | 55% | -51% | -14% | +77% | +10% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 7 | 73% | +1495% | +601% | 70% | -51% | -14% | +602% | +12% |
| META | 2013-08-15 → 2026-03-31 | 12.6 | 8 | 61% | +1477% | +190% | 39% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| MA | 2009-08-11 → 2020-11-03 | 11.2 | 3 | 33% | +1442% | +138% | 32% | -41% | +10% | +61% | +159% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 39%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 4 | 77% | +10682% | +2841% | 72% | -64% | -9% | +766% | +35% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 40% | +8125% | +459% | 39% | -63% | -10% | +197% | +40% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 5 | 75% | +5612% | +445% | 42% | -82% | -27% | +424% | +63% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 64% | +5097% | +803% | 56% | -85% | +3% | +191% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 5 | 42% | +3990% | +951% | 63% | -66% | -22% | +886% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 50% | +3634% | -21% | -6% | -66% | -35% | +54% | +608% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 64% | +3268% | +964% | 67% | -64% | -17% | +365% | +31% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 38% | +2740% | +34% | 9% | -54% | -18% | +155% | +20% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 6 | 50% | +1750% | +142% | 30% | -61% | -34% | +177% | +59% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 59% | +1668% | +370% | 54% | -70% | -9% | +142% | +12% |
| FTAI | 2019-11-05 → 2026-10-30 | 7.0 | 2 | 31% | +1665% | -22% | -8% | -73% | -34% | +19% | +2151% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 7 | 54% | +1647% | -25% | -10% | -60% | -44% | +42% | +70% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 17% | +1624% | -27% | -11% | -71% | -33% | +11% | +138% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 59% | +1572% | +147% | 32% | -51% | -19% | +77% | +20% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 7 | 73% | +1495% | +601% | 70% | -51% | -14% | +602% | +12% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 51% | +1443% | +179% | 37% | -48% | -23% | +105% | +26% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 24% | +1250% | -17% | -7% | -58% | -26% | +23% | +90% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 2 | 30% | +1156% | +205% | 44% | -44% | -5% | +222% | +312% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 28%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +28.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 57% | +10682% | +1341% | 57% | -64% | -11% | +382% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +80% | 13% | -69% | -27% | +74% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 52% | +5612% | +136% | 21% | -82% | -27% | +130% | +41% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 57% | +5097% | +2014% | 77% | -85% | -23% | +449% | +22% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -36% | -12% | -66% | -17% | +13% | +230% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 43% | +3268% | +219% | 33% | -64% | -17% | +139% | +20% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 37% | +2783% | +61% | 14% | -59% | -18% | +45% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +25% | 7% | -54% | -18% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTNT | 2010-11-23 → 2023-09-29 | 12.8 | 12 | 56% | +1766% | +183% | 36% | -51% | -19% | +98% | +17% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 6 | 37% | +1750% | +205% | 38% | -61% | -11% | +177% | +71% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SMCI | 2012-01-19 → 2024-10-31 | 12.8 | 4 | 24% | +1638% | +206% | 39% | -75% | -5% | +158% | +42% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 12% | +1624% | +7% | 2% | -71% | -12% | +11% | +123% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| XYZ | 2016-11-08 → 2021-11-30 | 5.1 | 4 | 68% | +1588% | +96% | 24% | -62% | -45% | +401% | +32% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| 003670.KS | 2011-04-25 → 2024-04-30 | 13.0 | 2 | 16% | +1442% | +43% | 13% | -63% | +2% | +40% | +975% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 10% | +1250% | -2% | -1% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 33%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +28.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 56% | +10682% | +1360% | 57% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +80% | 13% | -69% | -27% | +74% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 51% | +5612% | +387% | 39% | -82% | -27% | +173% | +41% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 57% | +5097% | +1853% | 75% | -85% | -23% | +407% | +24% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| SMCI | 2012-01-19 → 2024-07-24 | 12.5 | 4 | 22% | +4148% | +649% | 54% | -72% | -5% | +158% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 43% | +3268% | +219% | 33% | -64% | -17% | +139% | +20% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 37% | +2783% | +16% | 4% | -59% | -20% | +45% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +25% | 7% | -54% | -18% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 12% | +1965% | +92% | 22% | -62% | +2% | +88% | +975% |
| FTNT | 2010-11-23 → 2023-09-29 | 12.8 | 12 | 56% | +1766% | +183% | 36% | -51% | -19% | +98% | +17% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 6 | 37% | +1750% | +205% | 38% | -61% | -11% | +177% | +71% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 12% | +1624% | +7% | 2% | -71% | -12% | +11% | +123% |
| XYZ | 2016-11-08 → 2021-11-30 | 5.1 | 5 | 62% | +1588% | +54% | 15% | -62% | -45% | +375% | +30% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 10% | +1250% | -2% | -1% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 57; median capture 30%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +33.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 53% | +10682% | +1115% | 53% | -64% | -11% | +307% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +64% | 11% | -69% | -27% | +75% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 51% | +5612% | +387% | 39% | -82% | -27% | +173% | +41% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 48% | +5296% | +299% | 35% | -66% | -15% | +187% | +77% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 60% | +5097% | +3192% | 88% | -85% | -23% | +884% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 10% | +4658% | +28% | 6% | -59% | -19% | +82% | +348% |
| SMCI | 2012-01-19 → 2024-07-24 | 12.5 | 4 | 21% | +4148% | +628% | 53% | -72% | -5% | +158% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 41% | +3268% | +223% | 33% | -64% | -17% | +139% | +32% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | -2% | -1% | -59% | -27% | +45% | +21% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 31% | +2436% | +339% | 46% | -66% | -22% | +312% | +21% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 12% | +1965% | +92% | 22% | -62% | +2% | +88% | +975% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 50% | +1826% | +114% | 26% | -51% | -19% | +97% | +17% |
| XPO | 2010-06-09 → 2018-08-01 | 8.1 | 5 | 32% | +1750% | +213% | 39% | -61% | -11% | +177% | +55% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 54% | +1668% | +219% | 40% | -70% | -18% | +143% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 16% | +1624% | -26% | -11% | -71% | -31% | +11% | +96% |
| XYZ | 2016-11-08 → 2021-11-30 | 5.1 | 4 | 58% | +1588% | +63% | 17% | -62% | -45% | +375% | +32% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 10% | +1367% | +15% | 5% | -46% | -4% | +18% | +448% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 57% | +1178% | +130% | 33% | -48% | -23% | +54% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 28, 2010: 30, 2011: 29, 2012: 46, 2013: 33, 2014: 35, 2015: 50, 2016: 44, 2017: 39, 2018: 40, 2019: 45, 2020: 46, 2021: 51, 2022: 59, 2023: 43, 2024: 51, 2025: 61, 2026: 56. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-28 | 2025-10-31 | 104 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-04-30 | 101 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MPWR | 2009-01-30 | 2025-01-31 | 85 | 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2013-10-31 | 2026-04-30 | 82 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NFLX | 2009-10-30 | 2020-01-31 | 79 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-08-31 | 76 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-09-30 | 74 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| AVGO | 2014-11-28 | 2026-12-31 | 73 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| CPRT | 2008-11-28 | 2024-09-30 | 70 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2026-01-30 | 67 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| REGN | 2011-10-31 | 2024-03-29 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| URI | 2012-12-31 | 2025-03-31 | 63 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| ULTA | 2010-08-31 | 2023-03-31 | 60 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| FTNT | 2012-06-29 | 2023-10-31 | 59 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NOW | 2015-04-30 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| NVMI.TA | 2017-10-31 | 2026-08-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| 068270.KS | 2011-11-30 | 2019-04-30 | 56 | 2011, 2012, 2013, 2016, 2017, 2018, 2019 |
| META | 2015-01-30 | 2026-02-27 | 54 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| KLAC | 2012-08-31 | 2023-10-31 | 52 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| ADBE | 2017-02-28 | 2021-04-30 | 51 | 2017, 2018, 2019, 2020, 2021 |
| GILD | 2008-11-28 | 2015-12-31 | 50 | 2008, 2009, 2010, 2013, 2014, 2015 |
| PWR | 2008-11-28 | 2026-12-31 | 49 | 2008, 2009, 2023, 2024, 2025, 2026 |
| NOVO-B.CO | 2011-10-31 | 2025-01-31 | 46 | 2011, 2012, 2013, 2015, 2016, 2023, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ISRG | 2008-11-28 | 2025-05-30 | 46 | 2008, 2009, 2012, 2013, 2017, 2018, 2019, 2025 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| CRM | 2008-11-28 | 2020-04-30 | 46 | 2008, 2010, 2011, 2012, 2019, 2020 |
| ODFL | 2012-05-31 | 2023-12-29 | 46 | 2012, 2013, 2015, 2022, 2023 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-12-31 | 44 | 2018, 2019, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 20, 2010: 18, 2011: 18, 2012: 26, 2013: 21, 2014: 23, 2015: 40, 2016: 35, 2017: 30, 2018: 34, 2019: 31, 2020: 31, 2021: 39, 2022: 39, 2023: 18, 2024: 31, 2025: 46, 2026: 44. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-04-30 | 101 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NFLX | 2009-10-30 | 2020-01-31 | 79 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| TDG | 2012-01-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-04-30 | 67 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NVDA | 2017-07-31 | 2026-08-31 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-01-30 | 57 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2015-07-31 | 2025-09-30 | 56 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| MPWR | 2009-01-30 | 2022-11-30 | 54 | 2009, 2015, 2016, 2017, 2018, 2021, 2022 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| PWR | 2008-11-28 | 2026-12-31 | 49 | 2008, 2009, 2023, 2024, 2025, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| 068270.KS | 2012-01-31 | 2019-04-30 | 45 | 2012, 2013, 2016, 2017, 2018, 2019 |
| CPRT | 2009-03-31 | 2020-10-30 | 45 | 2009, 2017, 2018, 2019, 2020 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-12-31 | 44 | 2018, 2019, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2019-09-30 | 43 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| INCY | 2011-10-31 | 2017-03-31 | 43 | 2011, 2012, 2014, 2015, 2016, 2017 |
| CMG | 2010-12-31 | 2022-04-29 | 42 | 2010, 2011, 2012, 2015, 2020, 2021, 2022 |
| CNC | 2012-04-30 | 2016-12-30 | 42 | 2012, 2013, 2014, 2015, 2016 |
| ADBE | 2017-12-29 | 2021-04-30 | 41 | 2017, 2018, 2019, 2020, 2021 |
| UTHR | 2008-11-28 | 2015-12-31 | 41 | 2008, 2009, 2010, 2014, 2015 |
| SMCI | 2011-09-30 | 2025-08-29 | 40 | 2011, 2012, 2015, 2016, 2024, 2025 |
| FTAI | 2018-06-29 | 2026-09-30 | 40 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| 196170.KQ | 2019-11-29 | 2026-07-31 | 38 | 2019, 2020, 2021, 2024, 2025, 2026 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| 003670.KS | 2011-11-30 | 2024-09-30 | 36 | 2011, 2012, 2022, 2023, 2024 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 35 | 2015, 2016, 2020, 2021, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 15, 2012: 16, 2013: 17, 2014: 18, 2015: 21, 2016: 19, 2017: 20, 2018: 22, 2019: 16, 2020: 17, 2021: 16, 2022: 19, 2023: 18, 2024: 21, 2025: 20, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2012-11-30 | 48 | 2008, 2009, 2010, 2011, 2012 |
| NFLX | 2009-10-30 | 2019-04-30 | 47 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| AMZN | 2008-12-31 | 2018-08-31 | 40 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 39 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| AAPL | 2008-11-28 | 2012-12-31 | 37 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 068270.KS | 2012-05-31 | 2019-02-28 | 31 | 2012, 2016, 2018, 2019 |
| 196170.KQ | 2019-11-29 | 2025-01-31 | 31 | 2019, 2020, 2021, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-02-26 | 29 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-11-30 | 27 | 2023, 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 26 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-09-30 | 26 | 2017, 2018, 2024 |
| TDG | 2012-04-30 | 2020-02-28 | 26 | 2012, 2013, 2014, 2020 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 26 | 2018, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| TFII.TO | 2012-07-31 | 2023-04-28 | 24 | 2012, 2013, 2022, 2023 |
| FTNT | 2021-12-31 | 2023-08-31 | 21 | 2021, 2022, 2023 |
| MNST | 2012-01-31 | 2016-04-29 | 21 | 2012, 2013, 2016 |
| 003670.KS | 2011-11-30 | 2024-03-29 | 20 | 2011, 2012, 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2020-08-31 | 20 | 2010, 2011, 2012, 2020 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| INCY | 2011-10-31 | 2015-11-30 | 17 | 2011, 2014, 2015 |
| UTHR | 2008-12-31 | 2014-12-31 | 16 | 2008, 2009, 2010, 2014 |
| CNC | 2012-08-31 | 2016-06-30 | 16 | 2012, 2013, 2015, 2016 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 15, 2012: 16, 2013: 17, 2014: 18, 2015: 21, 2016: 19, 2017: 20, 2018: 22, 2019: 16, 2020: 17, 2021: 16, 2022: 19, 2023: 18, 2024: 21, 2025: 20, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2012-11-30 | 48 | 2008, 2009, 2010, 2011, 2012 |
| NFLX | 2009-10-30 | 2019-04-30 | 47 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| AMZN | 2008-12-31 | 2018-08-31 | 40 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 39 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| AAPL | 2008-11-28 | 2012-12-31 | 37 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 068270.KS | 2012-05-31 | 2019-02-28 | 31 | 2012, 2016, 2018, 2019 |
| 196170.KQ | 2019-11-29 | 2025-01-31 | 31 | 2019, 2020, 2021, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-02-26 | 29 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-11-30 | 27 | 2023, 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 26 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-09-30 | 26 | 2017, 2018, 2024 |
| TDG | 2012-04-30 | 2020-02-28 | 26 | 2012, 2013, 2014, 2020 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 26 | 2018, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| TFII.TO | 2012-07-31 | 2023-04-28 | 24 | 2012, 2013, 2022, 2023 |
| FTNT | 2021-12-31 | 2023-08-31 | 21 | 2021, 2022, 2023 |
| MNST | 2012-01-31 | 2016-04-29 | 21 | 2012, 2013, 2016 |
| 003670.KS | 2011-11-30 | 2024-03-29 | 20 | 2011, 2012, 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2020-08-31 | 20 | 2010, 2011, 2012, 2020 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| INCY | 2011-10-31 | 2015-11-30 | 17 | 2011, 2014, 2015 |
| UTHR | 2008-12-31 | 2014-12-31 | 16 | 2008, 2009, 2010, 2014 |
| CNC | 2012-08-31 | 2016-06-30 | 16 | 2012, 2013, 2015, 2016 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 21, 2010: 19, 2011: 19, 2012: 20, 2013: 21, 2014: 20, 2015: 21, 2016: 19, 2017: 21, 2018: 18, 2019: 18, 2020: 19, 2021: 17, 2022: 26, 2023: 26, 2024: 22, 2025: 18, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 46 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| NVDA | 2017-04-28 | 2025-03-31 | 45 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 45 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2010-09-30 | 2023-03-31 | 44 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| BKNG | 2008-11-28 | 2012-06-29 | 40 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-02-28 | 2020-09-30 | 40 | 2014, 2015, 2016, 2019, 2020 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 39 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 38 | 2014, 2015, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-04-30 | 33 | 2017, 2018, 2022, 2023, 2024 |
| 068270.KS | 2012-05-31 | 2019-02-28 | 30 | 2012, 2016, 2017, 2018, 2019 |
| AVGO | 2014-11-28 | 2023-12-29 | 30 | 2014, 2015, 2016, 2017, 2023 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2016, 2017 |
| REGN | 2011-10-31 | 2014-02-28 | 28 | 2011, 2012, 2013, 2014 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| GILD | 2008-11-28 | 2014-10-31 | 27 | 2008, 2009, 2013, 2014 |
| TSCO | 2010-03-31 | 2013-04-30 | 25 | 2010, 2011, 2012, 2013 |
| VEEV | 2017-03-31 | 2020-09-30 | 25 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-01-29 | 24 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-07-31 | 2023-11-30 | 24 | 2015, 2016, 2022, 2023 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-08-31 | 23 | 2008, 2009, 2014, 2015 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 23 | 2018, 2024, 2025, 2026 |
| TDG | 2008-11-28 | 2020-02-28 | 22 | 2008, 2009, 2010, 2012, 2013, 2020 |
| FTNT | 2012-06-29 | 2023-04-28 | 22 | 2012, 2019, 2021, 2022, 2023 |
| AXON | 2013-10-31 | 2020-01-31 | 22 | 2013, 2014, 2015, 2019, 2020 |
| TEAM | 2018-09-28 | 2020-05-29 | 20 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 20 | 2023, 2024, 2026 |
| CMG | 2010-12-31 | 2020-08-31 | 19 | 2010, 2011, 2012, 2020 |
| MNST | 2012-01-31 | 2016-06-30 | 19 | 2012, 2013, 2015, 2016 |
| 035720.KS | 2011-04-29 | 2022-03-31 | 18 | 2011, 2021, 2022 |
| URI | 2012-12-31 | 2024-03-29 | 18 | 2012, 2013, 2014, 2022, 2023, 2024 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| FTAI | 2023-12-29 | 2025-05-30 | 17 | 2023, 2024, 2025 |
| CRDO | 2025-02-28 | 2026-10-30 | 17 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-09-30 | 16 | 2025, 2026 |
| TFII.TO | 2012-10-31 | 2023-03-31 | 16 | 2012, 2013, 2022, 2023 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 18 | 11 / 7 | 42% | 6.4% | 56% | +15.3% | +11.1% | 8 | 9 | 6 | 1 | 85 |
| 2020-02-19 | 29 | 23 / 6 | 37% | 6.2% | 66% | +21.5% | +24.4% | 10 | 19 | 10 | 7 | 22 |
| 2025-02-19 | 31 | 21 / 10 | 41% | 5.3% | 48% | +19.2% | -1.4% | 16 | 14 | 11 | 8 | 35 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 6669.TW | 4.34 (2018-06-18) | 1.61 (2018-10-11) | 63% | third | 2019-01-11, 2.69 | 6.4% | 2019-10-14, 4.39 | peak | +63.3% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 196170.KQ | 17.77 (2020-02-14) | 10.02 (2020-03-19) | 44% | third | 2020-03-31, 14.32 | 12.0% | 2020-05-04, 20.76 | peak | +45.0% |  | 1x |
| 2020-02-19 | 035420.KS | 160.88 (2020-01-16) | 110.82 (2020-03-23) | 31% | third | 2020-03-31, 135.12 | 5.6% | 2020-05-06, 168.70 | peak | +24.9% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | 035720.KS | 31.74 (2020-02-19) | 21.22 (2020-03-19) | 33% | third | 2020-04-03, 25.52 | 3.1% | 2020-05-06, 32.48 | peak | +27.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | 196170.KQ | 245.06 (2024-11-11) | 176.79 (2025-04-07) | 28% | db | 2025-04-11, 198.23 | 9.3% | 2025-05-16, 174.67 | stop | -11.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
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
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2014-11-28 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-29 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-29 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2023-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2015-04-30 | 2015-04-30 | +2597% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-29 | +16242% |
| PWR | 2022 | 2008-02-29 | 2008-08-29 | +2407% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2008-08-29 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-29 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | not in universe/prices | | |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | – |  |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2009-08-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 780; with income statements: 779; with ≥ 40 quarters (10y): 698; median first quarter: 1999-03-31; median earnings rows: 108
- Tickers with usable quarters: 779; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
