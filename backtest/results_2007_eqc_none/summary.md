# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:51 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 618 tickers with prices · 639 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8120 | +0.7% | +2.2% | +4.8% | +9.8% | 53% | +21.7% | +1.5% |
| 2 | 8372 | +0.5% | +1.4% | +2.7% | +5.7% | 54% | +17.5% | -2.7% |
| 3 | 8439 | +0.4% | +1.1% | +2.4% | +5.1% | 54% | +17.0% | -3.2% |
| 4 | 8508 | +0.5% | +1.5% | +2.9% | +6.0% | 55% | +17.9% | -2.4% |
| 5 | 8458 | +0.7% | +1.9% | +3.3% | +7.0% | 57% | +18.8% | -1.4% |
| 6 | 8396 | +0.6% | +2.0% | +3.9% | +7.7% | 57% | +19.5% | -0.7% |
| 7 | 8407 | +0.7% | +2.0% | +4.2% | +9.2% | 59% | +21.0% | +0.8% |
| 8 | 8353 | +0.7% | +2.4% | +4.8% | +9.1% | 56% | +20.9% | +0.7% |
| 9 | 8261 | +0.8% | +2.1% | +4.8% | +10.0% | 58% | +21.8% | +1.6% |
| 10 | 8023 | +1.0% | +3.4% | +7.0% | +14.7% | 58% | +26.5% | +6.3% |

Top decile minus bottom decile, 12M excess return: **+4.9 pp**; rank correlation of decile vs 12M excess: **0.64**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 78202 | 14.5% | 3.5% | 5.2% |
| Score decile 10 | 7517 | 22.9% | 6.7% | 7.9% |
| Score decile 1 | 7623 | 16.4% | 5.2% | 6.2% |
| Score top quintile ∩ buy state | 6014 | 20.2% | 5.4% | 6.7% |
| Score top decile ∩ buy state | 3150 | 22.2% | 6.9% | 8.0% |
| Financials lane top decile ∩ buy state | 443 | 10.4% | 0.9% | 5.2% |
| Current gates proxy | 9750 | 17.0% | 5.0% | 9.4% |
| Inflection (buy state + accelerating growth) | 10924 | 16.5% | 4.3% | 5.3% |
| Score top quintile ∩ buy state OR Inflection | 13452 | 16.6% | 4.1% | 5.2% |
| Buy state, any score (all tickers) | 31839 | 13.2% | 3.1% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.1% / 62% (n=4631)
- 2020–22: +2.8% / 47% (n=1362)
- 2023–26: +17.7% / 56% (n=1524)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 39697 | +0.9% / +0.4% | 52% | +2.6% / +1.3% | 54% | +9.3% / +3.5% | 55% | +0.2% | +1.2% |
| Caution | 20339 | +0.4% / +0.2% | 51% | +1.2% / +0.5% | 52% | +4.7% / +1.1% | 52% | -0.1% | -1.7% |
| Ignition | 7 | +3.0% / -2.4% | 43% | +18.9% / -3.3% | 43% | +30.5% / +4.6% | 57% | +2.3% | +25.5% |
| Pullback-buy | 177 | -0.1% / -1.3% | 45% | -0.7% / -0.8% | 48% | +4.5% / +1.3% | 53% | -0.4% | -1.6% |
| Breakout | 3909 | +0.4% / +0.1% | 51% | +1.2% / +0.3% | 51% | +7.4% / +2.4% | 54% | -0.1% | +1.5% |
| Confirmed trend | 29769 | +0.5% / +0.2% | 51% | +1.5% / +0.6% | 52% | +7.5% / +3.0% | 55% | +0.1% | +1.7% |
| Base | 30993 | +0.2% / +0.1% | 51% | +0.9% / +0.4% | 52% | +3.7% / +1.4% | 53% | -0.2% | -2.2% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4477 | +1.2% | +3.6% | +14.7% | 60% |
| Caution | 2516 | +0.6% | +2.1% | +10.9% | 56% |
| Pullback-buy | 46 | +2.9% | +3.5% | +7.9% | 66% |
| Breakout | 764 | +0.7% | +1.0% | +9.5% | 54% |
| Confirmed trend | 5499 | +0.9% | +2.9% | +13.0% | 58% |
| Base | 3039 | +0.7% | +1.9% | +9.3% | 57% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +10.4% | +26.5% | 0.49 | -48.8% | 46% | 3 |
| Financials lane: top quintile ∩ Buy state | +13.1% | +18.8% | 0.75 | -34.4% | 55% | 5 |
| Score top decile | +21.9% | +21.1% | 1.05 | -44.3% | 64% | 35 |
| Score top quintile ∩ Buy state | +18.7% | +21.3% | 0.91 | -54.9% | 63% | 28 |
| Score top decile ∩ Buy state | +21.5% | +22.0% | 1.00 | -49.3% | 63% | 15 |
| Score top decile ∩ Confirmed trend | +22.9% | +22.8% | 1.03 | -49.4% | 63% | 13 |
| Buy state only (all tickers) | +14.5% | +15.9% | 0.94 | -45.0% | 63% | 148 |
| Inflection (buy state + accelerating growth) | +17.1% | +18.4% | 0.96 | -45.8% | 61% | 51 |
| Score top quintile ∩ Buy state OR Inflection | +17.0% | +18.2% | 0.96 | -48.9% | 61% | 62 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.2% | +22.4% | 1.01 | -57.1% | 64% | 47 |
| 12-1 momentum top decile (all) | +21.8% | +22.0% | 1.01 | -50.6% | 67% | 55 |
| Scored universe (equal weight) | +17.4% | +17.7% | 1.00 | -44.5% | 66% | 364 |
| All tickers (equal weight) | +15.7% | +17.1% | 0.94 | -45.6% | 66% | 545 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.5% | +19.9% | 1.21 | -26.9% | 57% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.8% | +20.7% | 1.22 | -27.8% | 58% | 13 |
| Score top decile + NDX storm-warning regime | +23.1% | +18.4% | 1.23 | -22.7% | 57% | 35 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.6% | +16.4% | 1.18 | -19.8% | 56% | 51 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.1% | +14.3% | 1.24 | -18.9% | 60% | 364 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.9% | +19.9% | 1.22 | -24.4% | 58% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.3% | +20.7% | 1.24 | -25.3% | 58% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.6% | +18.4% | 1.25 | -22.7% | 58% | 35 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.6% | +16.5% | 1.18 | -20.4% | 56% | 51 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.1% | +14.5% | 1.23 | -22.8% | 60% | 364 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1194** across 487 tickers (941 episodes in names with fundamentals). Median gain 184%, median length 636 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1194 | 91% | **74%** | 41% | 44% |
| Technical buy state (any) | with fundamentals | 941 | 92% | **75%** | 42% | 44% |
| Score top quintile | with fundamentals | 941 | 54% | **43%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 941 | 46% | **32%** | 18% | 33% |
| Current gates proxy | with fundamentals | 941 | 45% | **30%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 941 | 80% | **59%** | 30% | 37% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 941 | 83% | **62%** | 33% | 39% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1164): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 156 | 23% | 42% | 46% | 59% |
| 2009 | 69 | 17% | 48% | 49% | 57% |
| 2010 | 18 | 50% | 56% | 61% | 61% |
| 2011 | 22 | 27% | 73% | 73% | 82% |
| 2012 | 43 | 40% | 77% | 77% | 93% |
| 2013 | 16 | 75% | 81% | 88% | 100% |
| 2014 | 10 | 40% | 60% | 70% | 100% |
| 2015 | 11 | 73% | 100% | 100% | 100% |
| 2016 | 51 | 45% | 78% | 80% | 92% |
| 2017 | 20 | 60% | 75% | 80% | 90% |
| 2018 | 21 | 71% | 100% | 100% | 100% |
| 2019 | 33 | 61% | 76% | 85% | 91% |
| 2020 | 218 | 17% | 55% | 57% | 76% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 73 | 52% | 62% | 68% | 74% |
| 2023 | 54 | 37% | 74% | 76% | 87% |
| 2024 | 41 | 46% | 63% | 73% | 83% |
| 2025 | 69 | 17% | 49% | 52% | 78% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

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
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2015-04-30 | 11% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2009-08-31 | 62% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2013-11-29 | 13% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2012-12-31 | 7% | 2011-11-30 | 14% | yes | -14% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | – |  | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| PWR | 2020-01-31 | 2026-05-06 | +1934% | – |  | 2020-10-30 | 61% | yes | -15% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +25.4% | -41.3% | 2026-11-23 | 1.10 | 1262 | 37% | +7.6% | -2.6% | 7% | 0% | 52 / 93 | 17.3 | 29 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.6% | -40.1% | 2026-11-23 | 1.09 | 1262 | 37% | +7.6% | -2.6% | 7% | 0% | 52 / 93 | 17.3 | 29 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -38.0% | 2026-11-23 | 1.08 | 1112 | 39% | +8.1% | -2.3% | 7% | 0% | 70 / 101 | 16.6 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.6% | -34.7% | 2026-11-20 | 1.20 | 728 | 45% | +13.6% | -2.1% | 12% | 1% | 102 / 146 | 15.6 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -32.5% | 2026-11-20 | 1.21 | 728 | 45% | +13.6% | -2.1% | 12% | 1% | 102 / 146 | 15.6 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.0% | 2025-04-07 | 1.14 | 657 | 44% | +11.6% | -2.5% | 11% | 0% | 101 / 144 | 14.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.9% | -31.8% | 2026-11-20 | 1.17 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -29.2% | 2026-11-20 | 1.19 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -30.3% | 2009-07-08 | 1.14 | 589 | 48% | +17.0% | -1.1% | 13% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -28.3% | 2026-11-23 | 1.13 | 559 | 47% | +13.9% | -1.8% | 12% | 1% | 119 / 167 | 13.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +27.0% | -27.8% | 2025-04-07 | 1.23 | 727 | 47% | +16.0% | -1.6% | 13% | 1% | 131 / 181 | 19.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.7% | -27.8% | 2025-04-07 | 1.22 | 739 | 48% | +16.2% | -1.3% | 13% | 1% | 131 / 181 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -28.9% | 2011-10-03 | 1.17 | 572 | 52% | +32.2% | +1.3% | 18% | 4% | 196 / 341 | 28.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.6% | -30.3% | 2023-05-02 | 1.16 | 539 | 50% | +27.2% | -0.3% | 17% | 3% | 163 / 296 | 23.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.1% | -33.8% | 2026-11-20 | 1.13 | 589 | 50% | +19.0% | +0.0% | 15% | 3% | 147 / 212 | 18.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.0% | -31.9% | 2026-11-20 | 1.14 | 595 | 50% | +19.3% | +0.0% | 15% | 3% | 141 / 206 | 18.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +27.1% | -31.9% | 2026-11-20 | 1.18 | 607 | 50% | +20.8% | +0.0% | 15% | 3% | 140 / 207 | 18.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.1% | -27.1% | 2018-12-24 | 1.17 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.4% | -31.8% | 2019-10-08 | 1.06 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -38.6% | 2009-07-08 | 1.08 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.3% | -57.9% | 2009-07-08 | 1.00 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.7% | -35.1% | 2026-11-20 | 1.05 | 611 | 50% | +10.4% | -0.1% | 9% | 1% | 94 / 147 | 13.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.7% | -28.0% | 2026-11-20 | 1.16 | 601 | 48% | +14.1% | -0.8% | 13% | 2% | 114 / 169 | 15.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.6% | -29.2% | 2026-11-20 | 1.12 | 501 | 45% | +14.7% | -2.3% | 12% | 1% | 112 / 169 | 12.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +25.7% | -28.2% | 2026-11-20 | 1.16 | 564 | 48% | +15.8% | -0.8% | 13% | 1% | 128 / 179 | 14.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +27.9% | -27.4% | 2025-04-07 | 1.22 | 543 | 48% | +17.5% | -0.8% | 14% | 1% | 129 / 181 | 14.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.8% | -28.8% | 2021-05-13 | 1.18 | 493 | 48% | +17.7% | -0.7% | 14% | 1% | 128 / 183 | 13.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +27.3% | -29.2% | 2026-11-25 | 1.19 | 474 | 49% | +17.8% | -0.4% | 14% | 1% | 128 / 179 | 12.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -28.6% | 2025-04-07 | 1.33 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -30.3% | 2009-07-08 | 1.30 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.7% | -29.5% | 2011-10-03 | 1.06 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.4% | -29.2% | 2011-10-03 | 1.13 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.4% | -29.5% | 2011-10-03 | 1.02 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.0% | -28.8% | 2011-12-19 | 1.09 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.2% | -34.8% | 2009-07-08 | 1.26 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.1% | -31.6% | 2009-07-08 | 1.21 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.4% | -29.2% | 2026-11-20 | 1.21 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.4% | -29.2% | 2026-11-20 | 1.16 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.2% | -29.9% | 2020-04-03 | 1.18 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.8% | -33.5% | 2020-04-03 | 1.22 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.9% | -31.2% | 2020-04-03 | 1.19 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.6% | -34.8% | 2020-04-03 | 1.23 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.6% | -35.0% | 2020-04-03 | 1.24 | 666 | 48% | +16.1% | -1.1% | 13% | 2% | 119 / 169 | 16.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.6% | -30.3% | 2020-04-03 | 1.19 | 673 | 49% | +16.5% | -0.4% | 13% | 1% | 112 / 163 | 16.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.3% | -33.9% | 2020-04-03 | 1.24 | 673 | 49% | +16.5% | -0.4% | 13% | 1% | 112 / 163 | 16.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.7% | -35.2% | 2020-04-03 | 1.24 | 673 | 49% | +16.5% | -0.4% | 13% | 1% | 112 / 163 | 16.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.0% | -35.3% | 2020-04-03 | 1.25 | 673 | 49% | +16.5% | -0.4% | 13% | 1% | 112 / 163 | 16.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.2% | -29.2% | 2026-11-20 | 1.21 | 610 | 47% | +16.6% | -1.7% | 13% | 2% | 128 / 180 | 15.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.6% | -29.2% | 2026-11-20 | 1.31 | 610 | 47% | +16.6% | -1.7% | 13% | 2% | 128 / 180 | 15.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.7% | -29.2% | 2026-11-20 | 1.29 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.8% | -34.8% | 2009-07-08 | 1.16 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.2% | -34.8% | 2009-07-08 | 1.21 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.0% | -34.8% | 2009-07-08 | 1.12 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.0% | -34.8% | 2009-07-08 | 1.12 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.3% | -34.8% | 2009-07-08 | 1.17 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.2% | -35.5% | 2009-07-08 | 1.18 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.6% | -35.5% | 2009-07-08 | 1.28 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.2% | -35.5% | 2009-07-08 | 1.32 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.4% | -35.5% | 2009-07-08 | 1.23 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.8% | -35.5% | 2009-07-08 | 1.25 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.2% | -35.5% | 2009-07-08 | 1.29 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.4% | -29.2% | 2026-11-20 | 1.19 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.5% | -29.2% | 2026-11-20 | 1.26 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.3% | -29.2% | 2026-11-20 | 1.28 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.5% | -29.2% | 2026-11-20 | 1.30 | 589 | 48% | +16.9% | -0.8% | 14% | 2% | 128 / 180 | 15.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +36.1% | -28.6% | 2025-04-07 | 1.43 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.4% | -35.5% | 2009-07-08 | 1.41 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +38.9% | -41.4% | 2009-07-08 | 1.36 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +36.0% | -29.8% | 2025-04-07 | 1.41 | 802 | 50% | +20.9% | -0.1% | 14% | 1% | 129 / 176 | 20.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -35.5% | 2009-07-08 | 1.39 | 802 | 50% | +20.9% | -0.1% | 14% | 1% | 129 / 176 | 20.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +36.1% | -33.6% | 2026-11-20 | 1.40 | 778 | 50% | +20.8% | -0.2% | 15% | 1% | 137 / 184 | 21.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -35.5% | 2009-07-08 | 1.38 | 778 | 50% | +20.8% | -0.2% | 15% | 1% | 137 / 184 | 21.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +34.6% | -34.2% | 2026-11-20 | 1.36 | 815 | 49% | +20.1% | -0.8% | 15% | 1% | 132 / 181 | 21.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.8% | -35.5% | 2009-07-08 | 1.34 | 815 | 49% | +20.1% | -0.8% | 15% | 1% | 132 / 181 | 21.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.8% | -28.6% | 2025-04-07 | 1.33 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +33.1% | -30.3% | 2009-07-08 | 1.30 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.8% | -28.7% | 2010-07-02 | 1.39 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +36.4% | -30.3% | 2009-07-08 | 1.34 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +39.6% | -29.0% | 2010-07-02 | 1.42 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.9% | -30.3% | 2009-07-08 | 1.37 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.5% | -29.0% | 2010-07-02 | 1.44 | 827 | 49% | +18.3% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.0% | -30.3% | 2009-07-08 | 1.38 | 827 | 49% | +18.1% | -0.6% | 13% | 1% | 119 / 164 | 20.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.3% | -34.4% | 2026-11-20 | 1.18 | 686 | 48% | +16.9% | -1.2% | 13% | 2% | 132 / 181 | 18.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.2% | -31.3% | 2026-11-20 | 1.19 | 686 | 48% | +16.9% | -1.2% | 13% | 2% | 132 / 181 | 18.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -32.5% | 2026-11-23 | 1.17 | 702 | 47% | +14.2% | -1.7% | 11% | 1% | 119 / 166 | 17.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +25.5% | -54.6% | 2009-07-08 | 1.01 | 686 | 48% | +16.9% | -1.2% | 13% | 2% | 132 / 181 | 18.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.2% | -36.6% | 2009-07-08 | 1.28 | 686 | 48% | +16.9% | -1.2% | 13% | 2% | 132 / 181 | 18.3 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.5% | -39.1% | 2026-11-23 | 1.11 | 578 | 46% | +14.2% | -1.6% | 11% | 1% | 118 / 162 | 13.7 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.6% | -36.7% | 2026-11-23 | 1.10 | 578 | 46% | +14.2% | -1.6% | 11% | 1% | 118 / 162 | 13.7 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -34.5% | 2026-11-06 | 1.11 | 542 | 47% | +13.7% | -0.9% | 11% | 1% | 114 / 159 | 12.8 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.1% | -32.1% | 2026-11-20 | 1.19 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -30.3% | 2026-11-20 | 1.19 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -30.2% | 2026-11-20 | 1.18 | 628 | 47% | +17.4% | -0.8% | 13% | 1% | 123 / 181 | 17.0 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.3% | -29.2% | 2018-12-24 | 1.15 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.4% | -32.6% | 2019-10-02 | 1.03 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.4% | -35.4% | 2009-07-08 | 1.07 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.6% | -54.6% | 2008-10-27 | 1.00 | 613 | 48% | +19.6% | -0.9% | 14% | 2% | 151 / 198 | 17.9 | 29 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.5% | -42.9% | 2026-11-25 | 1.15 | 973 | 35% | +7.3% | -3.2% | 7% | 0% | 47 / 88 | 12.6 | 22 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.1% | -41.6% | 2026-11-25 | 1.13 | 973 | 35% | +7.3% | -3.2% | 7% | 0% | 47 / 88 | 12.6 | 22 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -38.9% | 2026-11-25 | 1.14 | 837 | 37% | +7.9% | -2.7% | 7% | 0% | 68 / 97 | 11.9 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.4% | -34.5% | 2026-11-20 | 1.20 | 561 | 43% | +12.4% | -2.9% | 12% | 1% | 97 / 134 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -32.2% | 2026-11-20 | 1.20 | 561 | 43% | +12.4% | -2.9% | 12% | 1% | 97 / 134 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -29.5% | 2025-04-07 | 1.12 | 490 | 42% | +10.0% | -3.5% | 11% | 0% | 99 / 134 | 9.9 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.8% | -31.4% | 2026-11-20 | 1.18 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -28.6% | 2026-11-20 | 1.19 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.0% | -28.7% | 2025-04-07 | 1.15 | 460 | 46% | +15.1% | -2.3% | 12% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -32.9% | 2026-11-23 | 1.12 | 424 | 43% | +11.7% | -3.0% | 11% | 1% | 117 / 153 | 9.6 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.7% | 2021-05-13 | 1.16 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.5% | 2019-03-06 | 1.04 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -35.2% | 2009-07-06 | 1.08 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -54.3% | 2009-07-06 | 1.01 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -28.3% | 2025-04-07 | 1.33 | 691 | 48% | +18.0% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.6% | -29.5% | 2025-04-07 | 1.30 | 691 | 48% | +17.7% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.2% | -28.3% | 2025-04-07 | 1.40 | 691 | 48% | +18.0% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.2% | -29.5% | 2025-04-07 | 1.37 | 691 | 48% | +17.7% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.2% | -33.6% | 2026-11-20 | 1.19 | 547 | 44% | +14.6% | -3.5% | 13% | 3% | 126 / 166 | 13.4 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.5% | -30.4% | 2026-11-20 | 1.18 | 547 | 44% | +14.6% | -3.5% | 13% | 3% | 126 / 166 | 13.4 | 22 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.2% | 2026-11-23 | 1.15 | 552 | 43% | +12.0% | -3.3% | 11% | 1% | 114 / 152 | 12.4 | 22 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.1% | -37.0% | 2026-11-23 | 1.13 | 432 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 153 | 9.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.7% | -34.0% | 2026-11-23 | 1.12 | 432 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 153 | 9.8 | 22 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -32.4% | 2026-12-21 | 1.12 | 400 | 48% | +12.9% | -1.7% | 11% | 1% | 116 / 151 | 9.2 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.7% | -30.7% | 2016-02-09 | 1.23 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -29.9% | 2016-02-09 | 1.21 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -29.0% | 2023-04-26 | 1.20 | 478 | 46% | +16.5% | -1.5% | 14% | 1% | 123 / 170 | 12.2 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.7% | -27.6% | 2018-12-24 | 1.20 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -31.0% | 2019-03-06 | 1.10 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.9% | -29.7% | 2008-10-27 | 1.13 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.8% | -52.1% | 2008-10-27 | 1.04 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.4% | -42.9% | 2026-11-25 | 1.08 | 831 | 35% | +6.9% | -3.2% | 7% | 0% | 45 / 86 | 10.5 | 18 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.0% | -41.6% | 2026-11-25 | 1.06 | 831 | 35% | +6.9% | -3.2% | 7% | 0% | 45 / 86 | 10.5 | 18 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -38.9% | 2026-11-25 | 1.09 | 707 | 38% | +7.8% | -2.6% | 8% | 0% | 69 / 96 | 10.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.4% | -34.8% | 2023-02-21 | 1.18 | 460 | 44% | +12.9% | -2.2% | 13% | 1% | 98 / 134 | 9.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.2% | -33.9% | 2023-02-21 | 1.18 | 460 | 44% | +12.9% | -2.2% | 13% | 1% | 98 / 134 | 9.1 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -33.4% | 2010-02-25 | 1.05 | 400 | 44% | +10.9% | -2.2% | 12% | 0% | 100 / 136 | 8.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.1% | -31.3% | 2026-11-20 | 1.14 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.2% | -29.8% | 2023-02-21 | 1.16 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -30.7% | 2023-02-22 | 1.14 | 380 | 47% | +15.3% | -2.0% | 13% | 2% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -31.9% | 2026-11-23 | 1.01 | 345 | 45% | +12.1% | -2.3% | 12% | 1% | 119 / 155 | 7.9 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.6% | -29.8% | 2023-02-21 | 1.12 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.6% | -33.0% | 2019-03-06 | 1.01 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.1% | -35.1% | 2009-07-06 | 1.07 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.3% | -54.1% | 2009-07-06 | 1.00 | 380 | 47% | +15.2% | -1.7% | 14% | 3% | 126 / 164 | 9.2 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.5% | -30.6% | 2011-10-03 | 1.31 | 615 | 49% | +18.1% | -0.6% | 14% | 1% | 112 / 151 | 13.8 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.6% | -29.0% | 2025-04-07 | 1.30 | 615 | 49% | +17.7% | -0.6% | 14% | 1% | 112 / 151 | 13.8 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -30.6% | 2011-10-03 | 1.37 | 615 | 49% | +18.1% | -0.6% | 14% | 1% | 112 / 151 | 13.8 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.8% | -29.0% | 2025-04-07 | 1.35 | 615 | 49% | +17.7% | -0.6% | 14% | 1% | 112 / 151 | 13.8 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.4% | -33.0% | 2026-11-20 | 1.14 | 462 | 45% | +13.8% | -3.0% | 13% | 3% | 124 / 166 | 11.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -30.4% | 2026-11-20 | 1.14 | 462 | 45% | +13.8% | -3.0% | 13% | 3% | 124 / 166 | 11.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -30.9% | 2023-05-03 | 1.08 | 463 | 43% | +11.7% | -3.3% | 11% | 1% | 116 / 153 | 10.5 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.5% | -36.1% | 2026-11-23 | 1.07 | 359 | 47% | +12.9% | -1.7% | 12% | 1% | 118 / 154 | 8.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.7% | -34.0% | 2026-11-23 | 1.07 | 359 | 47% | +12.9% | -1.7% | 12% | 1% | 118 / 154 | 8.3 | 18 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -33.9% | 2023-05-02 | 1.08 | 339 | 50% | +13.1% | -0.3% | 12% | 1% | 121 / 152 | 7.9 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.2% | -32.5% | 2016-02-09 | 1.18 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.4% | -32.2% | 2016-02-09 | 1.17 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -32.8% | 2023-05-04 | 1.11 | 409 | 45% | +14.7% | -1.6% | 12% | 1% | 123 / 169 | 10.3 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -28.6% | 2018-12-24 | 1.14 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.3% | 2019-03-04 | 1.04 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -30.2% | 2022-06-13 | 1.08 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.3% | -51.9% | 2008-10-27 | 1.01 | 404 | 45% | +17.1% | -1.7% | 13% | 2% | 151 / 184 | 11.1 | 18 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.1% | -42.9% | 2026-11-25 | 1.11 | 899 | 34% | +7.0% | -3.2% | 7% | 0% | 45 / 86 | 11.3 | 20 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.7% | -41.6% | 2026-11-25 | 1.09 | 899 | 34% | +7.0% | -3.2% | 7% | 0% | 45 / 86 | 11.3 | 20 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -38.9% | 2026-11-25 | 1.08 | 769 | 37% | +7.4% | -2.8% | 8% | 0% | 69 / 95 | 10.8 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.0% | -34.5% | 2026-11-20 | 1.22 | 510 | 43% | +12.4% | -2.7% | 12% | 1% | 98 / 132 | 10.0 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -32.2% | 2026-11-20 | 1.22 | 510 | 43% | +12.4% | -2.7% | 12% | 1% | 98 / 132 | 10.0 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -33.6% | 2010-02-25 | 1.05 | 444 | 42% | +9.6% | -3.7% | 11% | 0% | 98 / 133 | 8.8 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.9% | -31.4% | 2011-10-03 | 1.16 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.2% | -31.4% | 2011-10-03 | 1.17 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.5% | -29.0% | 2021-05-13 | 1.14 | 418 | 45% | +15.2% | -2.4% | 13% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -32.9% | 2026-11-23 | 1.01 | 381 | 43% | +11.1% | -3.0% | 12% | 1% | 116 / 154 | 8.7 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -28.5% | 2023-02-21 | 1.14 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.5% | -33.0% | 2019-03-06 | 1.02 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -35.2% | 2009-07-06 | 1.07 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.9% | -54.3% | 2009-07-06 | 1.00 | 418 | 45% | +15.0% | -2.3% | 14% | 2% | 123 / 164 | 10.1 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -32.3% | 2011-10-03 | 1.30 | 650 | 48% | +18.2% | -0.7% | 14% | 1% | 112 / 153 | 14.7 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.9% | -29.2% | 2025-04-07 | 1.29 | 650 | 48% | +17.8% | -0.8% | 14% | 1% | 112 / 153 | 14.7 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.3% | -32.3% | 2011-10-03 | 1.37 | 650 | 48% | +18.2% | -0.7% | 14% | 1% | 112 / 153 | 14.7 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -29.2% | 2025-04-07 | 1.34 | 650 | 48% | +17.8% | -0.8% | 14% | 1% | 112 / 153 | 14.7 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.2% | -33.6% | 2026-11-20 | 1.17 | 497 | 43% | +14.6% | -3.8% | 13% | 3% | 123 / 166 | 12.2 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.6% | -30.4% | 2026-11-20 | 1.16 | 497 | 43% | +14.6% | -3.8% | 13% | 3% | 123 / 166 | 12.2 | 20 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -30.2% | 2026-11-23 | 1.08 | 501 | 42% | +11.4% | -3.6% | 11% | 1% | 114 / 152 | 11.3 | 20 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.9% | -36.9% | 2026-11-23 | 1.09 | 398 | 45% | +13.1% | -2.5% | 11% | 1% | 113 / 152 | 9.0 | 20 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.8% | -34.0% | 2026-11-23 | 1.08 | 398 | 45% | +13.1% | -2.5% | 11% | 1% | 113 / 152 | 9.0 | 20 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -32.8% | 2016-04-05 | 1.08 | 371 | 47% | +11.9% | -2.5% | 11% | 1% | 113 / 149 | 8.4 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.1% | -33.6% | 2016-02-09 | 1.19 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -33.2% | 2016-02-09 | 1.17 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -32.2% | 2023-05-04 | 1.13 | 437 | 46% | +15.0% | -1.8% | 13% | 2% | 122 / 171 | 11.2 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -28.7% | 2018-12-24 | 1.16 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.7% | -32.5% | 2019-03-06 | 1.07 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.4% | -29.8% | 2018-12-24 | 1.10 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.2% | -52.1% | 2008-10-27 | 1.02 | 434 | 46% | +17.4% | -1.7% | 14% | 2% | 151 / 186 | 12.1 | 20 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | drift | storm | +28.7% | -41.2% | 2026-11-25 | 1.16 | 937 | 35% | +7.6% | -3.2% | 7% | 0% | 48 / 89 | 12.2 | 21 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | monthly EW | storm | +27.4% | -39.9% | 2026-11-25 | 1.14 | 937 | 35% | +7.6% | -3.2% | 7% | 0% | 48 / 89 | 12.2 | 21 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -37.6% | 2026-11-25 | 1.15 | 805 | 38% | +8.3% | -2.6% | 8% | 0% | 68 / 97 | 11.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.7% | -34.7% | 2023-02-21 | 1.21 | 531 | 44% | +13.3% | -2.7% | 12% | 1% | 98 / 136 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -33.8% | 2023-02-21 | 1.21 | 531 | 44% | +13.3% | -2.7% | 12% | 1% | 98 / 136 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -33.2% | 2023-05-02 | 1.12 | 463 | 43% | +10.8% | -3.1% | 11% | 0% | 99 / 136 | 9.4 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.9% | -31.7% | 2026-11-20 | 1.18 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -29.8% | 2023-02-21 | 1.20 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.3% | -30.4% | 2023-02-22 | 1.16 | 437 | 46% | +16.1% | -2.0% | 13% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -37.9% | 2026-11-20 | 1.12 | 403 | 44% | +12.6% | -2.8% | 12% | 1% | 116 / 155 | 9.2 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.6% | -29.8% | 2023-02-21 | 1.17 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.7% | -32.5% | 2019-03-06 | 1.05 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.0% | -35.2% | 2009-07-06 | 1.10 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.3% | -54.3% | 2009-07-06 | 1.03 | 437 | 46% | +15.9% | -2.2% | 14% | 2% | 125 / 166 | 10.7 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.1% | -29.0% | 2026-11-20 | 1.33 | 670 | 49% | +18.7% | -0.7% | 14% | 1% | 114 / 156 | 15.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.8% | -29.5% | 2025-04-07 | 1.31 | 670 | 49% | +18.3% | -0.6% | 14% | 1% | 114 / 156 | 15.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.2% | -29.0% | 2026-11-20 | 1.40 | 670 | 49% | +18.7% | -0.7% | 14% | 1% | 114 / 156 | 15.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.4% | -29.5% | 2025-04-07 | 1.37 | 670 | 49% | +18.3% | -0.6% | 14% | 1% | 114 / 156 | 15.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.3% | -32.6% | 2026-11-20 | 1.20 | 523 | 44% | +15.4% | -3.6% | 13% | 3% | 126 / 168 | 12.9 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -29.0% | 2026-11-20 | 1.19 | 523 | 44% | +15.4% | -3.6% | 13% | 3% | 126 / 168 | 12.9 | 21 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -31.1% | 2026-11-23 | 1.15 | 530 | 43% | +12.7% | -3.0% | 11% | 1% | 112 / 153 | 12.0 | 21 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.2% | -35.8% | 2026-11-23 | 1.14 | 415 | 47% | +14.5% | -1.7% | 12% | 1% | 118 / 155 | 9.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.9% | -33.2% | 2023-05-02 | 1.12 | 415 | 47% | +14.5% | -1.7% | 12% | 1% | 118 / 155 | 9.5 | 21 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -34.1% | 2023-05-02 | 1.12 | 384 | 49% | +13.7% | -0.4% | 12% | 1% | 118 / 153 | 8.9 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | drift | storm | +32.2% | -31.3% | 2026-11-20 | 1.24 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm | +30.2% | -30.2% | 2026-11-20 | 1.22 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.8% | 2023-05-02 | 1.21 | 458 | 47% | +17.1% | -1.2% | 14% | 2% | 123 / 172 | 11.8 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.1% | -27.8% | 2026-11-05 | 1.21 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.6% | -31.0% | 2019-03-06 | 1.11 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | trend half | +26.3% | -30.5% | 2008-10-27 | 1.14 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | none | +28.1% | -53.2% | 2008-10-27 | 1.05 | 450 | 47% | +18.9% | -1.3% | 15% | 2% | 151 / 188 | 12.7 | 21 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | drift | storm | +29.4% | -38.7% | 2026-11-25 | 1.17 | 894 | 36% | +8.0% | -3.1% | 8% | 0% | 47 / 89 | 11.7 | 20 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | monthly EW | storm | +27.9% | -37.4% | 2026-11-25 | 1.15 | 894 | 36% | +8.0% | -3.1% | 8% | 0% | 47 / 89 | 11.7 | 20 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -35.4% | 2026-11-25 | 1.17 | 767 | 39% | +8.8% | -2.5% | 8% | 0% | 69 / 98 | 11.1 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.2% | -34.8% | 2023-02-21 | 1.22 | 506 | 43% | +13.4% | -2.6% | 13% | 1% | 99 / 138 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.3% | -33.8% | 2023-02-21 | 1.22 | 506 | 43% | +13.4% | -2.6% | 13% | 1% | 99 / 138 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -33.2% | 2023-05-02 | 1.12 | 441 | 43% | +11.2% | -2.9% | 11% | 0% | 99 / 139 | 9.2 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.1% | -30.9% | 2023-02-21 | 1.18 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -29.8% | 2023-02-21 | 1.20 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.6% | -30.4% | 2023-02-22 | 1.16 | 415 | 47% | +16.4% | -1.2% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -37.9% | 2026-11-20 | 1.08 | 381 | 45% | +13.0% | -2.3% | 12% | 1% | 119 / 158 | 8.9 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.7% | -29.8% | 2023-02-21 | 1.16 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -33.6% | 2019-10-08 | 1.05 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.2% | -35.5% | 2009-07-06 | 1.10 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.5% | -54.9% | 2009-07-06 | 1.03 | 415 | 47% | +16.2% | -1.7% | 13% | 2% | 127 / 168 | 10.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.7% | -28.3% | 2025-04-07 | 1.34 | 650 | 49% | +18.8% | -0.4% | 14% | 1% | 116 / 157 | 15.1 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.4% | -29.5% | 2025-04-07 | 1.32 | 650 | 49% | +18.4% | -0.4% | 14% | 1% | 116 / 157 | 15.1 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.8% | -28.3% | 2025-04-07 | 1.41 | 650 | 49% | +18.8% | -0.4% | 14% | 1% | 116 / 157 | 15.1 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.6% | -29.5% | 2025-04-07 | 1.37 | 650 | 49% | +18.4% | -0.4% | 14% | 1% | 116 / 157 | 15.1 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.1% | -30.3% | 2025-04-07 | 1.21 | 500 | 45% | +16.2% | -3.1% | 14% | 3% | 128 / 169 | 12.5 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.4% | -28.6% | 2025-04-07 | 1.20 | 500 | 45% | +16.2% | -3.1% | 14% | 3% | 128 / 169 | 12.5 | 20 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -29.8% | 2025-04-07 | 1.17 | 504 | 44% | +13.4% | -2.9% | 12% | 1% | 116 / 155 | 11.5 | 20 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.9% | -33.9% | 2023-05-02 | 1.12 | 400 | 48% | +14.2% | -1.5% | 12% | 1% | 118 / 157 | 9.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -33.2% | 2023-05-02 | 1.11 | 400 | 48% | +14.2% | -1.5% | 12% | 1% | 118 / 157 | 9.3 | 20 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -34.1% | 2023-05-02 | 1.13 | 369 | 50% | +14.2% | -0.2% | 12% | 1% | 118 / 155 | 8.7 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | drift | storm | +32.3% | -30.7% | 2016-02-09 | 1.23 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm | +30.1% | -29.9% | 2016-02-09 | 1.21 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -32.1% | 2023-05-02 | 1.20 | 441 | 46% | +17.2% | -1.5% | 14% | 2% | 123 / 172 | 11.4 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.0% | -28.6% | 2023-05-02 | 1.20 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.6% | -31.9% | 2019-03-06 | 1.10 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | trend half | +26.2% | -30.6% | 2008-10-27 | 1.13 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | none | +28.1% | -53.4% | 2008-10-27 | 1.04 | 433 | 46% | +19.1% | -1.6% | 15% | 3% | 151 / 188 | 12.2 | 20 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.5% | -42.9% | 2026-11-25 | 1.15 | 973 | 35% | +7.3% | -3.2% | 7% | 0% | 47 / 88 | 12.6 | 22 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.1% | -41.6% | 2026-11-25 | 1.13 | 973 | 35% | +7.3% | -3.2% | 7% | 0% | 47 / 88 | 12.6 | 22 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -38.9% | 2026-11-25 | 1.14 | 837 | 37% | +7.9% | -2.7% | 7% | 0% | 68 / 97 | 11.9 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.4% | -34.5% | 2026-11-20 | 1.20 | 561 | 43% | +12.4% | -2.9% | 12% | 1% | 97 / 134 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -32.2% | 2026-11-20 | 1.20 | 561 | 43% | +12.4% | -2.9% | 12% | 1% | 97 / 134 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -29.5% | 2025-04-07 | 1.12 | 490 | 42% | +10.0% | -3.5% | 11% | 0% | 99 / 134 | 9.9 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.8% | -31.4% | 2026-11-20 | 1.18 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -28.6% | 2026-11-20 | 1.19 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.0% | -28.7% | 2025-04-07 | 1.15 | 460 | 46% | +15.1% | -2.3% | 12% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -32.9% | 2026-11-23 | 1.12 | 424 | 43% | +11.7% | -3.0% | 11% | 1% | 117 / 153 | 9.6 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.7% | 2021-05-13 | 1.16 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.5% | 2019-03-06 | 1.04 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -35.2% | 2009-07-06 | 1.08 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -54.3% | 2009-07-06 | 1.01 | 460 | 46% | +14.9% | -2.3% | 13% | 2% | 124 / 163 | 11.1 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.0% | -28.3% | 2025-04-07 | 1.33 | 691 | 48% | +18.0% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.6% | -29.5% | 2025-04-07 | 1.30 | 691 | 48% | +17.7% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.2% | -28.3% | 2025-04-07 | 1.40 | 691 | 48% | +18.0% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.2% | -29.5% | 2025-04-07 | 1.37 | 691 | 48% | +17.7% | -0.8% | 13% | 1% | 113 / 155 | 15.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.2% | -33.6% | 2026-11-20 | 1.19 | 547 | 44% | +14.6% | -3.5% | 13% | 3% | 126 / 166 | 13.4 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.5% | -30.4% | 2026-11-20 | 1.18 | 547 | 44% | +14.6% | -3.5% | 13% | 3% | 126 / 166 | 13.4 | 22 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.2% | 2026-11-23 | 1.15 | 552 | 43% | +12.0% | -3.3% | 11% | 1% | 114 / 152 | 12.4 | 22 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.1% | -37.0% | 2026-11-23 | 1.13 | 432 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 153 | 9.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.7% | -34.0% | 2026-11-23 | 1.12 | 432 | 46% | +13.6% | -1.9% | 11% | 1% | 116 / 153 | 9.8 | 22 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -32.4% | 2026-12-21 | 1.12 | 400 | 48% | +12.9% | -1.7% | 11% | 1% | 116 / 151 | 9.2 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.7% | -30.7% | 2016-02-09 | 1.23 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -29.9% | 2016-02-09 | 1.21 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -29.0% | 2023-04-26 | 1.20 | 478 | 46% | +16.5% | -1.5% | 14% | 1% | 123 / 170 | 12.2 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.7% | -27.6% | 2018-12-24 | 1.20 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -31.0% | 2019-03-06 | 1.10 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.9% | -29.7% | 2008-10-27 | 1.13 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.8% | -52.1% | 2008-10-27 | 1.04 | 467 | 47% | +18.4% | -1.4% | 14% | 2% | 151 / 187 | 13.1 | 22 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +28.3% | -41.4% | 2026-11-25 | 1.12 | 847 | 34% | +6.4% | -3.2% | 6% | 0% | 49 / 88 | 10.9 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.6% | -39.9% | 2026-11-25 | 1.12 | 847 | 34% | +6.4% | -3.2% | 6% | 0% | 49 / 88 | 10.9 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -36.8% | 2026-11-25 | 1.13 | 733 | 37% | +6.8% | -2.7% | 7% | 0% | 68 / 95 | 10.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -32.3% | 2026-11-20 | 1.13 | 483 | 40% | +10.2% | -3.7% | 11% | 0% | 96 / 133 | 9.5 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -29.7% | 2020-03-12 | 1.15 | 483 | 40% | +10.2% | -3.7% | 11% | 0% | 96 / 133 | 9.5 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -32.6% | 2020-04-09 | 1.05 | 422 | 39% | +8.7% | -4.1% | 10% | 0% | 93 / 132 | 8.4 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -29.3% | 2025-04-07 | 1.17 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.9% | -27.3% | 2025-04-07 | 1.19 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.6% | -28.7% | 2025-04-07 | 1.18 | 394 | 47% | +14.1% | -1.7% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -32.1% | 2026-03-30 | 1.09 | 362 | 44% | +10.4% | -3.2% | 11% | 0% | 111 / 151 | 8.2 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.1% | -27.4% | 2018-12-24 | 1.16 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.0% | -34.1% | 2019-03-06 | 1.04 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.9% | -29.4% | 2008-10-09 | 1.08 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.3% | -51.4% | 2008-10-09 | 1.02 | 394 | 48% | +14.1% | -1.5% | 12% | 1% | 124 / 164 | 9.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.2% | -28.2% | 2025-04-07 | 1.34 | 614 | 49% | +17.7% | -0.6% | 13% | 0% | 109 / 151 | 14.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.4% | -29.5% | 2025-04-07 | 1.34 | 614 | 49% | +17.4% | -0.6% | 13% | 0% | 109 / 151 | 14.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.6% | -28.6% | 2023-10-27 | 1.42 | 614 | 49% | +17.7% | -0.6% | 13% | 0% | 109 / 151 | 14.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.8% | -29.5% | 2025-04-07 | 1.39 | 614 | 49% | +17.4% | -0.6% | 13% | 0% | 109 / 151 | 14.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.0% | -30.1% | 2026-11-20 | 1.19 | 472 | 47% | +14.3% | -1.9% | 12% | 2% | 130 / 170 | 12.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -27.1% | 2025-04-07 | 1.19 | 472 | 47% | +14.3% | -1.9% | 12% | 2% | 130 / 170 | 12.0 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -29.7% | 2025-04-07 | 1.13 | 484 | 45% | +11.0% | -2.6% | 11% | 0% | 118 / 153 | 11.1 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.4% | -34.9% | 2026-11-23 | 1.03 | 368 | 46% | +11.2% | -2.2% | 9% | 1% | 116 / 152 | 8.3 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.9% | -31.6% | 2026-11-23 | 1.04 | 368 | 46% | +11.2% | -2.2% | 9% | 1% | 116 / 152 | 8.3 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -36.1% | 2019-01-14 | 0.97 | 341 | 48% | +10.3% | -2.3% | 9% | 1% | 117 / 149 | 7.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +31.6% | -30.0% | 2026-11-20 | 1.21 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.0% | -28.6% | 2016-02-09 | 1.20 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -28.3% | 2025-04-07 | 1.17 | 420 | 48% | +14.4% | -0.6% | 13% | 1% | 123 / 170 | 10.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -26.8% | 2026-11-05 | 1.17 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.6% | -33.1% | 2019-03-06 | 1.06 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.6% | -30.0% | 2008-10-27 | 1.10 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.8% | -52.8% | 2008-10-27 | 1.02 | 411 | 48% | +17.5% | -0.7% | 14% | 2% | 151 / 190 | 11.7 | 19 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +26.5% | -41.4% | 2026-11-25 | 1.07 | 931 | 35% | +6.5% | -3.0% | 6% | 0% | 49 / 89 | 12.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.1% | -39.9% | 2026-11-25 | 1.07 | 931 | 35% | +6.5% | -3.0% | 6% | 0% | 49 / 89 | 12.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -36.8% | 2026-11-25 | 1.03 | 809 | 37% | +6.9% | -2.6% | 6% | 0% | 69 / 96 | 11.6 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.1% | -32.8% | 2020-03-12 | 1.08 | 535 | 41% | +10.4% | -3.0% | 11% | 0% | 98 / 134 | 10.7 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -32.1% | 2020-03-12 | 1.11 | 535 | 41% | +10.4% | -3.0% | 11% | 0% | 98 / 134 | 10.7 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -33.7% | 2020-04-09 | 1.01 | 470 | 40% | +8.6% | -4.1% | 10% | 0% | 96 / 132 | 9.4 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.2% | -34.3% | 2020-03-12 | 1.11 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -33.6% | 2020-03-12 | 1.14 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.7% | -31.3% | 2020-03-12 | 1.12 | 441 | 47% | +13.7% | -1.8% | 11% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -32.5% | 2020-04-09 | 1.02 | 407 | 43% | +9.8% | -3.0% | 10% | 0% | 109 / 149 | 9.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -30.4% | 2020-03-12 | 1.10 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.7% | -38.3% | 2020-05-28 | 0.99 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -34.9% | 2020-03-20 | 1.02 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.1% | -51.4% | 2008-10-09 | 0.96 | 441 | 47% | +13.7% | -1.4% | 12% | 1% | 118 / 163 | 10.8 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -27.7% | 2011-11-25 | 1.29 | 659 | 49% | +17.1% | -0.7% | 12% | 0% | 108 / 152 | 15.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.7% | -29.1% | 2025-04-07 | 1.29 | 659 | 49% | +16.7% | -0.7% | 13% | 0% | 108 / 152 | 15.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.1% | -30.3% | 2023-10-27 | 1.38 | 659 | 49% | +17.1% | -0.7% | 12% | 0% | 108 / 152 | 15.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.3% | -31.5% | 2023-10-27 | 1.35 | 659 | 49% | +16.7% | -0.7% | 13% | 0% | 108 / 152 | 15.1 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.6% | -30.1% | 2026-11-20 | 1.15 | 521 | 48% | +14.1% | -1.4% | 12% | 1% | 129 / 170 | 13.3 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.7% | -28.1% | 2020-03-12 | 1.16 | 521 | 48% | +14.1% | -1.4% | 12% | 1% | 129 / 170 | 13.3 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -29.2% | 2025-04-07 | 1.10 | 530 | 45% | +10.8% | -2.5% | 10% | 0% | 115 / 153 | 12.2 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -35.2% | 2026-11-23 | 0.97 | 411 | 47% | +11.5% | -1.5% | 10% | 1% | 118 / 155 | 9.4 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -32.6% | 2020-04-09 | 0.97 | 411 | 47% | +11.5% | -1.5% | 10% | 1% | 118 / 155 | 9.4 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.0% | 2011-12-19 | 0.83 | 382 | 48% | +10.6% | -0.8% | 10% | 1% | 118 / 152 | 8.7 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +29.7% | -29.2% | 2025-04-07 | 1.17 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.5% | -27.5% | 2016-02-09 | 1.17 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -28.5% | 2025-04-07 | 1.15 | 463 | 48% | +14.2% | -0.7% | 13% | 1% | 123 / 172 | 11.9 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.1% | -27.2% | 2018-12-24 | 1.14 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -33.0% | 2019-03-06 | 1.03 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.5% | -29.0% | 2008-10-27 | 1.07 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.7% | -51.4% | 2008-10-27 | 1.00 | 454 | 48% | +17.0% | -0.6% | 14% | 2% | 152 / 191 | 13.0 | 21 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +26.8% | +24.7% | +12.2% | +11.4% | +24.7% | +24.7% | +24.7% | +25.9% | +25.4% | +23.5% |
| 2010 | +50.1% | +45.6% | +39.2% | +49.2% | +45.6% | +45.6% | +45.6% | +50.8% | +55.3% | +12.8% |
| 2011 | +5.9% | +4.2% | -3.1% | -2.9% | +4.2% | +4.2% | +4.2% | +1.3% | -1.5% | -0.0% |
| 2012 | +20.2% | +24.1% | +30.4% | +26.9% | +24.1% | +24.1% | +24.1% | +19.6% | +11.0% | +13.4% |
| 2013 | +59.2% | +72.1% | +71.0% | +74.9% | +72.1% | +72.1% | +72.1% | +62.1% | +57.6% | +29.6% |
| 2014 | +17.7% | +21.9% | +26.7% | +25.6% | +21.9% | +21.9% | +21.9% | +23.6% | +20.9% | +11.4% |
| 2015 | +22.5% | +25.5% | +25.3% | +23.9% | +25.5% | +25.5% | +25.5% | +25.1% | +19.0% | -0.7% |
| 2016 | +12.2% | +9.5% | +11.0% | +10.3% | +9.5% | +9.5% | +9.5% | +7.6% | +4.3% | +9.5% |
| 2017 | +70.8% | +84.1% | +82.0% | +84.2% | +84.1% | +84.1% | +84.1% | +64.3% | +64.1% | +19.4% |
| 2018 | +19.9% | +23.5% | +22.5% | +23.9% | +24.7% | +24.7% | +23.5% | +31.0% | +29.1% | -6.2% |
| 2019 | +40.0% | +46.1% | +49.3% | +48.6% | +46.1% | +48.9% | +46.1% | +28.1% | +18.8% | +28.9% |
| 2020 | +97.1% | +121.8% | +131.0% | +124.7% | +121.8% | +113.8% | +121.8% | +101.8% | +84.2% | +16.3% |
| 2021 | +31.5% | +23.8% | +29.2% | +25.8% | +26.0% | +24.8% | +23.8% | +58.9% | +58.6% | +26.9% |
| 2022 | -15.3% | -15.2% | -15.6% | -15.2% | -15.6% | -15.6% | -15.2% | -15.0% | -15.0% | -19.4% |
| 2023 | +36.6% | +40.5% | +46.1% | +45.8% | +43.2% | +45.7% | +40.5% | +58.7% | +50.2% | +24.2% |
| 2024 | +35.8% | +33.9% | +35.9% | +36.8% | +35.2% | +34.7% | +33.9% | +38.1% | +51.0% | +23.3% |
| 2025 | +26.7% | +20.2% | +20.0% | +23.4% | +18.0% | +15.3% | +20.2% | +18.7% | +22.5% | +16.4% |
| 2026 | +12.8% | +10.5% | +15.0% | +10.5% | +10.3% | +18.8% | +10.5% | +24.2% | +29.0% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -4.5% | -4.5% | -4.7% | -5.1% | -5.5% | -4.5% | -5.5% | -5.5% | -38.5% |
| 2009 | +30.0% | +29.8% | +27.9% | +26.8% | +29.8% | +29.8% | +29.8% | +29.8% | +31.1% | +23.5% |
| 2010 | +46.2% | +46.6% | +41.6% | +44.8% | +46.6% | +46.6% | +46.6% | +52.1% | +54.8% | +12.8% |
| 2011 | +9.2% | +12.4% | +12.1% | +7.2% | +12.4% | +12.4% | +12.4% | +12.1% | +4.6% | -0.0% |
| 2012 | +24.8% | +27.7% | +27.2% | +27.5% | +27.7% | +27.7% | +27.7% | +17.9% | +14.6% | +13.4% |
| 2013 | +56.0% | +61.9% | +67.1% | +65.9% | +61.9% | +61.9% | +61.9% | +55.6% | +53.8% | +29.6% |
| 2014 | +22.8% | +22.8% | +24.9% | +21.0% | +22.8% | +22.8% | +22.8% | +16.2% | +17.9% | +11.4% |
| 2015 | +17.6% | +19.7% | +15.0% | +12.3% | +19.7% | +19.7% | +19.7% | +21.6% | +18.9% | -0.7% |
| 2016 | +9.1% | +13.6% | +16.0% | +16.4% | +13.6% | +13.6% | +13.6% | +11.2% | +8.9% | +9.5% |
| 2017 | +63.7% | +80.5% | +78.6% | +79.2% | +80.5% | +81.0% | +80.5% | +65.1% | +63.5% | +19.4% |
| 2018 | +14.0% | +18.6% | +20.6% | +20.8% | +21.2% | +21.7% | +18.6% | +28.2% | +27.0% | -6.2% |
| 2019 | +44.0% | +52.1% | +51.3% | +56.4% | +52.1% | +53.0% | +52.1% | +42.8% | +33.6% | +28.9% |
| 2020 | +90.0% | +105.9% | +114.0% | +104.4% | +106.5% | +105.6% | +105.9% | +101.6% | +88.7% | +16.3% |
| 2021 | +27.9% | +25.0% | +29.3% | +25.5% | +26.2% | +18.9% | +25.0% | +36.8% | +36.5% | +26.9% |
| 2022 | -14.8% | -15.9% | -16.3% | -16.4% | -15.8% | -16.4% | -15.9% | -15.2% | -15.2% | -19.4% |
| 2023 | +41.4% | +39.9% | +46.3% | +43.9% | +43.4% | +44.0% | +39.9% | +56.0% | +53.1% | +24.2% |
| 2024 | +50.8% | +53.5% | +38.5% | +45.6% | +51.4% | +49.5% | +53.5% | +51.8% | +47.8% | +23.3% |
| 2025 | +31.4% | +25.3% | +20.0% | +27.5% | +24.7% | +25.2% | +25.3% | +24.0% | +28.2% | +16.4% |
| 2026 | +13.0% | +7.7% | +6.2% | +7.7% | +9.2% | +15.1% | +7.7% | +16.3% | +23.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +26.9% | +24.8% | +12.3% | +11.4% | +24.8% | +24.8% | +24.8% | +26.1% | +25.6% | +23.5% |
| 2010 | +50.1% | +45.4% | +38.9% | +49.6% | +45.4% | +45.4% | +45.4% | +50.2% | +55.6% | +12.8% |
| 2011 | +7.1% | +4.2% | -2.6% | -2.6% | +4.2% | +4.2% | +4.2% | +0.8% | -2.5% | -0.0% |
| 2012 | +21.0% | +25.3% | +31.7% | +28.2% | +25.3% | +25.3% | +25.3% | +19.6% | +11.2% | +13.4% |
| 2013 | +62.4% | +79.0% | +77.4% | +82.3% | +79.0% | +79.0% | +79.0% | +62.9% | +58.3% | +29.6% |
| 2014 | +23.6% | +32.6% | +40.5% | +36.6% | +32.6% | +32.6% | +32.6% | +34.6% | +30.4% | +11.4% |
| 2015 | +23.8% | +29.0% | +29.7% | +28.6% | +29.0% | +29.0% | +29.0% | +28.1% | +21.3% | -0.7% |
| 2016 | +9.9% | +6.4% | +5.6% | +4.8% | +6.4% | +6.4% | +6.4% | +4.5% | +1.2% | +9.5% |
| 2017 | +72.8% | +84.1% | +81.9% | +84.0% | +84.1% | +84.1% | +84.1% | +65.0% | +64.9% | +19.4% |
| 2018 | +19.7% | +24.5% | +23.2% | +25.6% | +25.8% | +25.8% | +24.5% | +32.3% | +30.7% | -6.2% |
| 2019 | +38.8% | +44.8% | +48.7% | +47.4% | +44.8% | +47.3% | +44.8% | +27.0% | +17.8% | +28.9% |
| 2020 | +103.9% | +128.1% | +135.9% | +128.7% | +128.1% | +117.7% | +128.1% | +107.7% | +89.9% | +16.3% |
| 2021 | +31.4% | +24.9% | +29.7% | +26.2% | +26.7% | +24.8% | +24.9% | +59.8% | +58.9% | +26.9% |
| 2022 | -15.7% | -15.5% | -16.1% | -15.5% | -16.1% | -16.0% | -15.5% | -15.2% | -15.2% | -19.4% |
| 2023 | +35.3% | +39.2% | +45.7% | +44.7% | +41.8% | +44.5% | +39.2% | +58.0% | +49.7% | +24.2% |
| 2024 | +34.3% | +33.2% | +34.4% | +35.8% | +33.8% | +32.9% | +33.2% | +34.8% | +46.5% | +23.3% |
| 2025 | +25.0% | +17.6% | +17.4% | +20.4% | +15.6% | +12.8% | +17.6% | +16.5% | +20.5% | +16.4% |
| 2026 | +12.8% | +10.0% | +15.9% | +10.0% | +9.4% | +19.8% | +10.0% | +22.6% | +26.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | -0.6% | +49.3% | +132.0% | +37.4% | +70.0% |  | +57.6% |
| G15.Q75.G67 | daily | monthly EW | storm | -0.2% | +51.0% | +128.2% | +39.6% | +64.0% |  | +56.5% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +27.5% | +46.6% | +148.9% | +39.0% | +62.9% |  | +65.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +28.3% | +48.3% | +143.1% | +38.8% | +60.1% |  | +63.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +18.7% | +50.0% | +148.1% | +36.4% | +61.7% |  | +63.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +18.3% | +51.2% | +141.6% | +37.8% | +59.5% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +5.2% | +47.4% | +140.3% | +38.9% | +55.9% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +17.4% | +61.8% | +135.7% | +35.9% | +59.6% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +17.1% | +60.2% | +136.2% | +35.9% | +58.6% |  | +61.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +14.9% | +59.2% | +115.6% | +32.7% | +53.8% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +12.9% | +55.7% | +132.6% | +33.8% | +58.1% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +13.2% | +55.5% | +139.9% | +33.8% | +66.0% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +13.2% | +54.5% | +132.8% | +33.2% | +63.4% |  | +59.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +12.5% | +55.7% | +142.0% | +34.7% | +58.8% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.3% | +32.8% | +105.6% | +33.8% | +42.5% |  | +46.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.1% | +16.3% | +74.1% | +29.7% | +26.5% |  | +33.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +19.1% | +37.1% | +115.4% | +31.9% | +46.6% |  | +50.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +18.9% | +60.6% | +164.2% | +43.0% | +68.4% |  | +71.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +27.0% | +22.1% | +82.9% | +29.0% | +33.5% |  | +38.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +29.3% | +29.0% | +104.5% | +38.1% | +30.3% |  | +46.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +30.2% | +22.1% | +74.0% | +26.9% | +33.5% |  | +37.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +9.5% | +23.2% | +105.4% | +28.8% | +28.3% |  | +39.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +35.8% | +87.1% | +235.6% | +48.4% | +101.4% |  | +101.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +33.7% | +61.5% | +156.4% | +30.9% | +70.8% |  | +70.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +38.8% | +63.2% | +148.5% | +31.2% | +61.6% |  | +68.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +18.3% | +46.4% | +118.5% | +37.8% | +55.2% |  | +55.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +18.3% | +49.5% | +132.2% | +37.8% | +60.0% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +18.3% | +63.8% | +168.2% | +37.8% | +87.3% |  | +75.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +18.3% | +52.3% | +146.7% | +37.8% | +64.8% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +18.3% | +66.8% | +184.0% | +37.8% | +92.6% |  | +79.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +18.3% | +67.2% | +179.8% | +37.8% | +97.5% |  | +80.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +18.3% | +64.4% | +140.4% | +37.8% | +52.0% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +18.3% | +91.7% | +174.0% | +37.8% | +70.8% |  | +78.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +18.3% | +92.8% | +188.2% | +37.8% | +71.1% |  | +81.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +18.3% | +95.0% | +185.8% | +37.8% | +79.2% |  | +83.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +42.6% | +51.2% | +141.6% | +37.6% | +59.5% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +42.6% | +87.1% | +235.6% | +37.6% | +101.4% |  | +100.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +18.3% | +87.1% | +235.6% | +37.8% | +101.4% |  | +96.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +35.8% | +51.2% | +141.6% | +48.4% | +59.5% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +35.8% | +51.2% | +141.6% | +80.0% | +59.5% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | -2.9% | +51.2% | +141.6% | +37.0% | +59.5% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +35.8% | +51.2% | +141.6% | +48.4% | +59.5% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +35.8% | +51.2% | +141.6% | +75.9% | +59.5% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +34.3% | +51.2% | +141.6% | +58.7% | +59.5% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +34.3% | +87.1% | +235.6% | +58.7% | +101.4% |  | +103.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +34.3% | +87.1% | +235.6% | +92.5% | +101.4% |  | +110.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.0% | +87.1% | +235.6% | +41.4% | +101.4% |  | +92.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.3% | +87.1% | +235.6% | +58.7% | +101.4% |  | +103.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.3% | +87.1% | +235.6% | +88.2% | +101.4% |  | +109.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +25.8% | +50.9% | +150.2% | +49.1% | +69.7% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +40.9% | +53.6% | +170.5% | +70.2% | +92.3% |  | +85.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +45.9% | +64.5% | +187.6% | +79.9% | +99.4% |  | +95.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.8% | +75.5% | +201.7% | +83.8% | +101.3% |  | +102.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +20.1% | +45.7% | +143.8% | +40.2% | +76.9% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +20.0% | +46.3% | +137.1% | +42.6% | +71.4% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +20.5% | +55.3% | +160.1% | +47.6% | +81.1% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.9% | +78.3% | +225.6% | +78.5% | +116.9% |  | +107.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +31.9% | +46.4% | +136.7% | +32.3% | +70.5% |  | +63.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +32.4% | +47.4% | +132.8% | +32.9% | +64.1% |  | +61.9% |
| G15.Q75.G67 | month-end | drift | storm | +21.4% | +53.4% | +148.6% | +41.0% | +76.0% |  | +68.1% |
| G15.Q75.G67 | month-end | monthly EW | storm | +21.0% | +53.7% | +135.7% | +42.5% | +68.6% |  | +64.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +20.8% | +33.1% | +102.8% | +37.1% | +51.3% |  | +49.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +20.5% | +14.8% | +73.7% | +31.8% | +35.1% |  | +35.2% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +22.6% | +36.7% | +115.2% | +40.2% | +55.6% |  | +54.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +24.4% | +61.7% | +164.3% | +49.6% | +78.0% |  | +75.6% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +22.2% | +53.9% | +154.8% | +36.1% | +55.4% |  | +64.5% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +22.4% | +55.8% | +152.9% | +37.4% | +50.4% |  | +63.8% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +12.3% | +55.3% | +178.4% | +41.1% | +42.2% |  | +65.8% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +12.2% | +57.4% | +174.4% | +40.4% | +40.4% |  | +64.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +16.1% | +56.8% | +170.8% | +40.6% | +42.7% |  | +65.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +58.1% | +164.6% | +41.9% | +42.2% |  | +64.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.1% | +54.7% | +162.1% | +43.8% | +41.0% |  | +60.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +38.6% | +124.0% | +37.5% | +26.9% |  | +48.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +21.1% | +88.7% | +33.0% | +12.7% |  | +33.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.3% | +43.4% | +134.7% | +35.5% | +30.4% |  | +51.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.4% | +68.6% | +189.4% | +47.3% | +49.8% |  | +74.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.3% | +55.6% | +158.8% | +39.6% | +67.6% |  | +68.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.3% | +56.5% | +152.9% | +41.0% | +61.1% |  | +66.8% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +18.1% | +49.5% | +154.6% | +33.4% | +61.8% |  | +63.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.4% | +51.5% | +152.0% | +32.9% | +56.0% |  | +62.2% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +20.5% | +62.3% | +162.2% | +40.3% | +61.3% |  | +69.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +20.4% | +62.8% | +148.0% | +41.2% | +53.0% |  | +65.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +20.4% | +40.8% | +111.4% | +36.2% | +39.9% |  | +49.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +20.4% | +21.3% | +79.3% | +31.2% | +27.2% |  | +35.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +20.4% | +44.8% | +124.2% | +39.2% | +43.8% |  | +54.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +20.4% | +71.6% | +177.9% | +48.2% | +61.5% |  | +75.9% |
| Db6x3.Q75x50.Dn30 | daily | drift | storm | +16.5% | +59.7% | +154.4% | +36.1% | +38.7% |  | +61.1% |
| Db6x3.Q75x50.Dn30 | daily | monthly EW | storm | +16.6% | +62.2% | +151.7% | +37.7% | +32.2% |  | +60.1% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | -4.0% | +57.0% | +186.8% | +44.8% | +46.6% |  | +66.2% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | -4.3% | +59.8% | +182.2% | +43.6% | +42.3% |  | +64.7% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +6.2% | +60.6% | +176.9% | +47.1% | +42.2% |  | +66.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +6.2% | +61.1% | +171.0% | +47.6% | +39.9% |  | +65.2% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -4.2% | +57.5% | +170.7% | +49.3% | +38.0% |  | +62.3% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +3.9% | +39.9% | +125.4% | +44.0% | +24.9% |  | +47.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +1.6% | +20.8% | +86.5% | +40.4% | +10.9% |  | +32.1% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +4.7% | +44.6% | +137.3% | +47.5% | +28.3% |  | +52.5% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +6.6% | +71.8% | +198.7% | +58.2% | +47.4% |  | +76.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +16.9% | +55.6% | +157.9% | +46.7% | +49.9% |  | +65.4% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +16.7% | +55.7% | +151.8% | +47.8% | +47.1% |  | +63.8% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +16.3% | +57.4% | +149.9% | +31.8% | +51.8% |  | +61.4% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +16.2% | +59.5% | +147.1% | +31.4% | +48.9% |  | +60.6% |
| Db6x3.Q75x50.Dn30 | month-end | drift | storm | +17.6% | +61.5% | +172.6% | +47.0% | +48.8% |  | +69.5% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm | +17.2% | +61.5% | +157.0% | +47.5% | +41.3% |  | +64.9% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +17.2% | +39.1% | +116.1% | +43.6% | +30.2% |  | +49.2% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +17.2% | +19.2% | +80.8% | +39.7% | +19.3% |  | +35.2% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +17.2% | +42.9% | +125.8% | +48.8% | +33.4% |  | +53.6% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | none | +17.2% | +70.3% | +179.7% | +57.0% | +48.2% |  | +74.5% |
| Db7x3.Q75x50.Dn30 | daily | drift | storm | +18.9% | +60.7% | +156.5% | +39.5% | +55.7% |  | +66.3% |
| Db7x3.Q75x50.Dn30 | daily | monthly EW | storm | +19.0% | +62.9% | +153.8% | +41.9% | +50.2% |  | +65.6% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +2.7% | +60.4% | +177.7% | +50.1% | +44.1% |  | +67.0% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +2.7% | +62.8% | +174.7% | +50.2% | +42.2% |  | +66.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +5.7% | +59.6% | +168.3% | +46.1% | +43.9% |  | +64.7% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +5.7% | +60.9% | +163.8% | +47.3% | +43.2% |  | +64.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -5.2% | +56.7% | +160.6% | +48.8% | +41.8% |  | +60.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +3.5% | +40.1% | +117.7% | +42.8% | +27.8% |  | +46.4% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +1.2% | +21.4% | +78.8% | +38.2% | +13.5% |  | +30.6% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +4.3% | +44.8% | +125.2% | +46.2% | +31.3% |  | +50.4% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +6.2% | +71.5% | +181.1% | +57.9% | +50.9% |  | +73.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +17.8% | +58.2% | +160.6% | +41.6% | +67.2% |  | +69.1% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +17.6% | +59.2% | +155.5% | +42.9% | +60.5% |  | +67.2% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +14.0% | +50.5% | +145.1% | +32.7% | +64.6% |  | +61.4% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +14.1% | +52.6% | +142.9% | +32.7% | +58.4% |  | +60.1% |
| Db7x3.Q75x50.Dn30 | month-end | drift | storm | +17.7% | +66.4% | +161.0% | +44.4% | +62.2% |  | +70.3% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm | +17.4% | +67.4% | +146.5% | +45.1% | +53.9% |  | +66.1% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +17.4% | +44.6% | +108.7% | +41.0% | +40.8% |  | +50.5% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +17.4% | +24.4% | +76.0% | +36.8% | +28.0% |  | +36.5% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +17.4% | +48.7% | +120.3% | +46.0% | +44.7% |  | +55.4% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | none | +17.4% | +76.5% | +173.4% | +54.4% | +62.5% |  | +76.8% |
| Db8x4.Q75x50.Dn25 | daily | drift | storm | +22.2% | +55.1% | +154.1% | +39.1% | +56.8% |  | +65.4% |
| Db8x4.Q75x50.Dn25 | daily | monthly EW | storm | +22.4% | +57.0% | +152.2% | +40.7% | +51.7% |  | +64.8% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | drift | storm | +12.3% | +56.6% | +178.4% | +42.4% | +46.2% |  | +67.2% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | monthly EW | storm | +12.2% | +58.8% | +174.4% | +41.9% | +43.9% |  | +66.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | drift | storm | +16.1% | +56.8% | +170.8% | +43.2% | +43.9% |  | +66.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +58.1% | +164.6% | +44.7% | +42.8% |  | +65.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.1% | +54.7% | +162.1% | +47.2% | +41.6% |  | +61.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +38.6% | +124.0% | +40.3% | +27.5% |  | +48.8% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +21.1% | +88.7% | +35.9% | +13.2% |  | +34.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | trend half | +14.3% | +43.4% | +134.7% | +43.7% | +30.9% |  | +53.4% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | none | +16.4% | +68.6% | +189.4% | +55.1% | +50.5% |  | +76.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | drift | storm | +22.3% | +55.5% | +158.9% | +42.1% | +69.6% |  | +69.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | monthly EW | storm | +22.3% | +56.5% | +152.8% | +43.7% | +62.5% |  | +67.6% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | drift | storm | +18.1% | +50.6% | +154.6% | +34.0% | +65.3% |  | +64.5% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.4% | +52.6% | +152.0% | +33.7% | +59.9% |  | +63.3% |
| Db8x4.Q75x50.Dn25 | month-end | drift | storm | +20.5% | +62.3% | +163.1% | +44.0% | +64.7% |  | +70.9% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm | +20.4% | +62.8% | +148.7% | +44.7% | +55.5% |  | +66.4% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend half | +20.4% | +40.8% | +112.0% | +40.0% | +42.2% |  | +51.1% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend out | +20.4% | +21.3% | +79.9% | +35.4% | +29.3% |  | +37.3% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | trend half | +20.4% | +44.8% | +124.9% | +45.0% | +46.2% |  | +56.3% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | none | +20.4% | +71.6% | +178.7% | +53.9% | +64.1% |  | +77.8% |
| Db8x4.Q75x50.Dn22 | daily | drift | storm | +22.2% | +56.7% | +155.7% | +43.5% | +53.9% |  | +66.4% |
| Db8x4.Q75x50.Dn22 | daily | monthly EW | storm | +22.4% | +58.9% | +152.5% | +45.4% | +47.8% |  | +65.4% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | drift | storm | +12.3% | +60.0% | +168.7% | +42.9% | +40.1% |  | +64.8% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | monthly EW | storm | +12.2% | +62.4% | +165.6% | +42.4% | +36.0% |  | +63.7% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | drift | storm | +16.1% | +59.5% | +156.8% | +45.9% | +41.2% |  | +63.9% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +61.2% | +152.4% | +47.2% | +39.1% |  | +63.2% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.1% | +56.8% | +149.8% | +49.9% | +36.2% |  | +59.0% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +40.3% | +113.0% | +42.8% | +24.2% |  | +46.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +21.6% | +78.8% | +38.3% | +10.3% |  | +32.0% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | trend half | +14.3% | +45.1% | +123.1% | +46.2% | +27.6% |  | +51.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | none | +16.4% | +71.9% | +176.1% | +57.8% | +46.6% |  | +73.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | drift | storm | +22.3% | +55.8% | +161.1% | +45.6% | +73.3% |  | +71.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | monthly EW | storm | +22.3% | +57.0% | +153.6% | +47.2% | +65.0% |  | +69.0% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | drift | storm | +18.1% | +55.8% | +154.4% | +34.0% | +41.4% |  | +60.7% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.4% | +58.2% | +152.1% | +33.6% | +39.6% |  | +60.4% |
| Db8x4.Q75x50.Dn22 | month-end | drift | storm | +20.5% | +62.4% | +159.4% | +45.8% | +69.7% |  | +71.5% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm | +20.4% | +63.7% | +142.8% | +45.3% | +59.3% |  | +66.3% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend half | +20.4% | +41.4% | +107.4% | +40.8% | +45.7% |  | +51.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend out | +20.4% | +21.7% | +76.4% | +36.4% | +32.6% |  | +37.5% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | trend half | +20.4% | +45.4% | +120.1% | +43.9% | +49.8% |  | +55.9% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | none | +20.4% | +72.6% | +172.1% | +51.4% | +68.2% |  | +76.9% |
| Db8x2.Q75x50.Dn30 | daily | drift | storm | +22.2% | +53.9% | +154.8% | +36.1% | +55.4% |  | +64.5% |
| Db8x2.Q75x50.Dn30 | daily | monthly EW | storm | +22.4% | +55.8% | +152.9% | +37.4% | +50.4% |  | +63.8% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +12.3% | +55.3% | +178.4% | +41.1% | +42.2% |  | +65.8% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +12.2% | +57.4% | +174.4% | +40.4% | +40.4% |  | +64.9% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +16.1% | +56.8% | +170.8% | +40.6% | +42.7% |  | +65.4% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +15.9% | +58.1% | +164.6% | +41.9% | +42.2% |  | +64.6% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.1% | +54.7% | +162.1% | +43.8% | +41.0% |  | +60.7% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +38.6% | +124.0% | +37.5% | +26.9% |  | +48.1% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +21.1% | +88.7% | +33.0% | +12.7% |  | +33.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.3% | +43.4% | +134.7% | +35.5% | +30.4% |  | +51.6% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.4% | +68.6% | +189.4% | +47.3% | +49.8% |  | +74.3% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.3% | +55.6% | +158.8% | +39.6% | +67.6% |  | +68.8% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.3% | +56.5% | +152.9% | +41.0% | +61.1% |  | +66.8% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +18.1% | +49.5% | +154.6% | +33.4% | +61.8% |  | +63.5% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.4% | +51.5% | +152.0% | +32.9% | +56.0% |  | +62.2% |
| Db8x2.Q75x50.Dn30 | month-end | drift | storm | +20.5% | +62.3% | +162.2% | +40.3% | +61.3% |  | +69.3% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm | +20.4% | +62.8% | +148.0% | +41.2% | +53.0% |  | +65.1% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +20.4% | +40.8% | +111.4% | +36.2% | +39.9% |  | +49.7% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +20.4% | +21.3% | +79.3% | +31.2% | +27.2% |  | +35.9% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | trend half | +20.4% | +44.8% | +124.2% | +39.2% | +43.8% |  | +54.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | none | +20.4% | +71.6% | +177.9% | +48.2% | +61.5% |  | +75.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +30.9% | +54.2% | +157.6% | +49.5% | +58.4% |  | +70.1% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +31.2% | +55.3% | +152.5% | +48.6% | +51.8% |  | +67.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +19.9% | +27.8% | +162.1% | +57.6% | +37.2% |  | +60.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +19.9% | +28.9% | +155.3% | +54.3% | +35.2% |  | +58.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +16.7% | +36.3% | +156.8% | +59.9% | +42.3% |  | +62.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +16.6% | +37.4% | +152.6% | +60.4% | +41.7% |  | +61.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.2% | +33.8% | +148.9% | +62.8% | +41.6% |  | +60.3% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.6% | +20.4% | +115.6% | +53.8% | +27.4% |  | +46.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.6% | +5.0% | +82.9% | +47.2% | +14.0% |  | +33.1% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +16.6% | +24.3% | +133.2% | +49.8% | +30.6% |  | +50.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.6% | +46.1% | +194.0% | +63.9% | +48.7% |  | +73.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.5% | +49.3% | +136.8% | +56.5% | +68.6% |  | +66.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.5% | +49.1% | +129.9% | +55.9% | +61.2% |  | +63.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +18.1% | +40.1% | +151.3% | +39.0% | +53.4% |  | +60.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.4% | +41.0% | +143.8% | +38.5% | +47.9% |  | +57.9% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +20.5% | +52.6% | +145.9% | +58.5% | +62.0% |  | +67.9% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +20.4% | +51.4% | +133.1% | +57.7% | +52.4% |  | +63.0% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +20.4% | +32.1% | +99.7% | +51.7% | +38.1% |  | +48.4% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +20.4% | +14.7% | +70.3% | +45.8% | +24.6% |  | +35.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +20.4% | +35.7% | +112.9% | +55.0% | +41.9% |  | +53.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +20.4% | +59.5% | +163.5% | +63.4% | +60.7% |  | +73.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +20.6% | +51.2% | +145.5% | +43.2% | +70.3% |  | +66.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +21.2% | +52.4% | +140.7% | +43.0% | +65.9% |  | +64.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +20.0% | +26.4% | +145.7% | +48.2% | +54.8% |  | +59.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +20.0% | +27.7% | +139.9% | +45.9% | +52.6% |  | +57.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +16.7% | +27.3% | +146.1% | +51.3% | +55.1% |  | +59.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +16.6% | +28.2% | +142.7% | +51.7% | +54.6% |  | +58.8% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.0% | +25.3% | +138.8% | +54.0% | +53.9% |  | +57.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.6% | +12.3% | +108.9% | +45.7% | +39.2% |  | +44.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.6% | -2.1% | +78.9% | +39.8% | +24.6% |  | +31.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +16.6% | +16.0% | +126.0% | +42.2% | +42.7% |  | +48.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.6% | +36.3% | +182.5% | +55.6% | +62.2% |  | +70.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +23.0% | +39.0% | +132.5% | +51.6% | +76.5% |  | +64.5% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +23.1% | +38.6% | +125.9% | +52.2% | +71.5% |  | +62.2% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.2% | +42.2% | +144.9% | +32.8% | +69.2% |  | +61.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.9% | +42.8% | +138.2% | +32.9% | +64.9% |  | +59.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +21.3% | +43.3% | +141.1% | +54.8% | +71.9% |  | +66.5% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +21.2% | +42.4% | +128.2% | +54.6% | +64.2% |  | +62.1% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +21.2% | +24.2% | +97.1% | +47.3% | +48.8% |  | +47.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +21.2% | +8.0% | +69.4% | +40.2% | +34.1% |  | +34.6% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +21.2% | +27.7% | +109.0% | +51.6% | +52.8% |  | +52.5% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +21.2% | +49.9% | +155.5% | +61.9% | +73.2% |  | +72.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -26.5% | -22.6% | -23.1% | -28.3% | -27.5% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.7% | -23.5% | -22.3% | -26.2% | -25.1% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -26.1% | -23.5% | -22.3% | -26.2% | -25.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.6% | -23.3% | -25.9% | -27.2% | -25.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.3% | -23.6% | -27.3% | -26.6% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.1% | -24.1% | -26.5% | -26.9% | -33.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -28.2% | -24.1% | -25.5% | -26.8% | -30.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -26.4% | -24.5% | -25.0% | -27.6% | -30.5% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.1% | -19.7% | -22.6% | -23.9% | -26.2% |
| G15.Q75.G67 | storm + trend out | 0.0% | -29.3% | -15.2% | -22.6% | -21.1% | -24.6% |
| G15.Q75.G67 | trend half | -28.1% | -29.0% | -26.5% | -28.2% | -24.2% | -26.2% |
| G15.Q75.G67 | none | -49.6% | -29.5% | -37.0% | -31.4% | -27.5% | -28.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.2% | -15.5% | -21.5% | -20.0% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.0% | -17.7% | -22.6% | -22.9% | -26.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -20.2% | -15.5% | -27.4% | -20.0% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.6% | -20.1% | -17.9% | -20.5% | -20.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -25.6% | -23.8% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -25.6% | -24.2% | -22.6% | -26.8% | -28.6% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.3% | -23.8% | -22.9% | -26.0% | -28.6% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -21.8% | -23.7% | -27.4% | -27.5% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.6% | -19.2% | -22.9% | -23.5% | -26.2% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.6% | -14.6% | -22.9% | -21.1% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -28.6% | -28.8% | -26.1% | -28.0% | -23.8% | -26.2% |
| Db8x4.Q75x50.Dn30 | none | -50.2% | -27.9% | -36.9% | -31.6% | -26.6% | -28.6% |
| Db6x3.Q75x50.Dn30 | storm | -4.4% | -25.7% | -21.8% | -25.0% | -25.3% | -28.6% |
| Db6x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.3% | -19.7% | -26.4% | -26.8% | -27.5% |
| Db6x3.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -17.5% | -25.0% | -22.5% | -26.2% |
| Db6x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.5% | -13.2% | -25.0% | -19.8% | -24.6% |
| Db6x3.Q75x50.Dn30 | trend half | -28.4% | -29.0% | -25.6% | -28.2% | -22.8% | -26.2% |
| Db6x3.Q75x50.Dn30 | none | -50.0% | -28.2% | -37.0% | -30.9% | -25.8% | -28.6% |
| Db7x3.Q75x50.Dn30 | storm | -4.4% | -25.3% | -23.6% | -23.6% | -25.5% | -28.6% |
| Db7x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.2% | -21.6% | -24.6% | -26.9% | -27.5% |
| Db7x3.Q75x50.Dn30 | storm + trend half | -2.2% | -27.7% | -19.1% | -23.6% | -22.9% | -26.2% |
| Db7x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.7% | -14.6% | -23.6% | -20.5% | -24.6% |
| Db7x3.Q75x50.Dn30 | trend half | -28.6% | -28.9% | -26.1% | -29.0% | -23.2% | -26.2% |
| Db7x3.Q75x50.Dn30 | none | -50.2% | -27.9% | -36.8% | -33.0% | -26.1% | -28.6% |
| Db8x4.Q75x50.Dn25 | storm | -4.4% | -25.3% | -23.8% | -24.7% | -26.0% | -29.6% |
| Db8x4.Q75x50.Dn25 | storm [executed one close later] | -7.2% | -27.2% | -21.8% | -25.9% | -27.4% | -28.4% |
| Db8x4.Q75x50.Dn25 | storm + trend half | -2.2% | -27.7% | -19.2% | -24.7% | -23.5% | -26.8% |
| Db8x4.Q75x50.Dn25 | storm + trend out | 0.0% | -30.7% | -14.6% | -24.7% | -21.1% | -24.8% |
| Db8x4.Q75x50.Dn25 | trend half | -28.5% | -28.9% | -26.1% | -28.0% | -23.8% | -26.8% |
| Db8x4.Q75x50.Dn25 | none | -50.2% | -27.9% | -36.9% | -30.7% | -26.6% | -29.6% |
| Db8x4.Q75x50.Dn22 | storm | -4.4% | -25.3% | -23.7% | -24.7% | -25.9% | -25.5% |
| Db8x4.Q75x50.Dn22 | storm [executed one close later] | -7.2% | -27.2% | -21.7% | -25.9% | -27.3% | -24.0% |
| Db8x4.Q75x50.Dn22 | storm + trend half | -2.2% | -27.7% | -19.2% | -24.7% | -23.3% | -22.5% |
| Db8x4.Q75x50.Dn22 | storm + trend out | 0.0% | -30.7% | -14.8% | -24.7% | -20.9% | -22.5% |
| Db8x4.Q75x50.Dn22 | trend half | -28.9% | -28.9% | -26.1% | -28.0% | -23.6% | -22.5% |
| Db8x4.Q75x50.Dn22 | none | -50.8% | -27.9% | -36.6% | -30.7% | -26.4% | -25.5% |
| Db8x2.Q75x50.Dn30 | storm | -4.4% | -25.3% | -23.8% | -22.9% | -26.0% | -28.6% |
| Db8x2.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -21.8% | -23.7% | -27.4% | -27.5% |
| Db8x2.Q75x50.Dn30 | storm + trend half | -2.2% | -27.6% | -19.2% | -22.9% | -23.5% | -26.2% |
| Db8x2.Q75x50.Dn30 | storm + trend out | 0.0% | -30.6% | -14.6% | -22.9% | -21.1% | -24.6% |
| Db8x2.Q75x50.Dn30 | trend half | -28.6% | -28.8% | -26.1% | -28.0% | -23.8% | -26.2% |
| Db8x2.Q75x50.Dn30 | none | -50.2% | -27.9% | -36.9% | -31.6% | -26.6% | -28.6% |
| Db8x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -23.7% | -21.6% | -21.8% | -25.0% | -26.2% |
| Db8x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.3% | -19.6% | -21.9% | -26.5% | -25.0% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.4% | -18.5% | -21.8% | -22.1% | -23.8% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.7% | -15.5% | -21.8% | -19.3% | -23.3% |
| Db8x4.Q100x50.U75x100.Dn30 | trend half | -29.4% | -28.6% | -23.8% | -29.0% | -22.5% | -23.8% |
| Db8x4.Q100x50.U75x100.Dn30 | none | -51.4% | -26.4% | -31.8% | -34.6% | -25.8% | -26.2% |
| Db9x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -23.7% | -23.7% | -21.8% | -24.5% | -26.2% |
| Db9x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.3% | -22.1% | -21.9% | -26.2% | -25.0% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.4% | -20.0% | -21.8% | -21.9% | -23.8% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.7% | -16.4% | -21.8% | -19.4% | -23.3% |
| Db9x4.Q100x50.U75x100.Dn30 | trend half | -29.4% | -28.6% | -25.2% | -29.0% | -22.4% | -23.8% |
| Db9x4.Q100x50.U75x100.Dn30 | none | -51.4% | -26.4% | -33.7% | -34.6% | -25.4% | -26.2% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 35%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +25.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 39% | +7747% | +18% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 41% | +6510% | +782% | 52% | -82% | -19% | +283% | +44% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +115% | 22% | -64% | -17% | +97% | +19% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | +57% | 13% | -59% | -27% | +45% | +20% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 7 | 46% | +2658% | +447% | 51% | -85% | -23% | +191% | +22% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 10 | 35% | +2436% | +215% | 35% | -66% | -22% | +67% | +20% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 46% | +1826% | +142% | 30% | -51% | -19% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 10 | 63% | +1299% | +228% | 45% | -39% | -23% | +174% | +19% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 26% | +1281% | +173% | 38% | -99% | -21% | +136% | +73% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 45% | +1061% | +107% | 30% | -31% | -15% | +74% | +15% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 41%, median share of time held 46%, median round trips 8, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 7 | 20% | +25288% | +9% | 2% | -48% | -17% | +67% | +32% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 7 | 41% | +7320% | +685% | 48% | -82% | -19% | +283% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 44% | +5097% | +670% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 34% | +3268% | +96% | 19% | -64% | -17% | +97% | +18% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | +57% | 13% | -59% | -27% | +45% | +20% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 7 | 70% | +2223% | +871% | 72% | -47% | -10% | +255% | +11% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +154% | 33% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 20% | +1367% | +58% | 17% | -46% | -4% | +36% | +303% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 11 | 66% | +1299% | +189% | 40% | -39% | -23% | +174% | +18% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 26% | +1281% | +173% | 38% | -99% | -21% | +136% | +73% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 56; median capture 41%, median share of time held 56%, median round trips 4, median re-buy price vs the previous exit +53.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +573% | 43% | -63% | -18% | +264% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +483% | 40% | -69% | -16% | +233% | +19% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 5 | 67% | +6510% | +617% | 47% | -82% | -17% | +294% | +43% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 8 | 64% | +4755% | +220% | 30% | -60% | -44% | +67% | +34% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| BKNG | 2008-05-30 → 2025-11-28 | 17.5 | 6 | 49% | +3606% | +1131% | 69% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 66% | +3206% | +195% | 31% | -52% | -10% | +139% | +236% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 38% | +2380% | +307% | 44% | -44% | -8% | +334% | +174% |
| CDNS | 2012-08-21 → 2024-10-31 | 12.2 | 2 | 14% | +2050% | -6% | -2% | -32% | -12% | +7% | +2184% |
| ODFL | 2012-03-06 → 2024-01-31 | 11.9 | 2 | 38% | +1930% | +181% | 34% | -38% | +25% | +124% | +623% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 42% | +1771% | +220% | 40% | -64% | +49% | +115% | +485% |
| ULTA | 2010-08-20 → 2023-08-31 | 13.0 | 6 | 59% | +1697% | +429% | 58% | -65% | -10% | +318% | +25% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 62% | +1572% | +301% | 49% | -51% | -14% | +77% | +10% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 10 | 69% | +1479% | +447% | 62% | -70% | -8% | +175% | +16% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 61% | +1471% | +200% | 40% | -61% | -35% | +177% | +53% |
| MA | 2009-08-11 → 2020-11-03 | 11.2 | 3 | 33% | +1442% | +138% | 32% | -41% | +10% | +61% | +159% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 41%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +33.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 43% | +8125% | +585% | 44% | -63% | -10% | +264% | +14% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +483% | 40% | -69% | -16% | +233% | +19% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 5 | 67% | +6510% | +617% | 47% | -82% | -17% | +294% | +43% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 6 | 48% | +3990% | +1259% | 70% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| AXON | 2014-01-14 → 2026-07-31 | 12.5 | 9 | 58% | +2821% | -1% | -0% | -60% | -44% | +67% | +37% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 38% | +2740% | +34% | 9% | -54% | -18% | +155% | +20% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 51% | +2664% | -41% | -16% | -66% | -35% | +14% | +608% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 32% | +1885% | +119% | 26% | -38% | -6% | +89% | +324% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 22% | +1503% | +36% | 11% | -64% | -9% | +42% | +48% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 62% | +1479% | +377% | 57% | -70% | -8% | +142% | +15% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 61% | +1471% | +200% | 40% | -61% | -35% | +177% | +53% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 43% | +1443% | +136% | 31% | -48% | -23% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 78% | +1299% | +490% | 67% | -39% | -6% | +318% | +22% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 41% | +1281% | -69% | -45% | -99% | -74% | +74% | +73% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 15% | +1250% | -15% | -6% | -58% | -26% | +23% | +83% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 2 | 30% | +1156% | +205% | 44% | -44% | -5% | +222% | +312% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 35%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +28.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 51% | +6510% | +252% | 30% | -82% | -17% | +130% | +48% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 42% | +3999% | +126% | 22% | -59% | -27% | +69% | +34% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -36% | -12% | -66% | -17% | +13% | +230% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 40% | +3268% | +151% | 26% | -64% | -17% | +139% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +7% | 2% | -54% | -28% | +97% | +14% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 4 | 61% | +2658% | +1360% | 81% | -85% | -23% | +449% | +22% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 40% | +2436% | +495% | 55% | -66% | -22% | +386% | +20% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 26% | +1885% | +104% | 24% | -38% | -6% | +76% | +308% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 6 | 52% | +1471% | +235% | 44% | -61% | -11% | +177% | +45% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 51% | +1303% | +329% | 55% | -58% | -16% | +113% | +27% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 75% | +1299% | +666% | 77% | -39% | -6% | +318% | +19% |
| NOVO-B.CO | 2010-12-30 → 2024-09-30 | 13.8 | 2 | 12% | +1286% | +24% | 8% | -46% | -4% | +28% | +1021% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 44% | +1202% | +244% | 48% | -74% | -5% | +221% | +100% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| SMCI | 2014-06-11 → 2025-01-31 | 10.6 | 3 | 28% | +1159% | +215% | 45% | -85% | -6% | +158% | +121% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 38%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +31.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 50% | +6510% | +625% | 47% | -82% | -17% | +216% | +48% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 41% | +3999% | +62% | 13% | -59% | -27% | +69% | +36% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 40% | +3268% | +151% | 26% | -64% | -17% | +139% | +20% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +7% | 2% | -54% | -28% | +97% | +14% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 4 | 60% | +2658% | +1248% | 78% | -85% | -23% | +407% | +31% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 40% | +2436% | +495% | 55% | -66% | -22% | +386% | +20% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 26% | +1885% | +104% | 24% | -38% | -6% | +76% | +308% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 13 | 56% | +1479% | +222% | 42% | -70% | -18% | +142% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 6 | 47% | +1471% | +197% | 39% | -61% | -18% | +177% | +64% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 51% | +1303% | +254% | 48% | -58% | -16% | +113% | +27% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 75% | +1299% | +666% | 77% | -39% | -6% | +318% | +19% |
| NOVO-B.CO | 2010-12-30 → 2024-09-30 | 13.8 | 2 | 12% | +1286% | +24% | 8% | -46% | -4% | +28% | +1021% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 35%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +29.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +56% | 10% | -69% | -27% | +74% | +25% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 50% | +6510% | +625% | 47% | -82% | -17% | +216% | +48% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 54% | +5296% | +359% | 38% | -66% | -15% | +151% | +86% |
| AXON | 2013-08-20 → 2025-03-05 | 11.5 | 10 | 42% | +4821% | +111% | 19% | -59% | -20% | +45% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 35% | +3268% | +118% | 22% | -64% | -17% | +139% | +30% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| SHOP.TO | 2016-07-25 → 2025-04-09 | 8.7 | 3 | 66% | +2658% | +1672% | 87% | -85% | -23% | +690% | +25% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 39% | +2436% | +527% | 57% | -66% | -22% | +412% | +20% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 48% | +1826% | +160% | 32% | -51% | -19% | +97% | +15% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| ULTA | 2010-08-20 → 2023-05-31 | 12.8 | 7 | 52% | +1674% | +373% | 54% | -65% | -23% | +279% | +30% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 18% | +1516% | +41% | 12% | -38% | -6% | +59% | +337% |
| CRM | 2008-02-13 → 2020-12-02 | 12.8 | 12 | 57% | +1479% | +249% | 45% | -70% | -18% | +143% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 42% | +1471% | +205% | 40% | -61% | -18% | +177% | +50% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 14% | +1367% | +52% | 16% | -46% | -4% | +58% | +862% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 24% | +1365% | +156% | 35% | -64% | -9% | +121% | +188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| CVNA | 2018-05-03 → 2026-02-18 | 7.8 | 4 | 33% | +1281% | +215% | 44% | -99% | -21% | +173% | +68% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 12% | +1244% | +8% | 3% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 53% | +1178% | +125% | 32% | -48% | -23% | +54% | +28% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 28, 2010: 29, 2011: 29, 2012: 44, 2013: 32, 2014: 32, 2015: 44, 2016: 38, 2017: 34, 2018: 39, 2019: 40, 2020: 40, 2021: 45, 2022: 51, 2023: 30, 2024: 44, 2025: 51, 2026: 49. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-28 | 2025-10-31 | 105 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-04-30 | 100 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2009-01-30 | 2025-01-31 | 83 | 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2010-12-31 | 2024-12-31 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NVDA | 2017-04-28 | 2026-11-30 | 79 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2009-10-30 | 2019-12-31 | 77 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-10-31 | 75 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| CPRT | 2008-11-28 | 2024-12-31 | 73 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| URI | 2012-12-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| REGN | 2011-10-31 | 2024-03-29 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| ULTA | 2010-08-31 | 2023-07-31 | 64 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-02-28 | 2021-11-30 | 58 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| FTNT | 2012-06-29 | 2023-10-31 | 57 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| META | 2015-01-30 | 2026-03-31 | 55 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NVMI.TA | 2017-12-29 | 2026-08-31 | 54 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| PWR | 2008-11-28 | 2026-12-31 | 50 | 2008, 2009, 2023, 2024, 2025, 2026 |
| ISRG | 2008-11-28 | 2025-07-31 | 50 | 2008, 2009, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| GILD | 2008-11-28 | 2015-11-30 | 49 | 2008, 2009, 2010, 2013, 2014, 2015 |
| ODFL | 2012-04-30 | 2023-12-29 | 49 | 2012, 2013, 2014, 2015, 2022, 2023 |
| KLAC | 2012-08-31 | 2023-08-31 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NOVO-B.CO | 2011-10-31 | 2025-01-31 | 46 | 2011, 2012, 2013, 2015, 2016, 2023, 2024, 2025 |
| CRM | 2008-11-28 | 2020-03-31 | 45 | 2008, 2010, 2011, 2012, 2019, 2020 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| INCY | 2011-10-31 | 2026-12-31 | 44 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| TEAM | 2018-09-28 | 2022-02-28 | 42 | 2018, 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 20, 2010: 18, 2011: 20, 2012: 27, 2013: 22, 2014: 24, 2015: 37, 2016: 30, 2017: 23, 2018: 31, 2019: 27, 2020: 23, 2021: 35, 2022: 33, 2023: 12, 2024: 25, 2025: 37, 2026: 38. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-04-30 | 100 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2010-12-31 | 2024-12-31 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NFLX | 2009-10-30 | 2019-12-31 | 77 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-10-31 | 69 | 2012, 2013, 2014, 2015, 2016, 2020, 2025 |
| BKNG | 2008-11-28 | 2025-04-30 | 67 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 63 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| MPWR | 2009-01-30 | 2022-11-30 | 53 | 2009, 2015, 2016, 2017, 2021, 2022 |
| PWR | 2008-11-28 | 2026-12-31 | 50 | 2008, 2009, 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| CPRT | 2009-03-31 | 2020-10-30 | 45 | 2009, 2017, 2018, 2019, 2020 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| INCY | 2011-10-31 | 2026-12-31 | 44 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| SMCI | 2011-08-31 | 2025-08-29 | 41 | 2011, 2012, 2015, 2016, 2024, 2025 |
| UTHR | 2008-11-28 | 2015-11-30 | 40 | 2008, 2009, 2010, 2014, 2015 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2018-05-31 | 2021-07-30 | 39 | 2018, 2019, 2020, 2021 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| CNC | 2012-04-30 | 2016-12-30 | 36 | 2012, 2013, 2015, 2016 |
| ISRG | 2008-11-28 | 2025-07-31 | 36 | 2008, 2009, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| CRM | 2008-11-28 | 2020-03-31 | 33 | 2008, 2010, 2011, 2012, 2019, 2020 |
| HTHT | 2016-12-30 | 2019-08-30 | 33 | 2016, 2017, 2018, 2019 |
| GMAB.CO | 2015-01-30 | 2021-10-29 | 33 | 2015, 2016, 2017, 2018, 2021 |
| CMG | 2010-12-31 | 2015-09-30 | 33 | 2010, 2011, 2012, 2015 |
| GILD | 2008-11-28 | 2015-11-30 | 30 | 2008, 2009, 2010, 2014, 2015 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 13, 2012: 17, 2013: 17, 2014: 18, 2015: 22, 2016: 19, 2017: 18, 2018: 20, 2019: 15, 2020: 17, 2021: 17, 2022: 17, 2023: 12, 2024: 19, 2025: 18, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 49 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2012-11-30 | 48 | 2008, 2009, 2010, 2011, 2012 |
| NFLX | 2009-10-30 | 2019-04-30 | 48 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| DXCM | 2014-03-31 | 2021-06-30 | 47 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| AMZN | 2008-12-31 | 2018-09-28 | 43 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| AAPL | 2008-11-28 | 2012-11-30 | 41 | 2008, 2009, 2010, 2011, 2012 |
| TSLA | 2013-12-31 | 2022-12-30 | 41 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-11-30 | 36 | 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2021-03-31 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| TDG | 2012-02-29 | 2020-02-28 | 28 | 2012, 2013, 2014, 2016, 2020 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ILMN | 2008-11-28 | 2015-08-31 | 27 | 2008, 2009, 2014, 2015 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2022-11-30 | 25 | 2009, 2015, 2016, 2017, 2021, 2022 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| TFII.TO | 2012-07-31 | 2023-04-28 | 21 | 2012, 2013, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 21 | 2018, 2019, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 20 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| CMG | 2010-12-31 | 2012-07-31 | 20 | 2010, 2011, 2012 |
| MNST | 2012-01-31 | 2016-04-29 | 19 | 2012, 2013, 2015, 2016 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-12-31 | 18 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| URI | 2013-09-30 | 2024-08-30 | 16 | 2013, 2014, 2024 |
| UTHR | 2008-12-31 | 2014-12-31 | 16 | 2008, 2009, 2010, 2014 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 13, 2012: 17, 2013: 17, 2014: 18, 2015: 22, 2016: 19, 2017: 18, 2018: 20, 2019: 15, 2020: 17, 2021: 17, 2022: 17, 2023: 12, 2024: 19, 2025: 18, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 49 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2012-11-30 | 48 | 2008, 2009, 2010, 2011, 2012 |
| NFLX | 2009-10-30 | 2019-04-30 | 48 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| DXCM | 2014-03-31 | 2021-06-30 | 47 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| AMZN | 2008-12-31 | 2018-09-28 | 43 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| AAPL | 2008-11-28 | 2012-11-30 | 41 | 2008, 2009, 2010, 2011, 2012 |
| TSLA | 2013-12-31 | 2022-12-30 | 41 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-11-30 | 36 | 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2021-03-31 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| TDG | 2012-02-29 | 2020-02-28 | 28 | 2012, 2013, 2014, 2016, 2020 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ILMN | 2008-11-28 | 2015-08-31 | 27 | 2008, 2009, 2014, 2015 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2022-11-30 | 25 | 2009, 2015, 2016, 2017, 2021, 2022 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| TFII.TO | 2012-07-31 | 2023-04-28 | 21 | 2012, 2013, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 21 | 2018, 2019, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 20 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| CMG | 2010-12-31 | 2012-07-31 | 20 | 2010, 2011, 2012 |
| MNST | 2012-01-31 | 2016-04-29 | 19 | 2012, 2013, 2015, 2016 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| INCY | 2014-08-29 | 2016-07-29 | 18 | 2014, 2015, 2016 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-12-31 | 18 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| URI | 2013-09-30 | 2024-08-30 | 16 | 2013, 2014, 2024 |
| UTHR | 2008-12-31 | 2014-12-31 | 16 | 2008, 2009, 2010, 2014 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 21, 2010: 19, 2011: 17, 2012: 18, 2013: 20, 2014: 20, 2015: 18, 2016: 18, 2017: 20, 2018: 21, 2019: 18, 2020: 17, 2021: 19, 2022: 24, 2023: 20, 2024: 19, 2025: 17, 2026: 14. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-09-30 | 51 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-12-31 | 49 | 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2009-10-30 | 2019-04-30 | 45 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| ULTA | 2010-09-30 | 2023-04-28 | 45 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| BKNG | 2008-11-28 | 2012-07-31 | 44 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-03-31 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 41 | 2014, 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-03-31 | 2020-09-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2013-07-31 | 2025-06-30 | 31 | 2013, 2014, 2015, 2019, 2020, 2024, 2025 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2016, 2017 |
| AVGO | 2014-11-28 | 2017-10-31 | 29 | 2014, 2015, 2016, 2017 |
| REGN | 2011-10-31 | 2014-03-31 | 29 | 2011, 2012, 2013, 2014 |
| GILD | 2008-11-28 | 2014-10-31 | 28 | 2008, 2009, 2013, 2014 |
| MELI | 2010-12-31 | 2021-02-26 | 27 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| PANW | 2015-07-31 | 2023-12-29 | 26 | 2015, 2016, 2022, 2023 |
| URI | 2012-12-31 | 2024-05-31 | 25 | 2012, 2013, 2014, 2023, 2024 |
| TSCO | 2010-03-31 | 2013-04-30 | 25 | 2010, 2011, 2012, 2013 |
| 6857.T | 2020-02-28 | 2026-12-31 | 24 | 2020, 2021, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-08-31 | 24 | 2008, 2009, 2014, 2015 |
| TDG | 2008-11-28 | 2020-02-28 | 23 | 2008, 2009, 2010, 2012, 2013, 2020 |
| FTNT | 2012-06-29 | 2023-05-31 | 23 | 2012, 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2024-01-31 | 2026-02-27 | 22 | 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2021-10-29 | 22 | 2018, 2019, 2020, 2021 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| MNST | 2012-01-31 | 2016-06-30 | 20 | 2012, 2015, 2016 |
| CRDO | 2025-02-28 | 2026-10-30 | 20 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CMG | 2010-12-31 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| FFIV | 2010-03-31 | 2011-11-30 | 17 | 2010, 2011 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 16 | 2020, 2021, 2022, 2025 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| INSM | 2025-02-28 | 2026-12-31 | 16 | 2025, 2026 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 16 | 9 / 7 | 42% | 7.1% | 56% | +13.5% | +11.1% | 7 | 8 | 5 | 1 | 85 |
| 2020-02-19 | 27 | 21 / 6 | 37% | 7.3% | 63% | +20.5% | +22.4% | 10 | 17 | 9 | 7 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.7% | +20.6% | 13 | 14 | 11 | 7 | 42 |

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
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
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
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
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
| SMCI | 2023 | 2008-01-31 | 2010-02-26 | +7815% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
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
| ORLY | 2015 | 2009-07-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 640; with income statements: 639; with ≥ 40 quarters (10y): 572; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 639; median quarters per ticker: 120; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
