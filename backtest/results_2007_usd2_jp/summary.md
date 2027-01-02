# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:28 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 756 tickers with prices · 779 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10426 | +0.6% | +1.7% | +3.4% | +7.5% | 51% | +19.6% | +0.5% |
| 2 | 10643 | +0.3% | +1.0% | +2.1% | +4.4% | 50% | +16.5% | -2.6% |
| 3 | 10704 | +0.4% | +0.9% | +1.5% | +3.5% | 51% | +15.5% | -3.5% |
| 4 | 10749 | +0.3% | +1.1% | +2.1% | +4.3% | 52% | +16.3% | -2.7% |
| 5 | 10739 | +0.5% | +1.5% | +2.9% | +5.6% | 54% | +17.7% | -1.4% |
| 6 | 10621 | +0.5% | +1.6% | +3.2% | +6.4% | 55% | +18.4% | -0.7% |
| 7 | 10675 | +0.6% | +1.7% | +3.7% | +8.0% | 57% | +20.1% | +0.9% |
| 8 | 10554 | +0.6% | +2.0% | +4.2% | +8.1% | 55% | +20.2% | +1.1% |
| 9 | 10481 | +0.7% | +2.0% | +4.6% | +9.2% | 56% | +21.2% | +2.2% |
| 10 | 10238 | +1.0% | +3.1% | +6.3% | +13.4% | 57% | +25.5% | +6.5% |

Top decile minus bottom decile, 12M excess return: **+5.9 pp**; rank correlation of decile vs 12M excess: **0.78**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 99351 | 13.9% | 3.3% | 5.1% |
| Score decile 10 | 9593 | 21.5% | 6.3% | 7.2% |
| Score decile 1 | 9796 | 15.4% | 4.4% | 5.8% |
| Score top quintile ∩ buy state | 7506 | 19.2% | 5.3% | 6.3% |
| Score top decile ∩ buy state | 3916 | 21.2% | 6.7% | 7.5% |
| Financials lane top decile ∩ buy state | 513 | 9.7% | 0.8% | 5.5% |
| Current gates proxy | 10797 | 16.4% | 4.8% | 9.4% |
| Inflection (buy state + accelerating growth) | 12581 | 16.0% | 4.3% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 15941 | 16.0% | 4.1% | 5.2% |
| Buy state, any score (all tickers) | 38038 | 12.9% | 3.2% | 5.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.4% / 61% (n=5930)
- 2020–22: +4.2% / 48% (n=1746)
- 2023–26: +15.7% / 54% (n=1917)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 51009 | +0.8% / +0.3% | 52% | +2.3% / +1.0% | 53% | +8.0% / +2.4% | 53% | +0.2% | +1.0% |
| Caution | 25658 | +0.3% / +0.1% | 51% | +1.0% / +0.3% | 51% | +3.8% / +0.1% | 50% | -0.1% | -1.6% |
| Ignition | 10 | +1.3% / -2.6% | 40% | +12.1% / -3.1% | 40% | +25.7% / +6.2% | 60% | +1.0% | +21.2% |
| Pullback-buy | 246 | -0.4% / -1.5% | 44% | +0.3% / -0.3% | 48% | +5.8% / +0.2% | 50% | -0.7% | +0.4% |
| Breakout | 4807 | +0.4% / +0.1% | 51% | +1.0% / -0.0% | 50% | +6.7% / +1.4% | 52% | -0.1% | +1.6% |
| Confirmed trend | 35520 | +0.4% / +0.1% | 51% | +1.3% / +0.3% | 51% | +6.6% / +1.8% | 53% | +0.1% | +1.7% |
| Base | 37849 | +0.1% / +0.0% | 50% | +0.6% / +0.1% | 50% | +3.0% / +0.5% | 51% | -0.3% | -2.1% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5573 | +1.1% | +3.4% | +13.8% | 59% |
| Caution | 3295 | +0.5% | +2.1% | +9.8% | 55% |
| Pullback-buy | 62 | +1.8% | +2.4% | +8.8% | 60% |
| Breakout | 951 | +0.7% | +1.2% | +9.5% | 53% |
| Confirmed trend | 6882 | +0.9% | +2.7% | +11.9% | 56% |
| Base | 3995 | +0.7% | +1.8% | +8.5% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.1% | +23.5% | 0.56 | -40.4% | 49% | 3 |
| Financials lane: top quintile ∩ Buy state | +10.6% | +18.1% | 0.65 | -31.7% | 55% | 5 |
| Score top decile | +21.0% | +20.2% | 1.05 | -43.7% | 66% | 45 |
| Score top quintile ∩ Buy state | +18.2% | +20.6% | 0.92 | -56.1% | 65% | 35 |
| Score top decile ∩ Buy state | +20.7% | +21.1% | 1.00 | -49.3% | 63% | 18 |
| Score top decile ∩ Confirmed trend | +21.7% | +21.6% | 1.02 | -49.4% | 62% | 16 |
| Buy state only (all tickers) | +13.2% | +15.4% | 0.89 | -46.4% | 65% | 177 |
| Inflection (buy state + accelerating growth) | +16.5% | +17.8% | 0.95 | -45.8% | 64% | 59 |
| Score top quintile ∩ Buy state OR Inflection | +16.3% | +17.6% | 0.95 | -48.9% | 63% | 74 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.6% | +22.0% | 1.00 | -57.1% | 65% | 52 |
| 12-1 momentum top decile (all) | +20.0% | +21.3% | 0.97 | -51.0% | 67% | 68 |
| Scored universe (equal weight) | +16.2% | +16.8% | 0.99 | -44.4% | 67% | 462 |
| All tickers (equal weight) | +14.8% | +16.3% | 0.94 | -44.7% | 66% | 677 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.9% | +18.8% | 1.24 | -21.5% | 57% | 18 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.9% | +19.3% | 1.25 | -22.8% | 57% | 16 |
| Score top decile + NDX storm-warning regime | +22.2% | +17.2% | 1.26 | -20.6% | 60% | 45 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.1% | +15.6% | 1.20 | -18.3% | 58% | 59 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.0% | +13.4% | 1.25 | -17.9% | 60% | 462 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.1% | +18.9% | 1.25 | -19.4% | 58% | 18 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.1% | +19.4% | 1.26 | -20.8% | 57% | 16 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.6% | +17.3% | 1.27 | -20.6% | 60% | 45 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.1% | +15.8% | 1.20 | -21.1% | 58% | 59 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.1% | +13.6% | 1.24 | -22.0% | 61% | 462 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1456** across 594 tickers (1160 episodes in names with fundamentals). Median gain 176%, median length 608 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1456 | 92% | **74%** | 41% | 44% |
| Technical buy state (any) | with fundamentals | 1160 | 93% | **76%** | 43% | 46% |
| Score top quintile | with fundamentals | 1160 | 53% | **43%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 1160 | 46% | **32%** | 18% | 33% |
| Current gates proxy | with fundamentals | 1160 | 41% | **26%** | 17% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1160 | 77% | **56%** | 29% | 38% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1160 | 80% | **61%** | 32% | 40% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1420): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 180 | 22% | 38% | 42% | 58% |
| 2009 | 79 | 19% | 44% | 46% | 54% |
| 2010 | 20 | 50% | 60% | 65% | 65% |
| 2011 | 27 | 41% | 70% | 78% | 81% |
| 2012 | 68 | 38% | 59% | 65% | 94% |
| 2013 | 20 | 65% | 65% | 75% | 100% |
| 2014 | 13 | 38% | 46% | 62% | 100% |
| 2015 | 17 | 59% | 88% | 88% | 94% |
| 2016 | 63 | 41% | 75% | 78% | 92% |
| 2017 | 25 | 60% | 72% | 84% | 92% |
| 2018 | 24 | 71% | 96% | 96% | 100% |
| 2019 | 40 | 57% | 70% | 78% | 90% |
| 2020 | 259 | 17% | 52% | 55% | 75% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 85 | 53% | 62% | 68% | 75% |
| 2023 | 67 | 36% | 70% | 73% | 88% |
| 2024 | 58 | 43% | 66% | 74% | 88% |
| 2025 | 98 | 18% | 55% | 59% | 83% |
| 2026 | 12 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2010-01-29 | 52% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-08-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-02-28 | 12% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| 5801.T | 2023-11-23 | 2026-05-26 | +2367% | – |  | – |  | no | -48% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2012-12-31 | 7% | 2011-11-30 | 14% | yes | -14% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.4% | -42.6% | 2026-11-20 | 1.10 | 1580 | 35% | +7.2% | -2.8% | 7% | 0% | 49 / 92 | 21.3 | 37 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.7% | -41.1% | 2026-11-20 | 1.10 | 1580 | 35% | +7.2% | -2.8% | 7% | 0% | 49 / 92 | 21.3 | 37 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -36.4% | 2026-11-20 | 1.10 | 1385 | 37% | +7.8% | -2.5% | 7% | 0% | 63 / 100 | 20.4 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -36.9% | 2026-11-20 | 1.16 | 910 | 43% | +11.9% | -2.7% | 11% | 0% | 98 / 143 | 19.1 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.0% | -34.9% | 2026-11-20 | 1.17 | 910 | 43% | +11.9% | -2.7% | 11% | 0% | 98 / 143 | 19.1 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -29.6% | 2026-11-23 | 1.14 | 822 | 42% | +10.4% | -2.9% | 10% | 0% | 99 / 142 | 17.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.2% | -33.5% | 2026-11-20 | 1.14 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.6% | -30.9% | 2026-11-20 | 1.15 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.7% | -30.3% | 2009-07-08 | 1.11 | 739 | 47% | +14.6% | -1.8% | 12% | 2% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -29.2% | 2026-11-23 | 1.11 | 700 | 45% | +12.1% | -2.6% | 10% | 1% | 117 / 163 | 16.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +24.0% | -26.9% | 2018-12-24 | 1.19 | 898 | 47% | +14.2% | -1.8% | 12% | 1% | 129 / 178 | 23.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.9% | -26.1% | 2026-11-20 | 1.19 | 927 | 47% | +13.9% | -1.7% | 12% | 1% | 128 / 177 | 24.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.9% | -28.8% | 2011-10-03 | 1.15 | 703 | 51% | +29.8% | +0.8% | 17% | 4% | 197 / 341 | 35.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.4% | -29.3% | 2026-11-20 | 1.14 | 667 | 49% | +25.0% | -0.8% | 15% | 3% | 166 / 296 | 29.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.1% | -35.6% | 2026-11-20 | 1.11 | 738 | 47% | +16.7% | -1.7% | 13% | 2% | 134 / 201 | 21.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +23.8% | -33.3% | 2026-11-20 | 1.12 | 745 | 47% | +16.9% | -1.8% | 13% | 2% | 132 / 195 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.2% | -33.3% | 2026-11-20 | 1.18 | 757 | 48% | +19.0% | -1.6% | 13% | 2% | 132 / 196 | 21.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.7% | -28.7% | 2026-11-20 | 1.14 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.4% | -32.9% | 2019-10-02 | 1.03 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.7% | -38.6% | 2009-07-08 | 1.04 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.2% | -57.9% | 2009-07-08 | 0.93 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.9% | -31.4% | 2026-11-20 | 1.03 | 768 | 48% | +9.4% | -1.6% | 9% | 1% | 93 / 144 | 16.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +23.3% | -28.8% | 2026-11-20 | 1.13 | 752 | 46% | +12.3% | -2.2% | 12% | 1% | 112 / 166 | 18.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +24.0% | -30.4% | 2026-11-20 | 1.12 | 632 | 44% | +12.7% | -2.9% | 11% | 1% | 110 / 161 | 15.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.2% | -27.5% | 2026-11-20 | 1.12 | 715 | 46% | +13.5% | -2.2% | 11% | 1% | 121 / 173 | 18.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +24.7% | -27.2% | 2026-11-20 | 1.18 | 677 | 47% | +14.9% | -2.1% | 12% | 1% | 125 / 176 | 17.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.5% | -28.1% | 2023-02-22 | 1.17 | 616 | 46% | +15.4% | -2.1% | 12% | 1% | 125 / 177 | 16.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +23.6% | -29.6% | 2026-11-25 | 1.13 | 568 | 47% | +13.9% | -2.3% | 11% | 1% | 118 / 170 | 14.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.2% | -29.1% | 2026-11-20 | 1.29 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.3% | -30.3% | 2009-07-08 | 1.25 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.6% | -28.7% | 2011-10-03 | 1.02 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +21.0% | -28.9% | 2026-11-20 | 1.09 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.4% | -28.7% | 2011-10-03 | 0.99 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.9% | -27.6% | 2011-12-19 | 1.07 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +31.7% | -34.8% | 2009-07-08 | 1.23 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.1% | -30.9% | 2026-11-20 | 1.21 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +26.7% | -30.9% | 2026-11-20 | 1.18 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +24.0% | -30.9% | 2026-11-20 | 1.14 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +24.8% | -30.9% | 2026-11-20 | 1.17 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +28.0% | -30.9% | 2026-11-20 | 1.23 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +25.6% | -30.9% | 2026-11-20 | 1.18 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +28.8% | -30.9% | 2026-11-20 | 1.24 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +28.6% | -30.9% | 2026-11-20 | 1.24 | 848 | 46% | +14.1% | -1.9% | 12% | 1% | 113 / 164 | 20.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +24.7% | -30.9% | 2026-11-20 | 1.15 | 861 | 47% | +14.2% | -1.6% | 11% | 1% | 103 / 156 | 19.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.5% | -32.9% | 2020-04-03 | 1.22 | 861 | 47% | +14.2% | -1.6% | 11% | 1% | 103 / 156 | 19.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +27.9% | -33.9% | 2020-04-03 | 1.22 | 861 | 47% | +14.2% | -1.6% | 11% | 1% | 103 / 156 | 19.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +28.1% | -34.0% | 2020-04-03 | 1.22 | 861 | 47% | +14.2% | -1.6% | 11% | 1% | 103 / 156 | 19.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +26.8% | -30.9% | 2026-11-20 | 1.19 | 764 | 45% | +14.3% | -2.6% | 12% | 1% | 120 / 174 | 19.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +32.1% | -30.9% | 2026-11-20 | 1.30 | 764 | 45% | +14.3% | -2.6% | 12% | 1% | 120 / 174 | 19.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +29.8% | -30.9% | 2026-11-20 | 1.26 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +26.4% | -34.8% | 2009-07-08 | 1.12 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +29.5% | -34.8% | 2009-07-08 | 1.18 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +23.2% | -34.8% | 2009-07-08 | 1.08 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +25.9% | -34.8% | 2009-07-08 | 1.09 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +27.9% | -34.8% | 2009-07-08 | 1.14 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +26.7% | -35.5% | 2009-07-08 | 1.14 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +32.0% | -35.5% | 2009-07-08 | 1.25 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +35.1% | -35.5% | 2009-07-08 | 1.30 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +28.5% | -35.5% | 2009-07-08 | 1.20 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.4% | -35.5% | 2009-07-08 | 1.22 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.5% | -35.5% | 2009-07-08 | 1.27 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +27.9% | -30.9% | 2026-11-20 | 1.18 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.9% | -30.9% | 2026-11-20 | 1.24 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +32.5% | -30.9% | 2026-11-20 | 1.28 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +33.6% | -30.9% | 2026-11-20 | 1.30 | 739 | 47% | +14.4% | -2.0% | 12% | 1% | 124 / 174 | 19.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +33.6% | -29.1% | 2026-11-20 | 1.39 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.1% | -35.5% | 2009-07-08 | 1.38 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +35.3% | -41.4% | 2009-07-08 | 1.32 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +33.1% | -29.7% | 2026-11-20 | 1.37 | 934 | 48% | +18.7% | -1.0% | 14% | 1% | 126 / 173 | 23.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.6% | -35.5% | 2009-07-08 | 1.35 | 934 | 48% | +18.7% | -1.0% | 14% | 1% | 126 / 173 | 23.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +33.0% | -32.4% | 2026-11-20 | 1.36 | 909 | 48% | +18.7% | -1.6% | 14% | 1% | 132 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.5% | -35.5% | 2009-07-08 | 1.34 | 909 | 48% | +18.7% | -1.6% | 14% | 1% | 132 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +31.9% | -34.6% | 2026-11-20 | 1.33 | 952 | 47% | +18.1% | -1.8% | 14% | 1% | 129 / 178 | 24.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.4% | -35.5% | 2009-07-08 | 1.31 | 952 | 47% | +18.1% | -1.8% | 14% | 1% | 129 / 178 | 24.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.4% | -29.9% | 2023-10-27 | 1.30 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +30.2% | -30.3% | 2009-07-08 | 1.26 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.2% | -30.0% | 2023-10-27 | 1.35 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +32.5% | -30.3% | 2009-07-08 | 1.29 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.9% | -30.0% | 2023-10-27 | 1.38 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +34.1% | -30.3% | 2009-07-08 | 1.32 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.9% | -30.0% | 2023-10-27 | 1.40 | 958 | 47% | +16.5% | -1.6% | 12% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.0% | -30.3% | 2009-07-08 | 1.34 | 958 | 47% | +16.2% | -1.7% | 13% | 1% | 112 / 162 | 22.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.8% | -35.5% | 2026-11-20 | 1.17 | 861 | 47% | +15.3% | -1.7% | 12% | 2% | 129 / 177 | 22.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.8% | -32.3% | 2026-11-20 | 1.18 | 861 | 47% | +15.3% | -1.7% | 12% | 2% | 129 / 177 | 22.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -32.1% | 2026-11-20 | 1.16 | 877 | 46% | +12.9% | -2.1% | 10% | 1% | 117 / 163 | 21.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +22.9% | -54.3% | 2009-07-08 | 0.98 | 861 | 47% | +15.3% | -1.7% | 12% | 2% | 129 / 177 | 22.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.2% | -36.6% | 2009-07-08 | 1.28 | 861 | 47% | +15.3% | -1.7% | 12% | 2% | 129 / 177 | 22.4 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -41.9% | 2026-11-20 | 1.12 | 704 | 44% | +13.7% | -2.5% | 11% | 1% | 118 / 162 | 16.8 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.0% | -39.8% | 2026-11-20 | 1.12 | 704 | 44% | +13.7% | -2.5% | 11% | 1% | 118 / 162 | 16.8 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -38.0% | 2026-12-22 | 1.15 | 657 | 47% | +13.5% | -1.5% | 11% | 1% | 114 / 160 | 15.6 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.8% | -29.6% | 2026-11-20 | 1.23 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.6% | -27.3% | 2026-11-20 | 1.22 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.2% | 2023-02-24 | 1.23 | 770 | 48% | +16.6% | -0.8% | 13% | 1% | 123 / 181 | 20.7 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.3% | -27.1% | 2018-12-24 | 1.19 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -30.2% | 2019-03-06 | 1.07 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.3% | -37.8% | 2009-07-08 | 1.09 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.1% | -57.4% | 2009-07-08 | 0.99 | 757 | 48% | +18.7% | -0.6% | 14% | 2% | 152 / 197 | 22.1 | 37 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +26.8% | -41.3% | 2026-11-25 | 1.12 | 1027 | 35% | +6.8% | -2.9% | 7% | 0% | 51 / 91 | 13.8 | 23 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.2% | -39.9% | 2026-11-25 | 1.12 | 1027 | 35% | +6.8% | -2.9% | 7% | 0% | 51 / 91 | 13.8 | 23 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -36.8% | 2026-11-25 | 1.09 | 899 | 37% | +7.1% | -2.6% | 7% | 0% | 69 / 98 | 13.0 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -32.2% | 2020-03-12 | 1.10 | 590 | 42% | +10.6% | -3.0% | 11% | 0% | 99 / 137 | 12.0 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -31.5% | 2020-03-12 | 1.14 | 590 | 42% | +10.6% | -3.0% | 11% | 0% | 99 / 137 | 12.0 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -32.8% | 2020-04-09 | 1.03 | 521 | 40% | +8.7% | -3.9% | 10% | 0% | 97 / 134 | 10.5 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.5% | -36.8% | 2020-03-12 | 1.09 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -36.5% | 2020-03-12 | 1.13 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.0% | -34.1% | 2020-03-12 | 1.11 | 480 | 48% | +14.1% | -1.4% | 11% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -35.6% | 2020-04-09 | 1.02 | 445 | 44% | +10.5% | -2.9% | 10% | 0% | 112 / 154 | 10.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.2% | -33.4% | 2020-03-12 | 1.10 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.7% | -39.6% | 2020-05-28 | 0.99 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -37.7% | 2020-03-20 | 1.01 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -50.3% | 2008-10-09 | 0.94 | 480 | 48% | +14.1% | -1.1% | 12% | 1% | 120 / 168 | 12.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -27.7% | 2011-11-25 | 1.30 | 692 | 49% | +17.4% | -0.6% | 13% | 1% | 112 / 156 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -29.4% | 2025-04-07 | 1.28 | 692 | 49% | +17.0% | -0.6% | 13% | 1% | 112 / 156 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -29.9% | 2023-10-27 | 1.35 | 692 | 49% | +17.4% | -0.6% | 13% | 1% | 112 / 156 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.7% | -31.6% | 2010-07-02 | 1.31 | 692 | 49% | +17.0% | -0.6% | 13% | 1% | 112 / 156 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.2% | -30.2% | 2026-11-20 | 1.18 | 576 | 48% | +14.4% | -1.4% | 12% | 1% | 130 / 173 | 14.9 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.4% | -27.8% | 2011-08-22 | 1.19 | 576 | 48% | +14.4% | -1.4% | 12% | 1% | 130 / 173 | 14.9 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -29.2% | 2011-08-22 | 1.14 | 586 | 46% | +11.1% | -2.6% | 10% | 0% | 118 / 156 | 13.8 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -35.5% | 2026-11-23 | 1.06 | 461 | 47% | +11.7% | -1.5% | 10% | 1% | 119 / 155 | 10.6 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.4% | -32.6% | 2011-12-19 | 1.07 | 461 | 47% | +11.7% | -1.5% | 10% | 1% | 119 / 155 | 10.6 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -35.7% | 2011-12-19 | 0.94 | 430 | 48% | +10.4% | -1.4% | 10% | 1% | 118 / 151 | 9.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +29.8% | -29.8% | 2026-11-20 | 1.20 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -27.7% | 2026-11-20 | 1.21 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -28.1% | 2025-04-07 | 1.18 | 513 | 48% | +14.9% | -0.7% | 13% | 1% | 123 / 176 | 13.5 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.3% | 2018-12-24 | 1.19 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.6% | 2019-03-06 | 1.08 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.6% | -29.7% | 2008-10-27 | 1.11 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.6% | -52.4% | 2008-10-27 | 1.02 | 502 | 49% | +18.1% | -0.5% | 14% | 2% | 152 / 196 | 14.7 | 23 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +27.4% | -43.8% | 2026-11-20 | 1.14 | 1035 | 35% | +6.9% | -2.9% | 7% | 0% | 52 / 91 | 13.9 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +26.8% | -42.3% | 2026-11-20 | 1.15 | 1035 | 35% | +6.9% | -2.9% | 7% | 0% | 52 / 91 | 13.9 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -44.5% | 2026-11-20 | 1.12 | 910 | 37% | +7.2% | -2.7% | 7% | 0% | 69 / 98 | 13.1 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -34.5% | 2020-03-12 | 1.11 | 595 | 41% | +10.9% | -3.1% | 12% | 0% | 99 / 137 | 12.1 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -33.9% | 2020-03-12 | 1.14 | 595 | 41% | +10.9% | -3.1% | 12% | 0% | 99 / 137 | 12.1 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -35.8% | 2020-04-09 | 1.02 | 530 | 39% | +8.8% | -4.2% | 10% | 0% | 96 / 133 | 10.6 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -34.6% | 2020-03-12 | 1.11 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -34.1% | 2020-03-12 | 1.15 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -31.8% | 2020-03-12 | 1.13 | 486 | 48% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -32.5% | 2020-04-09 | 1.04 | 454 | 43% | +10.6% | -3.2% | 11% | 0% | 108 / 153 | 10.4 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -30.8% | 2020-03-12 | 1.12 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -37.3% | 2020-05-28 | 1.01 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.5% | -35.3% | 2020-03-20 | 1.03 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.3% | -50.4% | 2008-10-09 | 0.96 | 486 | 47% | +14.5% | -1.4% | 12% | 1% | 118 / 167 | 12.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -27.7% | 2011-11-25 | 1.30 | 701 | 49% | +17.3% | -0.8% | 13% | 1% | 110 / 155 | 16.3 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -29.0% | 2025-04-07 | 1.28 | 701 | 48% | +16.9% | -1.2% | 13% | 1% | 110 / 155 | 16.3 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.8% | -30.9% | 2023-10-27 | 1.35 | 701 | 49% | +17.3% | -0.8% | 13% | 1% | 110 / 155 | 16.3 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.3% | -32.0% | 2023-10-27 | 1.30 | 701 | 48% | +16.9% | -1.2% | 13% | 1% | 110 / 155 | 16.3 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.5% | -31.0% | 2026-11-20 | 1.19 | 582 | 48% | +14.1% | -1.2% | 12% | 1% | 128 / 172 | 15.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -27.8% | 2011-08-22 | 1.22 | 582 | 48% | +14.1% | -1.2% | 12% | 1% | 128 / 172 | 15.0 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.8% | 2026-11-20 | 1.17 | 594 | 46% | +11.0% | -2.6% | 10% | 0% | 114 / 155 | 13.8 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -41.1% | 2026-12-14 | 1.03 | 472 | 45% | +10.9% | -2.7% | 10% | 1% | 118 / 154 | 10.7 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -38.8% | 2026-12-14 | 1.04 | 472 | 45% | +10.9% | -2.7% | 10% | 1% | 118 / 154 | 10.7 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -36.3% | 2026-12-21 | 0.96 | 440 | 46% | +10.2% | -2.7% | 10% | 1% | 116 / 150 | 9.9 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +29.6% | -30.8% | 2026-11-20 | 1.21 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -28.8% | 2026-11-20 | 1.22 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -28.7% | 2026-11-20 | 1.19 | 520 | 48% | +14.4% | -0.7% | 13% | 1% | 123 / 174 | 13.5 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.6% | -27.4% | 2018-12-24 | 1.20 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -32.6% | 2019-03-06 | 1.10 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +24.8% | -29.7% | 2008-10-27 | 1.12 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +26.7% | -52.4% | 2008-10-27 | 1.03 | 508 | 49% | +17.4% | -0.4% | 14% | 2% | 153 / 193 | 14.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.3% | -41.8% | 2026-11-25 | 1.10 | 1016 | 35% | +6.8% | -2.9% | 7% | 0% | 52 / 91 | 13.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.7% | -40.4% | 2026-11-25 | 1.10 | 1016 | 35% | +6.8% | -2.9% | 7% | 0% | 52 / 91 | 13.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -37.4% | 2026-11-25 | 1.07 | 891 | 37% | +7.1% | -2.6% | 7% | 0% | 69 / 98 | 12.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -34.0% | 2026-11-20 | 1.09 | 581 | 42% | +10.7% | -3.0% | 11% | 0% | 99 / 137 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -32.5% | 2020-03-12 | 1.13 | 581 | 42% | +10.7% | -3.0% | 11% | 0% | 99 / 137 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -33.7% | 2020-04-09 | 1.01 | 512 | 40% | +8.7% | -4.0% | 10% | 0% | 98 / 135 | 10.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.5% | -34.6% | 2020-03-12 | 1.09 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -34.1% | 2020-03-12 | 1.12 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.0% | -31.8% | 2020-03-12 | 1.10 | 477 | 48% | +14.0% | -1.3% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -32.5% | 2020-04-09 | 1.01 | 441 | 44% | +10.3% | -2.9% | 10% | 0% | 112 / 154 | 10.2 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -30.8% | 2020-03-12 | 1.09 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -37.3% | 2020-05-28 | 0.99 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -35.3% | 2020-03-20 | 1.00 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -50.3% | 2008-10-09 | 0.93 | 477 | 48% | +14.0% | -1.2% | 12% | 1% | 119 / 167 | 12.0 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -27.7% | 2011-11-25 | 1.29 | 687 | 49% | +17.3% | -0.6% | 13% | 1% | 112 / 156 | 16.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.3% | -29.4% | 2025-04-07 | 1.27 | 687 | 49% | +16.8% | -0.7% | 13% | 1% | 112 / 156 | 16.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -29.9% | 2023-10-27 | 1.34 | 687 | 49% | +17.3% | -0.6% | 13% | 1% | 112 / 156 | 16.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -31.6% | 2010-07-02 | 1.30 | 687 | 49% | +16.8% | -0.7% | 13% | 1% | 112 / 156 | 16.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -31.3% | 2026-11-20 | 1.15 | 572 | 48% | +14.0% | -1.4% | 12% | 1% | 128 / 172 | 14.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.9% | -27.8% | 2011-08-22 | 1.17 | 572 | 48% | +14.0% | -1.4% | 12% | 1% | 128 / 172 | 14.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.5% | 2025-04-07 | 1.11 | 583 | 45% | +10.9% | -2.6% | 10% | 0% | 117 / 155 | 13.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.3% | -35.6% | 2026-11-23 | 1.04 | 455 | 47% | +11.6% | -1.7% | 10% | 1% | 118 / 155 | 10.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.0% | -32.6% | 2011-12-19 | 1.05 | 455 | 47% | +11.6% | -1.7% | 10% | 1% | 118 / 155 | 10.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -35.7% | 2011-12-19 | 0.92 | 426 | 47% | +10.4% | -1.5% | 10% | 1% | 118 / 151 | 9.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.0% | -29.8% | 2026-11-20 | 1.18 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -27.7% | 2026-11-20 | 1.18 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -28.5% | 2025-04-07 | 1.16 | 510 | 47% | +14.8% | -0.7% | 13% | 1% | 123 / 176 | 13.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.3% | 2018-12-24 | 1.16 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.2% | -32.6% | 2019-03-06 | 1.06 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.0% | -29.7% | 2008-10-27 | 1.09 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.9% | -52.4% | 2008-10-27 | 1.00 | 499 | 49% | +17.8% | -0.5% | 14% | 2% | 152 / 196 | 14.6 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +26.1% | -41.8% | 2026-11-25 | 1.10 | 1027 | 35% | +7.0% | -2.9% | 7% | 0% | 52 / 91 | 13.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.3% | -40.4% | 2026-11-25 | 1.10 | 1027 | 35% | +7.0% | -2.9% | 7% | 0% | 52 / 91 | 13.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -37.4% | 2026-11-25 | 1.07 | 902 | 37% | +7.3% | -2.6% | 7% | 0% | 69 / 98 | 13.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.7% | -34.0% | 2026-11-20 | 1.07 | 586 | 42% | +10.4% | -3.0% | 11% | 0% | 99 / 137 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.9% | -32.5% | 2020-03-12 | 1.11 | 586 | 42% | +10.4% | -3.0% | 11% | 0% | 99 / 137 | 11.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -33.7% | 2020-04-09 | 0.99 | 517 | 40% | +8.4% | -4.1% | 10% | 0% | 97 / 134 | 10.4 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -34.6% | 2020-03-12 | 1.07 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -34.1% | 2020-03-12 | 1.10 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.4% | -31.8% | 2020-03-12 | 1.09 | 483 | 48% | +13.6% | -1.5% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -32.5% | 2020-04-09 | 0.99 | 447 | 44% | +10.0% | -3.0% | 10% | 0% | 110 / 153 | 10.3 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -30.8% | 2020-03-12 | 1.07 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -37.3% | 2020-05-28 | 0.96 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.1% | -35.3% | 2020-03-20 | 0.98 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.8% | -50.3% | 2008-10-09 | 0.91 | 483 | 47% | +13.6% | -1.4% | 12% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.1% | -27.7% | 2011-11-25 | 1.28 | 697 | 49% | +16.9% | -0.8% | 12% | 1% | 112 / 154 | 16.2 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.9% | -29.4% | 2025-04-07 | 1.26 | 697 | 49% | +16.5% | -0.7% | 12% | 1% | 112 / 154 | 16.2 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.5% | -29.9% | 2023-10-27 | 1.34 | 697 | 49% | +16.9% | -0.8% | 12% | 1% | 112 / 154 | 16.2 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.3% | -33.9% | 2010-07-02 | 1.30 | 697 | 49% | +16.5% | -0.7% | 12% | 1% | 112 / 154 | 16.2 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.3% | -31.3% | 2026-11-20 | 1.15 | 582 | 48% | +14.0% | -1.6% | 12% | 1% | 126 / 171 | 14.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.5% | -27.6% | 2025-04-07 | 1.17 | 582 | 48% | +14.0% | -1.6% | 12% | 1% | 126 / 171 | 14.9 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -29.5% | 2025-04-07 | 1.11 | 592 | 45% | +11.0% | -2.7% | 10% | 0% | 117 / 155 | 13.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -35.5% | 2026-11-23 | 1.08 | 459 | 46% | +11.8% | -2.0% | 10% | 1% | 118 / 155 | 10.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.5% | -32.1% | 2026-11-23 | 1.08 | 459 | 46% | +11.8% | -2.0% | 10% | 1% | 118 / 155 | 10.5 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -31.8% | 2019-01-14 | 0.95 | 430 | 47% | +10.8% | -1.9% | 10% | 1% | 118 / 151 | 9.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +29.0% | -29.8% | 2026-11-20 | 1.19 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -27.7% | 2026-11-20 | 1.19 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -28.5% | 2025-04-07 | 1.17 | 517 | 47% | +15.1% | -0.7% | 13% | 1% | 123 / 176 | 13.7 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -27.3% | 2018-12-24 | 1.16 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.9% | -32.6% | 2019-03-06 | 1.05 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -29.7% | 2008-10-27 | 1.08 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.7% | -52.4% | 2008-10-27 | 1.00 | 506 | 48% | +18.0% | -0.6% | 14% | 2% | 152 / 195 | 14.8 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +26.4% | -41.8% | 2026-11-25 | 1.11 | 1023 | 35% | +7.0% | -2.9% | 6% | 0% | 51 / 91 | 13.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.5% | -40.4% | 2026-11-25 | 1.10 | 1023 | 35% | +7.0% | -2.9% | 6% | 0% | 51 / 91 | 13.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -37.4% | 2026-11-25 | 1.07 | 898 | 37% | +7.1% | -2.6% | 6% | 0% | 69 / 97 | 12.9 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -34.0% | 2026-11-20 | 1.06 | 584 | 42% | +10.3% | -3.1% | 11% | 0% | 99 / 137 | 11.8 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -32.5% | 2020-03-12 | 1.09 | 584 | 42% | +10.3% | -3.1% | 11% | 0% | 99 / 137 | 11.8 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -33.7% | 2020-04-09 | 0.97 | 515 | 40% | +8.3% | -4.1% | 10% | 0% | 97 / 134 | 10.4 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -34.6% | 2020-03-12 | 1.06 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -34.1% | 2020-03-12 | 1.09 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.1% | -31.8% | 2020-03-12 | 1.07 | 481 | 48% | +13.5% | -1.5% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -32.5% | 2020-04-09 | 0.97 | 445 | 44% | +9.8% | -3.0% | 10% | 0% | 110 / 152 | 10.2 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.2% | -30.8% | 2020-03-12 | 1.05 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.8% | -37.3% | 2020-05-28 | 0.95 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.9% | -35.3% | 2020-03-20 | 0.97 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.6% | -50.3% | 2008-10-09 | 0.90 | 481 | 47% | +13.4% | -1.4% | 11% | 1% | 119 / 166 | 12.0 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.0% | -27.7% | 2011-11-25 | 1.27 | 699 | 49% | +16.7% | -0.8% | 12% | 1% | 110 / 153 | 16.1 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.8% | -29.3% | 2025-04-07 | 1.26 | 699 | 48% | +16.3% | -0.8% | 12% | 1% | 110 / 153 | 16.1 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.3% | -29.9% | 2023-10-27 | 1.33 | 699 | 49% | +16.7% | -0.8% | 12% | 1% | 110 / 153 | 16.1 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.1% | -33.9% | 2010-07-02 | 1.30 | 699 | 48% | +16.3% | -0.8% | 12% | 1% | 110 / 153 | 16.1 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.4% | -31.3% | 2026-11-20 | 1.15 | 578 | 48% | +13.9% | -1.7% | 11% | 1% | 126 / 171 | 14.8 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.5% | -27.6% | 2025-04-07 | 1.17 | 578 | 48% | +13.9% | -1.7% | 11% | 1% | 126 / 171 | 14.8 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.5% | 2025-04-07 | 1.11 | 588 | 45% | +10.9% | -2.8% | 10% | 0% | 117 / 155 | 13.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -35.5% | 2026-11-23 | 1.07 | 458 | 47% | +11.7% | -1.9% | 10% | 1% | 118 / 155 | 10.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -32.1% | 2026-11-23 | 1.07 | 458 | 47% | +11.7% | -1.9% | 10% | 1% | 118 / 155 | 10.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -31.8% | 2019-01-14 | 0.94 | 429 | 47% | +10.5% | -1.5% | 10% | 1% | 118 / 151 | 9.6 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +29.2% | -29.8% | 2026-11-20 | 1.19 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -27.7% | 2026-11-20 | 1.19 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -28.5% | 2025-04-07 | 1.17 | 513 | 47% | +15.0% | -0.7% | 13% | 1% | 123 / 176 | 13.5 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -27.3% | 2018-12-24 | 1.16 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -32.6% | 2019-03-06 | 1.05 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.9% | -29.7% | 2008-10-27 | 1.09 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.0% | -52.4% | 2008-10-27 | 1.00 | 502 | 49% | +18.0% | -0.5% | 14% | 2% | 152 / 195 | 14.7 | 23 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +29.1% | -43.3% | 2026-11-25 | 1.21 | 1040 | 35% | +7.5% | -2.9% | 7% | 0% | 44 / 88 | 13.4 | 23 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.8% | -42.0% | 2026-11-25 | 1.20 | 1040 | 35% | +7.5% | -2.9% | 7% | 0% | 44 / 88 | 13.4 | 23 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -39.1% | 2026-11-25 | 1.21 | 893 | 37% | +8.2% | -2.6% | 8% | 0% | 63 / 96 | 12.7 | 23 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -34.5% | 2026-11-20 | 1.22 | 590 | 42% | +11.9% | -2.9% | 12% | 1% | 97 / 134 | 11.6 | 23 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -32.0% | 2026-11-20 | 1.22 | 590 | 42% | +11.9% | -2.9% | 12% | 1% | 97 / 134 | 11.6 | 23 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -30.0% | 2026-03-30 | 1.14 | 515 | 42% | +9.5% | -3.1% | 10% | 0% | 98 / 133 | 10.3 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -31.4% | 2026-11-20 | 1.18 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -28.5% | 2026-11-20 | 1.20 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -28.0% | 2009-07-06 | 1.16 | 484 | 46% | +14.7% | -1.9% | 12% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.6% | 2026-11-23 | 1.12 | 446 | 43% | +11.3% | -2.9% | 11% | 1% | 116 / 153 | 10.1 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.5% | -27.6% | 2018-12-24 | 1.17 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.1% | -32.5% | 2019-03-06 | 1.07 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.6% | -35.4% | 2009-07-06 | 1.09 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.5% | -54.5% | 2009-07-06 | 1.01 | 484 | 46% | +14.6% | -2.1% | 13% | 2% | 125 / 164 | 11.7 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -26.8% | 2025-04-07 | 1.36 | 711 | 48% | +17.5% | -0.8% | 13% | 1% | 112 / 154 | 16.2 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.1% | -28.4% | 2025-04-07 | 1.33 | 711 | 49% | +17.1% | -0.8% | 13% | 1% | 112 / 154 | 16.2 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.9% | -28.1% | 2023-10-26 | 1.43 | 711 | 48% | +17.5% | -0.8% | 13% | 1% | 112 / 154 | 16.2 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -28.5% | 2023-10-26 | 1.39 | 711 | 49% | +17.1% | -0.8% | 13% | 1% | 112 / 154 | 16.2 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -33.6% | 2026-11-20 | 1.24 | 586 | 45% | +15.2% | -2.9% | 13% | 2% | 126 / 167 | 14.4 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.5% | -30.0% | 2026-11-20 | 1.23 | 586 | 45% | +15.2% | -2.9% | 13% | 2% | 126 / 167 | 14.4 | 23 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -30.2% | 2026-11-23 | 1.19 | 590 | 44% | +12.3% | -3.0% | 11% | 1% | 114 / 152 | 13.2 | 23 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.3% | -37.0% | 2026-11-23 | 1.18 | 457 | 46% | +14.1% | -2.2% | 12% | 1% | 113 / 153 | 10.4 | 23 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.0% | -34.0% | 2026-11-23 | 1.17 | 457 | 46% | +14.1% | -2.2% | 12% | 1% | 113 / 153 | 10.4 | 23 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -32.4% | 2026-12-21 | 1.17 | 422 | 48% | +13.4% | -1.7% | 12% | 1% | 114 / 152 | 9.7 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +31.2% | -30.8% | 2016-02-09 | 1.27 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -30.6% | 2016-02-09 | 1.25 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -28.6% | 2023-04-26 | 1.25 | 509 | 47% | +17.2% | -0.9% | 14% | 1% | 123 / 171 | 13.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.2% | -27.6% | 2018-12-24 | 1.23 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.9% | -31.0% | 2019-03-06 | 1.14 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.4% | -29.7% | 2008-10-27 | 1.16 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.1% | -52.1% | 2008-10-27 | 1.06 | 498 | 48% | +19.1% | -0.9% | 14% | 2% | 152 / 189 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.5% | -43.3% | 2026-11-25 | 1.18 | 998 | 35% | +7.5% | -3.0% | 7% | 0% | 47 / 89 | 13.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.1% | -42.0% | 2026-11-25 | 1.16 | 998 | 35% | +7.5% | -3.0% | 7% | 0% | 47 / 89 | 13.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -39.1% | 2026-11-25 | 1.17 | 861 | 37% | +8.1% | -2.7% | 7% | 0% | 64 / 97 | 12.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.1% | -34.5% | 2026-11-20 | 1.18 | 573 | 42% | +11.8% | -3.0% | 12% | 1% | 97 / 134 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -32.0% | 2026-11-20 | 1.18 | 573 | 42% | +11.8% | -3.0% | 12% | 1% | 97 / 134 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -30.0% | 2026-03-30 | 1.08 | 500 | 42% | +9.2% | -3.6% | 10% | 0% | 98 / 133 | 10.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -31.4% | 2026-11-20 | 1.15 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -28.5% | 2026-11-20 | 1.16 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.5% | -28.9% | 2021-05-13 | 1.12 | 472 | 46% | +14.4% | -2.0% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -32.6% | 2026-11-23 | 1.08 | 434 | 43% | +10.8% | -3.0% | 10% | 1% | 116 / 151 | 9.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -27.7% | 2021-05-13 | 1.13 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.2% | -32.5% | 2019-03-06 | 1.01 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -35.4% | 2009-07-06 | 1.05 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.3% | -54.5% | 2009-07-06 | 0.98 | 472 | 46% | +14.3% | -2.1% | 12% | 2% | 124 / 163 | 11.3 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.4% | -26.9% | 2011-10-03 | 1.32 | 696 | 48% | +17.3% | -0.8% | 13% | 1% | 112 / 154 | 15.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.8% | -28.4% | 2025-04-07 | 1.29 | 696 | 48% | +17.0% | -1.1% | 13% | 1% | 112 / 154 | 15.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.3% | -28.1% | 2023-10-26 | 1.40 | 696 | 48% | +17.3% | -0.8% | 13% | 1% | 112 / 154 | 15.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.1% | -28.5% | 2023-10-26 | 1.35 | 696 | 48% | +17.0% | -1.1% | 13% | 1% | 112 / 154 | 15.8 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.6% | -33.6% | 2026-11-20 | 1.21 | 566 | 45% | +14.7% | -2.9% | 13% | 2% | 126 / 166 | 13.9 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.9% | -30.0% | 2026-11-20 | 1.19 | 566 | 45% | +14.7% | -2.9% | 13% | 2% | 126 / 166 | 13.9 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -30.2% | 2026-11-23 | 1.15 | 570 | 44% | +12.0% | -3.1% | 11% | 1% | 114 / 151 | 12.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.3% | -37.0% | 2026-11-23 | 1.17 | 442 | 46% | +13.8% | -2.2% | 12% | 1% | 114 / 153 | 10.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.8% | -34.0% | 2026-11-23 | 1.15 | 442 | 46% | +13.8% | -2.2% | 12% | 1% | 114 / 153 | 10.0 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -32.4% | 2026-12-21 | 1.15 | 409 | 48% | +13.2% | -1.8% | 12% | 1% | 113 / 152 | 9.4 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.4% | -30.8% | 2016-02-09 | 1.25 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -30.6% | 2016-02-09 | 1.22 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -29.0% | 2023-04-26 | 1.23 | 490 | 47% | +17.1% | -1.2% | 14% | 1% | 123 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -27.6% | 2018-12-24 | 1.20 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.6% | -31.0% | 2019-03-06 | 1.10 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -29.7% | 2008-10-27 | 1.13 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.1% | -52.1% | 2008-10-27 | 1.04 | 479 | 47% | +18.9% | -1.2% | 14% | 2% | 151 / 189 | 13.6 | 23 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +23.4% | +21.8% | +19.8% | +21.8% | +21.0% | +21.0% | +23.7% | +23.7% | +23.5% |
| 2010 | +39.3% | +50.5% | +50.5% | +50.5% | +45.7% | +47.9% | +34.0% | +43.4% | +12.8% |
| 2011 | +2.4% | -3.6% | -3.6% | -3.6% | -5.7% | -5.7% | -3.7% | -2.0% | -0.0% |
| 2012 | +25.1% | +13.1% | +13.1% | +13.1% | +13.1% | +13.1% | +30.3% | +24.8% | +13.4% |
| 2013 | +53.6% | +55.7% | +55.7% | +55.7% | +55.7% | +55.7% | +72.5% | +72.5% | +29.6% |
| 2014 | +15.7% | +18.3% | +18.6% | +18.3% | +18.3% | +18.3% | +21.1% | +21.1% | +11.4% |
| 2015 | +13.7% | +22.7% | +20.5% | +22.7% | +22.7% | +22.7% | +26.0% | +26.0% | -0.7% |
| 2016 | +7.8% | +3.3% | +11.9% | +2.1% | +2.1% | +2.1% | +10.6% | +9.5% | +9.5% |
| 2017 | +66.6% | +60.9% | +67.2% | +59.2% | +57.8% | +59.2% | +80.2% | +79.6% | +19.4% |
| 2018 | +10.0% | +23.9% | +23.8% | +26.3% | +26.3% | +26.3% | +19.1% | +21.3% | -6.2% |
| 2019 | +42.0% | +11.8% | +16.0% | +16.0% | +16.0% | +16.0% | +45.1% | +45.1% | +28.9% |
| 2020 | +88.9% | +77.2% | +73.8% | +77.2% | +77.2% | +76.3% | +115.4% | +115.1% | +16.3% |
| 2021 | +42.3% | +63.1% | +66.6% | +62.4% | +62.4% | +51.6% | +35.5% | +23.8% | +26.9% |
| 2022 | -15.3% | -15.6% | -15.6% | -15.6% | -15.6% | -15.0% | -15.9% | -15.2% | -19.4% |
| 2023 | +29.7% | +49.8% | +45.6% | +49.8% | +49.8% | +49.8% | +41.8% | +41.8% | +24.2% |
| 2024 | +39.9% | +50.6% | +48.6% | +50.6% | +50.6% | +51.1% | +24.5% | +24.5% | +23.3% |
| 2025 | +26.4% | +24.3% | +27.5% | +25.7% | +20.2% | +19.7% | +21.4% | +21.4% | +16.4% |
| 2026 | +5.5% | +25.4% | +24.9% | +21.6% | +21.1% | +21.1% | +9.0% | +8.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -5.6% | -5.6% | -5.6% | -5.6% | -5.6% | -4.5% | -4.5% | -38.5% |
| 2009 | +27.7% | +28.1% | +28.1% | +28.1% | +25.2% | +25.2% | +27.3% | +27.3% | +23.5% |
| 2010 | +41.3% | +48.5% | +48.5% | +48.5% | +42.2% | +50.8% | +39.0% | +46.7% | +12.8% |
| 2011 | +11.7% | +0.8% | +0.8% | +0.8% | +9.4% | +9.4% | +14.6% | +21.2% | -0.0% |
| 2012 | +25.9% | +18.4% | +20.0% | +18.4% | +14.5% | +14.5% | +28.2% | +25.1% | +13.4% |
| 2013 | +56.0% | +65.7% | +65.7% | +65.7% | +65.7% | +65.7% | +61.0% | +63.0% | +29.6% |
| 2014 | +19.4% | +19.1% | +19.1% | +19.1% | +19.1% | +19.1% | +20.2% | +20.2% | +11.4% |
| 2015 | +16.8% | +18.4% | +18.5% | +18.4% | +18.4% | +18.4% | +18.2% | +18.2% | -0.7% |
| 2016 | +7.6% | +11.4% | +11.5% | +11.4% | +11.4% | +11.4% | +11.8% | +13.6% | +9.5% |
| 2017 | +61.6% | +58.8% | +59.4% | +58.8% | +57.5% | +58.8% | +79.2% | +79.2% | +19.4% |
| 2018 | +13.3% | +24.7% | +26.0% | +25.8% | +25.8% | +25.8% | +16.2% | +16.9% | -6.2% |
| 2019 | +49.0% | +46.0% | +47.6% | +34.3% | +34.3% | +34.3% | +60.2% | +51.6% | +28.9% |
| 2020 | +83.9% | +84.8% | +84.7% | +82.4% | +82.4% | +82.4% | +101.4% | +97.4% | +16.3% |
| 2021 | +34.7% | +43.4% | +41.7% | +43.3% | +43.3% | +36.7% | +30.8% | +25.8% | +26.9% |
| 2022 | -15.1% | -15.6% | -15.6% | -15.6% | -15.6% | -15.2% | -16.3% | -15.9% | -19.4% |
| 2023 | +30.0% | +50.2% | +48.9% | +50.2% | +50.2% | +50.2% | +41.4% | +41.4% | +24.2% |
| 2024 | +43.9% | +47.7% | +47.2% | +47.7% | +47.7% | +49.0% | +53.5% | +53.5% | +23.3% |
| 2025 | +28.8% | +29.8% | +31.3% | +28.2% | +27.4% | +27.4% | +23.4% | +23.0% | +16.4% |
| 2026 | +13.2% | +17.0% | +14.4% | +17.0% | +17.0% | +17.0% | +4.0% | +3.6% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +23.7% | +21.9% | +20.0% | +21.9% | +21.0% | +21.0% | +23.8% | +23.8% | +23.5% |
| 2010 | +39.4% | +50.0% | +50.0% | +50.0% | +45.4% | +47.5% | +33.8% | +43.2% | +12.8% |
| 2011 | +3.7% | -4.5% | -4.5% | -4.5% | -6.7% | -6.7% | -4.1% | -1.8% | -0.0% |
| 2012 | +25.4% | +13.2% | +13.2% | +13.2% | +13.2% | +13.2% | +30.9% | +26.0% | +13.4% |
| 2013 | +55.7% | +56.1% | +56.1% | +56.1% | +56.1% | +56.1% | +76.5% | +77.7% | +29.6% |
| 2014 | +20.3% | +26.3% | +26.6% | +26.3% | +26.3% | +26.3% | +31.4% | +31.5% | +11.4% |
| 2015 | +15.3% | +24.2% | +21.7% | +24.2% | +24.2% | +24.2% | +29.3% | +29.3% | -0.7% |
| 2016 | +6.1% | +1.1% | +9.5% | +0.0% | +0.0% | +0.0% | +7.3% | +6.5% | +9.5% |
| 2017 | +68.5% | +61.7% | +69.8% | +60.2% | +58.8% | +60.2% | +80.6% | +80.2% | +19.4% |
| 2018 | +10.3% | +25.4% | +24.3% | +27.8% | +27.8% | +27.8% | +21.1% | +23.0% | -6.2% |
| 2019 | +40.7% | +11.5% | +15.3% | +15.3% | +15.3% | +15.3% | +43.9% | +43.9% | +28.9% |
| 2020 | +96.0% | +83.0% | +79.2% | +83.0% | +83.0% | +82.3% | +123.8% | +123.6% | +16.3% |
| 2021 | +41.9% | +61.7% | +65.4% | +61.0% | +61.0% | +51.9% | +35.6% | +25.2% | +26.9% |
| 2022 | -15.7% | -15.8% | -15.8% | -15.8% | -15.8% | -15.2% | -16.2% | -15.5% | -19.4% |
| 2023 | +28.3% | +49.0% | +44.8% | +49.0% | +49.0% | +49.0% | +40.6% | +40.6% | +24.2% |
| 2024 | +40.0% | +46.2% | +44.6% | +46.2% | +46.2% | +46.8% | +23.3% | +23.3% | +23.3% |
| 2025 | +25.7% | +22.0% | +25.1% | +23.6% | +18.4% | +17.9% | +20.0% | +20.0% | +16.4% |
| 2026 | +5.6% | +24.8% | +23.1% | +20.1% | +20.1% | +20.1% | +9.0% | +8.6% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | -1.2% | +57.3% | +129.9% | +28.6% | +71.4% |  | +57.2% |
| G15.Q75.G67 | daily | monthly EW | storm | -0.8% | +58.1% | +126.7% | +29.6% | +68.5% |  | +56.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +25.9% | +51.3% | +144.1% | +32.8% | +60.1% |  | +62.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +26.5% | +53.2% | +137.6% | +33.3% | +58.0% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +17.3% | +52.1% | +139.8% | +29.3% | +59.6% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +16.8% | +53.3% | +132.5% | +30.8% | +58.3% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +4.0% | +50.2% | +128.1% | +30.6% | +57.4% |  | +54.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +16.6% | +61.6% | +125.3% | +29.1% | +55.7% |  | +57.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +16.6% | +62.3% | +124.0% | +28.2% | +53.2% |  | +56.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +12.2% | +63.6% | +107.6% | +27.4% | +55.8% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +12.0% | +57.1% | +118.0% | +32.9% | +62.5% |  | +56.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +13.0% | +53.7% | +134.9% | +29.9% | +65.6% |  | +59.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +13.0% | +53.1% | +130.5% | +29.3% | +59.3% |  | +57.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +11.6% | +59.7% | +134.9% | +28.4% | +61.4% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.8% | +34.4% | +96.6% | +26.9% | +43.0% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.6% | +17.4% | +65.5% | +23.1% | +28.5% |  | +30.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +17.6% | +38.7% | +106.4% | +26.0% | +46.5% |  | +47.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +17.4% | +62.8% | +155.3% | +36.8% | +66.0% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.5% | +24.2% | +77.0% | +22.7% | +35.3% |  | +36.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +27.7% | +30.8% | +95.8% | +32.1% | +32.7% |  | +43.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +28.7% | +24.2% | +70.6% | +21.4% | +35.3% |  | +36.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +8.1% | +27.1% | +97.7% | +22.7% | +29.9% |  | +37.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +32.6% | +91.6% | +226.4% | +35.2% | +96.0% |  | +96.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +41.3% | +65.0% | +151.2% | +28.1% | +74.1% |  | +72.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +36.2% | +65.7% | +144.2% | +23.4% | +62.5% |  | +66.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +16.8% | +55.4% | +107.1% | +30.8% | +54.1% |  | +52.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +16.8% | +62.4% | +119.4% | +30.8% | +57.1% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +16.8% | +86.2% | +159.1% | +30.8% | +82.5% |  | +75.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +16.8% | +70.0% | +132.5% | +30.8% | +60.2% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +16.8% | +94.6% | +173.9% | +30.8% | +85.9% |  | +80.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +16.8% | +88.4% | +172.0% | +30.8% | +89.7% |  | +79.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +16.8% | +61.0% | +129.4% | +30.8% | +54.1% |  | +58.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +16.8% | +88.8% | +165.8% | +30.8% | +73.5% |  | +75.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +16.8% | +90.4% | +178.7% | +30.8% | +73.9% |  | +78.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +16.8% | +90.7% | +178.0% | +30.8% | +79.6% |  | +79.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +39.6% | +53.3% | +132.5% | +41.9% | +58.3% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +39.6% | +91.6% | +226.4% | +41.9% | +96.0% |  | +99.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +16.8% | +91.6% | +226.4% | +30.8% | +96.0% |  | +92.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +32.6% | +53.3% | +132.5% | +35.2% | +58.3% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +32.6% | +53.3% | +132.5% | +63.5% | +58.3% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | -4.2% | +53.3% | +132.5% | +28.8% | +58.3% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +32.6% | +53.3% | +132.5% | +35.2% | +58.3% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.6% | +53.3% | +132.5% | +59.8% | +58.3% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.1% | +53.3% | +132.5% | +41.8% | +58.3% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +31.1% | +91.6% | +226.4% | +41.8% | +96.0% |  | +97.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +31.1% | +91.6% | +226.4% | +71.5% | +96.0% |  | +103.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -5.2% | +91.6% | +226.4% | +32.0% | +96.0% |  | +88.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.1% | +91.6% | +226.4% | +41.8% | +96.0% |  | +97.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.1% | +91.6% | +226.4% | +67.6% | +96.0% |  | +102.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +25.8% | +52.1% | +149.5% | +44.8% | +78.9% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.7% | +55.2% | +176.6% | +62.1% | +93.2% |  | +85.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +42.4% | +68.5% | +199.4% | +67.2% | +95.9% |  | +94.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.3% | +79.5% | +221.9% | +67.7% | +96.0% |  | +101.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +18.8% | +52.1% | +133.8% | +27.4% | +71.4% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +18.5% | +51.5% | +128.2% | +28.1% | +67.6% |  | +58.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +19.0% | +60.9% | +154.7% | +33.9% | +77.3% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.8% | +87.0% | +218.4% | +52.2% | +106.9% |  | +99.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.9% | +45.0% | +123.3% | +26.0% | +68.3% |  | +58.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.2% | +45.6% | +119.2% | +26.9% | +63.8% |  | +56.7% |
| G15.Q75.G67 | month-end | drift | storm | +20.7% | +59.0% | +140.8% | +31.1% | +64.3% |  | +63.2% |
| G15.Q75.G67 | month-end | monthly EW | storm | +20.3% | +58.5% | +129.4% | +30.9% | +59.3% |  | +59.7% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +20.1% | +37.2% | +95.1% | +26.2% | +45.4% |  | +44.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +19.8% | +18.4% | +65.3% | +21.6% | +32.2% |  | +31.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +17.7% | +40.9% | +107.3% | +29.3% | +49.5% |  | +48.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +15.2% | +66.6% | +157.8% | +37.7% | +68.4% |  | +69.1% |
| Db10.U75.Dn30 | daily | drift | storm | +30.0% | +57.8% | +131.4% | +44.1% | +67.7% |  | +66.2% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +29.5% | +57.4% | +126.0% | +44.2% | +63.8% |  | +64.2% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +27.9% | +23.2% | +130.1% | +47.2% | +54.9% |  | +56.7% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +27.7% | +24.2% | +123.5% | +45.6% | +52.2% |  | +54.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +13.3% | +20.2% | +130.2% | +50.6% | +55.2% |  | +53.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +13.2% | +20.3% | +125.3% | +51.3% | +54.7% |  | +53.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.2% | +17.7% | +123.0% | +51.4% | +54.2% |  | +51.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.2% | +5.1% | +93.7% | +44.7% | +40.1% |  | +39.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.2% | -8.6% | +65.6% | +38.1% | +26.3% |  | +26.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.2% | +8.4% | +109.5% | +41.2% | +43.3% |  | +43.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.2% | +27.5% | +162.2% | +55.2% | +61.8% |  | +64.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +49.1% | +127.0% | +49.6% | +74.0% |  | +64.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +46.6% | +121.5% | +50.4% | +69.3% |  | +61.6% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.2% | +47.2% | +134.1% | +37.2% | +63.4% |  | +61.4% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.4% | +46.1% | +130.9% | +37.5% | +57.7% |  | +59.5% |
| Db10.U75.Dn30 | month-end | drift | storm | +18.4% | +57.5% | +138.7% | +51.6% | +69.8% |  | +67.2% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +18.4% | +54.8% | +126.3% | +51.6% | +63.2% |  | +62.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +35.3% | +93.0% | +44.4% | +48.4% |  | +47.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +17.7% | +63.9% | +37.5% | +34.4% |  | +34.4% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +18.4% | +38.9% | +105.4% | +48.7% | +52.4% |  | +52.8% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +18.4% | +62.7% | +155.3% | +58.8% | +72.0% |  | +73.4% |
| Ab10.U75.An30 | daily | drift | storm | +28.4% | +59.2% | +128.0% | +43.1% | +68.8% |  | +65.5% |
| Ab10.U75.An30 | daily | monthly EW | storm | +27.8% | +58.8% | +121.8% | +42.4% | +66.5% |  | +63.5% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +27.3% | +21.8% | +127.5% | +44.0% | +61.1% |  | +56.3% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +27.2% | +22.6% | +120.5% | +41.9% | +58.5% |  | +54.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +11.5% | +24.3% | +127.6% | +46.3% | +60.8% |  | +54.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +11.4% | +24.9% | +122.1% | +47.0% | +60.4% |  | +53.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +21.8% | +120.9% | +47.4% | +58.1% |  | +51.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.4% | +9.1% | +90.9% | +40.4% | +45.2% |  | +39.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.4% | -5.1% | +63.2% | +33.9% | +30.6% |  | +26.8% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +11.4% | +12.5% | +106.6% | +36.0% | +48.5% |  | +43.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +11.4% | +32.4% | +158.5% | +49.5% | +67.7% |  | +63.9% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +18.4% | +51.1% | +122.9% | +49.5% | +71.6% |  | +62.7% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +18.4% | +48.5% | +117.3% | +50.4% | +71.3% |  | +61.2% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.9% | +45.3% | +128.9% | +34.9% | +57.7% |  | +57.9% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.6% | +44.5% | +125.2% | +34.8% | +56.4% |  | +56.7% |
| Ab10.U75.An30 | month-end | drift | storm | +18.4% | +59.3% | +136.3% | +50.8% | +65.7% |  | +66.1% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +18.4% | +56.5% | +124.4% | +50.4% | +62.1% |  | +62.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +18.4% | +36.7% | +91.4% | +43.7% | +48.2% |  | +47.7% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +18.4% | +18.9% | +62.5% | +37.3% | +35.0% |  | +34.4% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +18.4% | +40.4% | +103.7% | +46.8% | +52.2% |  | +52.3% |
| Ab10.U75.An30 | month-end | monthly EW | none | +18.4% | +64.5% | +153.2% | +56.1% | +70.7% |  | +72.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +30.0% | +47.9% | +131.4% | +42.5% | +69.5% |  | +64.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +29.5% | +48.8% | +126.0% | +42.6% | +65.2% |  | +62.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +27.9% | +24.2% | +130.1% | +47.7% | +58.6% |  | +57.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +27.7% | +25.2% | +123.5% | +45.8% | +56.0% |  | +55.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +13.3% | +24.3% | +130.2% | +50.6% | +58.9% |  | +55.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +13.2% | +24.9% | +125.3% | +51.3% | +58.4% |  | +54.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.2% | +21.8% | +123.0% | +51.4% | +57.3% |  | +52.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.2% | +9.1% | +93.7% | +44.7% | +43.4% |  | +40.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.2% | -5.1% | +65.6% | +38.1% | +29.0% |  | +28.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.2% | +12.5% | +109.5% | +41.2% | +46.6% |  | +44.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.2% | +32.4% | +162.2% | +55.2% | +65.6% |  | +65.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.2% | +38.5% | +126.0% | +49.6% | +76.8% |  | +62.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +37.9% | +119.6% | +50.4% | +72.2% |  | +60.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.2% | +40.0% | +132.6% | +34.0% | +66.9% |  | +59.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.4% | +39.4% | +126.5% | +34.3% | +61.4% |  | +57.4% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +18.4% | +43.5% | +135.2% | +51.6% | +69.0% |  | +63.5% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +18.4% | +42.7% | +122.6% | +51.6% | +62.0% |  | +59.5% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +18.4% | +24.7% | +93.0% | +44.4% | +47.3% |  | +45.6% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +18.4% | +8.5% | +66.6% | +37.5% | +33.4% |  | +32.9% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +18.4% | +28.0% | +105.0% | +48.7% | +51.3% |  | +50.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +18.4% | +50.0% | +149.9% | +58.8% | +70.7% |  | +69.5% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | drift | storm | +29.9% | +47.9% | +131.4% | +42.5% | +66.5% |  | +63.6% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +29.6% | +48.8% | +126.0% | +42.6% | +62.1% |  | +61.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +28.3% | +24.2% | +130.1% | +47.7% | +50.6% |  | +56.2% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +28.3% | +25.2% | +123.5% | +45.8% | +47.4% |  | +54.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +13.9% | +24.3% | +130.2% | +50.6% | +50.7% |  | +54.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +13.9% | +24.9% | +125.3% | +51.3% | +49.6% |  | +53.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +21.8% | +123.0% | +51.4% | +50.2% |  | +51.5% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.9% | +9.1% | +93.7% | +44.7% | +35.5% |  | +39.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.9% | -5.1% | +65.6% | +38.1% | +22.1% |  | +26.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.9% | +12.5% | +109.5% | +41.2% | +38.6% |  | +43.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.9% | +32.4% | +162.2% | +55.2% | +56.4% |  | +64.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.4% | +38.5% | +126.0% | +49.6% | +70.0% |  | +60.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.5% | +37.9% | +119.6% | +50.4% | +64.9% |  | +58.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.9% | +40.0% | +132.6% | +34.0% | +62.0% |  | +58.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.3% | +39.4% | +126.5% | +34.3% | +56.2% |  | +56.3% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | drift | storm | +17.0% | +43.5% | +135.2% | +51.6% | +68.0% |  | +63.0% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +17.0% | +42.7% | +122.6% | +51.6% | +61.0% |  | +59.0% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +17.0% | +24.7% | +93.0% | +44.4% | +46.4% |  | +45.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +17.0% | +8.5% | +66.6% | +37.5% | +32.5% |  | +32.4% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +17.0% | +28.0% | +105.0% | +48.7% | +50.3% |  | +49.8% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +17.0% | +50.0% | +149.9% | +58.8% | +69.7% |  | +69.1% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | drift | storm | +29.9% | +47.9% | +133.9% | +42.5% | +66.4% |  | +64.1% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | monthly EW | storm | +29.6% | +48.8% | +128.5% | +42.6% | +62.1% |  | +62.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +28.3% | +24.2% | +131.9% | +47.7% | +50.6% |  | +56.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +28.3% | +25.2% | +124.7% | +45.8% | +47.4% |  | +54.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +13.9% | +24.3% | +129.5% | +50.6% | +50.8% |  | +53.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +13.9% | +24.9% | +124.2% | +51.3% | +49.6% |  | +52.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +21.8% | +121.7% | +51.4% | +50.2% |  | +51.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.9% | +9.1% | +92.7% | +44.7% | +35.5% |  | +39.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.9% | -5.1% | +64.7% | +38.1% | +22.1% |  | +26.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.9% | +12.5% | +108.5% | +41.2% | +38.6% |  | +42.9% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.9% | +32.4% | +160.9% | +55.2% | +56.4% |  | +63.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.4% | +38.5% | +125.7% | +49.6% | +69.8% |  | +60.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.5% | +37.9% | +119.1% | +50.4% | +64.9% |  | +58.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.9% | +40.0% | +132.6% | +34.0% | +61.6% |  | +58.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.3% | +39.4% | +126.1% | +34.3% | +56.2% |  | +56.3% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | drift | storm | +17.0% | +43.5% | +135.9% | +51.6% | +67.8% |  | +63.2% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm | +17.0% | +42.7% | +122.8% | +51.6% | +61.0% |  | +59.0% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +17.0% | +24.7% | +93.2% | +44.4% | +46.4% |  | +45.1% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +17.0% | +8.5% | +66.7% | +37.5% | +32.5% |  | +32.4% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | trend half | +17.0% | +28.0% | +105.1% | +48.7% | +50.3% |  | +49.8% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | none | +17.0% | +50.0% | +150.1% | +58.8% | +69.7% |  | +69.1% |
| Db8.Q75.Dn30 | daily | drift | storm | +22.0% | +65.5% | +154.7% | +36.0% | +53.6% |  | +66.3% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +22.4% | +66.6% | +152.3% | +37.2% | +51.2% |  | +66.0% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +13.0% | +55.3% | +173.7% | +42.2% | +36.9% |  | +64.2% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +13.0% | +57.4% | +169.2% | +41.6% | +35.8% |  | +63.4% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +16.6% | +56.0% | +164.4% | +42.0% | +39.5% |  | +63.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +16.5% | +57.3% | +155.6% | +43.3% | +40.2% |  | +62.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.4% | +53.3% | +151.8% | +44.3% | +41.0% |  | +58.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.0% | +37.9% | +117.4% | +38.8% | +26.7% |  | +47.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.5% | +20.4% | +84.0% | +34.3% | +14.0% |  | +32.8% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.8% | +42.6% | +127.7% | +36.8% | +29.9% |  | +50.4% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +17.0% | +67.7% | +179.5% | +48.7% | +47.2% |  | +72.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.4% | +63.7% | +153.8% | +41.0% | +62.2% |  | +68.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.6% | +63.5% | +146.6% | +42.3% | +57.3% |  | +66.4% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.5% | +51.4% | +156.3% | +33.4% | +52.4% |  | +62.2% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.0% | +53.6% | +153.5% | +32.9% | +47.2% |  | +61.1% |
| Db8.Q75.Dn30 | month-end | drift | storm | +19.3% | +72.0% | +159.3% | +41.9% | +54.9% |  | +69.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +19.2% | +71.3% | +144.3% | +42.7% | +48.9% |  | +65.3% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +19.2% | +48.2% | +107.1% | +37.6% | +36.8% |  | +49.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +19.2% | +27.7% | +74.7% | +32.6% | +25.0% |  | +35.9% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +19.2% | +52.3% | +119.9% | +40.7% | +40.3% |  | +54.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +19.2% | +80.6% | +174.3% | +49.8% | +56.7% |  | +76.1% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +22.0% | +55.7% | +149.9% | +36.1% | +53.1% |  | +63.4% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +22.4% | +57.7% | +147.5% | +37.4% | +50.6% |  | +63.1% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +13.0% | +55.3% | +172.6% | +42.6% | +36.9% |  | +64.1% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +13.0% | +57.4% | +167.9% | +41.9% | +35.8% |  | +63.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +16.6% | +56.0% | +163.7% | +42.0% | +39.5% |  | +63.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +16.5% | +57.3% | +154.6% | +43.3% | +40.2% |  | +62.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.4% | +53.3% | +150.7% | +44.3% | +41.0% |  | +58.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.0% | +37.9% | +116.5% | +38.8% | +26.7% |  | +46.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.5% | +20.4% | +83.3% | +34.3% | +14.0% |  | +32.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.8% | +42.6% | +126.8% | +36.8% | +29.9% |  | +50.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +17.0% | +67.7% | +178.3% | +48.7% | +47.2% |  | +71.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.4% | +55.0% | +149.8% | +41.0% | +61.7% |  | +66.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.6% | +55.9% | +142.1% | +42.3% | +56.7% |  | +63.9% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.5% | +49.6% | +149.3% | +33.4% | +53.3% |  | +60.6% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.0% | +51.5% | +145.9% | +32.9% | +48.0% |  | +59.3% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +19.3% | +61.9% | +154.3% | +41.9% | +54.6% |  | +66.4% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +19.2% | +62.4% | +139.3% | +42.7% | +48.4% |  | +62.4% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +19.2% | +40.5% | +105.0% | +37.6% | +36.3% |  | +47.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +19.2% | +21.1% | +74.8% | +32.6% | +24.6% |  | +34.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +19.2% | +44.4% | +117.2% | +40.7% | +39.9% |  | +52.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +19.2% | +71.2% | +167.6% | +49.8% | +56.2% |  | +72.8% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -27.9% | -22.0% | -22.5% | -28.0% | -26.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -26.9% | -23.1% | -20.2% | -24.3% | -24.5% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.9% | -23.3% | -20.2% | -24.4% | -22.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.7% | -21.8% | -24.4% | -26.7% | -26.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.7% | -22.5% | -25.3% | -26.8% | -29.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.1% | -23.7% | -23.9% | -27.1% | -34.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -28.4% | -23.7% | -23.2% | -26.5% | -28.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.6% | -23.2% | -23.2% | -27.0% | -28.5% |
| G15.Q75.G67 | storm + trend half | -2.2% | -28.3% | -19.2% | -22.0% | -23.8% | -25.4% |
| G15.Q75.G67 | storm + trend out | 0.0% | -29.9% | -14.9% | -22.0% | -21.3% | -23.7% |
| G15.Q75.G67 | trend half | -28.1% | -30.2% | -24.6% | -29.5% | -24.3% | -25.4% |
| G15.Q75.G67 | none | -49.6% | -31.2% | -34.0% | -36.5% | -27.4% | -27.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -21.5% | -15.1% | -20.9% | -20.3% | -20.1% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -22.8% | -17.4% | -22.0% | -22.7% | -25.7% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -21.5% | -15.1% | -26.4% | -20.3% | -20.1% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -25.7% | -21.4% | -18.7% | -20.7% | -14.4% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -27.3% | -22.9% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -27.3% | -22.9% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -27.3% | -23.4% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -27.3% | -22.9% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -27.3% | -23.4% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -27.3% | -23.4% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -27.3% | -23.5% | -22.0% | -26.3% | -27.8% |
| Db10.U75.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.5% | -25.1% | -26.2% |
| Db10.U75.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.6% | -27.2% | -24.9% |
| Db10.U75.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.5% | -22.6% | -23.8% |
| Db10.U75.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.5% | -20.1% | -23.2% |
| Db10.U75.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.4% | -23.2% | -23.8% |
| Db10.U75.Dn30 | none | -50.3% | -27.6% | -33.7% | -35.2% | -26.3% | -26.2% |
| Ab10.U75.An30 | storm | -4.4% | -24.3% | -23.7% | -21.5% | -24.9% | -27.0% |
| Ab10.U75.An30 | storm [executed one close later] | -7.2% | -25.3% | -22.1% | -21.6% | -26.8% | -25.5% |
| Ab10.U75.An30 | storm + trend half | -2.2% | -25.9% | -20.0% | -21.5% | -22.4% | -24.3% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.5% | -19.9% | -23.4% |
| Ab10.U75.An30 | trend half | -28.6% | -27.7% | -25.2% | -29.4% | -23.0% | -24.3% |
| Ab10.U75.An30 | none | -50.4% | -27.9% | -33.7% | -35.2% | -26.1% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.5% | -25.1% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.6% | -27.2% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.5% | -22.6% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.5% | -20.1% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.4% | -23.2% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -50.3% | -27.6% | -33.7% | -35.2% | -26.3% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.5% | -25.1% | -27.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.6% | -27.2% | -25.5% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.5% | -22.6% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.5% | -20.1% | -23.4% |
| Db10x5.Q100x50.U75x100.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.4% | -23.2% | -24.3% |
| Db10x5.Q100x50.U75x100.Dn30 | none | -50.3% | -27.6% | -33.7% | -35.2% | -26.3% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm | -4.4% | -24.0% | -23.7% | -21.8% | -25.0% | -27.0% |
| Db10x3.Q100x33.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.9% | -27.1% | -25.5% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.8% | -22.5% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.8% | -20.1% | -23.4% |
| Db10x3.Q100x33.U75x100.Dn30 | trend half | -28.6% | -27.6% | -25.2% | -29.0% | -23.1% | -24.3% |
| Db10x3.Q100x33.U75x100.Dn30 | none | -50.3% | -27.6% | -33.7% | -34.6% | -26.3% | -27.0% |
| Db8.Q75.Dn30 | storm | -4.4% | -25.3% | -23.6% | -22.6% | -24.5% | -28.5% |
| Db8.Q75.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -21.8% | -23.3% | -26.3% | -27.4% |
| Db8.Q75.Dn30 | storm + trend half | -2.2% | -27.6% | -19.2% | -22.6% | -22.0% | -26.1% |
| Db8.Q75.Dn30 | storm + trend out | 0.0% | -30.6% | -14.8% | -22.6% | -19.7% | -24.6% |
| Db8.Q75.Dn30 | trend half | -28.7% | -28.8% | -25.1% | -28.4% | -22.5% | -26.1% |
| Db8.Q75.Dn30 | none | -50.5% | -27.9% | -35.0% | -32.2% | -25.4% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.3% | -23.6% | -22.9% | -24.5% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -21.8% | -23.7% | -26.3% | -27.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.6% | -19.2% | -22.9% | -22.0% | -26.1% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.6% | -14.8% | -22.9% | -19.7% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -28.7% | -28.8% | -25.1% | -28.0% | -22.5% | -26.1% |
| Db8x4.Q75x50.Dn30 | none | -50.5% | -27.9% | -35.0% | -31.6% | -25.4% | -28.5% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 33%, median share of time held 38%, median round trips 6, median re-buy price vs the previous exit +28.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 22% | +14479% | +492% | 36% | -76% | +1% | +118% | +39% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 40% | +7747% | +4% | 1% | -69% | -28% | +37% | +23% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 8 | 44% | +7320% | +576% | 44% | -82% | -21% | +283% | +34% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 40% | +6968% | +556% | 44% | -63% | -10% | +227% | +22% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 31% | +6859% | +22% | 5% | -66% | -15% | +40% | +64% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 8 | 39% | +5097% | +533% | 47% | -85% | -23% | +191% | +26% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 38% | +3268% | +149% | 26% | -64% | -17% | +97% | +18% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 12 | 37% | +2860% | -1% | -0% | -59% | -27% | +45% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 29% | +2740% | -27% | -10% | -54% | -18% | +42% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 10 | 35% | +2436% | +215% | 35% | -66% | -22% | +67% | +20% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 11 | 45% | +1772% | +165% | 33% | -65% | -23% | +145% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 48% | +1456% | +181% | 38% | -48% | -23% | +105% | +26% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +35% | 11% | -46% | -4% | +36% | +437% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| MU | 2018-07-11 → 2026-11-06 | 8.3 | 2 | 8% | +1206% | +48% | 15% | -58% | -13% | +70% | +785% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 58; median capture 33%, median share of time held 43%, median round trips 8, median re-buy price vs the previous exit +22.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 22% | +14479% | +492% | 36% | -76% | +1% | +118% | +39% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 10 | 54% | +7782% | +686% | 47% | -63% | -13% | +255% | +18% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 8 | 44% | +7320% | +576% | 44% | -82% | -21% | +283% | +34% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 7 | 38% | +6859% | +76% | 13% | -66% | -15% | +80% | +34% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 38% | +3268% | +149% | 26% | -64% | -17% | +97% | +18% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 13 | 37% | +2860% | -13% | -4% | -59% | -27% | +45% | +27% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 32% | +2740% | -27% | -9% | -54% | -18% | +42% | +18% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 6 | 31% | +2385% | -7% | -2% | -65% | -16% | +19% | +68% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 31% | +2059% | +52% | 14% | -73% | -34% | +71% | +410% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-11-03 → 2026-12-31 | 15.2 | 11 | 45% | +1775% | +272% | 45% | -58% | -14% | +147% | +14% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 12 | 47% | +1772% | +133% | 29% | -65% | -23% | +145% | +19% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 4 | 22% | +1367% | +80% | 22% | -46% | -4% | +36% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 66; median capture 42%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +70.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 43% | +14479% | +3558% | 72% | -76% | +1% | +780% | +32% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +573% | 43% | -63% | -18% | +264% | +22% |
| MELI | 2009-07-24 → 2025-10-31 | 16.3 | 12 | 71% | +7772% | +751% | 49% | -69% | -13% | +325% | +23% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 6 | 74% | +7320% | +483% | 41% | -82% | -27% | +424% | +34% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| NVDA | 2017-03-17 → 2026-12-31 | 9.8 | 3 | 71% | +5052% | +311% | 36% | -66% | -9% | +210% | +255% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 9 | 65% | +4755% | +178% | 26% | -60% | -44% | +67% | +34% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 5 | 50% | +3946% | +1339% | 72% | -66% | -22% | +922% | +20% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 72% | +3268% | +1134% | 71% | -64% | -17% | +365% | +17% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 34% | +2893% | +311% | 42% | -54% | -19% | +313% | +220% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 67% | +2405% | +123% | 25% | -54% | -10% | +139% | +236% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 38% | +2380% | +307% | 44% | -44% | -8% | +334% | +174% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| HEI | 2011-11-03 → 2026-05-29 | 14.6 | 7 | 38% | +1852% | +61% | 16% | -58% | -18% | +63% | +54% |
| ODFL | 2012-03-06 → 2024-04-30 | 12.2 | 2 | 40% | +1789% | +140% | 30% | -38% | +17% | +106% | +688% |
| URI | 2012-12-24 → 2025-12-31 | 13.0 | 3 | 45% | +1758% | +186% | 36% | -64% | -10% | +113% | +157% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 10 | 67% | +1668% | +508% | 63% | -70% | -9% | +189% | +16% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 37% | +1648% | +201% | 39% | -41% | +10% | +80% | +148% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 67% | +1572% | +366% | 55% | -51% | -14% | +77% | +10% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| ULTA | 2010-09-10 → 2023-08-31 | 13.0 | 6 | 59% | +1501% | +371% | 56% | -65% | -10% | +272% | +25% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 60; median capture 42%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +38.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 27% | +14479% | +419% | 33% | -76% | +1% | +203% | +50% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 45% | +8125% | +542% | 42% | -63% | -10% | +264% | +22% |
| MELI | 2009-07-24 → 2025-10-31 | 16.3 | 12 | 71% | +7772% | +751% | 49% | -69% | -13% | +325% | +23% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 6 | 74% | +7320% | +483% | 41% | -82% | -27% | +424% | +34% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| NVDA | 2017-03-17 → 2026-12-31 | 9.8 | 4 | 53% | +5052% | -26% | -8% | -66% | -21% | +14% | +315% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-09 | 16.9 | 5 | 48% | +3369% | +1134% | 71% | -66% | -22% | +922% | +20% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 72% | +3268% | +1134% | 71% | -64% | -17% | +365% | +17% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 34% | +2893% | +311% | 42% | -54% | -19% | +313% | +220% |
| AXON | 2014-01-14 → 2026-07-31 | 12.5 | 10 | 58% | +2821% | -14% | -4% | -60% | -44% | +67% | +34% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 40% | +2740% | +42% | 10% | -54% | -18% | +170% | +20% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 3 | 35% | +1885% | +133% | 28% | -38% | -6% | +101% | +348% |
| HEI | 2011-11-03 → 2026-05-29 | 14.6 | 7 | 30% | +1852% | +7% | 2% | -58% | -18% | +23% | +54% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 6 | 56% | +1772% | +377% | 53% | -65% | -9% | +272% | +25% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 61% | +1668% | +430% | 58% | -70% | -9% | +142% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| URI | 2012-12-24 → 2025-01-31 | 12.1 | 6 | 28% | +1625% | +122% | 28% | -64% | -10% | +64% | +17% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 8 | 62% | +1591% | +316% | 50% | -48% | -23% | +130% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 11 | 61% | +1572% | +243% | 44% | -51% | -14% | +77% | +15% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 57; median capture 32%, median share of time held 43%, median round trips 6, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 25% | +14479% | +396% | 32% | -76% | +1% | +189% | +50% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 8 | 53% | +7320% | +104% | 17% | -82% | -27% | +126% | +38% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 40% | +6968% | +556% | 44% | -63% | -10% | +227% | +22% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 42% | +6859% | -13% | -3% | -66% | -15% | +13% | +92% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 50% | +5097% | +2303% | 80% | -85% | -23% | +680% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 44% | +3999% | +36% | 8% | -59% | -27% | +45% | +25% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 46% | +3268% | +190% | 30% | -64% | -17% | +139% | +19% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 39% | +2436% | +527% | 57% | -66% | -22% | +412% | +20% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 4 | 29% | +1885% | +116% | 26% | -38% | -6% | +136% | +26% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 7 | 51% | +1772% | +373% | 53% | -65% | -19% | +250% | +25% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 14 | 50% | +1572% | +86% | 22% | -51% | -20% | +88% | +17% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +35% | 11% | -46% | -4% | +36% | +437% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 6 | 24% | +1365% | +89% | 24% | -64% | -10% | +55% | +17% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 43% | +1363% | +286% | 50% | -61% | -5% | +261% | +100% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +319% | 54% | -58% | -16% | +108% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 57; median capture 33%, median share of time held 40%, median round trips 6, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 24% | +14479% | +541% | 37% | -76% | +1% | +274% | +50% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 8 | 52% | +7320% | +321% | 33% | -82% | -27% | +216% | +38% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 40% | +6968% | +556% | 44% | -63% | -10% | +227% | +22% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 40% | +6859% | +12% | 3% | -66% | -15% | +23% | +92% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 50% | +5097% | +2303% | 80% | -85% | -23% | +680% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 43% | +3999% | -4% | -1% | -59% | -27% | +45% | +29% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 46% | +3268% | +190% | 30% | -64% | -17% | +139% | +19% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 39% | +2436% | +527% | 57% | -66% | -22% | +412% | +20% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| ODFL | 2012-03-06 → 2023-12-12 | 11.8 | 4 | 29% | +1885% | +116% | 26% | -38% | -6% | +136% | +26% |
| ULTA | 2010-09-10 → 2023-05-25 | 12.7 | 7 | 51% | +1772% | +373% | 53% | -65% | -19% | +250% | +25% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 14 | 50% | +1572% | +86% | 22% | -51% | -20% | +88% | +17% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 8 | 58% | +1456% | +285% | 49% | -48% | -23% | +130% | +25% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 63% | +1381% | +52% | 16% | -62% | -45% | +317% | +32% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +35% | 11% | -46% | -4% | +36% | +437% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 6 | 24% | +1365% | +89% | 24% | -64% | -10% | +55% | +17% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 58; median capture 32%, median share of time held 40%, median round trips 5, median re-buy price vs the previous exit +33.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 6 | 36% | +14479% | +2925% | 68% | -76% | -4% | +660% | +31% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +56% | 10% | -69% | -27% | +74% | +25% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 8 | 51% | +7320% | +402% | 37% | -82% | -27% | +216% | +34% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 40% | +6968% | +556% | 44% | -63% | -10% | +227% | +22% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 56% | +6859% | +422% | 39% | -66% | -15% | +151% | +50% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 55% | +5097% | +3058% | 87% | -85% | -23% | +1115% | +18% |
| AXON | 2013-08-20 → 2025-03-05 | 11.5 | 13 | 43% | +4821% | +31% | 7% | -59% | -22% | +45% | +29% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 48% | +4069% | +362% | 41% | -52% | -27% | +201% | +33% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 41% | +3268% | +152% | 26% | -64% | -17% | +139% | +19% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 50% | +2715% | +589% | 58% | -46% | -9% | +210% | +125% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 39% | +2436% | +527% | 57% | -66% | -22% | +412% | +20% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 54% | +1668% | +219% | 40% | -70% | -18% | +143% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| ULTA | 2010-09-10 → 2023-05-31 | 12.7 | 7 | 52% | +1481% | +321% | 52% | -65% | -23% | +238% | +30% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 56% | +1456% | +130% | 30% | -48% | -23% | +54% | +26% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +32% | 10% | -46% | -4% | +36% | +439% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 25% | +1303% | +119% | 30% | -64% | -10% | +101% | +67% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 29, 2010: 29, 2011: 38, 2012: 54, 2013: 41, 2014: 43, 2015: 55, 2016: 48, 2017: 41, 2018: 48, 2019: 54, 2020: 50, 2021: 54, 2022: 61, 2023: 43, 2024: 57, 2025: 62, 2026: 60. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| TDG | 2008-11-28 | 2025-10-31 | 109 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| MELI | 2010-12-31 | 2025-09-30 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MPWR | 2009-01-30 | 2025-01-31 | 90 | 2009, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-11-28 | 86 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-11-30 | 82 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2009-10-30 | 2020-01-31 | 80 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ANET | 2017-07-31 | 2026-12-31 | 79 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| URI | 2012-09-28 | 2025-11-28 | 75 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| CPRT | 2008-11-28 | 2025-01-31 | 75 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TSCO | 2010-03-31 | 2023-08-31 | 69 | 2010, 2011, 2012, 2013, 2014, 2022, 2023 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2023-07-31 | 64 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 64 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| ISRG | 2008-11-28 | 2025-08-29 | 64 | 2008, 2009, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| REGN | 2011-10-31 | 2024-03-29 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| NVMI.TA | 2017-10-31 | 2026-11-30 | 62 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| PANW | 2015-06-30 | 2025-07-31 | 61 | 2015, 2016, 2022, 2023, 2024, 2025 |
| 6920.T | 2017-06-30 | 2022-11-30 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| FTNT | 2012-06-29 | 2023-10-31 | 59 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| ADBE | 2017-02-28 | 2021-12-31 | 59 | 2017, 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2014-12-31 | 2026-03-31 | 56 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| 7453.T | 2015-01-30 | 2026-12-31 | 53 | 2015, 2016, 2017, 2025, 2026 |
| KLAC | 2012-08-31 | 2023-09-29 | 52 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| GILD | 2008-11-28 | 2015-12-31 | 52 | 2008, 2009, 2010, 2013, 2014, 2015 |
| ODFL | 2012-03-30 | 2024-01-31 | 52 | 2012, 2013, 2015, 2019, 2022, 2023, 2024 |
| PWR | 2008-11-28 | 2026-12-31 | 52 | 2008, 2009, 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| WAB | 2009-04-30 | 2024-12-31 | 49 | 2009, 2012, 2013, 2014, 2015, 2024 |
| CRM | 2008-11-28 | 2020-05-29 | 49 | 2008, 2010, 2011, 2012, 2019, 2020 |
| HEI | 2011-09-30 | 2026-04-30 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023, 2026 |
| APO | 2014-01-31 | 2025-10-31 | 47 | 2014, 2020, 2021, 2023, 2024, 2025 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 22, 2010: 18, 2011: 24, 2012: 35, 2013: 28, 2014: 30, 2015: 47, 2016: 39, 2017: 31, 2018: 37, 2019: 39, 2020: 36, 2021: 45, 2022: 41, 2023: 16, 2024: 26, 2025: 44, 2026: 47. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2010-12-31 | 2025-09-30 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NFLX | 2009-10-30 | 2020-01-31 | 80 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| TDG | 2012-01-31 | 2025-10-31 | 76 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2025 |
| BKNG | 2008-11-28 | 2025-02-28 | 75 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 66 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| MPWR | 2009-01-30 | 2022-11-30 | 57 | 2009, 2015, 2016, 2017, 2018, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| PWR | 2008-11-28 | 2026-12-31 | 52 | 2008, 2009, 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2023-01-31 | 51 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| ISRG | 2008-11-28 | 2025-07-31 | 49 | 2008, 2009, 2011, 2012, 2013, 2018, 2019, 2025 |
| ADBE | 2017-10-31 | 2021-09-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2015-11-30 | 2023-10-31 | 47 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| CPRT | 2009-03-31 | 2020-10-30 | 46 | 2009, 2017, 2018, 2019, 2020 |
| INCY | 2011-10-31 | 2026-12-31 | 44 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| CNC | 2012-03-30 | 2016-12-30 | 43 | 2012, 2013, 2014, 2015, 2016 |
| CMG | 2010-12-31 | 2022-05-31 | 43 | 2010, 2011, 2012, 2015, 2020, 2021, 2022 |
| ODFL | 2012-07-31 | 2023-07-31 | 42 | 2012, 2013, 2015, 2019, 2022, 2023 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| UTHR | 2008-11-28 | 2016-01-29 | 42 | 2008, 2009, 2010, 2014, 2015, 2016 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-07-31 | 41 | 2015, 2016, 2022, 2023, 2024, 2025 |
| SMCI | 2011-08-31 | 2025-08-29 | 41 | 2011, 2012, 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| PYPL | 2018-10-31 | 2022-01-31 | 40 | 2018, 2019, 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| CRM | 2008-11-28 | 2020-05-29 | 38 | 2008, 2010, 2011, 2012, 2019, 2020 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 12, 2012: 19, 2013: 24, 2014: 22, 2015: 21, 2016: 19, 2017: 19, 2018: 21, 2019: 16, 2020: 19, 2021: 17, 2022: 17, 2023: 15, 2024: 20, 2025: 19, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| BKNG | 2008-11-28 | 2014-02-28 | 50 | 2008, 2009, 2010, 2011, 2012, 2013, 2014 |
| NFLX | 2009-10-30 | 2019-04-30 | 50 | 2009, 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2017-05-31 | 46 | 2010, 2011, 2012, 2013, 2016, 2017 |
| DXCM | 2014-02-28 | 2020-09-30 | 44 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 41 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| AMZN | 2008-12-31 | 2018-08-31 | 39 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| AAPL | 2008-11-28 | 2012-11-30 | 38 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-03-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 31 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| 6920.T | 2019-10-31 | 2022-03-31 | 30 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| TDG | 2012-04-30 | 2020-02-28 | 26 | 2012, 2013, 2014, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| FTNT | 2019-11-29 | 2023-10-31 | 25 | 2019, 2020, 2021, 2022, 2023 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2022-11-30 | 22 | 2009, 2015, 2016, 2017, 2022 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 21 | 2012, 2013, 2021, 2022, 2023 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2023-02-28 | 20 | 2015, 2016, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CMG | 2010-12-31 | 2020-08-31 | 20 | 2010, 2011, 2012, 2020 |
| INCY | 2014-08-29 | 2016-08-31 | 19 | 2014, 2015, 2016 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2020, 2021 |
| GILD | 2008-11-28 | 2014-11-28 | 17 | 2008, 2009, 2014 |
| DLTR | 2010-01-29 | 2013-03-29 | 17 | 2010, 2012, 2013 |
| XPO | 2011-06-30 | 2015-04-30 | 17 | 2011, 2012, 2013, 2014, 2015 |
| REGN | 2012-12-31 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 14, 2011: 12, 2012: 19, 2013: 24, 2014: 22, 2015: 21, 2016: 19, 2017: 19, 2018: 21, 2019: 16, 2020: 19, 2021: 17, 2022: 17, 2023: 15, 2024: 20, 2025: 19, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| BKNG | 2008-11-28 | 2014-02-28 | 50 | 2008, 2009, 2010, 2011, 2012, 2013, 2014 |
| NFLX | 2009-10-30 | 2019-04-30 | 50 | 2009, 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2017-05-31 | 46 | 2010, 2011, 2012, 2013, 2016, 2017 |
| DXCM | 2014-02-28 | 2020-09-30 | 44 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 41 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2023-01-31 | 41 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| AMZN | 2008-12-31 | 2018-08-31 | 39 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| AAPL | 2008-11-28 | 2012-11-30 | 38 | 2008, 2009, 2010, 2011, 2012 |
| NVDA | 2017-07-31 | 2025-03-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-10-30 | 31 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 31 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| 6920.T | 2019-10-31 | 2022-03-31 | 30 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| TDG | 2012-04-30 | 2020-02-28 | 26 | 2012, 2013, 2014, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 26 | 2015, 2016, 2017 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| FTNT | 2019-11-29 | 2023-10-31 | 25 | 2019, 2020, 2021, 2022, 2023 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2022-11-30 | 22 | 2009, 2015, 2016, 2017, 2022 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 21 | 2012, 2013, 2021, 2022, 2023 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2023-02-28 | 20 | 2015, 2016, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CMG | 2010-12-31 | 2020-08-31 | 20 | 2010, 2011, 2012, 2020 |
| INCY | 2014-08-29 | 2016-08-31 | 19 | 2014, 2015, 2016 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 18 | 2015, 2016, 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2020, 2021 |
| GILD | 2008-11-28 | 2014-11-28 | 17 | 2008, 2009, 2014 |
| DLTR | 2010-01-29 | 2013-03-29 | 17 | 2010, 2012, 2013 |
| XPO | 2011-06-30 | 2015-04-30 | 17 | 2011, 2012, 2013, 2014, 2015 |
| REGN | 2012-12-31 | 2014-05-30 | 17 | 2012, 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 20, 2010: 19, 2011: 19, 2012: 19, 2013: 21, 2014: 19, 2015: 18, 2016: 22, 2017: 21, 2018: 19, 2019: 18, 2020: 19, 2021: 18, 2022: 24, 2023: 22, 2024: 18, 2025: 17, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2022-02-28 | 51 | 2017, 2018, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2025-03-31 | 47 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| BKNG | 2008-11-28 | 2013-11-29 | 46 | 2008, 2009, 2010, 2011, 2012, 2013 |
| ULTA | 2010-09-30 | 2023-04-28 | 46 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| NFLX | 2009-10-30 | 2019-03-29 | 45 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2024-07-31 | 35 | 2017, 2018, 2022, 2023, 2024 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2016, 2017 |
| GILD | 2008-11-28 | 2014-10-31 | 29 | 2008, 2009, 2013, 2014 |
| REGN | 2011-10-31 | 2014-03-31 | 29 | 2011, 2012, 2013, 2014 |
| PANW | 2015-06-30 | 2023-11-30 | 26 | 2015, 2016, 2022, 2023 |
| FIX | 2023-03-31 | 2026-11-30 | 26 | 2023, 2024, 2025, 2026 |
| AVGO | 2014-11-28 | 2017-03-31 | 26 | 2014, 2015, 2016, 2017 |
| AXON | 2013-07-31 | 2020-01-31 | 25 | 2013, 2014, 2015, 2019, 2020 |
| HTHT | 2016-12-30 | 2019-03-29 | 25 | 2016, 2017, 2018, 2019 |
| MELI | 2010-12-31 | 2021-02-26 | 25 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| TSCO | 2010-03-31 | 2022-10-31 | 24 | 2010, 2011, 2012, 2013, 2022 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-07-31 | 23 | 2008, 2009, 2014, 2015 |
| TEAM | 2018-09-28 | 2021-10-29 | 21 | 2018, 2019, 2020, 2021 |
| TDG | 2008-11-28 | 2020-02-28 | 21 | 2008, 2009, 2010, 2012, 2013, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 20 | 2025, 2026 |
| MNST | 2012-01-31 | 2016-06-30 | 20 | 2012, 2015, 2016 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| APP | 2024-11-29 | 2026-06-30 | 19 | 2024, 2025, 2026 |
| CMG | 2010-12-31 | 2020-08-31 | 19 | 2010, 2011, 2012, 2020 |
| URI | 2012-10-31 | 2024-03-29 | 18 | 2012, 2013, 2014, 2023, 2024 |
| VEEV | 2017-05-31 | 2020-09-30 | 18 | 2017, 2018, 2019, 2020 |
| TFII.TO | 2011-03-31 | 2023-02-28 | 17 | 2011, 2021, 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| FTNT | 2012-06-29 | 2023-03-31 | 16 | 2012, 2019, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2020, 2021 |
| FFIV | 2010-03-31 | 2011-11-30 | 16 | 2010, 2011 |
| CLS.TO | 2025-06-30 | 2026-09-30 | 16 | 2025, 2026 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 26 | 13 / 13 | 42% | 7.8% | 54% | +16.0% | +11.1% | 12 | 12 | 9 | 4 | 76 |
| 2020-02-19 | 34 | 26 / 8 | 39% | 7.8% | 65% | +20.1% | +23.4% | 12 | 21 | 11 | 8 | 22 |
| 2025-02-19 | 34 | 22 / 12 | 42% | 5.3% | 50% | +20.1% | +9.6% | 17 | 16 | 12 | 7 | 42 |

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
| 2018-08-29 | KKR | 25.21 (2018-07-26) | 17.10 (2018-12-24) | 32% | db | 2019-01-08, 19.35 | 11.5% | 2019-07-24, 25.26 | peak | +30.5% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | FTAI | 10.90 (2018-01-04) | 7.61 (2018-12-24) | 30% | third | 2019-01-10, 8.73 | 0.2% | 2019-01-23, 8.64 | stop | -1.0% |  | 1x |
| 2018-08-29 | CNC | 73.44 (2018-08-29) | 54.54 (2018-12-24) | 26% | db | 2019-01-11, 59.99 | 8.4% | 2019-03-26, 54.85 | stop | -8.6% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | 6920.T | 19.91 (2018-03-08) | 10.87 (2018-10-29) | 45% | db | 2019-01-18, 13.43 | 18.2% | 2019-03-22, 20.68 | peak | +54.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% | yes | 2x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | NVMI.TA | 3185.82 (2018-06-06) | 2131.70 (2018-12-24) | 33% | db | 2019-01-24, 2403.40 | 7.7% | 2019-09-26, 3210.01 | peak | +33.6% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | AXON | 74.89 (2018-07-23) | 39.74 (2018-12-24) | 47% | third | 2019-02-05, 52.50 | 2.0% | 2019-02-08, 51.43 | stop | -2.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | MU | 61.04 (2018-05-29) | 28.29 (2018-12-24) | 54% | third | 2019-02-13, 40.63 | 3.5% | 2019-03-05, 38.98 | stop | -4.1% | yes | 2x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 7974.T | 36.46 (2018-03-22) | 20.36 (2018-12-26) | 44% | db | 2019-04-12, 24.60 | 14.0% | 2020-04-14, 35.43 | time | +44.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | AXON | 88.90 (2020-02-19) | 52.61 (2020-03-18) | 41% | third | 2020-03-25, 71.15 | 9.1% | 2020-04-02, 62.64 | stop | -12.0% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | 6920.T | 52.50 (2020-02-13) | 37.61 (2020-03-16) | 28% | db | 2020-03-25, 45.09 | 16.5% | 2020-04-17, 53.16 | peak | +17.9% |  | 1x |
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
| 2020-02-19 | ISRG | 205.00 (2020-01-23) | 122.58 (2020-03-23) | 40% | third | 2020-03-26, 167.16 | 10.2% | 2020-07-17, 216.91 | peak | +29.8% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | 7936.T | 24.10 (2025-02-18) | 18.06 (2025-04-07) | 25% | db | 2025-04-11, 19.98 | 7.6% | 2025-06-02, 24.31 | peak | +21.7% | yes | 2x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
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
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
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
| SMCI | 2023 | 2008-01-31 | 2010-02-26 | +7815% |
| PLTR | 2024 | 2021-10-29 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-04-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-08-31 | 2023-08-31 | +858% |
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

- FMP symbols requested: 780; with income statements: 779; with ≥ 40 quarters (10y): 708; median first quarter: 1999-03-31; median earnings rows: 108
- Tickers with usable quarters: 779; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
