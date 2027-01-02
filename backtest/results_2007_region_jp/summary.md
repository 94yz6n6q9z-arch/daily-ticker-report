# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:28 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 756 tickers with prices · 779 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.2% | -29.6% | 2026-11-20 | 1.30 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.3% | -30.3% | 2009-07-08 | 1.25 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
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
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +33.6% | -29.6% | 2026-11-20 | 1.40 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.2% | -35.5% | 2009-07-08 | 1.38 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +35.3% | -41.4% | 2009-07-08 | 1.32 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +33.0% | -29.7% | 2026-11-20 | 1.38 | 955 | 48% | +18.7% | -1.1% | 14% | 1% | 126 / 172 | 24.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.7% | -35.5% | 2009-07-08 | 1.36 | 955 | 48% | +18.7% | -1.1% | 14% | 1% | 126 / 172 | 24.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +32.9% | -32.8% | 2026-11-20 | 1.36 | 928 | 48% | +18.7% | -1.4% | 14% | 1% | 132 / 179 | 24.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.6% | -35.5% | 2009-07-08 | 1.35 | 928 | 48% | +18.7% | -1.4% | 14% | 1% | 132 / 179 | 24.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +31.7% | -35.1% | 2026-11-20 | 1.33 | 978 | 47% | +18.0% | -1.9% | 13% | 1% | 128 / 176 | 25.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.4% | -35.5% | 2009-07-08 | 1.32 | 978 | 47% | +18.0% | -1.9% | 13% | 1% | 128 / 176 | 25.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.5% | -30.0% | 2023-10-27 | 1.31 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +30.3% | -30.3% | 2009-07-08 | 1.26 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.4% | -30.1% | 2023-10-27 | 1.36 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +32.6% | -30.3% | 2009-07-08 | 1.30 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +36.0% | -30.1% | 2023-10-27 | 1.39 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +34.1% | -30.3% | 2009-07-08 | 1.33 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.0% | -30.1% | 2023-10-27 | 1.41 | 977 | 47% | +16.6% | -1.6% | 12% | 1% | 112 / 161 | 23.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.1% | -30.3% | 2009-07-08 | 1.35 | 977 | 47% | +16.3% | -1.7% | 13% | 1% | 112 / 161 | 23.2 | 37 |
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
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +23.6% | -40.9% | 2026-11-20 | 1.10 | 1667 | 36% | +7.1% | -3.0% | 7% | 0% | 49 / 93 | 22.7 | 41 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +22.8% | -39.3% | 2026-11-20 | 1.10 | 1667 | 36% | +7.1% | -3.0% | 7% | 0% | 49 / 93 | 22.7 | 41 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -34.5% | 2026-11-20 | 1.09 | 1457 | 38% | +7.6% | -2.7% | 7% | 0% | 63 / 101 | 21.7 | 41 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.9% | -37.1% | 2026-11-20 | 1.17 | 974 | 43% | +11.5% | -2.8% | 11% | 1% | 99 / 143 | 20.6 | 41 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -34.3% | 2026-11-20 | 1.20 | 974 | 43% | +11.5% | -2.8% | 11% | 1% | 99 / 143 | 20.6 | 41 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -29.2% | 2026-11-23 | 1.15 | 873 | 42% | +10.5% | -3.1% | 11% | 0% | 100 / 143 | 18.6 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.9% | -31.5% | 2026-11-20 | 1.16 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -28.4% | 2026-11-20 | 1.18 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.2% | -30.3% | 2009-07-08 | 1.13 | 781 | 49% | +14.9% | -0.7% | 12% | 2% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -29.9% | 2026-11-23 | 1.12 | 741 | 46% | +12.0% | -1.9% | 11% | 0% | 119 / 165 | 18.1 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.3% | -26.2% | 2018-12-24 | 1.16 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -29.9% | 2019-10-08 | 1.05 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.3% | -37.2% | 2009-07-08 | 1.07 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.9% | -55.9% | 2009-07-08 | 0.96 | 781 | 49% | +14.9% | -0.9% | 12% | 1% | 127 / 177 | 20.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.2% | -26.0% | 2025-04-07 | 1.30 | 1015 | 49% | +16.6% | -0.6% | 13% | 1% | 117 / 163 | 24.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +26.9% | -30.3% | 2009-07-08 | 1.23 | 1015 | 49% | +16.1% | -0.7% | 13% | 1% | 117 / 163 | 24.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.3% | -31.7% | 2023-10-27 | 1.40 | 1015 | 49% | +16.6% | -0.6% | 13% | 1% | 117 / 163 | 24.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.5% | -32.9% | 2023-10-27 | 1.31 | 1015 | 49% | +16.1% | -0.7% | 13% | 1% | 117 / 163 | 24.4 | 41 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.4% | -34.2% | 2026-11-20 | 1.16 | 909 | 48% | +14.8% | -1.4% | 12% | 1% | 127 / 178 | 23.9 | 41 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.6% | -30.4% | 2026-11-20 | 1.18 | 909 | 48% | +14.8% | -1.4% | 12% | 1% | 127 / 178 | 23.9 | 41 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -30.4% | 2026-11-20 | 1.14 | 930 | 46% | +12.3% | -2.1% | 11% | 0% | 117 / 164 | 22.4 | 41 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.7% | -38.4% | 2026-11-20 | 1.12 | 743 | 45% | +13.2% | -2.1% | 12% | 1% | 118 / 164 | 17.8 | 41 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -35.5% | 2026-11-20 | 1.13 | 743 | 45% | +13.2% | -2.1% | 12% | 1% | 118 / 164 | 17.8 | 41 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -31.8% | 2019-01-14 | 1.10 | 691 | 47% | +12.7% | -1.4% | 12% | 1% | 117 / 162 | 16.5 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +26.1% | -32.2% | 2026-11-20 | 1.16 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +25.0% | -29.0% | 2026-11-20 | 1.16 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -28.4% | 2023-02-24 | 1.19 | 823 | 47% | +15.1% | -0.7% | 13% | 1% | 123 / 180 | 22.0 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.2% | -26.5% | 2026-11-20 | 1.15 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.0% | -28.9% | 2019-02-13 | 1.05 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.4% | -34.1% | 2009-07-08 | 1.06 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.1% | -52.7% | 2008-10-27 | 0.96 | 805 | 49% | +17.5% | -0.5% | 14% | 2% | 151 / 196 | 23.3 | 41 |
| G13.Q75.G67 | daily | Caution/Exit | drift | storm | +23.6% | -42.3% | 2026-11-23 | 1.09 | 1408 | 36% | +7.3% | -2.6% | 7% | 0% | 51 / 93 | 19.2 | 32 |
| G13.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.8% | -41.2% | 2026-11-23 | 1.08 | 1408 | 36% | +7.3% | -2.6% | 7% | 0% | 51 / 93 | 19.2 | 32 |
| G13.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -36.9% | 2026-11-23 | 1.09 | 1241 | 38% | +7.9% | -2.4% | 7% | 0% | 66 / 100 | 18.4 | 32 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.7% | -36.3% | 2026-11-20 | 1.15 | 814 | 43% | +11.8% | -2.5% | 11% | 0% | 99 / 143 | 17.1 | 32 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.1% | -34.3% | 2026-11-20 | 1.16 | 814 | 43% | +11.8% | -2.5% | 11% | 0% | 99 / 143 | 17.1 | 32 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -30.7% | 2026-11-23 | 1.08 | 736 | 42% | +9.8% | -3.2% | 10% | 0% | 99 / 141 | 15.5 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.4% | -33.4% | 2026-11-20 | 1.16 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.9% | -30.8% | 2026-11-20 | 1.19 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.9% | -30.0% | 2026-11-20 | 1.14 | 664 | 47% | +15.3% | -1.3% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -29.8% | 2026-11-23 | 1.12 | 630 | 45% | +12.3% | -2.6% | 11% | 0% | 118 / 164 | 15.3 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -28.5% | 2026-11-20 | 1.16 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.3% | -33.1% | 2019-10-08 | 1.05 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -34.6% | 2009-07-08 | 1.07 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -54.2% | 2009-07-08 | 0.97 | 664 | 47% | +15.1% | -1.8% | 13% | 2% | 126 / 176 | 17.2 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -29.3% | 2026-11-20 | 1.34 | 907 | 48% | +17.3% | -1.2% | 13% | 1% | 114 / 162 | 21.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.9% | -29.7% | 2025-04-07 | 1.30 | 907 | 48% | +17.0% | -1.1% | 13% | 1% | 114 / 162 | 21.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.0% | -29.4% | 2023-10-27 | 1.45 | 907 | 48% | +17.3% | -1.2% | 13% | 1% | 114 / 162 | 21.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.1% | -29.7% | 2025-04-07 | 1.39 | 907 | 48% | +17.0% | -1.1% | 13% | 1% | 114 / 162 | 21.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.0% | -34.7% | 2026-11-20 | 1.20 | 782 | 47% | +15.5% | -1.6% | 13% | 2% | 131 / 179 | 20.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.0% | -31.5% | 2026-11-20 | 1.21 | 782 | 47% | +15.5% | -1.6% | 13% | 2% | 131 / 179 | 20.6 | 32 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -32.2% | 2026-11-23 | 1.19 | 795 | 46% | +13.4% | -1.9% | 11% | 0% | 118 / 164 | 19.2 | 32 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -41.7% | 2026-11-23 | 1.09 | 645 | 44% | +12.4% | -2.3% | 10% | 2% | 117 / 158 | 15.0 | 32 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.7% | -39.8% | 2026-11-23 | 1.09 | 645 | 44% | +12.4% | -2.3% | 10% | 2% | 117 / 158 | 15.0 | 32 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -38.0% | 2026-11-06 | 1.10 | 604 | 46% | +12.0% | -2.1% | 10% | 1% | 112 / 156 | 13.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -30.7% | 2026-11-20 | 1.22 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.1% | -28.7% | 2026-11-20 | 1.21 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -28.5% | 2018-12-24 | 1.23 | 697 | 48% | +16.9% | -0.6% | 13% | 1% | 123 / 181 | 18.8 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -28.5% | 2018-12-24 | 1.20 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -32.4% | 2019-10-02 | 1.09 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -32.5% | 2009-07-08 | 1.10 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.6% | -54.2% | 2008-10-27 | 1.00 | 684 | 48% | +18.4% | -0.5% | 14% | 1% | 152 / 197 | 19.9 | 32 |
| G13.U100.G67 | daily | Caution/Exit | drift | storm | +24.6% | -38.9% | 2026-11-25 | 1.12 | 1465 | 36% | +7.6% | -3.0% | 7% | 0% | 51 / 95 | 20.3 | 35 |
| G13.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.8% | -37.8% | 2026-11-25 | 1.11 | 1465 | 36% | +7.6% | -3.0% | 7% | 0% | 51 / 95 | 20.3 | 35 |
| G13.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -34.9% | 2026-11-23 | 1.10 | 1290 | 38% | +8.0% | -2.7% | 8% | 0% | 66 / 102 | 19.4 | 35 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.8% | -35.0% | 2026-11-20 | 1.16 | 857 | 43% | +11.7% | -2.3% | 12% | 0% | 102 / 145 | 18.4 | 35 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -32.2% | 2026-11-20 | 1.18 | 857 | 43% | +11.7% | -2.3% | 12% | 0% | 102 / 145 | 18.4 | 35 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -31.1% | 2026-11-23 | 1.13 | 773 | 43% | +10.6% | -2.9% | 11% | 0% | 102 / 144 | 16.6 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.1% | -30.8% | 2026-11-20 | 1.16 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.9% | -28.2% | 2026-11-20 | 1.19 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.7% | -30.3% | 2009-07-08 | 1.14 | 693 | 50% | +15.1% | -0.2% | 13% | 2% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -31.5% | 2026-11-23 | 1.13 | 657 | 47% | +12.5% | -1.8% | 12% | 0% | 120 / 168 | 16.3 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -26.4% | 2018-12-24 | 1.17 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -31.2% | 2019-10-02 | 1.05 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.7% | -35.2% | 2009-07-08 | 1.08 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -53.0% | 2009-07-08 | 0.98 | 693 | 49% | +15.1% | -0.4% | 13% | 1% | 131 / 180 | 18.4 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.0% | -26.9% | 2025-04-07 | 1.32 | 939 | 49% | +17.0% | -0.4% | 13% | 1% | 117 / 164 | 22.7 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.8% | -30.3% | 2009-07-08 | 1.26 | 939 | 50% | +16.6% | -0.3% | 13% | 1% | 117 / 164 | 22.7 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -30.0% | 2023-10-27 | 1.41 | 939 | 49% | +17.0% | -0.4% | 13% | 1% | 117 / 164 | 22.7 | 35 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.5% | -31.1% | 2023-10-27 | 1.33 | 939 | 50% | +16.6% | -0.3% | 13% | 1% | 117 / 164 | 22.7 | 35 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.3% | -32.5% | 2026-11-20 | 1.18 | 812 | 49% | +15.2% | -1.1% | 13% | 1% | 132 / 181 | 21.6 | 35 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.5% | -28.8% | 2026-11-20 | 1.19 | 812 | 49% | +15.2% | -1.1% | 13% | 1% | 132 / 181 | 21.6 | 35 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -30.0% | 2026-11-23 | 1.15 | 830 | 47% | +12.8% | -1.9% | 12% | 0% | 118 / 164 | 20.1 | 35 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.5% | -35.6% | 2026-11-23 | 1.13 | 667 | 46% | +13.5% | -1.8% | 12% | 1% | 118 / 164 | 16.1 | 35 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -32.9% | 2026-11-23 | 1.14 | 667 | 46% | +13.5% | -1.8% | 12% | 1% | 118 / 164 | 16.1 | 35 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -32.7% | 2019-01-14 | 1.11 | 624 | 47% | +12.6% | -1.5% | 12% | 1% | 116 / 161 | 14.8 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | drift | storm | +27.0% | -28.6% | 2026-11-20 | 1.18 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.0% | -26.5% | 2025-04-07 | 1.18 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G13.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.4% | 2018-12-24 | 1.22 | 739 | 48% | +15.5% | -0.5% | 13% | 1% | 123 / 179 | 19.7 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -27.6% | 2018-12-24 | 1.18 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -31.6% | 2019-03-06 | 1.08 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.2% | -31.1% | 2009-07-08 | 1.09 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.9% | -52.3% | 2008-10-27 | 0.98 | 721 | 49% | +17.5% | -0.5% | 14% | 1% | 151 / 197 | 21.0 | 35 |
| G12.Q75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -43.7% | 2026-11-25 | 1.08 | 1328 | 36% | +7.4% | -2.7% | 7% | 0% | 51 / 93 | 18.1 | 30 |
| G12.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.2% | -42.3% | 2026-11-25 | 1.07 | 1328 | 36% | +7.4% | -2.7% | 7% | 0% | 51 / 93 | 18.1 | 30 |
| G12.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -40.1% | 2026-11-25 | 1.07 | 1170 | 38% | +7.9% | -2.5% | 7% | 0% | 66 / 100 | 17.3 | 30 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -34.9% | 2026-11-20 | 1.17 | 770 | 44% | +12.3% | -2.2% | 11% | 1% | 99 / 144 | 16.3 | 30 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -32.6% | 2026-11-20 | 1.18 | 770 | 44% | +12.3% | -2.2% | 11% | 1% | 99 / 144 | 16.3 | 30 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -29.1% | 2026-11-23 | 1.09 | 693 | 42% | +10.2% | -3.0% | 10% | 0% | 99 / 142 | 14.7 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.1% | -32.0% | 2026-11-20 | 1.17 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -29.3% | 2026-11-20 | 1.19 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.6% | -28.7% | 2026-11-20 | 1.15 | 617 | 48% | +16.0% | -1.2% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -28.3% | 2026-11-23 | 1.12 | 583 | 45% | +12.9% | -2.3% | 11% | 1% | 119 / 166 | 14.4 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -27.7% | 2023-05-02 | 1.17 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -31.7% | 2019-10-08 | 1.07 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.7% | -32.5% | 2009-07-08 | 1.09 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.6% | -51.2% | 2009-07-08 | 1.00 | 617 | 47% | +15.9% | -1.6% | 13% | 1% | 129 / 178 | 16.3 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.0% | -28.7% | 2026-11-20 | 1.38 | 858 | 49% | +18.3% | -0.6% | 13% | 1% | 118 / 164 | 20.8 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -28.9% | 2025-04-07 | 1.33 | 858 | 49% | +18.0% | -0.6% | 14% | 1% | 118 / 164 | 20.8 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -28.9% | 2023-10-26 | 1.48 | 858 | 49% | +18.3% | -0.6% | 13% | 1% | 118 / 164 | 20.8 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.5% | -28.9% | 2023-10-27 | 1.42 | 858 | 49% | +18.0% | -0.6% | 14% | 1% | 118 / 164 | 20.8 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.5% | -33.9% | 2026-11-20 | 1.20 | 741 | 47% | +15.6% | -1.7% | 12% | 2% | 133 / 178 | 19.4 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.5% | -30.5% | 2026-11-20 | 1.20 | 741 | 47% | +15.6% | -1.7% | 12% | 2% | 133 / 178 | 19.4 | 30 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.2% | 2026-11-23 | 1.18 | 754 | 46% | +13.4% | -2.3% | 11% | 0% | 119 / 163 | 18.1 | 30 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.2% | -40.4% | 2026-11-23 | 1.09 | 599 | 44% | +12.4% | -2.3% | 11% | 2% | 117 / 157 | 13.9 | 30 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -38.5% | 2026-11-23 | 1.10 | 599 | 44% | +12.4% | -2.3% | 11% | 2% | 117 / 157 | 13.9 | 30 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -37.0% | 2026-11-06 | 1.12 | 559 | 46% | +12.5% | -1.8% | 11% | 1% | 114 / 156 | 12.9 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -30.9% | 2026-11-20 | 1.20 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.8% | -28.9% | 2026-11-20 | 1.18 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -29.4% | 2018-12-24 | 1.21 | 663 | 48% | +16.9% | -0.5% | 13% | 1% | 123 / 179 | 17.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.6% | -29.2% | 2018-12-24 | 1.16 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -33.3% | 2019-10-22 | 1.05 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.7% | -32.7% | 2009-07-08 | 1.07 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.7% | -54.4% | 2008-10-27 | 0.99 | 652 | 48% | +18.1% | -0.6% | 14% | 1% | 152 / 194 | 18.7 | 30 |
| G12.U100.G67 | daily | Caution/Exit | drift | storm | +23.3% | -41.1% | 2026-11-25 | 1.06 | 1381 | 36% | +7.3% | -2.9% | 7% | 0% | 50 / 94 | 19.1 | 33 |
| G12.U100.G67 | daily | Caution/Exit | monthly EW | storm | +22.6% | -40.2% | 2026-11-25 | 1.05 | 1381 | 36% | +7.3% | -2.9% | 7% | 0% | 50 / 94 | 19.1 | 33 |
| G12.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -38.3% | 2026-11-25 | 1.04 | 1214 | 38% | +7.6% | -2.6% | 7% | 0% | 64 / 102 | 18.2 | 33 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.2% | -33.4% | 2026-11-20 | 1.16 | 805 | 44% | +11.9% | -2.2% | 12% | 0% | 101 / 146 | 17.4 | 33 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -31.1% | 2026-11-20 | 1.19 | 805 | 44% | +11.9% | -2.2% | 12% | 0% | 101 / 146 | 17.4 | 33 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -31.1% | 2026-11-23 | 1.10 | 724 | 43% | +10.6% | -3.0% | 11% | 0% | 101 / 145 | 15.7 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -29.8% | 2026-11-20 | 1.19 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -28.2% | 2026-11-20 | 1.23 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.9% | -28.3% | 2025-04-07 | 1.17 | 651 | 50% | +15.6% | +0.0% | 14% | 2% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -31.5% | 2026-11-23 | 1.15 | 617 | 47% | +12.8% | -1.8% | 12% | 0% | 121 / 169 | 15.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -25.7% | 2026-11-20 | 1.20 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -29.6% | 2019-03-06 | 1.08 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.0% | -31.0% | 2009-07-08 | 1.12 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.5% | -48.8% | 2009-07-08 | 1.04 | 651 | 49% | +15.6% | -0.3% | 14% | 1% | 132 / 182 | 17.5 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.9% | -26.5% | 2025-04-07 | 1.37 | 900 | 50% | +17.5% | -0.2% | 13% | 1% | 117 / 164 | 21.8 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -28.2% | 2025-04-07 | 1.31 | 900 | 50% | +17.0% | -0.2% | 14% | 1% | 117 / 164 | 21.8 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.0% | -30.0% | 2023-10-27 | 1.46 | 900 | 50% | +17.5% | -0.2% | 13% | 1% | 117 / 164 | 21.8 | 33 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.5% | -31.1% | 2023-10-27 | 1.38 | 900 | 50% | +17.0% | -0.2% | 14% | 1% | 117 / 164 | 21.8 | 33 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.2% | -31.6% | 2026-11-20 | 1.20 | 763 | 49% | +15.1% | -0.8% | 13% | 1% | 133 / 181 | 20.3 | 33 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -28.2% | 2026-11-20 | 1.23 | 763 | 49% | +15.1% | -0.8% | 13% | 1% | 133 / 181 | 20.3 | 33 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.4% | 2026-11-23 | 1.18 | 778 | 47% | +12.9% | -1.7% | 12% | 0% | 119 / 165 | 19.0 | 33 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -35.0% | 2026-11-23 | 1.11 | 626 | 46% | +12.9% | -1.6% | 12% | 1% | 118 / 162 | 14.9 | 33 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.6% | -32.6% | 2026-11-23 | 1.11 | 626 | 46% | +12.9% | -1.6% | 12% | 1% | 118 / 162 | 14.9 | 33 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -31.9% | 2011-11-25 | 1.08 | 583 | 47% | +12.2% | -1.0% | 11% | 1% | 118 / 160 | 13.8 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | drift | storm | +27.0% | -29.0% | 2025-04-07 | 1.17 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.0% | -27.4% | 2025-04-07 | 1.17 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G12.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -27.9% | 2018-11-20 | 1.20 | 696 | 47% | +15.1% | -0.7% | 13% | 1% | 123 / 178 | 18.4 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -27.8% | 2018-12-24 | 1.16 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.4% | 2019-03-06 | 1.06 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.3% | -31.1% | 2009-07-08 | 1.08 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | none | +24.2% | -52.3% | 2008-10-27 | 0.98 | 680 | 48% | +17.1% | -0.7% | 14% | 1% | 151 / 195 | 19.6 | 33 |
| G11.Q75.G67 | daily | Caution/Exit | drift | storm | +23.9% | -44.0% | 2026-11-25 | 1.06 | 1251 | 35% | +7.2% | -2.8% | 7% | 0% | 50 / 91 | 16.8 | 28 |
| G11.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.8% | -42.6% | 2026-11-25 | 1.04 | 1251 | 35% | +7.2% | -2.8% | 7% | 0% | 50 / 91 | 16.8 | 28 |
| G11.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -39.9% | 2026-11-25 | 1.04 | 1100 | 37% | +7.6% | -2.6% | 7% | 0% | 64 / 98 | 15.9 | 28 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -34.6% | 2026-11-20 | 1.18 | 715 | 43% | +12.4% | -2.5% | 12% | 1% | 98 / 140 | 14.8 | 28 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -32.2% | 2026-11-20 | 1.19 | 715 | 43% | +12.4% | -2.5% | 12% | 1% | 98 / 140 | 14.8 | 28 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.1% | 2023-05-02 | 1.11 | 635 | 42% | +10.3% | -3.1% | 11% | 0% | 98 / 138 | 13.1 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -33.1% | 2026-11-20 | 1.15 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -30.6% | 2026-11-20 | 1.17 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.6% | -30.1% | 2023-05-02 | 1.13 | 581 | 47% | +15.8% | -1.9% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -30.0% | 2026-11-23 | 1.10 | 542 | 44% | +12.6% | -2.7% | 11% | 1% | 116 / 161 | 12.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -28.9% | 2023-05-02 | 1.16 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -30.5% | 2019-03-06 | 1.06 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -32.5% | 2009-07-08 | 1.07 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.4% | -51.2% | 2009-07-08 | 0.98 | 581 | 46% | +15.6% | -2.0% | 13% | 2% | 126 / 174 | 14.9 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.4% | -28.8% | 2026-11-20 | 1.37 | 822 | 48% | +18.2% | -1.0% | 14% | 1% | 113 / 160 | 19.4 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -28.9% | 2025-04-07 | 1.32 | 822 | 48% | +18.0% | -1.1% | 14% | 1% | 113 / 160 | 19.4 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.5% | -29.7% | 2023-10-26 | 1.46 | 822 | 48% | +18.2% | -1.0% | 14% | 1% | 113 / 160 | 19.4 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -29.6% | 2023-10-26 | 1.40 | 822 | 48% | +18.0% | -1.1% | 14% | 1% | 113 / 160 | 19.4 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.1% | -34.3% | 2026-11-20 | 1.18 | 701 | 46% | +14.8% | -2.6% | 12% | 2% | 127 / 174 | 18.0 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.2% | -31.5% | 2026-11-20 | 1.18 | 701 | 46% | +14.8% | -2.6% | 12% | 2% | 127 / 174 | 18.0 | 28 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.7% | 2026-11-23 | 1.15 | 711 | 44% | +12.7% | -2.7% | 11% | 1% | 113 / 159 | 16.7 | 28 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.4% | -39.7% | 2026-11-23 | 1.09 | 565 | 45% | +12.6% | -2.3% | 11% | 2% | 116 / 155 | 12.9 | 28 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -37.8% | 2026-11-23 | 1.09 | 565 | 45% | +12.6% | -2.3% | 11% | 2% | 116 / 155 | 12.9 | 28 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -36.1% | 2026-11-06 | 1.09 | 526 | 46% | +12.5% | -1.7% | 11% | 1% | 113 / 153 | 12.0 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -32.1% | 2026-11-20 | 1.19 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -30.6% | 2026-11-20 | 1.18 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -30.3% | 2026-11-20 | 1.20 | 623 | 47% | +16.8% | -1.0% | 13% | 1% | 123 / 176 | 16.4 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -28.8% | 2018-12-24 | 1.16 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -32.1% | 2019-03-06 | 1.05 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -32.7% | 2009-07-08 | 1.07 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.6% | -54.4% | 2008-10-27 | 0.98 | 614 | 48% | +18.1% | -1.1% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G11.U100.G67 | daily | Caution/Exit | drift | storm | +24.0% | -40.9% | 2026-11-25 | 1.07 | 1296 | 35% | +6.9% | -3.0% | 7% | 0% | 50 / 93 | 17.6 | 30 |
| G11.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -39.8% | 2026-11-25 | 1.07 | 1296 | 35% | +6.9% | -3.0% | 7% | 0% | 50 / 93 | 17.6 | 30 |
| G11.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -37.9% | 2026-11-25 | 1.06 | 1138 | 37% | +7.2% | -2.8% | 7% | 0% | 66 / 100 | 16.8 | 30 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -33.9% | 2026-11-20 | 1.16 | 748 | 43% | +11.4% | -2.5% | 12% | 1% | 100 / 144 | 15.8 | 30 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -31.2% | 2026-11-20 | 1.19 | 748 | 43% | +11.4% | -2.5% | 12% | 1% | 100 / 144 | 15.8 | 30 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -29.7% | 2026-11-23 | 1.11 | 667 | 42% | +10.2% | -3.1% | 11% | 0% | 100 / 142 | 14.2 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.6% | -30.3% | 2026-11-20 | 1.18 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -28.2% | 2026-11-20 | 1.21 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.2% | -28.3% | 2025-04-07 | 1.16 | 609 | 49% | +15.4% | -0.3% | 13% | 2% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -31.6% | 2026-11-23 | 1.12 | 574 | 46% | +12.2% | -2.2% | 12% | 0% | 118 / 165 | 14.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -26.0% | 2018-12-24 | 1.19 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.2% | -30.8% | 2019-03-06 | 1.07 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -31.0% | 2009-07-08 | 1.10 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.6% | -48.8% | 2009-07-08 | 1.03 | 609 | 49% | +15.4% | -0.4% | 13% | 1% | 128 / 178 | 16.1 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -26.5% | 2025-04-07 | 1.38 | 859 | 50% | +17.6% | -0.1% | 14% | 1% | 114 / 162 | 20.5 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.3% | -28.2% | 2025-04-07 | 1.32 | 859 | 50% | +17.2% | -0.2% | 14% | 1% | 114 / 162 | 20.5 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.9% | -30.1% | 2023-10-27 | 1.47 | 859 | 50% | +17.6% | -0.1% | 14% | 1% | 114 / 162 | 20.5 | 30 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.3% | -31.2% | 2023-10-27 | 1.39 | 859 | 50% | +17.2% | -0.2% | 14% | 1% | 114 / 162 | 20.5 | 30 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.8% | -31.3% | 2026-11-20 | 1.17 | 721 | 48% | +14.2% | -1.9% | 13% | 1% | 131 / 178 | 18.9 | 30 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.4% | -27.7% | 2026-11-20 | 1.19 | 721 | 48% | +14.2% | -1.9% | 13% | 1% | 131 / 178 | 18.9 | 30 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.1% | 2026-11-23 | 1.14 | 737 | 46% | +12.0% | -2.6% | 11% | 0% | 118 / 162 | 17.6 | 30 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -32.9% | 2026-11-23 | 1.08 | 584 | 46% | +12.0% | -1.7% | 11% | 1% | 118 / 158 | 13.6 | 30 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -30.0% | 2026-11-23 | 1.09 | 584 | 46% | +12.0% | -1.7% | 11% | 1% | 118 / 158 | 13.6 | 30 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.2% | 2011-11-25 | 1.07 | 544 | 47% | +11.7% | -1.4% | 11% | 1% | 118 / 156 | 12.5 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | drift | storm | +26.6% | -29.6% | 2026-11-20 | 1.14 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -27.5% | 2025-04-07 | 1.14 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| G11.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -27.9% | 2018-11-20 | 1.17 | 655 | 47% | +14.6% | -0.9% | 13% | 1% | 122 / 174 | 17.0 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.9% | -27.8% | 2018-12-24 | 1.13 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -32.4% | 2019-03-06 | 1.03 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.1% | -31.1% | 2009-07-08 | 1.05 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.8% | -52.3% | 2008-10-27 | 0.96 | 641 | 48% | +16.5% | -0.8% | 14% | 1% | 151 / 192 | 18.2 | 30 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +23.4% | +24.1% | +38.0% | +23.1% | +39.6% | +37.1% | +39.6% | +37.1% | +23.5% |
| 2010 | +39.3% | +49.2% | +39.1% | +46.4% | +43.6% | +48.1% | +38.0% | +49.0% | +12.8% |
| 2011 | +2.4% | +1.3% | -0.7% | +0.7% | -1.1% | +0.5% | -1.7% | +0.3% | -0.0% |
| 2012 | +25.1% | +16.5% | +24.9% | +14.4% | +24.6% | +15.5% | +19.2% | +12.6% | +13.4% |
| 2013 | +53.6% | +53.7% | +57.8% | +55.6% | +57.6% | +54.8% | +59.7% | +55.8% | +29.6% |
| 2014 | +15.7% | +15.7% | +15.7% | +19.3% | +18.2% | +17.6% | +15.9% | +20.1% | +11.4% |
| 2015 | +13.7% | +15.6% | +18.7% | +18.8% | +19.2% | +19.3% | +19.9% | +18.9% | -0.7% |
| 2016 | +7.8% | +9.6% | +9.5% | +12.1% | +8.5% | +12.3% | +8.6% | +10.1% | +9.5% |
| 2017 | +66.6% | +59.1% | +68.7% | +59.7% | +68.8% | +61.8% | +73.3% | +63.2% | +19.4% |
| 2018 | +10.0% | +11.0% | +13.0% | +13.5% | +15.3% | +16.3% | +17.8% | +17.8% | -6.2% |
| 2019 | +42.0% | +34.8% | +41.6% | +33.6% | +38.2% | +36.1% | +44.3% | +40.8% | +28.9% |
| 2020 | +88.9% | +65.8% | +91.0% | +73.7% | +94.7% | +78.1% | +96.6% | +81.0% | +16.3% |
| 2021 | +42.3% | +42.5% | +39.9% | +45.9% | +42.5% | +47.3% | +40.9% | +47.8% | +26.9% |
| 2022 | -15.3% | -14.9% | -15.3% | -14.9% | -16.4% | -14.8% | -16.6% | -15.6% | -19.4% |
| 2023 | +29.7% | +42.0% | +27.8% | +38.3% | +29.0% | +38.0% | +30.4% | +39.4% | +24.2% |
| 2024 | +39.9% | +51.5% | +37.3% | +46.3% | +35.6% | +49.1% | +32.2% | +46.2% | +23.3% |
| 2025 | +26.4% | +26.6% | +27.0% | +28.1% | +29.7% | +30.0% | +29.9% | +29.3% | +16.4% |
| 2026 | +5.5% | +19.1% | +8.4% | +19.2% | +10.4% | +13.7% | +11.5% | +14.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -6.7% | -5.2% | -6.8% | -5.4% | -6.8% | -5.4% | -6.8% | -38.5% |
| 2009 | +27.7% | +23.4% | +35.5% | +31.2% | +34.0% | +33.4% | +34.1% | +33.2% | +23.5% |
| 2010 | +41.3% | +42.8% | +37.2% | +40.3% | +35.7% | +40.1% | +36.1% | +40.3% | +12.8% |
| 2011 | +11.7% | +2.1% | +15.0% | +3.6% | +15.8% | +1.6% | +12.8% | +1.7% | -0.0% |
| 2012 | +25.9% | +17.6% | +27.1% | +19.8% | +25.8% | +19.5% | +19.9% | +15.2% | +13.4% |
| 2013 | +56.0% | +62.8% | +57.1% | +62.8% | +56.6% | +62.5% | +57.6% | +62.3% | +29.6% |
| 2014 | +19.4% | +22.0% | +20.9% | +20.6% | +19.2% | +19.6% | +18.8% | +19.1% | +11.4% |
| 2015 | +16.8% | +14.9% | +16.5% | +16.1% | +16.9% | +16.7% | +16.6% | +16.6% | -0.7% |
| 2016 | +7.6% | +6.8% | +6.1% | +6.0% | +7.6% | +5.2% | +8.6% | +4.2% | +9.5% |
| 2017 | +61.6% | +56.6% | +63.3% | +54.6% | +64.3% | +56.7% | +68.4% | +59.5% | +19.4% |
| 2018 | +13.3% | +13.8% | +12.3% | +12.4% | +12.8% | +14.6% | +17.6% | +16.1% | -6.2% |
| 2019 | +49.0% | +45.4% | +41.9% | +45.9% | +38.9% | +46.8% | +39.8% | +41.7% | +28.9% |
| 2020 | +83.9% | +66.9% | +84.0% | +72.2% | +88.5% | +75.6% | +92.4% | +74.9% | +16.3% |
| 2021 | +34.7% | +32.9% | +35.1% | +32.2% | +28.5% | +35.0% | +29.0% | +33.5% | +26.9% |
| 2022 | -15.1% | -15.4% | -15.9% | -15.2% | -15.9% | -15.6% | -16.1% | -15.7% | -19.4% |
| 2023 | +30.0% | +33.2% | +37.4% | +43.1% | +36.7% | +44.0% | +39.1% | +45.0% | +24.2% |
| 2024 | +43.9% | +50.7% | +46.9% | +48.5% | +47.2% | +51.6% | +48.0% | +52.0% | +23.3% |
| 2025 | +28.8% | +26.6% | +27.7% | +28.4% | +28.9% | +26.3% | +27.7% | +25.5% | +16.4% |
| 2026 | +13.2% | +16.8% | +11.6% | +17.8% | +14.4% | +10.8% | +10.8% | +13.2% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +23.7% | +24.3% | +37.6% | +23.4% | +39.2% | +36.8% | +39.2% | +36.8% | +23.5% |
| 2010 | +39.4% | +49.7% | +39.6% | +46.9% | +44.1% | +48.6% | +38.4% | +49.5% | +12.8% |
| 2011 | +3.7% | +2.8% | -0.8% | +0.5% | -1.1% | +0.4% | -1.3% | +0.2% | -0.0% |
| 2012 | +25.4% | +16.0% | +25.8% | +14.2% | +25.5% | +15.2% | +20.5% | +12.4% | +13.4% |
| 2013 | +55.7% | +53.4% | +59.8% | +55.4% | +59.9% | +54.7% | +62.4% | +55.6% | +29.6% |
| 2014 | +20.3% | +21.8% | +21.0% | +25.5% | +23.9% | +24.1% | +23.7% | +26.4% | +11.4% |
| 2015 | +15.3% | +16.6% | +19.9% | +19.8% | +20.4% | +20.5% | +21.0% | +20.2% | -0.7% |
| 2016 | +6.1% | +7.4% | +7.6% | +9.8% | +6.7% | +10.0% | +6.6% | +7.9% | +9.5% |
| 2017 | +68.5% | +60.9% | +70.7% | +61.6% | +70.9% | +63.7% | +74.9% | +65.2% | +19.4% |
| 2018 | +10.3% | +11.0% | +13.7% | +13.5% | +15.9% | +17.0% | +18.3% | +18.8% | -6.2% |
| 2019 | +40.7% | +35.3% | +40.5% | +33.9% | +37.0% | +35.7% | +43.1% | +40.3% | +28.9% |
| 2020 | +96.0% | +70.3% | +98.1% | +77.9% | +103.3% | +82.4% | +104.7% | +85.6% | +16.3% |
| 2021 | +41.9% | +42.4% | +39.7% | +45.6% | +41.9% | +47.1% | +40.0% | +47.6% | +26.9% |
| 2022 | -15.7% | -15.3% | -15.7% | -15.3% | -16.6% | -15.3% | -16.9% | -16.0% | -19.4% |
| 2023 | +28.3% | +44.4% | +26.8% | +38.1% | +28.0% | +38.0% | +29.6% | +39.5% | +24.2% |
| 2024 | +40.0% | +50.7% | +36.4% | +43.4% | +34.7% | +46.0% | +31.2% | +43.1% | +23.3% |
| 2025 | +25.7% | +26.5% | +24.9% | +27.2% | +27.0% | +28.8% | +27.4% | +27.6% | +16.4% |
| 2026 | +5.6% | +16.9% | +8.4% | +17.6% | +10.6% | +12.6% | +12.0% | +13.6% | +5.6% |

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
| G15.U100.G67 | daily | drift | storm | -3.4% | +60.6% | +108.4% | +34.0% | +69.0% |  | +53.7% |
| G15.U100.G67 | daily | monthly EW | storm | -3.8% | +59.2% | +103.4% | +33.0% | +67.7% |  | +51.9% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +24.6% | +47.4% | +108.5% | +44.2% | +65.1% |  | +57.9% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +24.8% | +46.6% | +104.0% | +40.6% | +64.9% |  | +56.2% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +15.3% | +45.8% | +107.8% | +46.0% | +63.1% |  | +55.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +15.0% | +45.0% | +103.4% | +43.5% | +63.7% |  | +54.1% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.5% | +43.8% | +99.2% | +43.0% | +61.8% |  | +50.1% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.9% | +27.4% | +77.1% | +37.9% | +49.5% |  | +41.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.7% | +11.4% | +53.6% | +32.4% | +35.8% |  | +29.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +15.7% | +31.3% | +88.3% | +35.9% | +53.6% |  | +45.0% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +15.5% | +53.7% | +129.1% | +45.6% | +72.6% |  | +63.3% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +13.4% | +51.9% | +105.0% | +34.3% | +71.2% |  | +55.2% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +12.9% | +48.9% | +100.6% | +33.6% | +69.1% |  | +53.0% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.4% | +60.9% | +102.9% | +25.3% | +65.5% |  | +55.4% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.0% | +57.9% | +99.1% | +25.6% | +62.9% |  | +53.5% |
| G15.U100.G67 | month-end | drift | storm | +15.7% | +57.3% | +115.0% | +36.2% | +63.1% |  | +57.5% |
| G15.U100.G67 | month-end | monthly EW | storm | +15.1% | +54.1% | +106.8% | +34.3% | +60.2% |  | +54.1% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +14.9% | +36.0% | +80.6% | +28.6% | +46.9% |  | +41.4% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +14.5% | +19.5% | +57.2% | +22.9% | +34.2% |  | +29.7% |
| G15.U100.G67 | month-end | monthly EW | trend half | +16.6% | +39.1% | +93.0% | +30.6% | +50.9% |  | +46.0% |
| G15.U100.G67 | month-end | monthly EW | none | +18.3% | +61.1% | +135.2% | +38.3% | +68.9% |  | +64.3% |
| G13.Q75.G67 | daily | drift | storm | -5.6% | +49.8% | +130.6% | +33.9% | +72.3% |  | +56.2% |
| G13.Q75.G67 | daily | monthly EW | storm | -5.7% | +51.4% | +126.9% | +35.8% | +68.9% |  | +55.4% |
| G13.Q75.G67 | daily, 3-day confirmation | drift | storm | +26.7% | +50.1% | +147.5% | +32.2% | +63.0% |  | +63.9% |
| G13.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.2% | +52.1% | +141.3% | +32.4% | +61.2% |  | +62.8% |
| G13.Q75.G67 | daily, 5-day confirmation | drift | storm | +28.6% | +52.0% | +141.9% | +27.9% | +63.4% |  | +62.7% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.8% | +53.0% | +134.6% | +28.9% | +62.2% |  | +61.5% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.4% | +49.2% | +132.8% | +30.8% | +59.8% |  | +57.4% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.3% | +34.0% | +100.2% | +24.5% | +45.6% |  | +46.1% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.8% | +16.9% | +70.0% | +20.2% | +30.1% |  | +32.2% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +27.2% | +38.3% | +109.7% | +22.8% | +49.5% |  | +49.5% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +29.4% | +62.5% | +156.4% | +33.8% | +70.7% |  | +70.6% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.7% | +44.7% | +136.9% | +31.8% | +73.7% |  | +63.1% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.9% | +45.0% | +130.6% | +33.4% | +69.5% |  | +61.5% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.0% | +43.5% | +131.8% | +32.4% | +72.5% |  | +61.0% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.1% | +44.4% | +127.2% | +33.2% | +68.6% |  | +59.7% |
| G13.Q75.G67 | month-end | drift | storm | +27.6% | +50.9% | +144.0% | +37.4% | +66.7% |  | +65.3% |
| G13.Q75.G67 | month-end | monthly EW | storm | +27.3% | +51.4% | +132.2% | +38.3% | +61.4% |  | +62.1% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend half | +25.4% | +31.0% | +99.7% | +33.6% | +46.1% |  | +47.2% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend out | +23.5% | +13.0% | +71.1% | +29.0% | +31.7% |  | +33.7% |
| G13.Q75.G67 | month-end | monthly EW | trend half | +27.3% | +34.5% | +111.8% | +36.3% | +50.1% |  | +52.0% |
| G13.Q75.G67 | month-end | monthly EW | none | +30.9% | +59.3% | +159.9% | +44.9% | +70.2% |  | +73.0% |
| G13.U100.G67 | daily | drift | storm | -4.8% | +65.2% | +120.8% | +38.6% | +74.3% |  | +58.8% |
| G13.U100.G67 | daily | monthly EW | storm | -5.3% | +64.1% | +115.8% | +38.7% | +72.6% |  | +57.2% |
| G13.U100.G67 | daily, 3-day confirmation | drift | storm | +22.9% | +46.0% | +118.1% | +39.0% | +68.5% |  | +58.9% |
| G13.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +22.9% | +45.1% | +113.4% | +37.3% | +67.6% |  | +57.3% |
| G13.U100.G67 | daily, 5-day confirmation | drift | storm | +14.6% | +44.5% | +119.1% | +39.6% | +69.3% |  | +57.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +14.1% | +43.9% | +115.2% | +39.7% | +69.3% |  | +56.5% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +1.8% | +41.9% | +110.0% | +41.8% | +66.9% |  | +52.5% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +14.0% | +26.3% | +85.9% | +34.0% | +53.9% |  | +42.8% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.8% | +10.4% | +59.9% | +28.4% | +39.3% |  | +30.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +14.8% | +30.3% | +96.6% | +30.2% | +58.1% |  | +46.0% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | none | +14.6% | +52.6% | +139.6% | +41.3% | +78.4% |  | +65.3% |
| G13.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +12.6% | +53.2% | +115.5% | +41.1% | +76.7% |  | +59.8% |
| G13.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +12.0% | +50.3% | +110.6% | +41.8% | +74.1% |  | +57.8% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.7% | +64.1% | +110.8% | +30.9% | +69.2% |  | +59.5% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.2% | +61.2% | +107.6% | +30.7% | +65.9% |  | +57.5% |
| G13.U100.G67 | month-end | drift | storm | +23.2% | +57.8% | +120.4% | +44.1% | +66.9% |  | +62.5% |
| G13.U100.G67 | month-end | monthly EW | storm | +22.6% | +55.3% | +111.2% | +44.4% | +62.7% |  | +59.2% |
| G13.U100.G67 | month-end | monthly EW | storm + trend half | +20.8% | +35.9% | +84.0% | +38.4% | +49.6% |  | +45.7% |
| G13.U100.G67 | month-end | monthly EW | storm + trend out | +19.0% | +18.4% | +59.7% | +32.6% | +37.0% |  | +33.3% |
| G13.U100.G67 | month-end | monthly EW | trend half | +22.6% | +39.5% | +96.4% | +40.0% | +53.6% |  | +50.4% |
| G13.U100.G67 | month-end | monthly EW | none | +26.0% | +63.2% | +139.6% | +48.0% | +71.4% |  | +69.6% |
| G12.Q75.G67 | daily | drift | storm | -5.2% | +48.2% | +134.1% | +34.2% | +74.5% |  | +57.2% |
| G12.Q75.G67 | daily | monthly EW | storm | -5.1% | +49.8% | +130.0% | +36.1% | +71.4% |  | +56.4% |
| G12.Q75.G67 | daily, 3-day confirmation | drift | storm | +29.7% | +45.9% | +147.5% | +32.4% | +62.6% |  | +63.6% |
| G12.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +30.4% | +47.8% | +141.7% | +32.4% | +60.5% |  | +62.6% |
| G12.Q75.G67 | daily, 5-day confirmation | drift | storm | +30.2% | +48.2% | +145.7% | +29.1% | +62.0% |  | +63.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +30.4% | +49.4% | +136.7% | +30.1% | +61.9% |  | +61.7% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +15.1% | +44.7% | +134.8% | +31.8% | +61.2% |  | +57.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.8% | +31.2% | +102.0% | +25.7% | +46.7% |  | +46.7% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.3% | +14.9% | +71.5% | +21.3% | +32.1% |  | +33.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.7% | +35.4% | +111.5% | +23.9% | +50.6% |  | +50.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +31.0% | +58.6% | +158.7% | +35.0% | +70.4% |  | +70.8% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +29.9% | +44.4% | +143.8% | +32.6% | +76.4% |  | +65.4% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +30.1% | +45.0% | +135.8% | +34.4% | +72.7% |  | +63.6% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.6% | +44.8% | +139.8% | +28.8% | +61.2% |  | +60.3% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.8% | +45.8% | +135.6% | +29.2% | +60.4% |  | +59.6% |
| G12.Q75.G67 | month-end | drift | storm | +26.3% | +48.7% | +149.4% | +36.5% | +73.0% |  | +66.8% |
| G12.Q75.G67 | month-end | monthly EW | storm | +25.9% | +48.2% | +134.9% | +37.7% | +67.5% |  | +62.9% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend half | +24.1% | +28.5% | +102.1% | +33.1% | +51.7% |  | +47.9% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend out | +22.2% | +10.9% | +73.1% | +28.5% | +36.7% |  | +34.3% |
| G12.Q75.G67 | month-end | monthly EW | trend half | +25.9% | +31.9% | +114.5% | +35.7% | +55.8% |  | +52.8% |
| G12.Q75.G67 | month-end | monthly EW | none | +29.4% | +55.9% | +163.4% | +44.2% | +76.7% |  | +73.9% |
| G12.U100.G67 | daily | drift | storm | -7.0% | +67.6% | +115.6% | +38.4% | +69.6% |  | +56.9% |
| G12.U100.G67 | daily | monthly EW | storm | -7.6% | +66.5% | +110.2% | +38.3% | +69.0% |  | +55.3% |
| G12.U100.G67 | daily, 3-day confirmation | drift | storm | +25.7% | +48.6% | +122.0% | +38.3% | +66.5% |  | +60.2% |
| G12.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +25.8% | +48.3% | +116.2% | +36.3% | +65.7% |  | +58.5% |
| G12.U100.G67 | daily, 5-day confirmation | drift | storm | +26.8% | +46.5% | +121.7% | +39.6% | +69.1% |  | +60.7% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +26.9% | +46.7% | +117.6% | +39.4% | +68.9% |  | +59.9% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.4% | +43.7% | +114.5% | +41.8% | +64.8% |  | +55.4% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.4% | +29.2% | +87.0% | +33.7% | +52.5% |  | +45.4% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.9% | +13.3% | +59.9% | +28.1% | +37.1% |  | +32.1% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.3% | +33.2% | +97.8% | +29.9% | +56.7% |  | +48.6% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | none | +27.4% | +55.5% | +142.4% | +41.0% | +78.0% |  | +68.9% |
| G12.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +26.3% | +55.9% | +117.9% | +41.7% | +75.0% |  | +63.4% |
| G12.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.4% | +53.3% | +114.5% | +42.2% | +74.3% |  | +62.2% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.1% | +67.2% | +111.5% | +30.8% | +62.6% |  | +59.0% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.6% | +64.9% | +108.0% | +30.4% | +62.3% |  | +57.6% |
| G12.U100.G67 | month-end | drift | storm | +24.7% | +59.2% | +124.0% | +45.2% | +61.2% |  | +62.9% |
| G12.U100.G67 | month-end | monthly EW | storm | +24.3% | +56.6% | +114.7% | +45.4% | +58.7% |  | +59.9% |
| G12.U100.G67 | month-end | monthly EW | storm + trend half | +22.5% | +36.9% | +85.2% | +39.3% | +45.0% |  | +45.8% |
| G12.U100.G67 | month-end | monthly EW | storm + trend out | +20.7% | +19.2% | +59.1% | +33.4% | +32.0% |  | +32.9% |
| G12.U100.G67 | month-end | monthly EW | trend half | +24.3% | +40.6% | +97.3% | +40.9% | +48.8% |  | +50.4% |
| G12.U100.G67 | month-end | monthly EW | none | +27.8% | +64.9% | +142.7% | +49.0% | +66.9% |  | +70.3% |
| G11.Q75.G67 | daily | drift | storm | -6.1% | +50.1% | +136.0% | +33.4% | +68.6% |  | +56.4% |
| G11.Q75.G67 | daily | monthly EW | storm | -6.0% | +52.0% | +132.0% | +35.1% | +66.6% |  | +55.9% |
| G11.Q75.G67 | daily, 3-day confirmation | drift | storm | +29.7% | +52.5% | +153.9% | +34.0% | +63.6% |  | +66.7% |
| G11.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +30.4% | +54.4% | +148.1% | +33.6% | +61.6% |  | +65.6% |
| G11.Q75.G67 | daily, 5-day confirmation | drift | storm | +30.2% | +54.9% | +145.2% | +30.8% | +63.1% |  | +64.8% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +30.4% | +56.1% | +137.5% | +31.7% | +63.1% |  | +63.7% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +15.1% | +52.6% | +135.5% | +31.2% | +62.4% |  | +59.4% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +27.8% | +38.9% | +102.7% | +27.0% | +47.3% |  | +48.7% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.3% | +23.2% | +72.1% | +22.3% | +32.3% |  | +35.0% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.7% | +43.3% | +112.3% | +22.9% | +51.2% |  | +51.7% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +31.0% | +65.8% | +159.6% | +33.6% | +71.7% |  | +72.3% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +29.1% | +50.1% | +143.4% | +33.9% | +68.8% |  | +65.1% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +29.2% | +50.8% | +136.0% | +35.6% | +68.0% |  | +63.9% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.6% | +51.8% | +140.0% | +30.6% | +63.5% |  | +62.5% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.8% | +53.1% | +135.8% | +31.1% | +62.6% |  | +61.9% |
| G11.Q75.G67 | month-end | drift | storm | +26.5% | +49.9% | +153.9% | +39.2% | +65.5% |  | +67.0% |
| G11.Q75.G67 | month-end | monthly EW | storm | +26.2% | +49.5% | +139.9% | +40.1% | +62.0% |  | +63.5% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend half | +24.3% | +31.5% | +105.5% | +35.8% | +48.0% |  | +49.0% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend out | +22.4% | +15.3% | +75.2% | +31.4% | +34.6% |  | +35.8% |
| G11.Q75.G67 | month-end | monthly EW | trend half | +26.2% | +34.9% | +117.9% | +36.6% | +52.0% |  | +53.5% |
| G11.Q75.G67 | month-end | monthly EW | none | +29.7% | +57.0% | +168.6% | +43.7% | +70.8% |  | +74.0% |
| G11.U100.G67 | daily | drift | storm | +1.7% | +63.7% | +122.0% | +40.5% | +67.9% |  | +59.2% |
| G11.U100.G67 | daily | monthly EW | storm | +1.1% | +63.5% | +116.4% | +39.8% | +67.2% |  | +57.6% |
| G11.U100.G67 | daily, 3-day confirmation | drift | storm | +27.1% | +51.9% | +130.1% | +39.7% | +60.6% |  | +61.9% |
| G11.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +26.9% | +51.6% | +124.8% | +37.2% | +59.6% |  | +60.0% |
| G11.U100.G67 | daily, 5-day confirmation | drift | storm | +26.8% | +51.6% | +124.7% | +41.1% | +63.6% |  | +61.6% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +26.9% | +51.9% | +120.6% | +40.9% | +64.2% |  | +60.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.4% | +48.2% | +118.1% | +41.0% | +61.3% |  | +56.2% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.4% | +33.8% | +89.6% | +34.9% | +48.9% |  | +46.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.9% | +17.4% | +62.1% | +28.9% | +34.4% |  | +32.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.3% | +38.0% | +100.5% | +27.7% | +53.0% |  | +48.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | none | +27.4% | +61.1% | +145.7% | +37.6% | +73.1% |  | +69.0% |
| G11.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +26.8% | +52.2% | +120.9% | +43.3% | +71.5% |  | +62.9% |
| G11.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.9% | +51.3% | +116.6% | +43.4% | +71.2% |  | +61.9% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.1% | +65.1% | +111.3% | +29.9% | +59.2% |  | +57.7% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.5% | +63.0% | +107.3% | +29.2% | +60.2% |  | +56.4% |
| G11.U100.G67 | month-end | drift | storm | +24.9% | +52.9% | +125.8% | +46.8% | +65.8% |  | +63.3% |
| G11.U100.G67 | month-end | monthly EW | storm | +24.5% | +51.4% | +115.8% | +46.4% | +62.7% |  | +60.2% |
| G11.U100.G67 | month-end | monthly EW | storm + trend half | +22.7% | +32.5% | +88.7% | +40.8% | +48.3% |  | +46.6% |
| G11.U100.G67 | month-end | monthly EW | storm + trend out | +20.8% | +15.5% | +64.4% | +35.2% | +34.6% |  | +34.1% |
| G11.U100.G67 | month-end | monthly EW | trend half | +24.5% | +36.2% | +100.3% | +40.2% | +52.3% |  | +50.7% |
| G11.U100.G67 | month-end | monthly EW | none | +28.0% | +59.4% | +141.9% | +46.4% | +71.5% |  | +69.4% |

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
| G15.U100.G67 | storm | -4.4% | -25.2% | -21.9% | -20.9% | -24.5% | -27.6% |
| G15.U100.G67 | storm [executed one close later] | -7.2% | -25.9% | -20.5% | -21.2% | -26.4% | -27.2% |
| G15.U100.G67 | storm + trend half | -2.2% | -26.2% | -18.5% | -20.9% | -21.9% | -25.1% |
| G15.U100.G67 | storm + trend out | 0.0% | -27.9% | -15.2% | -20.9% | -19.4% | -22.9% |
| G15.U100.G67 | trend half | -26.4% | -27.9% | -23.3% | -27.5% | -22.5% | -25.1% |
| G15.U100.G67 | none | -47.1% | -28.7% | -31.3% | -33.9% | -25.6% | -27.6% |
| G13.Q75.G67 | storm | -4.4% | -25.2% | -24.2% | -21.6% | -26.2% | -28.5% |
| G13.Q75.G67 | storm [executed one close later] | -7.2% | -26.1% | -22.7% | -22.1% | -27.8% | -27.4% |
| G13.Q75.G67 | storm + trend half | -2.2% | -26.8% | -19.8% | -21.6% | -23.5% | -26.1% |
| G13.Q75.G67 | storm + trend out | 0.0% | -29.0% | -15.5% | -21.6% | -21.0% | -24.6% |
| G13.Q75.G67 | trend half | -28.1% | -28.7% | -25.6% | -29.1% | -24.0% | -26.1% |
| G13.Q75.G67 | none | -49.6% | -29.1% | -35.3% | -36.2% | -27.2% | -28.5% |
| G13.U100.G67 | storm | -4.4% | -24.5% | -22.0% | -21.1% | -25.5% | -28.2% |
| G13.U100.G67 | storm [executed one close later] | -7.2% | -25.2% | -20.7% | -21.5% | -27.5% | -27.6% |
| G13.U100.G67 | storm + trend half | -2.2% | -26.4% | -18.4% | -21.1% | -22.8% | -25.7% |
| G13.U100.G67 | storm + trend out | 0.0% | -29.0% | -14.9% | -21.1% | -20.2% | -23.6% |
| G13.U100.G67 | trend half | -24.1% | -28.1% | -22.3% | -27.7% | -23.4% | -25.7% |
| G13.U100.G67 | none | -43.7% | -28.0% | -29.8% | -34.1% | -26.6% | -28.2% |
| G12.Q75.G67 | storm | -4.4% | -24.9% | -24.2% | -23.3% | -25.3% | -28.5% |
| G12.Q75.G67 | storm [executed one close later] | -7.2% | -25.8% | -22.6% | -23.7% | -27.0% | -27.4% |
| G12.Q75.G67 | storm + trend half | -2.2% | -26.4% | -19.7% | -23.3% | -22.7% | -26.1% |
| G12.Q75.G67 | storm + trend out | 0.0% | -28.6% | -15.3% | -23.3% | -20.2% | -24.6% |
| G12.Q75.G67 | trend half | -25.8% | -28.3% | -25.5% | -28.9% | -23.2% | -26.1% |
| G12.Q75.G67 | none | -46.3% | -28.9% | -35.2% | -32.7% | -26.3% | -28.5% |
| G12.U100.G67 | storm | -4.4% | -22.8% | -22.3% | -20.7% | -25.2% | -28.2% |
| G12.U100.G67 | storm [executed one close later] | -7.2% | -23.6% | -21.0% | -21.2% | -27.2% | -27.6% |
| G12.U100.G67 | storm + trend half | -2.2% | -25.2% | -18.8% | -20.7% | -22.2% | -25.7% |
| G12.U100.G67 | storm + trend out | 0.0% | -28.3% | -15.4% | -20.7% | -19.3% | -23.6% |
| G12.U100.G67 | trend half | -24.1% | -26.9% | -22.5% | -26.2% | -22.8% | -25.7% |
| G12.U100.G67 | none | -43.7% | -26.4% | -29.6% | -31.6% | -26.3% | -28.2% |
| G11.Q75.G67 | storm | -4.4% | -24.9% | -23.7% | -23.9% | -25.1% | -28.5% |
| G11.Q75.G67 | storm [executed one close later] | -7.2% | -25.8% | -22.0% | -24.6% | -26.8% | -27.4% |
| G11.Q75.G67 | storm + trend half | -2.2% | -26.4% | -19.2% | -23.9% | -22.5% | -26.1% |
| G11.Q75.G67 | storm + trend out | 0.0% | -28.6% | -14.8% | -23.9% | -19.9% | -24.6% |
| G11.Q75.G67 | trend half | -25.8% | -28.3% | -25.0% | -29.9% | -23.0% | -26.1% |
| G11.Q75.G67 | none | -46.3% | -28.8% | -34.7% | -33.9% | -26.1% | -28.5% |
| G11.U100.G67 | storm | -4.4% | -23.3% | -22.2% | -22.3% | -25.1% | -28.2% |
| G11.U100.G67 | storm [executed one close later] | -7.2% | -24.1% | -20.9% | -22.6% | -27.2% | -27.6% |
| G11.U100.G67 | storm + trend half | -2.2% | -26.0% | -18.7% | -22.3% | -22.2% | -25.7% |
| G11.U100.G67 | storm + trend out | 0.0% | -29.4% | -15.3% | -22.3% | -19.4% | -23.6% |
| G11.U100.G67 | trend half | -24.1% | -27.8% | -22.4% | -28.0% | -22.8% | -25.7% |
| G11.U100.G67 | none | -43.7% | -27.0% | -29.5% | -31.8% | -26.3% | -28.2% |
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
